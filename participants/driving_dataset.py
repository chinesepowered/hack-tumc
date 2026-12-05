"""Generate a multi-driver public-track driving dataset for Grand Prix teams.

Includes camera frames, measured speed, actions, recovery-from-mistake episodes,
per-car tyre wear, and multi-car traffic using only public training circuits.
Every shard is a version-1 compatible NumPy ``.npz`` archive with extended
per-frame fields so teams can use it directly with ``participants.rookie`` or
custom training pipelines.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from functools import partial
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np

from simulation.grand_prix.gpu_challenge import CAMERA_BACKEND, CAMERA_BACKENDS, HEIGHT, WIDTH
from simulation.grand_prix.policy import Action, Observation


PUBLIC_TRAINING_TRACKS = ("Spielberg", "Spa", "Silverstone", "Zandvoort")
SEGMENTS: tuple[str, ...] = (
    "vision_lap",
    "demo_vision_lap",
    "map_reference",
    "recovery",
    "race_traffic_tyrewear",
)
OVERTAKE_SEGMENT = "race_overtake"
EXPANDED_SEGMENTS = SEGMENTS + ("race_grid", "race_godot", "crash_recovery", "corner", OVERTAKE_SEGMENT)
TEST_TRACK = "Zandvoort"
SCHEMA_VERSION = 2


def _curvature(geometry: Any, progress: float) -> float:
    headings = [geometry.point_at(progress + offset)[2] for offset in (-2.0, 2.0)]
    return abs(math.remainder(headings[1] - headings[0], math.tau)) / 4.0


def _coverage(geometry: Any, x: float, y: float) -> float:
    return _curvature(geometry, geometry.project(x, y).s_m)


def validate_public_tracks(tracks: list[str] | tuple[str, ...], *,
                           allowed_tracks: tuple[str, ...] = PUBLIC_TRAINING_TRACKS) -> tuple[str, ...]:
    """Ensure every requested track is an allowed public training circuit."""
    if not tracks:
        raise ValueError("Provide at least one public training track")
    unique = tuple(dict.fromkeys(tracks))
    disallowed = [name for name in unique if name not in allowed_tracks]
    if disallowed:
        allowed = ", ".join(allowed_tracks)
        bad = ", ".join(disallowed)
        raise ValueError(
            f"Refusing non-public or held-out track(s): {bad}. "
            f"Allowed public training tracks: {allowed}"
        )
    return unique


def _fast_map_teacher_action(
    geometry: Any,
    x: float,
    y: float,
    yaw: float,
    speed: float,
    *,
    lateral_offset: float = 0.0,
    max_speed: float = 5.4,
    lateral_accel: float = 4.2,
    braking: float = 5.6,
    grip_fraction: float = 1.0,
) -> tuple[float, float]:
    """Curvature-aware pure-pursuit reference driver with optional offset and grip scaling."""
    progress = geometry.project(x, y).s_m
    lookahead = float(np.clip(0.85 + 0.16 * speed, 0.95, 1.75))
    goal_x, goal_y, _ = geometry.point_at(progress + lookahead, lateral_offset)
    dx, dy = goal_x - x, goal_y - y
    lateral = -math.sin(yaw) * dx + math.cos(yaw) * dy
    pursuit = 2.0 * lateral / max(dx * dx + dy * dy, 0.05)
    steering = float(np.clip(math.atan(0.33 * pursuit), -0.4, 0.4))

    grip = max(0.35, float(grip_fraction))
    eff_lat = lateral_accel * grip
    eff_brake = braking * grip
    distances = np.arange(0.0, 9.0, 1.0)
    points = np.array([geometry.point_at(progress + d, lateral_offset)[:2] for d in distances])
    headings = np.arctan2(*np.diff(points, axis=0).T[::-1])
    bend = np.abs(np.diff(np.unwrap(headings)))
    corner_speed = np.sqrt(eff_lat / np.maximum(bend, 1e-4))
    approach_speed = np.sqrt(corner_speed**2 + eff_brake * np.maximum(0.0, distances[1:-1] - 0.7))
    speed_limit = math.sqrt((eff_lat + 0.2) / max(abs(pursuit), 1e-4))
    target_speed = float(np.clip(min(max_speed, float(approach_speed.min()), speed_limit), 1.0, max_speed))
    return steering, target_speed


def _encode_context(observation: Observation) -> str:
    return json.dumps({
        "situation": asdict(observation.situation) if observation.situation is not None else None,
        "car_state": asdict(observation.car_state) if observation.car_state is not None else None,
        "opponents": [asdict(reading) for reading in observation.opponents],
    }, separators=(",", ":"))


def _opponents_ahead_count(snapshot: Any, ego_index: int, max_dist_m: float = 25.0) -> int:
    """Count opponent cars ahead of ego within ``max_dist_m`` in ego forward coordinates."""
    x0 = float(snapshot.x[ego_index])
    y0 = float(snapshot.y[ego_index])
    theta0 = float(snapshot.yaw[ego_index])
    c, s = math.cos(theta0), math.sin(theta0)
    count = 0
    for idx in range(len(snapshot.x)):
        if idx == ego_index:
            continue
        dx = float(snapshot.x[idx]) - x0
        dy = float(snapshot.y[idx]) - y0
        forward = c * dx + s * dy
        lateral = -s * dx + c * dy
        if 0.2 < forward <= max_dist_m and abs(lateral) <= 3.5:
            count += 1
    return count


class _SelectiveRaceCamera:
    """Render full NumpyCamera POV frames only for recorded ego car(s) to save CPU."""

    def __init__(self, inner: Any, recorded_indices: set[int]) -> None:
        self._inner = inner
        self._recorded = recorded_indices
        self._blank = np.zeros((inner.height, inner.width, 3), dtype=np.uint8)

    def render(self, snapshot: Any, car_index: int) -> np.ndarray:
        if car_index in self._recorded:
            return self._inner.render(snapshot, car_index)
        return self._blank


class _TrafficTyreReferenceDriver:
    """Privileged multi-car reference driver that adapts to traffic and tyre wear."""

    def __init__(
        self,
        physics: Any,
        track: Any,
        index: int,
        base_offset: float,
        max_speed: float,
        *,
        pit_wear_threshold: float = 0.42,
        worn_tyre_grip_fraction: float = 0.65,
        record_stride: int = 0,
        recorder: dict[str, list[Any]] | None = None,
    ) -> None:
        self.physics = physics
        self.track = track
        self.index = index
        self.base_offset = float(base_offset)
        self.max_speed = float(max_speed)
        self.pit_wear_threshold = float(pit_wear_threshold)
        self.worn_tyre_grip_fraction = float(worn_tyre_grip_fraction)
        self.record_stride = int(record_stride)
        self.recorder = recorder
        self._pitted = False
        self._peak_wear = 0.0

    async def start(self, timeout_s: float) -> None:
        return None

    async def close(self) -> None:
        return None

    async def act(self, observation: Observation, timeout_s: float) -> Action:
        snapshot = self.physics.snapshot()
        x = float(snapshot.x[self.index])
        y = float(snapshot.y[self.index])
        yaw = float(snapshot.yaw[self.index])
        speed = float(observation.speed_mps)
        wear = float(observation.tyre_wear) if observation.tyre_wear is not None else 0.0

        # Traffic-aware lateral avoidance and speed cap when close behind another car.
        c, s = math.cos(yaw), math.sin(yaw)
        lane_offset = self.base_offset
        speed_cap = self.max_speed
        closest_forward = 999.0
        closest_lateral = 0.0
        for other in range(len(snapshot.x)):
            if other == self.index:
                continue
            dx = float(snapshot.x[other]) - x
            dy = float(snapshot.y[other]) - y
            forward = c * dx + s * dy
            lateral = -s * dx + c * dy
            if 0.2 < forward < 5.5 and abs(lateral) < 1.1 and forward < closest_forward:
                closest_forward = forward
                closest_lateral = lateral

        if closest_forward < 5.0:
            # Steer away from the car directly ahead within safe track corridor.
            avoid_dir = -1.0 if closest_lateral >= 0.0 else 1.0
            lane_offset = float(np.clip(self.base_offset + 0.45 * avoid_dir, -0.55, 0.55))
            if closest_forward < 2.4 and abs(closest_lateral) < 0.55:
                speed_cap = min(speed_cap, max(1.8, speed * 0.75))

        grip_fraction = 1.0 - (1.0 - self.worn_tyre_grip_fraction) * wear
        steer, target_speed = _fast_map_teacher_action(
            self.track,
            x,
            y,
            yaw,
            speed,
            lateral_offset=lane_offset,
            max_speed=speed_cap,
            lateral_accel=3.8,
            braking=5.2,
            grip_fraction=grip_fraction,
        )

        self._peak_wear = max(self._peak_wear, wear)
        if self._peak_wear >= 0.25 and wear < 0.05:
            self._pitted = True
        pit_request = bool(
            observation.tyre_wear is not None
            and not self._pitted
            and wear >= self.pit_wear_threshold
        )
        action = Action(steering_rad=steer, target_speed_mps=target_speed, pit_request=pit_request)

        if self.recorder is not None and self.record_stride > 0 and observation.tick % self.record_stride == 0:
            if "poses" in self.recorder:
                self.recorder["poses"].append((snapshot.copy(), self.index))
            else:
                self.recorder["frames"].append(observation.frame.copy())
            self.recorder["speeds"].append(speed)
            self.recorder["actions"].append((steer, target_speed))
            self.recorder["tyre_wear"].append(wear)
            self.recorder["pit_requests"].append(pit_request)
            self.recorder["has_traffic"].append(True)
            self.recorder["opponents_ahead"].append(_opponents_ahead_count(snapshot, self.index))
            self.recorder["is_recovery"].append(False)
            self.recorder["episode_ids"].append(1)
            self.recorder["ticks"].append(int(observation.tick))
            self.recorder["contexts"].append(_encode_context(observation))
            if "curvature_per_m" in self.recorder:
                self.recorder["curvature_per_m"].append(_coverage(self.track, x, y))

        return action


def _save_shard(
    output: Path,
    *,
    frames: list[np.ndarray],
    speeds: list[float],
    actions: list[tuple[float, float]],
    tyre_wear: list[float],
    pit_requests: list[bool],
    has_traffic: list[bool],
    opponents_ahead: list[int],
    is_recovery: list[bool],
    episode_ids: list[int],
    ticks: list[int],
    metadata: dict[str, Any],
    curvature_per_m: list[float] | None = None,
    traffic_labels: dict[str, np.ndarray] | None = None,
    contexts: list[str] | None = None,
) -> dict[str, Any]:
    """Write a version-1 compatible .npz shard with extended per-frame arrays."""
    output.parent.mkdir(parents=True, exist_ok=True)
    frames_arr = np.asarray(frames, dtype=np.uint8)
    speeds_arr = np.asarray(speeds, dtype=np.float32)
    actions_arr = np.asarray(actions, dtype=np.float32)
    wear_arr = np.asarray(tyre_wear, dtype=np.float32)
    pit_arr = np.asarray(pit_requests, dtype=bool)
    traffic_arr = np.asarray(has_traffic, dtype=bool)
    opp_arr = np.asarray(opponents_ahead, dtype=np.int16)
    recovery_arr = np.asarray(is_recovery, dtype=bool)
    ep_arr = np.asarray(episode_ids, dtype=np.int32)
    tick_arr = np.asarray(ticks, dtype=np.int32)
    coverage = {}
    if curvature_per_m is not None:
        curvature = np.asarray(curvature_per_m, dtype=np.float32)
        coverage["curvature_per_m"] = curvature

    with output.open("wb") as stream:
        np.savez_compressed(
            stream,
            version=1,
            schema_version=SCHEMA_VERSION,
            frames=frames_arr,
            speeds=speeds_arr,
            actions=actions_arr,
            tyre_wear=wear_arr,
            pit_requests=pit_arr,
            has_traffic=traffic_arr,
            opponents_ahead=opp_arr,
            is_recovery=recovery_arr,
            episode_ids=ep_arr,
            ticks=tick_arr,
            **coverage,
            **(traffic_labels or {}),
            **({"contexts": np.asarray(contexts)} if contexts is not None else {}),
            **metadata,
        )

    valid_wear = wear_arr[np.isfinite(wear_arr)]
    return {
        **metadata,
        "path": output.name,
        "frames": int(len(frames_arr)),
        "bytes": int(output.stat().st_size),
        "sha256": sha256(output.read_bytes()).hexdigest(),
        "recovery_frames": int(recovery_arr.sum()),
        "traffic_frames": int(traffic_arr.sum()),
        "frames_with_opponents_ahead": int((opp_arr > 0).sum()),
        "pit_request_frames": int(pit_arr.sum()),
        "tyre_wear_min": float(valid_wear.min()) if len(valid_wear) else None,
        "tyre_wear_max": float(valid_wear.max()) if len(valid_wear) else None,
        **({
            "side_by_side_frames": int(traffic_labels["side_by_side"].sum()),
            "overtaking_frames": int(traffic_labels["overtaking"].sum()),
        } if traffic_labels is not None else {}),
        **({"curvature_frames": {
            "straight": int((curvature < 0.02).sum()),
            "bend": int(((curvature >= 0.02) & (curvature < 0.08)).sum()),
            "tight_corner": int((curvature >= 0.08).sum()),
        }} if curvature_per_m is not None else {}),
    }


def _generate_solo_driver_shard(
    output: Path,
    map_name: str,
    map_dir: Path | None,
    seed: int,
    *,
    driver_kind: str,
    segment_type: str,
    perturbed_samples: int,
    rollout_stride: int = 2,
    extra_camera_seeds: int = 1,
    annotate_coverage: bool = False,
    camera_backend: str,
    cameras: ExitStack,
) -> dict[str, Any]:
    from participants.cv_planner import Driver as CVPlannerDriver
    from participants.rookie_demos import teacher_action
    from simulation.grand_prix.race import TrackGeometry
    from simulation.grand_prix.time_trial import (
        DemoVisionDriver,
        TimeTrialConfig,
        load_track_assets,
        make_env,
        open_camera,
        start_pose_from_centerline,
    )

    config = TimeTrialConfig.onboard(map_name=map_name, seed=seed, camera_backend=camera_backend)
    assets = load_track_assets(map_name, map_dir)
    geometry = TrackGeometry(*assets.centerline_widths.T)
    rng = np.random.default_rng(seed)

    if driver_kind == "cv_planner":
        vision_driver: Any = CVPlannerDriver()
    elif driver_kind == "demo_vision":
        vision_driver = DemoVisionDriver(vmax=3.2)
    elif driver_kind == "map_teacher":
        vision_driver = None
    else:
        raise ValueError(f"Unsupported solo driver_kind: {driver_kind}")

    frames: list[np.ndarray] = []
    speeds: list[float] = []
    actions: list[tuple[float, float]] = []
    tyre_wear: list[float] = []
    pit_requests: list[bool] = []
    has_traffic: list[bool] = []
    opponents_ahead: list[int] = []
    is_recovery: list[bool] = []
    episode_ids: list[int] = []
    ticks: list[int] = []
    curvature = [] if annotate_coverage else None

    def predict(frame: np.ndarray | None, x: float, y: float, yaw: float, speed: float, tick: int) -> tuple[float, float]:
        if driver_kind == "cv_planner":
            pred = vision_driver.drive(Observation(frame, speed, tick, "practice"))
            return float(pred.steering_rad), float(pred.target_speed_mps)
        if driver_kind == "demo_vision":
            pred = vision_driver(Observation(frame, speed, tick, "practice"))
            return float(pred.steering_rad), float(pred.target_speed_mps)
        return teacher_action(geometry, x, y, yaw, speed)

    def append(frame: np.ndarray, speed: float, action: tuple[float, float], x: float, y: float,
               *, recovery: bool, ep: int, tick: int) -> None:
        frames.append(frame)
        speeds.append(float(speed))
        actions.append(action)
        tyre_wear.append(float("nan"))
        pit_requests.append(False)
        has_traffic.append(False)
        opponents_ahead.append(0)
        is_recovery.append(recovery)
        episode_ids.append(ep)
        ticks.append(tick)
        if curvature is not None:
            curvature.append(_coverage(geometry, x, y))

    # 1. Perturbed off-center / off-heading poses across varied camera texture seeds.
    cam_seeds = [seed + offset for offset in range(max(1, extra_camera_seeds))]
    per_cam = [perturbed_samples // len(cam_seeds)] * len(cam_seeds)
    per_cam[0] += perturbed_samples - sum(per_cam)

    def perturb(camera, idx, count):
        for sample_idx, progress in enumerate(rng.uniform(0.0, geometry.length_m, count)):
            right, left = geometry.width_at(float(progress))
            offset = float(np.clip(rng.normal(0.0, 0.38), -0.68 * right, 0.68 * left))
            x, y, heading = geometry.point_at(float(progress), offset)
            yaw = float(heading + rng.uniform(-0.28, 0.28))
            speed = float(rng.uniform(0.5, 5.4 if driver_kind == "map_teacher" else 4.8))
            frame = camera.render(x, y, yaw)
            action = predict(frame, x, y, yaw, speed, 0)
            append(frame, speed, action, x, y, recovery=abs(offset) > 0.25 or abs(yaw - heading) > 0.14, ep=-(idx + 1), tick=sample_idx)

    first_camera = cameras.enter_context(open_camera(assets.centerline_widths, config))
    perturb(first_camera, 0, per_cam[0])
    for idx, (cam_seed, count) in enumerate(zip(cam_seeds[1:], per_cam[1:]), start=1):
        if count:
            with open_camera(assets.centerline_widths, replace(config, camera_seed=cam_seed)) as camera:
                perturb(camera, idx, count)

    # 2. Closed-loop rollout lap in f1tenth_gym.
    interval = config.control_interval_steps()
    max_ticks = int(200 * config.control_hz)
    env = make_env(assets, config)
    teacher_completed = False
    rollout_count = 0
    try:
        obs, _ = env.reset(seed=seed, options={"poses": start_pose_from_centerline(assets.centerline_widths)})
        initial_lap = obs["lap_counts"][0]
        for tick in range(max_ticks):
            x, y, yaw, speed = (float(obs[key][0]) for key in ("poses_x", "poses_y", "poses_theta", "linear_vels_x"))
            record = tick % rollout_stride == 0
            frame = first_camera.render(x, y, yaw) if (vision_driver is not None or record) else None
            action = predict(frame, x, y, yaw, speed, tick)
            if record:
                assert frame is not None
                append(frame, speed, action, x, y, recovery=False, ep=1, tick=tick)
                rollout_count += 1
            for _ in range(interval):
                obs, _, terminated, truncated, _ = env.step(np.array([action]))
                teacher_completed = bool(obs["lap_counts"][0] > initial_lap and not obs["collisions"][0])
                if terminated or truncated or teacher_completed:
                    break
            if terminated or truncated or teacher_completed:
                break
    finally:
        env.close()

    metadata = {
        "map": map_name,
        "map_digest_sha256": assets.digest_sha256,
        "seed": int(seed),
        "perturbations": int(perturbed_samples),
        "rollout_frames": int(rollout_count),
        "teacher_completed": bool(teacher_completed),
        "teacher": driver_kind,
        "segment_type": segment_type,
    }
    metadata["renderer"] = camera_backend
    return _save_shard(
        output,
        frames=frames,
        speeds=speeds,
        actions=actions,
        tyre_wear=tyre_wear,
        pit_requests=pit_requests,
        has_traffic=has_traffic,
        opponents_ahead=opponents_ahead,
        is_recovery=is_recovery,
        episode_ids=episode_ids,
        ticks=ticks,
        metadata=metadata,
        curvature_per_m=curvature,
    )


def _generate_recovery_shard(
    output: Path,
    map_name: str,
    map_dir: Path | None,
    seed: int,
    *,
    episodes: int,
    episode_ticks: int,
    perturbed_samples: int,
    annotate_coverage: bool = False,
    camera_backend: str,
    cameras: ExitStack,
) -> dict[str, Any]:
    """Generate closed-loop recovery-from-mistake episodes and high-offset recovery poses."""
    from simulation.grand_prix.race import TrackGeometry
    from simulation.grand_prix.time_trial import (
        TimeTrialConfig,
        load_track_assets,
        make_env,
        open_camera,
    )

    config = TimeTrialConfig.onboard(map_name=map_name, seed=seed, camera_backend=camera_backend)
    assets = load_track_assets(map_name, map_dir)
    geometry = TrackGeometry(*assets.centerline_widths.T)
    rng = np.random.default_rng(seed)
    camera = cameras.enter_context(open_camera(assets.centerline_widths, config))

    frames: list[np.ndarray] = []
    speeds: list[float] = []
    actions: list[tuple[float, float]] = []
    tyre_wear: list[float] = []
    pit_requests: list[bool] = []
    has_traffic: list[bool] = []
    opponents_ahead: list[int] = []
    is_recovery: list[bool] = []
    episode_ids: list[int] = []
    ticks: list[int] = []
    curvature = [] if annotate_coverage else None

    # 1. High-offset static recovery poses across two texture seeds.
    for sample_idx, progress in enumerate(rng.uniform(0.0, geometry.length_m, perturbed_samples)):
        right, left = geometry.width_at(float(progress))
        side = -1.0 if sample_idx % 2 == 0 else 1.0
        mag = float(rng.uniform(0.35, 0.78))
        offset = side * mag * (right if side < 0 else left)
        x, y, heading = geometry.point_at(float(progress), offset)
        # Bias heading slightly outward so the teacher demonstrates active recovery.
        yaw = float(heading + rng.uniform(-0.38, 0.38))
        speed = float(rng.uniform(1.0, 5.4))
        frame = camera.render(x, y, yaw)
        action = _fast_map_teacher_action(geometry, x, y, yaw, speed)
        frames.append(frame)
        speeds.append(speed)
        actions.append(action)
        tyre_wear.append(float("nan"))
        pit_requests.append(False)
        has_traffic.append(False)
        opponents_ahead.append(0)
        is_recovery.append(True)
        episode_ids.append(-1)
        ticks.append(sample_idx)
        if curvature is not None:
            curvature.append(_coverage(geometry, x, y))

    # 2. Closed-loop mistake-injection & recovery rollouts in f1tenth_gym.
    interval = config.control_interval_steps()
    env = make_env(assets, config)
    clean_episodes = 0
    rollout_frames = 0
    try:
        for ep in range(episodes):
            progress = float((ep + 0.5) * geometry.length_m / max(1, episodes))
            right, left = geometry.width_at(progress)
            side = -1.0 if ep % 2 == 0 else 1.0
            offset = side * float(rng.uniform(0.42, 0.68)) * (right if side < 0 else left)
            x0, y0, heading0 = geometry.point_at(progress, offset)
            yaw0 = float(heading0 + side * rng.uniform(-0.18, 0.24))
            obs, _ = env.reset(
                seed=seed + ep + 1,
                options={"poses": np.array([[x0, y0, yaw0]], dtype=np.float64)},
            )
            ep_buf: list[tuple[np.ndarray, float, tuple[float, float], int, float, float]] = []
            collided = False
            # Optional mid-episode steering mistake injection to create realistic drift-and-recover arcs.
            mistake_start = episode_ticks // 2
            mistake_end = mistake_start + 5
            mistake_steer = float(side * rng.uniform(0.22, 0.34))

            for tick in range(episode_ticks):
                x, y, yaw, speed = (float(obs[key][0]) for key in ("poses_x", "poses_y", "poses_theta", "linear_vels_x"))
                teacher_act = _fast_map_teacher_action(geometry, x, y, yaw, speed)
                if mistake_start <= tick < mistake_end:
                    # Execute a deliberate mistake, while recording the teacher's corrective label.
                    exec_act = (mistake_steer, max(2.2, min(4.0, teacher_act[1])))
                else:
                    exec_act = teacher_act
                frame = camera.render(x, y, yaw)
                ep_buf.append((frame, speed, teacher_act, tick, x, y))
                for _ in range(interval):
                    obs, _, terminated, truncated, _ = env.step(np.array([exec_act]))
                    if obs["collisions"][0]:
                        collided = True
                        break
                    if terminated or truncated:
                        break
                if collided or terminated or truncated:
                    break

            if not collided and ep_buf:
                clean_episodes += 1
                for frame, speed, teacher_act, tick, x, y in ep_buf:
                    frames.append(frame)
                    speeds.append(speed)
                    actions.append(teacher_act)
                    tyre_wear.append(float("nan"))
                    pit_requests.append(False)
                    has_traffic.append(False)
                    opponents_ahead.append(0)
                    is_recovery.append(True)
                    episode_ids.append(ep + 1)
                    ticks.append(tick)
                    if curvature is not None:
                        curvature.append(_coverage(geometry, x, y))
                    rollout_frames += 1
    finally:
        env.close()

    metadata = {
        "map": map_name,
        "map_digest_sha256": assets.digest_sha256,
        "seed": int(seed),
        "perturbations": int(perturbed_samples),
        "rollout_frames": int(rollout_frames),
        "teacher_completed": bool(clean_episodes > 0),
        "teacher": "recovery_map_teacher",
        "segment_type": "recovery",
    }
    metadata["renderer"] = camera_backend
    return _save_shard(
        output,
        frames=frames,
        speeds=speeds,
        actions=actions,
        tyre_wear=tyre_wear,
        pit_requests=pit_requests,
        has_traffic=has_traffic,
        opponents_ahead=opponents_ahead,
        is_recovery=is_recovery,
        episode_ids=episode_ids,
        ticks=ticks,
        metadata=metadata,
        curvature_per_m=curvature,
    )


def _generate_race_traffic_tyrewear_shard(
    output: Path,
    map_name: str,
    map_dir: Path | None,
    seed: int,
    *,
    cars: int = 4,
    laps: int = 2,
    record_stride: int = 2,
    segment: str = "race_traffic_tyrewear",
    annotate_coverage: bool = False,
    camera_backend: str,
) -> dict[str, Any]:
    """Run an Elite-level multi-car race with rendered traffic and per-car tyre wear."""
    from simulation.grand_prix.race import (
        F1TenthPhysics,
        MechanicsConfig,
        NumpyCamera,
        RaceConfig,
        TeamEntry,
        load_track_geometry,
        run_race_sync,
    )
    from simulation.grand_prix.time_trial import load_track_assets

    assets = load_track_assets(map_name, map_dir)
    varied = segment != "race_traffic_tyrewear"
    godot = camera_backend == CAMERA_BACKEND
    config = RaceConfig(
        track=map_name,
        map_dir=None if map_dir is None else str(map_dir),
        laps=laps,
        seed=seed,
        broadcast_visibility="public",
        **({"camera_width": WIDTH, "camera_height": HEIGHT} if godot else {}),
        max_duration_s=240.0 * laps,
        inference_timeout_s=0.25,
        finished_cooldown_speed_mps=0.0,
        include_opponents_in_camera=True,
        grid_spacing_m=1.6 if segment == "race_godot" else 2.6 if varied else 2.0,
        level=3,
        mechanics=MechanicsConfig(
            mandatory_pit=True,
            pit_window_start_lap=min(2, laps),
            pit_window_end_lap=laps,
            tyre_wear_per_m=0.0008,
            tyre_wear_lateral_weight=0.5,
            worn_tyre_grip_fraction=0.65,
        ),
    )
    track = load_track_geometry(config)
    physics = F1TenthPhysics(config, cars)
    car_dimensions = physics.car_dimensions if godot else None

    # Record from ego car index 2 (starts mid-pack so traffic is directly ahead!).
    ego_index = min(2, cars - 1)
    recorder: dict[str, list[Any]] = {
        "frames": [],
        "speeds": [],
        "actions": [],
        "tyre_wear": [],
        "pit_requests": [],
        "has_traffic": [],
        "opponents_ahead": [],
        "is_recovery": [],
        "episode_ids": [],
        "ticks": [],
        "contexts": [],
    }
    if annotate_coverage:
        recorder["curvature_per_m"] = []
    if godot:
        recorder["poses"] = []

    palette = [
        (220, 45, 45),
        (40, 120, 230),
        (45, 190, 95),
        (235, 175, 35),
        (170, 70, 210),
        (235, 110, 40),
    ]
    colors = [palette[idx % len(palette)] for idx in range(cars)]
    pit_lane = None
    from simulation.grand_prix.pit import PitLane

    pit_lane = PitLane.build(track, config.mechanics.pit_entry_s_m)
    if godot:
        blank = np.zeros((config.camera_height, config.camera_width, 3), dtype=np.uint8)

        class BlankCamera:
            def render(self, snapshot: Any, index: int) -> np.ndarray:
                return blank

        camera = BlankCamera()
    else:
        base_camera = NumpyCamera(track, config, colors, pit_lane=pit_lane)
        camera = _SelectiveRaceCamera(base_camera, recorded_indices={ego_index})

    entries: list[TeamEntry] = []
    for idx in range(cars):
        lane = 0.35 if idx % 2 == 0 else -0.35
        # Make cars ahead slightly slower than ego so ego catches and interacts with traffic.
        pace = 4.55 if idx < ego_index else (5.05 if idx == ego_index else 4.75)
        if varied:
            lane *= -1 if segment == "race_godot" else 0.75
            pace += (-0.35, 0.15, 0.25, -0.1)[idx % 4]
        driver = _TrafficTyreReferenceDriver(
            physics,
            track,
            idx,
            lane,
            pace,
            pit_wear_threshold=0.35,
            worn_tyre_grip_fraction=config.mechanics.worn_tyre_grip_fraction,
            record_stride=record_stride if idx == ego_index else 0,
            recorder=recorder if idx == ego_index else None,
        )
        entries.append(TeamEntry(f"ref-{idx + 1}", driver, color=colors[idx]))

    result = run_race_sync(entries, config, physics=physics, camera=camera)
    ego_result = next(r for r in result.results if r.team_id == f"ref-{ego_index + 1}")
    completed = bool(not result.partial and ego_result.laps_completed >= laps)
    if godot:
        from simulation.grand_prix.godot_camera import GodotRaceCamera

        renderer = GodotRaceCamera(track, config, colors, pit_lane, car_dimensions=car_dimensions)
        try:
            recorder["frames"] = [renderer.render(snapshot, index) for snapshot, index in recorder.pop("poses")]
        finally:
            renderer.close()

    metadata = {
        "map": map_name,
        "map_digest_sha256": assets.digest_sha256,
        "seed": int(seed),
        "perturbations": 0,
        "rollout_frames": int(len(recorder["frames"])),
        "teacher_completed": completed,
        "teacher": "race_reference",
        "segment_type": segment,
    }
    metadata["renderer"] = camera_backend
    return _save_shard(
        output,
        **recorder,
        metadata=metadata,
    )


def _overtake_proximity(snapshot: Any, ego_index: int) -> tuple[bool, float]:
    dx = snapshot.x - snapshot.x[ego_index]
    dy = snapshot.y - snapshot.y[ego_index]
    c, s = math.cos(snapshot.yaw[ego_index]), math.sin(snapshot.yaw[ego_index])
    forward = c * dx + s * dy
    lateral = np.abs(-s * dx + c * dy)
    rival = np.arange(len(dx)) != ego_index
    alongside = (np.abs(forward) <= 0.58) & (lateral <= 1.5) & rival
    ahead = (forward > 0.2) & (forward <= 25.0) & (lateral <= 3.5) & rival
    return bool(alongside.any()), float(forward[ahead].min(initial=np.inf))


def _generate_overtake_shard(
    output: Path, map_name: str, map_dir: Path | None, seed: int, *, episodes: int, stride: int,
    camera_backend: str,
) -> dict[str, Any]:
    from simulation.grand_prix.craft import HOLD_S, CleanPass, score_race_records
    from simulation.grand_prix.live_feed import read_events
    from simulation.grand_prix.race import (
        F1TenthPhysics, NullCamera, NumpyCamera, RaceConfig, TeamEntry, load_track_geometry, run_race_sync,
    )
    from simulation.grand_prix.time_trial import load_track_assets

    if episodes < 1 or stride < 1:
        raise ValueError("Overtake episodes and recording stride must be positive")
    godot = camera_backend == CAMERA_BACKEND
    config = RaceConfig(
        track=map_name, map_dir=None if map_dir is None else str(map_dir), seed=seed, laps=2,
        broadcast_visibility="public", max_duration_s=7.5, inference_timeout_s=0.25,
        **({"camera_width": WIDTH, "camera_height": HEIGHT} if godot else {}),
    )
    track = load_track_geometry(config)
    assets = load_track_assets(map_name, map_dir)
    colors = [(220, 45, 45), (40, 120, 230)]
    ego_index = 1
    rng = np.random.default_rng(seed)
    frames, speeds, actions, opponents, ids, ticks, curvature = [], [], [], [], [], [], []
    side_by_side, overtaking, gaps, contexts = [], [], [], []
    pass_count = 0

    class StaggeredPhysics(F1TenthPhysics):
        grid: np.ndarray

        def __enter__(self) -> StaggeredPhysics:
            return self

        def __exit__(self, *exc_info: Any) -> None:
            super().close()

        def close(self) -> None:
            # The episode runner does not own this shared environment.
            pass

        def reset(self, poses: np.ndarray) -> Any:
            return super().reset(self.grid)

    class PassingDriver:
        def __init__(self, physics: F1TenthPhysics, index: int, lane: float, pace: float) -> None:
            self.physics, self.index, self.lane, self.pace = physics, index, lane, pace
            self.samples = []

        async def start(self, timeout_s: float) -> None:
            return None

        async def close(self) -> None:
            return None

        async def act(self, observation: Observation, timeout_s: float) -> Action:
            snapshot = self.physics.snapshot()
            index = self.index
            lane = self.lane
            if index == ego_index:
                # Settle behind first, then move to the opposite side before drawing level.
                elapsed = observation.tick * config.control_dt
                blend = min(1.0, max(0.0, (elapsed - 0.35) / 0.75))
                lane *= 1.3 * blend - 0.3
            steer, speed = _fast_map_teacher_action(
                track, snapshot.x[index], snapshot.y[index], snapshot.yaw[index], observation.speed_mps,
                lateral_offset=lane, max_speed=self.pace, lateral_accel=3.4,
            )
            if index == ego_index and observation.tick % stride == 0:
                self.samples.append((snapshot.copy(), observation.tick, observation.speed_mps, (steer, speed),
                                     _encode_context(observation)))
            return Action(steering_rad=steer, target_speed_mps=speed)

    # Spread starts across the circuit, favoring sections with room to establish a pass.
    sections = np.linspace(0.0, track.length_m, num=9)
    starts = []
    for lo, hi in zip(sections[:-1], sections[1:]):
        candidates = np.linspace(lo, hi, num=12, endpoint=False)
        midpoint = track.length_m / 2
        # Race initialization wraps progress at the midpoint; keep both cars on the same side.
        candidates = candidates[(candidates < midpoint - 3.0) | (candidates > midpoint + 0.5)]
        starts.append(sorted(candidates, key=lambda pos: sum(
            _curvature(track, pos + offset) for offset in (0.0, 4.0, 8.0, 12.0, 16.0, 20.0)
        ))[:4])

    with (TemporaryDirectory(prefix="gp-overtake-") as telemetry_dir,
          StaggeredPhysics(config, 2) as physics, ExitStack() as cameras):
        if godot:
            from simulation.grand_prix.godot_camera import GodotRaceCamera

            camera = GodotRaceCamera(track, config, colors, None, car_dimensions=physics.car_dimensions)
            cameras.callback(camera.close)
        else:
            camera = NumpyCamera(track, config, colors)
        for episode in range(episodes):
            start = float(rng.choice(starts[episode % len(starts)]))
            gap = float(rng.uniform(1.55, 2.35))
            lane = (-1 if episode % 2 else 1) * float(rng.uniform(0.36, 0.44))
            rival_pace = float(rng.uniform(2.8, 3.4))
            delta = float(rng.uniform(1.0, 1.55))
            physics.grid = np.asarray([track.point_at(start + gap, lane), track.point_at(start, 0.3 * lane)])
            rival = PassingDriver(physics, 0, lane, rival_pace)
            ego = PassingDriver(physics, ego_index, -lane, rival_pace + delta)
            feed = Path(telemetry_dir) / f"{episode}.jsonl"
            run_race_sync(
                [TeamEntry("rival", rival, color=colors[0]), TeamEntry("ego", ego, color=colors[1])],
                config, physics=physics, camera=NullCamera(), telemetry_path=feed,
            )
            windows: list[CleanPass] = []
            score_race_records(read_events(feed), pass_windows=windows)
            windows = [
                window for window in windows if window.passer == "ego"
                and window.held_until_s - window.swap_s >= HOLD_S - 1e-6
            ]
            pass_count += len(windows)
            for snapshot, tick, speed, action, context in ego.samples:
                elapsed = tick * config.control_dt
                alongside, gap_ahead = _overtake_proximity(snapshot, ego_index)
                frames.append(camera.render(snapshot, ego_index))
                speeds.append(speed)
                actions.append(action)
                opponents.append(_opponents_ahead_count(snapshot, ego_index))
                ids.append(episode + 1)
                ticks.append(tick)
                curvature.append(_coverage(track, snapshot.x[ego_index], snapshot.y[ego_index]))
                side_by_side.append(alongside)
                overtaking.append(any(w.swap_s - 1e-6 <= elapsed <= w.held_until_s + 1e-6 for w in windows))
                gaps.append(gap_ahead)
                contexts.append(context)

    count = len(frames)
    return _save_shard(
        output, frames=frames, speeds=speeds, actions=actions, tyre_wear=[math.nan] * count,
        pit_requests=[False] * count, has_traffic=[True] * count, opponents_ahead=opponents,
        is_recovery=[False] * count, episode_ids=ids, ticks=ticks, curvature_per_m=curvature,
        contexts=contexts,
        traffic_labels={
            "side_by_side": np.asarray(side_by_side, dtype=bool),
            "overtaking": np.asarray(overtaking, dtype=bool),
            "gap_ahead_m": np.asarray(gaps, dtype=np.float32),
        },
        metadata={
            "map": map_name, "map_digest_sha256": assets.digest_sha256, "seed": seed,
            "perturbations": 0, "rollout_frames": count, "teacher_completed": count == (
                episodes * math.ceil(config.max_duration_s * config.control_hz / stride)
            ),
            "teacher": "race_reference", "segment_type": OVERTAKE_SEGMENT, "renderer": camera_backend,
            "clean_passes": pass_count,
        },
    )


def _crash_restarts(env: Any, geometry: Any, config: Any, rng: np.random.Generator, seed: int,
                    episodes: int, ticks: int) -> list[tuple[int, int, float, float, float, float, tuple[float, float]]]:
    rows = []
    interval = config.control_interval_steps()
    for episode in range(1, episodes + 1):
        progress = float(rng.uniform(0, geometry.length_m))
        side = -1 if episode % 2 else 1
        x, y, heading = geometry.point_at(progress)
        obs, _ = env.reset(seed=seed + episode, options={"poses": np.array([[x, y, heading + side * 0.85]])})
        for _ in range(120):
            obs, _, done, truncated, _ = env.step(np.array([[side * 0.24, 3.0]]))
            if done or truncated:
                break
        if not obs["collisions"][0]:
            continue
        hit = geometry.project(float(obs["poses_x"][0]), float(obs["poses_y"][0]))
        right, left = geometry.width_at(hit.s_m)
        side = -1 if hit.lateral_m < 0 else 1
        x, y, heading = geometry.point_at(hit.s_m, side * 0.48 * (right if side < 0 else left))
        obs, _ = env.reset(seed=seed + episode, options={"poses": np.array([[x, y, heading - side * 0.18]])})
        recovered = []
        for tick in range(ticks):
            x, y, yaw, speed = (float(obs[key][0]) for key in ("poses_x", "poses_y", "poses_theta", "linear_vels_x"))
            action = _fast_map_teacher_action(geometry, x, y, yaw, speed, max_speed=3.2)
            recovered.append((episode, tick, x, y, yaw, speed, action))
            for _ in range(interval):
                obs, _, done, truncated, _ = env.step(np.array([action]))
                if done or truncated:
                    break
            if done or truncated:
                break
        else:
            rows.extend(recovered)
    return rows


def _generate_targeted_shard(output: Path, map_name: str, map_dir: Path | None, seed: int, *,
                             segment: str, samples: int, episodes: int, ticks: int,
                             camera_backend: str) -> dict[str, Any]:
    from simulation.grand_prix.race import TrackGeometry
    from simulation.grand_prix.time_trial import TimeTrialConfig, load_track_assets, make_env, open_camera

    config = TimeTrialConfig.onboard(map_name=map_name, seed=seed, camera_backend=camera_backend)
    assets = load_track_assets(map_name, map_dir)
    geometry = TrackGeometry(*assets.centerline_widths.T)
    rng = np.random.default_rng(seed)

    crash = segment == "crash_recovery"
    if crash:
        env = make_env(assets, config)
        try:
            rows = _crash_restarts(env, geometry, config, rng, seed, episodes, ticks)
        finally:
            env.close()
    else:
        grid = np.arange(0, geometry.length_m, 0.25)
        candidates = [float(s) for s in grid if _curvature(geometry, float(s)) >= 0.04]
        rows = []
        for tick, progress in enumerate(rng.choice(candidates, samples)):
            x, y, heading = geometry.point_at(float(progress), float(rng.uniform(-0.35, 0.35)))
            yaw = heading + float(rng.uniform(-0.18, 0.18))
            speed = float(rng.uniform(1.2, 5.4))
            rows.append((-1, tick, x, y, yaw, speed, _fast_map_teacher_action(geometry, x, y, yaw, speed)))
    if not rows:
        raise ValueError(f"No {segment} examples recorded on {map_name}")

    episode_ids, ticks_recorded, xs, ys, yaws, speeds, actions = map(list, zip(*rows))
    count = len(rows)
    with open_camera(assets.centerline_widths, config) as camera:
        frames = [camera.render(x, y, yaw) for x, y, yaw in zip(xs, ys, yaws)]
    return _save_shard(
        output,
        frames=frames,
        speeds=speeds, actions=actions, tyre_wear=[math.nan] * count,
        pit_requests=[False] * count, has_traffic=[False] * count, opponents_ahead=[0] * count,
        is_recovery=[crash] * count, episode_ids=episode_ids, ticks=ticks_recorded,
        curvature_per_m=[_coverage(geometry, x, y) for x, y in zip(xs, ys)],
        metadata={
            "map": map_name, "map_digest_sha256": assets.digest_sha256, "seed": seed,
            "perturbations": 0 if crash else count, "rollout_frames": count if crash else 0,
            "teacher_completed": crash, "teacher": "recovery_map_teacher" if crash else "map_teacher",
            "segment_type": segment, "renderer": camera_backend,
        },
    )


@dataclass(frozen=True)
class DatasetConfig:
    tracks: tuple[str, ...] = PUBLIC_TRAINING_TRACKS
    segments: tuple[str, ...] = SEGMENTS
    seed: int = 100
    vision_samples: int = 800
    demo_vision_samples: int = 400
    map_reference_samples: int = 2400
    recovery_samples: int = 800
    recovery_episodes: int = 12
    recovery_episode_ticks: int = 60
    race_cars: int = 4
    race_laps: int = 2
    rollout_stride: int = 2
    race_stride: int = 2
    expanded: bool = False
    corner_samples: int = 600
    crash_episodes: int = 24
    crash_ticks: int = 35
    godot_stride: int = 8
    overtake_episodes: int = 40
    camera_backend: str = CAMERA_BACKEND


def _run_shard_job(
    job: tuple[str, str, int],
    *,
    output_dir: Path,
    map_dir: Path | None,
    cfg: DatasetConfig,
) -> dict[str, Any]:
    with ExitStack() as cameras:
        return _generate_shard(job, output_dir=output_dir, map_dir=map_dir, cfg=cfg, cameras=cameras)


def _generate_shard(job, *, output_dir, map_dir, cfg, cameras):
    map_name, segment, shard_seed = job
    shard_path = output_dir / "shards" / f"{map_name}_{segment}.npz"
    if segment == "vision_lap":
        return _generate_solo_driver_shard(
            shard_path,
            map_name,
            map_dir,
            shard_seed,
            driver_kind="cv_planner",
            segment_type=segment,
            perturbed_samples=cfg.vision_samples,
            rollout_stride=cfg.rollout_stride,
            extra_camera_seeds=2,
            annotate_coverage=cfg.expanded,
            camera_backend=cfg.camera_backend, cameras=cameras,
        )
    if segment == "demo_vision_lap":
        return _generate_solo_driver_shard(
            shard_path,
            map_name,
            map_dir,
            shard_seed,
            driver_kind="demo_vision",
            segment_type=segment,
            perturbed_samples=cfg.demo_vision_samples,
            rollout_stride=cfg.rollout_stride,
            extra_camera_seeds=1,
            annotate_coverage=cfg.expanded,
            camera_backend=cfg.camera_backend, cameras=cameras,
        )
    if segment == "map_reference":
        return _generate_solo_driver_shard(
            shard_path,
            map_name,
            map_dir,
            shard_seed,
            driver_kind="map_teacher",
            segment_type=segment,
            perturbed_samples=cfg.map_reference_samples,
            rollout_stride=cfg.rollout_stride,
            extra_camera_seeds=3,
            annotate_coverage=cfg.expanded,
            camera_backend=cfg.camera_backend, cameras=cameras,
        )
    if segment == "recovery":
        return _generate_recovery_shard(
            shard_path,
            map_name,
            map_dir,
            shard_seed,
            episodes=cfg.recovery_episodes,
            episode_ticks=cfg.recovery_episode_ticks,
            perturbed_samples=cfg.recovery_samples,
            annotate_coverage=cfg.expanded,
            camera_backend=cfg.camera_backend, cameras=cameras,
        )
    if segment in ("race_traffic_tyrewear", "race_grid", "race_godot"):
        return _generate_race_traffic_tyrewear_shard(
            shard_path,
            map_name,
            map_dir,
            shard_seed,
            cars=cfg.race_cars,
            laps=cfg.race_laps,
            record_stride=cfg.godot_stride if segment == "race_godot" else cfg.race_stride,
            segment=segment,
            annotate_coverage=cfg.expanded,
            camera_backend=cfg.camera_backend,
        )
    if segment == OVERTAKE_SEGMENT:
        return _generate_overtake_shard(
            shard_path, map_name, map_dir, shard_seed,
            episodes=cfg.overtake_episodes, stride=cfg.race_stride, camera_backend=cfg.camera_backend,
        )
    if segment in ("corner", "crash_recovery"):
        return _generate_targeted_shard(
            shard_path, map_name, map_dir, shard_seed, segment=segment,
            samples=cfg.corner_samples, episodes=cfg.crash_episodes, ticks=cfg.crash_ticks,
            camera_backend=cfg.camera_backend,
        )
    raise ValueError(f"Unknown segment: {segment}")


def build_dataset(
    output_dir: Path,
    *,
    map_dir: Path | None = None,
    config: DatasetConfig | None = None,
    jobs: int = 1,
) -> dict[str, Any]:
    """Build the complete public-track dataset and write ``manifest.json``."""
    cfg = config or DatasetConfig()
    if cfg.camera_backend not in CAMERA_BACKENDS:
        raise ValueError(f"unknown onboard camera backend: {cfg.camera_backend}")
    tracks = validate_public_tracks(cfg.tracks)
    if not cfg.segments:
        raise ValueError("Provide at least one segment type")
    segments = tuple(dict.fromkeys(cfg.segments))
    available_segments = EXPANDED_SEGMENTS if cfg.expanded else SEGMENTS
    invalid_segments = [s for s in segments if s not in available_segments]
    if invalid_segments:
        raise ValueError(f"Unknown segment(s): {', '.join(invalid_segments)}")
    if jobs < 1:
        raise ValueError("jobs must be positive")
    if cfg.expanded and not set(tracks) - {TEST_TRACK}:
        raise ValueError("Expanded dataset requires at least one training track")

    output_dir = Path(output_dir)
    (output_dir / "shards").mkdir(parents=True, exist_ok=True)

    started = perf_counter()
    shard_jobs = [
        (track, segment, cfg.seed + (
            PUBLIC_TRAINING_TRACKS.index(track) * 100 + EXPANDED_SEGMENTS.index(segment) * 10
            if cfg.expanded else t_idx * 100 + s_idx * 10
        ))
        for t_idx, track in enumerate(tracks)
        for s_idx, segment in enumerate(segments)
    ]
    worker = partial(_run_shard_job, output_dir=output_dir, map_dir=map_dir, cfg=cfg)
    if jobs == 1:
        shard_reports = [worker(job) for job in shard_jobs]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            shard_reports = list(pool.map(worker, shard_jobs))

    total_frames = sum(r["frames"] for r in shard_reports)
    total_bytes = sum(r["bytes"] for r in shard_reports)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "renderer": cfg.camera_backend,
        "public_training_tracks": list(tracks),
        "segments": list(segments),
        "seed": cfg.seed,
        "total_frames": total_frames,
        "total_bytes": total_bytes,
        "recovery_frames": sum(r["recovery_frames"] for r in shard_reports),
        "traffic_frames": sum(r["traffic_frames"] for r in shard_reports),
        "frames_with_opponents_ahead": sum(r["frames_with_opponents_ahead"] for r in shard_reports),
        "pit_request_frames": sum(r["pit_request_frames"] for r in shard_reports),
        "drivers": sorted({r["teacher"] for r in shard_reports}),
        "generation_s": round(perf_counter() - started, 2),
        "shards": shard_reports,
    }
    if cfg.expanded:
        manifest["split"] = fixed_split(shard_reports)
        if OVERTAKE_SEGMENT in segments:
            for key in ("clean_passes", "side_by_side_frames", "overtaking_frames"):
                manifest[key] = sum(row.get(key, 0) for row in shard_reports)
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def fixed_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    split = {}
    for name in ("train", "test"):
        group = [row for row in rows if (row["map"] == TEST_TRACK) == (name == "test")]
        split[name] = {
            "tracks": sorted({row["map"] for row in group}),
            "shards": sorted(row["path"] for row in group),
            "frames": sum(row["frames"] for row in group),
        }
    return split


def train_from_dataset(
    dataset_dir: Path,
    output: Path,
    *,
    segments: tuple[str, ...] = ("map_reference", "recovery", "vision_lap"),
    tracks: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Train a from-scratch Rookie policy checkpoint from selected dataset shards."""
    from participants.rookie import train as rookie_train

    manifest_path = Path(dataset_dir) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    default_tracks = manifest["split"]["train"]["tracks"] if "split" in manifest else manifest["public_training_tracks"]
    allowed_tracks = (set(validate_public_tracks(tracks)) if tracks
                      else set(default_tracks).intersection(PUBLIC_TRAINING_TRACKS))
    selected_segments = set(segments)
    shard_paths = [
        Path(dataset_dir) / "shards" / entry["path"]
        for entry in manifest["shards"]
        if entry["map"] in allowed_tracks and entry["segment_type"] in selected_segments
    ]
    if not shard_paths:
        raise ValueError("No dataset shards matched the requested tracks and segments")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = rookie_train(shard_paths, output)
    report["selected_segments"] = sorted(selected_segments)
    report["selected_tracks"] = sorted(allowed_tracks)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen = subparsers.add_parser("generate", help="generate public-track driving dataset shards")
    gen.add_argument("--output", type=Path, required=True)
    gen.add_argument("--map-dir", type=Path, help="parent directory of staged public training maps")
    gen.add_argument(
        "--track",
        action="append",
        dest="tracks",
        help=f"public training track (repeatable; allowed: {', '.join(PUBLIC_TRAINING_TRACKS)})",
    )
    gen.add_argument(
        "--segment",
        action="append",
        dest="segments",
        choices=EXPANDED_SEGMENTS,
        help="segment type to generate (repeatable; defaults to all)",
    )
    gen.add_argument("--seed", type=int, default=100)
    gen.add_argument("--expanded", action="store_true", help="include the fixed split and expanded segments")
    gen.add_argument("--camera-backend", choices=CAMERA_BACKENDS, default=CAMERA_BACKEND)
    gen.add_argument("--jobs", type=int, default=1)
    gen.add_argument("--vision-samples", type=int, default=800)
    gen.add_argument("--demo-vision-samples", type=int, default=400)
    gen.add_argument("--map-reference-samples", type=int, default=2400)
    gen.add_argument("--recovery-samples", type=int, default=800)
    gen.add_argument("--recovery-episodes", type=int, default=12)
    gen.add_argument("--recovery-episode-ticks", type=int, default=60)
    gen.add_argument("--race-cars", type=int, default=4)
    gen.add_argument("--race-laps", type=int, default=2)
    gen.add_argument("--race-stride", type=int,
                     help="record every Nth control tick (default: 8 for race_godot, 2 for other races)")
    gen.add_argument("--overtake-episodes", type=int, default=40)

    trn = subparsers.add_parser("train", help="train a from-scratch Rookie checkpoint from dataset shards")
    trn.add_argument("--dataset-dir", type=Path, required=True)
    trn.add_argument("--output", type=Path, required=True)
    trn.add_argument(
        "--segment",
        action="append",
        dest="segments",
        choices=EXPANDED_SEGMENTS,
        help="segment(s) to train on (default: map_reference, recovery, vision_lap)",
    )

    args = parser.parse_args()
    if args.command == "generate":
        if args.race_stride is not None and args.race_stride < 1:
            parser.error("--race-stride must be positive")
        cfg = DatasetConfig(
            tracks=tuple(args.tracks) if args.tracks else PUBLIC_TRAINING_TRACKS,
            segments=tuple(args.segments) if args.segments else EXPANDED_SEGMENTS if args.expanded else SEGMENTS,
            expanded=args.expanded,
            seed=args.seed,
            vision_samples=args.vision_samples,
            demo_vision_samples=args.demo_vision_samples,
            map_reference_samples=args.map_reference_samples,
            recovery_samples=args.recovery_samples,
            recovery_episodes=args.recovery_episodes,
            recovery_episode_ticks=args.recovery_episode_ticks,
            race_cars=args.race_cars,
            race_laps=args.race_laps,
            race_stride=DatasetConfig.race_stride if args.race_stride is None else args.race_stride,
            godot_stride=DatasetConfig.godot_stride if args.race_stride is None else args.race_stride,
            overtake_episodes=args.overtake_episodes,
            camera_backend=args.camera_backend,
        )
        try:
            report = build_dataset(args.output, map_dir=args.map_dir, config=cfg, jobs=args.jobs)
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps(report, indent=2))
        return 0

    segments = tuple(args.segments) if args.segments else ("map_reference", "recovery", "vision_lap")
    report = train_from_dataset(args.dataset_dir, args.output, segments=segments)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
