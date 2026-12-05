"""Generate paired RGB/speed and privileged teacher actions on public maps."""

from pathlib import Path

import numpy as np


def teacher_action(geometry, x: float, y: float, yaw: float, speed: float) -> tuple[float, float]:
    progress = geometry.project(x, y).s_m
    lookahead = np.clip(0.9 + 0.16 * speed, 1.0, 1.75)
    goal_x, goal_y, _ = geometry.point_at(progress + lookahead)
    dx, dy = goal_x - x, goal_y - y
    lateral = -np.sin(yaw) * dx + np.cos(yaw) * dy
    pursuit = 2 * lateral / max(dx * dx + dy * dy, 0.05)
    steering = np.clip(np.arctan(0.33 * pursuit), -0.4, 0.4)

    distances = np.arange(0.0, 9.0, 1.0)
    points = np.array([geometry.point_at(progress + d)[:2] for d in distances])
    headings = np.arctan2(*np.diff(points, axis=0).T[::-1])
    bend = np.abs(np.diff(np.unwrap(headings)))
    corner_speed = np.sqrt(3.4 / np.maximum(bend, 1e-4))
    approach_speed = np.sqrt(corner_speed ** 2 + 5.6 * np.maximum(0, distances[1:-1] - 0.7))
    speed_limit = np.sqrt(3.6 / max(abs(pursuit), 1e-4))
    return float(steering), float(min(5.4, approach_speed.min(), speed_limit))


def export_demos(
    output: Path, map_name: str, map_dir: Path | None, seed: int, samples: int, *, vision: bool = False,
) -> dict:
    from simulation.grand_prix.policy import Observation
    from simulation.grand_prix.race import TrackGeometry
    from simulation.grand_prix.time_trial import (
        TimeTrialConfig,
        _load_pov_camera_module,
        load_track_assets,
        make_env,
        start_pose_from_centerline,
    )

    if samples < 1:
        raise ValueError("samples must be positive")
    config = TimeTrialConfig(map_name=map_name, seed=seed, camera_seed=seed)
    assets = load_track_assets(map_name, map_dir)
    geometry = TrackGeometry(*assets.centerline_widths.T)
    pov = _load_pov_camera_module()
    texture, origin = pov.build_texture(geometry.xs, geometry.ys, geometry.w_left, geometry.w_right, seed=seed)
    camera = pov.PovCamera(texture, origin, width=config.image_width, height=config.image_height,
                           supersample=config.camera_supersample)
    rng = np.random.default_rng(seed)
    frames, speeds, actions = [], [], []
    if vision:
        from .cv_planner import Driver

        planner = Driver()

    def drive(x, y, yaw, speed, tick, record):
        frame = camera.render(x, y, yaw) if vision or record else None
        if vision:
            prediction = planner.drive(Observation(frame, speed, tick, "practice"))
            action = prediction.steering_rad, prediction.target_speed_mps
        else:
            action = teacher_action(geometry, x, y, yaw, speed)
        if record:
            frames.append(frame)
            speeds.append(speed)
            actions.append(action)
        return action

    for progress in rng.uniform(0, geometry.length_m, samples):
        right, left = geometry.width_at(progress)
        offset = float(np.clip(rng.normal(0, 0.35), -0.65 * right, 0.65 * left))
        x, y, heading = geometry.point_at(progress, offset)
        yaw = heading + rng.uniform(-0.26, 0.26)
        speed = rng.uniform(0, 5.5)
        drive(x, y, yaw, speed, 0, True)

    interval = config.control_interval_steps()
    max_ticks = int(200 * config.control_hz)
    env = make_env(assets, config)
    teacher_completed = False
    try:
        obs, _ = env.reset(seed=seed, options={"poses": start_pose_from_centerline(assets.centerline_widths)})
        initial_lap = obs["lap_counts"][0]
        for tick in range(max_ticks):
            x, y, yaw, speed = (float(obs[key][0]) for key in ("poses_x", "poses_y", "poses_theta", "linear_vels_x"))
            action = drive(x, y, yaw, speed, tick, tick % 2 == 0)
            for _ in range(interval):
                obs, _, terminated, truncated, _ = env.step(np.array([action]))
                teacher_completed = obs["lap_counts"][0] > initial_lap and not obs["collisions"][0]
                if terminated or truncated or teacher_completed:
                    break
            if terminated or truncated or teacher_completed:
                break
    finally:
        env.close()

    info = {
        "map": map_name, "map_digest_sha256": assets.digest_sha256, "seed": seed,
        "perturbations": samples, "rollout_frames": len(actions) - samples,
        "teacher_completed": bool(teacher_completed),
        "teacher": "cv_planner" if vision else "map",
    }
    with output.open("wb") as stream:
        np.savez_compressed(
            stream, version=1, frames=np.asarray(frames), speeds=np.asarray(speeds, dtype=np.float32),
            actions=np.asarray(actions, dtype=np.float32), **info,
        )
    return info
