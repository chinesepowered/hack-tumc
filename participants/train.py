"""Fit starter weights with behavior cloning from practice driving teachers."""

import argparse
import asyncio
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np

from . import config
from .model import features
from .sim_adapter import PracticeSim
from .track_model import fit_track_policy, pixels


def train(output: Path, *, seed: int = 0, samples: int = 1600) -> None:
    if samples < 1:
        raise ValueError("samples must be positive")
    rng = np.random.default_rng(seed)
    sim = PracticeSim()
    inputs, targets = [], []
    for _ in range(samples):
        obs = sim.reset(
            offset=rng.uniform(-1.1, 1.1),
            yaw_error=rng.uniform(-0.16, 0.16),
            speed_mps=rng.uniform(0.0, config.TARGET_SPEED_MPS),
            start_angle=rng.uniform(-math.pi, math.pi),
        )
        inputs.append(features(obs))
        targets.append(sim.teacher_steering())
    matrix = np.asarray(inputs)
    penalty = np.eye(matrix.shape[1]) * 0.01
    penalty[0, 0] = 0
    coefficients = np.linalg.solve(matrix.T @ matrix + penalty, matrix.T @ targets)
    output.write_text(
        json.dumps({"version": 1, "coefficients": coefficients.tolist()}) + "\n",
        encoding="utf-8",
    )


def train_track(
    output: Path, maps: list[str], *, seed: int = 0, samples: int = 1600,
    map_dir: Path | None = None,
) -> None:
    from simulation.grand_prix.policy import Action, Observation
    from simulation.grand_prix.time_trial import (
        DemoVisionDriver,
        TimeTrialConfig,
        _load_pov_camera_module,
        load_track_assets,
        run_time_trial,
    )

    if not maps or samples < 1:
        raise ValueError("Provide at least one map and a positive number of samples per map")
    rng = np.random.default_rng(seed)
    pov = _load_pov_camera_module()
    teacher = DemoVisionDriver(vmax=3.2)
    images, labels = [], []

    def record(observation: Observation) -> Action:
        action = teacher(observation)
        image = pixels(observation.frame)
        images.extend((image, image[:, ::-1].copy()))
        labels.extend(((action.steering_rad, action.target_speed_mps),
                       (-action.steering_rad, action.target_speed_mps)))
        return action

    configs = [
        TimeTrialConfig(map_name=name, map_dir=None if map_dir is None else str(map_dir),
                        seed=seed, practice_cutoff_s=175)
        for name in maps
    ]
    for config in configs:
        x, y, right, left = load_track_assets(config.map_name, config.map_dir).centerline_widths.T
        points = np.column_stack((x, y))
        segments = np.roll(points, -1, axis=0) - points
        lengths = np.linalg.norm(segments, axis=1)
        for camera_seed, count in enumerate((samples - samples // 2, samples // 2)):
            if not count:
                continue
            texture, origin = pov.build_texture(x, y, left, right, seed=camera_seed)
            camera = pov.PovCamera(
                texture, origin, width=config.image_width, height=config.image_height,
                supersample=config.camera_supersample,
            )
            probabilities = lengths / lengths.sum()
            for index in rng.choice(len(points), size=count, p=probabilities):
                dx, dy = segments[index]
                heading = math.atan2(dy, dx)
                across = np.clip(rng.normal(0.0, 0.45), -0.75 * right[index], 0.75 * left[index])
                px, py = points[index] + rng.random() * segments[index]
                frame = camera.render(
                    px - across * math.sin(heading), py + across * math.cos(heading),
                    heading + rng.uniform(-0.4, 0.4),
                )
                record(Observation(frame, 0.0, 0, "practice"))
            del camera, texture

        def expert_rollout(observation: Observation) -> Action:
            if observation.tick % 2 == 0:
                return record(observation)
            return teacher(observation)

        asyncio.run(run_time_trial(expert_rollout, config, phase="practice"))

    model = fit_track_policy(images, labels, rng)

    def learner_rollout(observation: Observation) -> Action:
        record(observation)
        return Action(*model.act(observation.frame))

    for config in configs:
        asyncio.run(run_time_trial(learner_rollout, replace(config, camera_seed=2), phase="practice"))
    fit_track_policy(images, labels, rng).save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples", type=int, default=1600)
    parser.add_argument("--map", action="append", help="train on evaluator camera frames from this public map (repeatable)")
    parser.add_argument("--map-dir", type=Path, help="directory containing local map folders")
    args = parser.parse_args()
    if args.map:
        train_track(args.output, args.map, seed=args.seed, samples=args.samples, map_dir=args.map_dir)
        print(f"Trained from {args.samples} sampled poses per map plus rollouts; wrote {args.output}")
    else:
        train(args.output, seed=args.seed, samples=args.samples)
        print(f"Trained on {args.samples} samples; wrote {args.output}")


if __name__ == "__main__":
    main()
