"""Build and verify a local CPU Rookie checkpoint."""

import argparse
import asyncio
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess

import numpy as np

from simulation.grand_prix.gpu_challenge import HEIGHT, WIDTH

from .rookie_policy import CHECKPOINT_NAME, Policy, camera_features, fit_policy


TARGET_LAP_S = {"Spielberg": 80.0, "Austin": 105.0}


def read_demos(demos: list[Path]):
    for demo in demos:
        with np.load(demo, allow_pickle=False) as archive:
            if archive["version"].shape != () or archive["version"].item() != 1:
                raise ValueError(f"{demo}: expected a version 1 demo archive")
            frames, speeds, actions = (archive[key] for key in ("frames", "speeds", "actions"))
            manifest = {key: archive[key].item() for key in (
                "map", "map_digest_sha256", "seed", "perturbations", "rollout_frames", "teacher_completed",
            )}
            if "teacher" in archive:
                manifest["teacher"] = archive["teacher"].item()
        count = len(frames)
        if (frames.dtype != np.uint8 or frames.shape not in ((count, 120, 160, 3), (count, HEIGHT, WIDTH, 3))
                or speeds.shape != (count,) or actions.shape != (count, 2)
                or not np.isfinite(speeds).all() or not np.isfinite(actions).all()):
            raise ValueError(f"{demo}: expected paired RGB frames, speeds and two-action labels")
        yield frames, speeds, actions, {**manifest, "path": str(demo)}


def train(demos: list[Path], output: Path, *, resume: Path | None = None) -> dict:
    initial = Policy.load(resume) if resume is not None else None
    resume_sha = sha256(resume.read_bytes()).hexdigest() if resume is not None else None
    features, labels = [], []
    manifests = []
    for frames, speeds, actions, manifest in read_demos(demos):
        usable = 0
        for frame, speed, action in zip(frames, speeds, actions):
            pair = camera_features(frame, float(speed))
            if pair is not None:
                features.extend(pair)
                steer, target = action
                labels.extend((action, (-steer, target)))
                usable += 1
        manifests.append({**manifest, "usable_frames": usable})
    fit_policy(np.asarray(features), np.asarray(labels), initial=initial).save(output)
    return {
        "checkpoint": str(output), "checkpoint_sha256": sha256(output.read_bytes()).hexdigest(),
        "training_examples": len(labels), "demos": manifests, "base_checkpoint_sha256": resume_sha,
    }


def attempt(job, *, output, map_dir, weights_dir, weights_revision, commit, policy_cwd, entry_point):
    from simulation.grand_prix.client import local_worker
    from simulation.grand_prix.time_trial import (
        Submission,
        TimeTrialConfig,
        evaluate_submission,
        valid_lap_ns_list,
        write_json_atomic,
    )

    map_name, seed = job
    run_id = f"rookie-{map_name}-{seed}"
    config = TimeTrialConfig(
        map_name=map_name, map_dir=map_dir, seed=seed, camera_seed=seed,
        require_two_timed_laps=True, official_cutoff_s=400.0,
    )
    result = asyncio.run(evaluate_submission(
        Submission(run_id, commit, weights_revision),
        partial(local_worker, entry_point, weights_dir, cwd=policy_cwd, source_only=True),
        config,
        include_practice=False,
    ))
    write_json_atomic(output / f"{run_id}.json", result)
    official = result["official"]
    if official is None:
        raise RuntimeError(f"{run_id}: {result['rejection_reason']}")
    laps = [ns / 1e9 for ns in valid_lap_ns_list(official)]
    return {
        "map": map_name, "seed": seed, "valid_laps_s": laps,
        "collision": official["collision"], "termination_reason": official["termination_reason"],
        "clean": len(laps) >= 2 and not official["collision"] and official["termination_reason"] == "completed_two_laps",
    }


def summarize(rows: list[dict], targets: dict[str, float] = TARGET_LAP_S) -> list[dict]:
    summary = []
    for map_name in dict.fromkeys(row["map"] for row in rows):
        sessions = [row for row in rows if row["map"] == map_name]
        clean_best = [min(row["valid_laps_s"]) for row in sessions if row["clean"]]
        target = targets[map_name]
        midpoint = median(clean_best) if clean_best else None
        summary.append({
            "map": map_name, "target_lap_s": target, "attempts": len(sessions),
            "clean_sessions": len(clean_best), "median_best_lap_s": midpoint,
            "met_target": (5 * len(clean_best) >= 4 * len(sessions)
                           and midpoint is not None and midpoint <= target),
        })
    return summary


def verify_policy_checkout(policy_cwd: Path, commit: str) -> Path:
    checkout = policy_cwd.resolve()

    def git(*args: str) -> str:
        try:
            result = subprocess.run(
                ["git", "-C", str(checkout), *args], check=True, capture_output=True, text=True,
            )
        except (OSError, subprocess.CalledProcessError) as error:
            raise ValueError("--policy-cwd must be an existing Git checkout with a commit") from error
        return result.stdout.strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != checkout:
        raise ValueError("--policy-cwd must be the root of the policy Git checkout")
    if git("rev-parse", "--verify", "HEAD") != commit:
        raise ValueError("--commit must match HEAD in --policy-cwd")
    if git("status", "--porcelain=v1", "--untracked-files=all", "--ignore-submodules=none"):
        raise ValueError("--policy-cwd must be clean; commit or remove local changes before evaluation")
    return checkout


def evaluate(args, *, checkpoint_name: str | None = CHECKPOINT_NAME, targets: dict[str, float] = TARGET_LAP_S) -> dict:
    from simulation.grand_prix.time_trial import write_json_atomic

    policy_cwd = verify_policy_checkout(args.policy_cwd, args.commit)
    weights_dir = args.weights_dir.resolve()
    if checkpoint_name is None:
        from simulation.grand_prix.submissions import ContentValidationError, hash_tree

        try:
            digest = hash_tree(weights_dir).sha256
        except ContentValidationError as error:
            raise ValueError(str(error)) from error
    else:
        digest = sha256((weights_dir / checkpoint_name).read_bytes()).hexdigest()
    revision = f"sha256:{digest}"
    args.output.mkdir(parents=True)
    run = partial(attempt, output=args.output, map_dir=args.map_dir, weights_dir=weights_dir,
                  weights_revision=revision, commit=args.commit, policy_cwd=policy_cwd,
                  entry_point=args.entry_point)
    jobs = [(name, seed) for name in args.map for seed in range(args.first_seed, args.first_seed + args.attempts)]
    if args.jobs == 1:
        rows = list(map(run, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            rows = list(pool.map(run, jobs))
    report = {"commit": args.commit, "weights_revision": revision, "attempts": rows, "summary": summarize(rows, targets)}
    write_json_atomic(args.output / "results.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demos = commands.add_parser("demos", help="export privileged teacher demonstrations on a public circuit")
    demos.add_argument("--map", required=True)
    demos.add_argument("--map-dir", type=Path, required=True, help="staged map directory or parent; no downloads")
    demos.add_argument("--seed", type=int, default=0)
    demos.add_argument("--samples", type=int, default=2200, help="perturbed poses, in addition to the teacher rollout")
    demos.add_argument("--vision", action="store_true", help="label and drive with the CV planner instead of the map teacher")
    demos.add_argument("--output", type=Path, required=True)
    training = commands.add_parser("train", help="fit a NumPy student from exported demos")
    training.add_argument("--demos", type=Path, action="append", required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--resume", type=Path, help="regularize the fit toward an existing Rookie checkpoint")
    scoring = commands.add_parser("evaluate", help="score with the official evaluator in trusted-local mode")
    scoring.add_argument("--map", choices=TARGET_LAP_S, action="append", required=True)
    scoring.add_argument("--map-dir", type=Path, required=True)
    scoring.add_argument("--weights-dir", type=Path, required=True)
    scoring.add_argument("--policy-cwd", type=Path, default=Path.cwd(), help="trusted source checkout to evaluate")
    scoring.add_argument("--entry-point", help="override the worker entry point and hash the staged weights tree")
    scoring.add_argument("--commit", required=True)
    scoring.add_argument("--first-seed", type=int, default=100)
    scoring.add_argument("--attempts", type=int, default=10, help="official sessions per track")
    scoring.add_argument("--jobs", type=int, default=1)
    scoring.add_argument("--output", type=Path, required=True, help="new directory for evaluator results")
    args = parser.parse_args()
    if args.command == "demos":
        from .rookie_demos import export_demos

        if args.seed < 0 or args.samples < 1:
            parser.error("seed must be nonnegative and samples must be positive")
        report = export_demos(args.output, args.map, args.map_dir, args.seed, args.samples, vision=args.vision)
    elif args.command == "train":
        report = train(args.demos, args.output, resume=args.resume)
    else:
        if (args.first_seed < 0 or min(args.attempts, args.jobs) < 1 or len(set(args.map)) != len(args.map)):
            parser.error("use distinct maps, a nonnegative first seed, and positive attempts/jobs")
        checkpoint_name = CHECKPOINT_NAME if args.entry_point is None else None
        args.entry_point = args.entry_point or "participants.rookie_policy:Driver"
        try:
            report = evaluate(args, checkpoint_name=checkpoint_name)
        except ValueError as error:
            parser.error(str(error))
    print(json.dumps(report, sort_keys=True))
    return int(args.command == "evaluate" and not all(row["met_target"] for row in report["summary"]))


if __name__ == "__main__":
    raise SystemExit(main())
