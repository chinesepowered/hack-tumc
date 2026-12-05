"""Build or measure any of the public-track learned starter paths on CPU."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .rookie import TARGET_LAP_S, evaluate, read_demos, train
from .rookie_demos import export_demos
from .rookie_policy import CHECKPOINT_NAME
from .track_model import fit_track_policy, load_track_policy, pixels
from .train import train_track


MAPS = tuple(TARGET_LAP_S)
TRACK_CHECKPOINT = "track.weights.npz"
PATH_TARGETS = {
    "vision-scratch": {"Spielberg": 83.0, "Austin": 110.0},
    "rookie-finetune": TARGET_LAP_S,
    "pixel-posttrain": {"Spielberg": 108.0, "Austin": 142.0},
}


def post_train(demos: list[Path], output: Path, base: Path) -> dict:
    initial = load_track_policy(base)
    images, labels, manifests = [], [], []
    for frames, _, actions, manifest in read_demos(demos):
        for frame, (steer, speed) in zip(frames, actions):
            image = pixels(frame)
            pace = float(np.clip(0.68 * speed, 1.0, 3.35))
            images.extend((image, image[:, ::-1].copy()))
            labels.extend(((steer, pace), (-steer, pace)))
        manifests.append(manifest)
    fit_track_policy(images, labels, np.random.default_rng(0), initial=initial).save(output)
    return {"training_examples": len(labels), "demos": manifests}


def build(
    path: str, map_dir: Path | None, output: Path, base: Path | None = None, *,
    demo_archives: list[Path] | None = None,
) -> dict:
    is_pixel = path == "pixel-posttrain"
    if demo_archives is not None and (not is_pixel or not demo_archives):
        raise ValueError("--demos requires at least one archive and is only supported for pixel-posttrain")
    if map_dir is None and not (demo_archives and base is not None):
        raise ValueError("--map-dir is required unless both --base and --demos are supplied")
    missing = [str(archive) for archive in demo_archives or [] if not Path(archive).is_file()]
    if missing:
        raise FileNotFoundError(f"--demos archive not found: {', '.join(missing)}")
    started = perf_counter()
    output.mkdir(parents=True)
    weights = output / "weights"
    weights.mkdir()
    demo_time, base_time = 0.0, 0.0

    def demos(prefix: str, first_seed: int, *, vision: bool = False) -> list[Path]:
        nonlocal demo_time
        start = perf_counter()
        archives = []
        for i, name in enumerate(MAPS):
            archive = output / f"{prefix}-{name}.npz"
            info = export_demos(archive, name, map_dir, first_seed + i, 2200, vision=vision)
            if not info["teacher_completed"]:
                raise RuntimeError(f"{prefix}: teacher failed to complete a clean lap on {name}")
            archives.append(archive)
        demo_time += perf_counter() - start
        return archives

    checkpoint = weights / (TRACK_CHECKPOINT if is_pixel else CHECKPOINT_NAME)
    if base is None and path != "vision-scratch":
        base_demos = [] if is_pixel else demos("base", 0)
        base = output / checkpoint.name
        start = perf_counter()
        if is_pixel:
            train_track(base, list(MAPS), seed=42, samples=4000, map_dir=map_dir)
        else:
            train(base_demos, base)
        base_time = perf_counter() - start

    archives = demo_archives if demo_archives is not None else demos(
        "training", 0 if is_pixel else 10, vision=path == "vision-scratch",
    )
    base_digest = sha256(base.read_bytes()).hexdigest() if base is not None else None
    start = perf_counter()
    report = post_train(archives, checkpoint, base) if is_pixel else train(archives, checkpoint, resume=base)
    return {
        **report, "path": path, "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "base_checkpoint": str(base) if base is not None else None,
        "base_checkpoint_sha256": base_digest,
        "base_fit_s": base_time, "demo_export_s": demo_time, "fit_s": perf_counter() - start,
        "total_s": perf_counter() - started,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="generate training data and write a staged checkpoint")
    scoring = commands.add_parser("evaluate", help="run both public circuits with the trusted-local evaluator")
    for command in (training, scoring):
        command.add_argument("path", choices=PATH_TARGETS)
        command.add_argument("--map-dir", required=command is scoring, type=Path)
        command.add_argument("--output", required=True, type=Path)
    training.add_argument("--base", type=Path, help="use your own compatible checkpoint instead of rebuilding the base")
    training.add_argument("--demos", type=Path, action="append", help="supply a pixel post-training demo archive (repeatable)")
    scoring.add_argument("--weights-dir", required=True, type=Path)
    scoring.add_argument("--commit", required=True)
    scoring.add_argument("--policy-cwd", type=Path, help="trusted submission checkout; defaults to driver:drive there")
    scoring.add_argument("--entry-point", help="override the worker's module:attribute")
    scoring.add_argument("--first-seed", type=int, default=400)
    scoring.add_argument("--attempts", type=int, default=10)
    scoring.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.command == "train":
        if args.base is not None and args.path == "vision-scratch":
            parser.error("vision-scratch does not take a base checkpoint")
        try:
            report = build(args.path, args.map_dir, args.output, args.base, demo_archives=args.demos)
        except (ValueError, FileNotFoundError) as error:
            parser.error(str(error))
        (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        failed = False
    else:
        if args.first_seed < 0 or min(args.attempts, args.jobs) < 1:
            parser.error("use a nonnegative first seed and positive attempts/jobs")
        args.map = MAPS
        is_pixel = args.path == "pixel-posttrain"
        if args.policy_cwd is None:
            args.policy_cwd = Path.cwd()
            default_entry = "participants.worker_policy:Driver" if is_pixel else "participants.rookie_policy:Driver"
            checkpoint_name = (TRACK_CHECKPOINT if is_pixel else CHECKPOINT_NAME) if args.entry_point is None else None
        else:
            default_entry = "driver:drive"
            checkpoint_name = None
        args.entry_point = args.entry_point or default_entry
        try:
            report = evaluate(
                args, checkpoint_name=checkpoint_name, targets=PATH_TARGETS[args.path],
            )
        except ValueError as error:
            parser.error(str(error))
        failed = not all(row["met_target"] for row in report["summary"])
    print(json.dumps(report, sort_keys=True))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
