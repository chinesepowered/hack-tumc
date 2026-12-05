"""Collect public Godot demos, fit a teacher, then distill its actions into a student."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..driving_dataset import PUBLIC_TRAINING_TRACKS, validate_public_tracks
from ..rookie_demos import teacher_action
from .policy import CHECKPOINT, COLS, ROWS, SPEED_SCALE, STEERING_SCALE, STUDENT, TEACHER, inputs, pool


def generate(output, tracks, seeds, samples):
    from simulation.grand_prix.race import TrackGeometry
    from simulation.grand_prix.time_trial import TimeTrialConfig, load_track_assets, open_camera

    tracks = validate_public_tracks(tracks)
    output.mkdir(parents=True)
    for track in tracks:
        assets = load_track_assets(track)
        geometry = TrackGeometry(*assets.centerline_widths.T)
        for seed in seeds:
            config = TimeTrialConfig.grand_prix(map_name=track, seed=seed)
            rng = np.random.default_rng(seed)
            images = np.empty((samples, ROWS, COLS, 3), dtype=np.float32)
            speeds = np.empty(samples, dtype=np.float32)
            actions = np.empty((samples, 2), dtype=np.float32)
            with open_camera(assets.centerline_widths, config) as camera:
                for i in range(samples):
                    progress = (i + rng.random()) * geometry.length_m / samples
                    right, left = geometry.width_at(progress)
                    offset = np.clip(rng.normal(0, 0.36), -0.6 * right, 0.6 * left)
                    x, y, heading = geometry.point_at(progress, offset)
                    yaw = heading + np.clip(rng.normal(0, 0.15), -0.35, 0.35)
                    speeds[i] = rng.uniform(0, SPEED_SCALE)
                    images[i] = pool(camera.render(x, y, yaw))
                    actions[i] = teacher_action(geometry, x, y, yaw, speeds[i])
            path = output / f"{track}-{seed}.npz"
            np.savez_compressed(path, track=track, map_sha256=assets.digest_sha256, seed=seed,
                                images=images, speeds=speeds, actions=actions)
            print(f"{path}: {samples} examples", flush=True)


def load_data(data):
    paths = sorted(data.glob("*.npz"))
    if not paths:
        raise ValueError(f"No demonstration shards in {data}")
    values, labels, shards = [], [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            track = shard["track"].item()
            validate_public_tracks([track])
            images, speeds, actions = (shard[key] for key in ("images", "speeds", "actions"))
            count = len(speeds)
            if (not count or images.shape != (count, ROWS, COLS, 3)
                    or speeds.shape != (count,) or actions.shape != (count, 2)
                    or not all(np.isfinite(x).all() for x in (images, speeds, actions))):
                raise ValueError(f"{path}: invalid demonstration arrays")
            speeds, actions = speeds.astype(np.float32), actions.astype(np.float32)
            images = images.astype(np.float32)
            values.extend((inputs(images, speeds), inputs(images[:, :, ::-1], speeds)))
            normalized = actions / np.array([STEERING_SCALE, SPEED_SCALE], np.float32)
            labels.extend((normalized, normalized * np.array([-1, 1], np.float32)))
            shards.append({"track": track, "seed": int(shard["seed"]), "samples": count,
                           "map_sha256": shard["map_sha256"].item()})
    return np.concatenate(values), np.concatenate(labels), shards


def make_model(layers):
    from torch import nn

    modules = []
    for fan_in, fan_out in zip(layers, layers[1:]):
        modules.extend((nn.Linear(fan_in, fan_out), nn.ReLU()))
    return nn.Sequential(*modules[:-1])


def export(model, directory):
    from torch import nn

    directory.mkdir()
    arrays = {}
    for i, layer in enumerate(module for module in model if isinstance(module, nn.Linear)):
        arrays[f"w{i}"] = layer.weight.detach().cpu().numpy()
        arrays[f"b{i}"] = layer.bias.detach().cpu().numpy()
    np.savez(directory / CHECKPOINT, version=1, **arrays)
    return sum(a.size for a in arrays.values())


def fit(data, output, *, device, epochs, student_epochs, batch_size, seed, soft_weight):
    import torch
    from torch.nn.functional import smooth_l1_loss

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: install a CUDA PyTorch build and use a GPU, or use --device cpu")
    torch.manual_seed(seed)
    if device == "cpu":
        torch.set_num_threads(1)
    values, labels, shards = load_data(data)
    values, labels = (torch.from_numpy(x).to(device) for x in (values, labels))
    output.mkdir(parents=True)

    def train(model, targets, rounds, name):
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, rounds, eta_min=0.0001)
        for epoch in range(rounds):
            total = torch.zeros((), device=device)
            order = torch.randperm(len(values), device=device)
            for indices in order.split(batch_size):
                optimizer.zero_grad()
                loss = smooth_l1_loss(model(values[indices]), targets[indices], beta=0.1)
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(indices)
            schedule.step()
            average = float(total / len(values))
            if epoch == 0 or (epoch + 1) % 10 == 0 or epoch == rounds - 1:
                print(f"{name} epoch {epoch + 1}/{rounds}: loss {average:.5f}", flush=True)
        return average

    teacher = make_model(TEACHER).to(device)
    teacher_loss = train(teacher, labels, epochs, "teacher")
    teacher.eval()
    with torch.no_grad():
        soft_actions = torch.cat([teacher(batch) for batch in values.split(batch_size)])
        soft_actions[:, 0].clamp_(-1, 1)
        soft_actions[:, 1].clamp_(0, 1)
        student_targets = labels.lerp(soft_actions, soft_weight)
    student = make_model(STUDENT).to(device)
    student_loss = train(student, student_targets, student_epochs, "student")
    report = {
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "torch": torch.__version__, "training_examples": len(values), "shards": shards,
        "seed": seed, "batch_size": batch_size, "soft_weight": soft_weight,
        "teacher": {"epochs": epochs, "loss": teacher_loss, "parameters": export(teacher, output / "teacher")},
        "student": {"epochs": student_epochs, "loss": student_loss, "parameters": export(student, output / "student")},
    }
    (output / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("generate", help="render paired camera observations and reference actions")
    collect.add_argument("--track", action="append", required=True, choices=PUBLIC_TRAINING_TRACKS)
    collect.add_argument("--seed", type=int, action="append", required=True)
    collect.add_argument("--samples", type=positive_int, default=1024, help="per track and seed")
    collect.add_argument("--output", type=Path, required=True)
    train = commands.add_parser("fit", help="train the teacher and distill the student from local shards")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    train.add_argument("--epochs", type=positive_int, default=60)
    train.add_argument("--student-epochs", type=positive_int, default=80)
    train.add_argument("--batch-size", type=positive_int, default=256)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--soft-weight", type=float, default=0.8)
    args = parser.parse_args()
    if args.command == "generate":
        if min(args.seed) < 0:
            parser.error("renderer seeds must be nonnegative")
        generate(args.output, args.track, sorted(set(args.seed)), args.samples)
    else:
        if not 0 < args.soft_weight <= 1:
            parser.error("--soft-weight must be in (0, 1]")
        fit(args.data, args.output, device=args.device, epochs=args.epochs, student_epochs=args.student_epochs,
            batch_size=args.batch_size, seed=args.seed, soft_weight=args.soft_weight)


if __name__ == "__main__":
    main()
