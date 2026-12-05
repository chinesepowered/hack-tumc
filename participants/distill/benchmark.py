"""Compare a student, teacher and Rookie in the same trusted-local public time trial."""

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

from simulation.grand_prix.client import local_worker
from simulation.grand_prix.time_trial import TimeTrialConfig, run_phase_with_factory, write_json_atomic

from ..driving_dataset import PUBLIC_TRAINING_TRACKS


ACTION_DEADLINE_S = 0.050


class DeadlineWorker:
    def __init__(self, worker):
        self.worker = worker
        self.start = worker.start
        self.close = worker.close

    async def act(self, observation, timeout_s):
        deadline = min(timeout_s, ACTION_DEADLINE_S)
        started = perf_counter()
        action = await self.worker.act(observation, timeout_s=deadline)
        if perf_counter() - started > deadline:
            raise TimeoutError("action round trip surpassed 50 ms")
        return action


async def compare(track, seed, source, models, baseline, output):
    config = TimeTrialConfig.grand_prix(map_name=track, seed=seed)
    training = json.loads((models / "training.json").read_text(encoding="utf-8"))
    if any(shard["seed"] == seed for shard in training["shards"]):
        raise ValueError("Choose a benchmark seed not used to generate training shards")
    output.mkdir(parents=True)
    rows = {}
    policies = (
        ("student", "participants.distill.policy:Driver", models / "student"),
        ("teacher", "participants.distill.policy:TeacherDriver", models / "teacher"),
        ("rookie", "participants.rookie_policy:Driver", baseline),
    )
    for name, entry_point, weights in policies:
        def factory():
            return DeadlineWorker(local_worker(entry_point, weights, cwd=source, source_only=True))

        run = (await run_phase_with_factory(factory, config, "official", name)).to_dict()
        write_json_atomic(output / f"{name}.json", run)
        operational = (run["telemetry_summary"] or {}).get("operational", {})
        rows[name] = {
            "status": run["status"], "termination_reason": run["termination_reason"],
            "valid_laps": run["valid_laps"], "best_lap_s": run["best_lap_s"],
            **operational,
        }
        print(json.dumps({name: rows[name]}, sort_keys=True), flush=True)
    write_json_atomic(output / "comparison.json", {
        "track": track, "seed": seed, "deadline_ms": ACTION_DEADLINE_S * 1000, "policies": rows,
    })
    student = rows["student"]
    return 0 if (student["status"] == "classified"
                 and student["termination_reason"] == "completed_two_laps"
                 and student["action_latency_max_ms"] <= ACTION_DEADLINE_S * 1000) else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=PUBLIC_TRAINING_TRACKS, default="Spielberg")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--models", type=Path, required=True, help="output directory of train fit")
    parser.add_argument("--baseline", type=Path, required=True, help="directory containing rookie.weights.npz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    return asyncio.run(compare(args.track, args.seed, args.source, args.models, args.baseline, args.output))


if __name__ == "__main__":
    raise SystemExit(main())
