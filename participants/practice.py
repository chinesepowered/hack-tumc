"""Run one provisional local practice lap and print a JSON result."""

import argparse
import json
import math
from dataclasses import dataclass, asdict
from numbers import Real
from pathlib import Path
from typing import Protocol

from . import config
from .model import make_policy
from .sim_adapter import Observation, PracticeSim


class Policy(Protocol):
    def act(self, obs: Observation) -> float: ...


@dataclass(frozen=True)
class LapResult:
    valid: bool
    reason: str
    steps: int
    progress: float
    lap_time_s: float | None


def run_lap(policy: Policy) -> LapResult:
    sim = PracticeSim()
    obs = sim.reset()
    progress = 0.0
    for step in range(1, config.MAX_STEPS + 1):
        steering = policy.act(obs)
        if (
            isinstance(steering, bool)
            or not isinstance(steering, Real)
            or not -1 <= steering <= 1
            or not math.isfinite(steering)
        ):
            return LapResult(False, "invalid_steering", step - 1, progress, None)
        state = sim.step(float(steering))
        progress = state.progress
        if not state.on_track:
            return LapResult(False, "off_track", step, progress, None)
        if state.completed:
            return LapResult(True, "completed", step, progress, round(step * config.DT_S, 9))
        if step < config.MAX_STEPS:
            obs = sim.observe()
    return LapResult(False, "step_limit", config.MAX_STEPS, progress, None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()
    result = run_lap(make_policy(args.weights))
    print(json.dumps(asdict(result)))
    return 0 if result.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
