"""Train, reload, and run a lap without accounts or prebuilt weights."""

import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .model import make_policy
from .practice import run_lap
from .train import train


def main() -> int:
    with TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "toy.weights.json"
        train(checkpoint)
        result = run_lap(make_policy(checkpoint))
    print(json.dumps(asdict(result)))
    return 0 if result.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
