"""Invoke the public Spielberg evaluator without changing its policy or scoring settings."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def run_spielberg(
    simulator_repo: str,
    policy_repo: str,
    entry_point: str,
    weights_dir: str | None = None,
) -> dict:
    with TemporaryDirectory() as directory:
        report = Path(directory) / "spielberg-practice.json"
        command = [
            sys.executable, "-m", "simulation.grand_prix.time_trial", "practice",
            "--map", "Spielberg", "--policy-cwd", str(Path(policy_repo).resolve()),
            "--entry-point", entry_point, "--out", str(report),
        ]
        if weights_dir is not None:
            command.extend(["--weights-dir", str(Path(weights_dir).resolve())])
        completed = subprocess.run(
            command, cwd=Path(simulator_repo), stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", check=False,
        )
        return {
            "exit_code": completed.returncode,
            "result": json.loads(report.read_text(encoding="utf-8")) if report.is_file() else None,
            "log": completed.stdout,
        }
