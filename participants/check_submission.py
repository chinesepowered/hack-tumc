"""Validate local submission files without executing policy code by default."""

import argparse
import asyncio
import json
from pathlib import Path

from simulation.grand_prix.submissions.artifacts import validate_submission_contents
from simulation.grand_prix.submissions.errors import PermanentSubmissionError
from simulation.grand_prix.submissions.isolation import TrustedLocalSmokeRunner
from simulation.grand_prix.submissions.models import PreflightRequest, normalize_weights_sha


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--entry-point", default="driver:Drive")
    parser.add_argument("--receipt", type=Path, help="optional portal-format receipt JSON to validate")
    parser.add_argument("--weights-sha", help="expected local SHA-256 weights tree digest")
    parser.add_argument("--smoke", action="store_true", help="also execute a trusted local policy")
    args = parser.parse_args()
    try:
        expected = normalize_weights_sha(args.weights_sha) if args.weights_sha is not None else None
        if expected and not expected.startswith("sha256:"):
            raise ValueError("--weights-sha requires a local tree digest; remote revisions are verified at intake")
        if args.receipt is not None:
            payload = json.loads(args.receipt.read_text())
            if not isinstance(payload, dict):
                raise ValueError("receipt must be a JSON object")
            receipt = PreflightRequest.from_bridge(payload, entry_point=args.entry_point)
            if receipt.spec.weights_sha.startswith("sha256:"):
                if expected is not None and expected != receipt.spec.weights_sha:
                    raise ValueError("--weights-sha does not match the receipt's pinned weights digest")
                expected = receipt.spec.weights_sha
        _, weights_digest = validate_submission_contents(
            args.source, args.weights, entry_point=args.entry_point, weights_sha=expected,
        )
        print(f"Static submission checks passed. Weights tree digest: sha256:{weights_digest.sha256}")
        if args.smoke:
            runner = TrustedLocalSmokeRunner(acknowledge_not_a_sandbox=True, source_only=True)
            asyncio.run(runner.smoke(args.source, args.weights, args.entry_point, timeout_s=15.0))
            print("Worker startup and preflight actions passed.")
    except (OSError, ValueError, PermanentSubmissionError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
