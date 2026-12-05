from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from participants import check_submission
from simulation.grand_prix.submissions.artifacts import hash_tree


class StaticSubmissionTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        workspace = Path(temporary.name)
        self.source, self.weights = workspace / "source", workspace / "weights"
        self.source.mkdir()
        self.weights.mkdir()
        (self.weights / "model.txt").write_text("weights")
        self.driver = self.source / "driver.py"
        self.argv = ["check_submission", "--source", str(self.source), "--weights", str(self.weights)]

    def run_check(self, *args):
        output, errors = StringIO(), StringIO()
        with patch.object(sys, "argv", [*self.argv, *args]), redirect_stdout(output), redirect_stderr(errors):
            try:
                result = check_submission.main()
            except SystemExit as error:
                result = error.code
        return result, output.getvalue(), errors.getvalue()

    def test_static_check_validates_receipt_and_digest_without_importing_policy(self):
        self.driver.write_text('from policy import Driver as Drive\nraise RuntimeError("not a static check")\n')
        (self.source / "policy.py").write_text("class Driver: pass\n")
        digest = f"sha256:{hash_tree(self.weights).sha256}"
        receipt = self.source.parent / "receipt.json"
        receipt.write_text(json.dumps({
            "schema": 1, "attempt_id": "a" * 32, "submission_id": "b" * 32,
            "round_id": "1", "team_id": "1", "received": 1000, "queued_at": 1000,
            "mode": "time_trial", "hidden": False, "receipt": "c" * 64,
            "code_repo": "https://github.com/team/policy", "code_sha": "d" * 40,
            "weights_repo": str(self.weights), "weights_sha": digest,
        }))
        status, output, _ = self.run_check("--receipt", str(receipt), "--weights-sha", digest)
        self.assertEqual(status, 0)
        self.assertIn(digest, output)

        (self.weights / "model.txt").write_text("changed weights")
        status, _, error = self.run_check("--receipt", str(receipt))
        self.assertEqual(status, 1)
        self.assertIn("digest does not match", error)

    def test_bare_annotation_does_not_bind_official_entry_point(self):
        self.driver.write_text("Drive: type\n")
        status, _, error = self.run_check()
        self.assertEqual(status, 1)
        self.assertIn("attribute is not declared", error)

    def test_smoke_executes_policy_after_static_validation(self):
        self.driver.write_text(
            "from simulation.grand_prix.policy import Action\n"
            "def Drive(observation): return Action(0.0, 0.0)\n"
        )
        status, output, error = self.run_check("--smoke")
        self.assertEqual(status, 0, error)
        self.assertIn("Static submission checks passed.", output)
        self.assertIn("Worker startup and preflight actions passed.", output)
