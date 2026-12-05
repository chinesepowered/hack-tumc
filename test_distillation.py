"""Exercise checkpoint export, offline inference and the comparison deadline."""

import asyncio
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from participants.distill.benchmark import DeadlineWorker, compare
from participants.distill.policy import CHECKPOINT, COLS, INPUTS, ROWS, Driver, TeacherDriver, inputs, pool
from participants.distill.train import export, fit, load_data, make_model
from simulation.grand_prix.policy import Observation


class DistillationTest(unittest.TestCase):
    def test_shard_mirrors_camera_and_steering(self):
        image = np.zeros((1, ROWS, COLS, 3), np.float32)
        image[:, :, 0] = 255
        with TemporaryDirectory() as directory:
            root = Path(directory)
            np.savez(root / "demo.npz", track="Spielberg", seed=7, map_sha256="digest", images=image,
                     speeds=[2.7], actions=[[0.2, 2.7]])
            values, targets, provenance = load_data(root)
        self.assertEqual(values.shape, (2, INPUTS))
        np.testing.assert_allclose(values[:, -1], [0.5, 0.5])
        np.testing.assert_equal(values[0, :-1].reshape(ROWS, COLS, 3)[:, ::-1],
                                values[1, :-1].reshape(ROWS, COLS, 3))
        np.testing.assert_allclose(targets, [[0.5, 0.5], [-0.5, 0.5]])
        self.assertEqual(provenance[0]["seed"], 7)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional training dependency")
    def test_fit_export_and_offline_numpy_inference(self):
        import torch

        with TemporaryDirectory() as directory:
            root = Path(directory)
            model_root = root / "models"
            generator = np.random.default_rng(0)
            np.savez(root / "demo.npz", track="Spielberg", seed=7, map_sha256="digest",
                     images=generator.uniform(0, 255, (6, ROWS, COLS, 3)),
                     speeds=np.linspace(0, 2, 6), actions=np.tile([0.1, 3], (6, 1)))
            fit(root, model_root, device="cpu", epochs=1, student_epochs=1, batch_size=4, seed=0, soft_weight=0.8)
            report = json.loads((model_root / "training.json").read_text())
            self.assertGreater(report["teacher"]["parameters"], 10 * report["student"]["parameters"])
            frame = generator.integers(0, 256, (240, 320, 3), dtype=np.uint8)
            observation = Observation(frame, 2.0, 0, "official")
            features = inputs(pool(frame), np.float32(observation.speed_mps))
            for name, driver_type in (("student", Driver), ("teacher", TeacherDriver)):
                with self.subTest(policy=name):
                    driver = driver_type()
                    driver.load(model_root / name)
                    action = driver.drive(observation)
                    self.assertLessEqual(abs(action.steering_rad), 0.4)
                    self.assertGreaterEqual(action.target_speed_mps, 0)

                    torch_model = make_model(driver.layers)
                    export(torch_model, root / name)
                    self.assertTrue((root / name / CHECKPOINT).is_file())
                    driver.load(root / name)
                    np.testing.assert_allclose(driver.predict(features),
                                               torch_model(torch.from_numpy(features)).detach().numpy(),
                                               atol=1e-6)

    def test_comparison_rejects_training_seed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "training.json").write_text('{"shards": [{"seed": 17}]}')
            with self.assertRaisesRegex(ValueError, "benchmark seed"):
                asyncio.run(compare("Spielberg", 17, root, root, root, root / "comparison"))
            self.assertFalse((root / "comparison").exists())

    def test_deadline_includes_round_trip(self):
        worker = Mock(act=AsyncMock(return_value="action"))
        bounded = DeadlineWorker(worker)
        with patch("participants.distill.benchmark.perf_counter", side_effect=(0.0, 0.049)):
            self.assertEqual(asyncio.run(bounded.act("observation", timeout_s=0.1)), "action")
        worker.act.assert_awaited_once_with("observation", timeout_s=0.05)
        with patch("participants.distill.benchmark.perf_counter", side_effect=(0.0, 0.051)):
            with self.assertRaises(TimeoutError):
                asyncio.run(bounded.act("observation", timeout_s=0.1))
