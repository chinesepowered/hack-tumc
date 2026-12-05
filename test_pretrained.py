import ctypes
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from participants.pretrained_policy import CHECKPOINT, Driver, predict, resize_frames
from simulation.grand_prix.policy import Observation


class PretrainedWorkerTest(unittest.TestCase):
    def test_worker_load_caps_already_loaded_numpy_blas(self):
        from participants.pretrained_policy import FORMAT, weight_shapes

        mode = getattr(os, "RTLD_NOLOAD", None)
        bundled_libs = Path(np.__file__).resolve().parents[1] / "numpy.libs"
        library = next(bundled_libs.glob("libscipy_openblas64_*.so"), None)
        if mode is None or library is None:
            self.skipTest("requires the NumPy Linux wheel with bundled OpenBLAS")
        blas = ctypes.CDLL(str(library), mode=mode)
        set_threads = blas.scipy_openblas_set_num_threads64_
        set_threads.argtypes = (ctypes.c_int,)
        set_threads.restype = None
        get_threads = blas.scipy_openblas_get_num_threads64_
        get_threads.argtypes = ()
        get_threads.restype = ctypes.c_int
        self.addCleanup(set_threads, get_threads())
        set_threads(2)
        self.assertEqual(get_threads(), 2)
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory)
            arrays = {name: np.zeros(shape, dtype=np.float32) for name, shape in weight_shapes().items()}
            np.savez(weights / CHECKPOINT, format=FORMAT, speed_cap=np.float32(3.2), **arrays)
            Driver().load(weights)
        self.assertEqual(get_threads(), 1)


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("torch", "torchvision")),
    "requires optional pretrained training dependencies",
)
class PretrainedTrainingTest(unittest.TestCase):
    def test_shard_selection_intersects_strict_track_renderer_and_manifest_split(self):
        from participants.pretrained_train import SEGMENTS, TRACKS, training_rows

        def row(name, track, renderer):
            return dict(path=f"{name}.npz", map=track, renderer=renderer, segment_type="map_reference")

        expected = row("eligible", "Spielberg", "godot")
        old_renderer = row("old", "Spa", "numpy")
        unlisted = row("unlisted", "Unlisted", "godot")
        held_out = row("held-out", "Zandvoort", "godot")
        manifest = {
            "shards": [held_out, unlisted, expected, old_renderer],
            "split": {"train": {"shards": [r["path"] for r in (expected, old_renderer, unlisted)]}},
        }
        self.assertEqual(list(training_rows(manifest, TRACKS, SEGMENTS)), [expected])
        with self.assertRaises(ValueError):
            list(training_rows(manifest, ("Unlisted",), SEGMENTS))

    def test_export_matches_torch_and_loads_offline_checkpoint(self):
        import torch

        from participants.pretrained_train import DrivingNet, export_weights

        torch.manual_seed(2026)
        model = DrivingNet()
        model.train()
        rng = np.random.default_rng(2026)
        frames = rng.integers(0, 256, (2, 240, 320, 3), dtype=np.uint8)
        speeds = torch.tensor([0.5, 3.3])
        frames_tensor = torch.from_numpy(resize_frames(frames))
        with torch.inference_mode():
            model(frames_tensor, speeds)
            expected = model.eval()(frames_tensor, speeds).numpy()
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory)
            export_weights(model, weights, 3.2)
            worker = Driver()
            worker.load(weights)
            self.assertEqual([p.name for p in weights.iterdir()], [CHECKPOINT])
            actual = [predict(frame, speed.item(), worker.weights) for frame, speed in zip(frames, speeds)]
            np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)
            action = worker.drive(Observation(frames[0], speeds[0].item(), 0, "practice"))
            self.assertAlmostEqual(action.steering_rad, float(np.clip(actual[0][0], -1, 1)) * 0.4)
            self.assertAlmostEqual(action.target_speed_mps, float(np.clip(actual[0][1] * 8, 0, 3.2)))
            for tick, index in enumerate((1, 0, 1), start=1):
                action = worker.drive(Observation(frames[index], speeds[index].item(), tick, "practice"))
                self.assertAlmostEqual(action.steering_rad, float(np.clip(actual[index][0], -1, 1)) * 0.4)
                self.assertAlmostEqual(action.target_speed_mps, float(np.clip(actual[index][1] * 8, 0, 3.2)))
            frame = frames[0, ::2, 1::2]
            with torch.inference_mode():
                steer, speed = model(torch.from_numpy(resize_frames(frame)[None]), speeds[:1]).numpy()[0]
            action = worker.drive(Observation(frame, speeds[0].item(), 4, "practice"))
            self.assertAlmostEqual(action.steering_rad, float(np.clip(steer, -1, 1)) * 0.4, places=6)
            self.assertAlmostEqual(action.target_speed_mps, float(np.clip(speed * 8, 0, 3.2)), places=5)
