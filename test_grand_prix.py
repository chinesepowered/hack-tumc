import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from driver import drive
from participants import driving_dataset, gpu_train
from participants.driving_dataset import _encode_context
from participants.gpu_policy import CHECKPOINT, CHECKPOINT_VERSION, IMAGE_SHAPE, NUM_CONTEXT, weight_shapes
from participants.gpu_train import load_examples, previous_capture_shard
from simulation.grand_prix.policy import CarState, Observation, OpponentReading
from simulation.grand_prix.wire import decode_message, decode_observation, encode_observation
from simulation.grand_prix.worker import _load_policy


class GrandPrixStarterTest(unittest.TestCase):
    def test_race_entry_point_loads_a_fresh_policy(self):
        weights = {name: np.zeros(shape, dtype=np.float32)
                   for name, shape in weight_shapes(IMAGE_SHAPE, CHECKPOINT_VERSION).items()}
        observation = Observation(np.zeros(IMAGE_SHAPE, np.uint8), 0.0, 0, "preflight")
        with TemporaryDirectory() as directory:
            stage = Path(directory)
            np.savez(stage / CHECKPOINT, version=CHECKPOINT_VERSION, **weights)
            act, choose_tyre = _load_policy("driver:Drive", stage)
            self.assertIsNot(act.__self__, drive)
            self.assertEqual(act(observation).target_speed_mps, 0.0)
            self.assertTrue(callable(choose_tyre))

    def test_race_godot_honors_explicit_recording_stride(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            for options, expected in (([], 8), (["--race-stride", "1"], 1)):
                args = ["driving_dataset", "generate", "--expanded", "--track", "Spielberg",
                        "--segment", "race_godot", "--output", directory, *options]
                with (self.subTest(options=options), patch("sys.argv", args), patch("builtins.print"),
                      patch.object(driving_dataset, "build_dataset", return_value={}) as build,
                      patch.object(driving_dataset, "_generate_race_traffic_tyrewear_shard") as generate):
                    driving_dataset.main()
                    driving_dataset._run_shard_job(
                        ("Spielberg", "race_godot", 100), output_dir=output, map_dir=None,
                        cfg=build.call_args.kwargs["config"],
                    )
                    self.assertEqual(generate.call_args.kwargs["record_stride"], expected)

    def test_rookie_fit_skips_ineligible_tracks_in_older_manifests(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.json").write_text(json.dumps({
                "public_training_tracks": ["Spielberg", "RetiredCircuit"],
                "shards": [{"path": f"{track}.npz", "map": track, "segment_type": "map_reference"}
                           for track in ("Spielberg", "RetiredCircuit")],
            }))
            output = root / "weights" / "rookie.weights.npz"
            with patch("participants.rookie.train", return_value={}) as fit:
                report = driving_dataset.train_from_dataset(root, output)
                fit.assert_called_once_with([root / "shards" / "Spielberg.npz"], output)
            self.assertEqual(report["selected_tracks"], ["Spielberg"])

    def test_fit_uses_only_training_shards_from_expanded_dataset_directories(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            shards = root / "shards"
            shards.mkdir()
            train, test = shards / "Spielberg.npz", shards / "Zandvoort.npz"
            train.touch()
            test.touch()
            (root / "manifest.json").write_text(json.dumps({
                "split": {"train": {"shards": [train.name]}, "test": {"shards": [test.name]}},
            }))
            previous_dir = Path.cwd()
            try:
                os.chdir(shards)
                for path in (root, shards, train, Path("."), Path(".."), Path(train.name)):
                    with (self.subTest(path=path), patch.object(gpu_train, "fit") as fit,
                          patch("sys.argv", ["gpu_train", "fit", "--data", str(path),
                                             "--output", str(root / "out")])):
                        gpu_train.main()
                        self.assertEqual(fit.call_args.args[0], [train])
            finally:
                os.chdir(previous_dir)

    def test_entry_point_uses_wire_history_car_state_and_radar(self):
        weights = {name: np.zeros(shape, dtype=np.float32)
                   for name, shape in weight_shapes(IMAGE_SHAPE, CHECKPOINT_VERSION).items()}
        # Route the history mask, damage and first radar range to the speed output.
        weights["fc.weight"][0, -NUM_CONTEXT + 12] = 1
        weights["fc.weight"][0, -NUM_CONTEXT + 14] = 1
        weights["fc.weight"][0, -NUM_CONTEXT + 18] = 1
        weights["output.weight"][1, 0] = 0.25
        frame = np.ones(IMAGE_SHAPE, np.uint8)
        last = np.zeros_like(frame)
        observation = Observation(frame, 2.0, 1, "race", previous_frame=last,
                                  car_state=CarState(damage_fraction=0.25),
                                  opponents=(OpponentReading(valid=True, range_m=15),))
        command = decode_message(encode_observation(observation))
        decoded = decode_observation(command, previous=Observation(last, 1.0, 0, "race"))
        self.assertIsNotNone(decoded.previous_frame)
        with TemporaryDirectory() as directory:
            stage = Path(directory)
            np.savez(stage / CHECKPOINT, version=CHECKPOINT_VERSION, **weights)
            policy = drive
            policy.load(stage)
            self.assertAlmostEqual(policy.drive(decoded).target_speed_mps, 3.5)
            self.assertAlmostEqual(policy.drive(decode_observation(command)).target_speed_mps, 1.5)

    def test_raw_dataset_pairs_only_consecutive_ticks_of_real_episodes(self):
        frames = np.arange(5, dtype=np.uint8)[:, None, None, None] * np.ones((5, 2, 3, 3), np.uint8)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "traffic.npz"
            context = _encode_context(Observation(frames[0], 0, 0, "race",
                                                  opponents=(OpponentReading(valid=True, range_m=15),)))
            np.savez(path, frames=frames, speeds=np.zeros(5), actions=np.zeros((5, 2)),
                     tyre_wear=[0.25, np.nan, 0.5, 0.75, 1],
                     episode_ids=[-1, -1, 1, 1, 1], ticks=[0, 1, 2, 3, 6], contexts=[context] * 5)
            images, features, _ = load_examples(path, image_shape=frames.shape[1:])
        self.assertEqual(images[:, 0, 0, 3].tolist(), [0, 1, 2, 2, 4])
        self.assertEqual(features[:, 12].tolist(), [0, 0, 0, 1, 0])
        self.assertEqual(features[:, 15].tolist(), [0.25, 0, 0.5, 0.75, 1])
        self.assertEqual(features[:, 18].tolist(), [0.5] * 5)

    def test_capture_recovers_history_across_selected_chunks_and_skipped_actions(self):
        def record(tick, action=True):
            return json.dumps({
                "tick": tick, "phase": "race", "has_previous_frame": True,
                "speed_mps": 1, "action": {"steering_rad": 0, "target_speed_mps": 4} if action else None,
            })

        with TemporaryDirectory() as directory:
            first, second = (Path(directory) / filename for filename in ("01-00000.npz", "01-00001.npz"))
            frames = np.full((3, 2, 3, 3), 7, np.uint8)
            np.savez(first, frames=frames[:1] - 5, records=[record(8)])
            frames[1] = 8
            np.savez(second, frames=frames, records=[record(9), record(10, action=False), record(11)])
            self.assertIsNone(previous_capture_shard(second, {second}))
            previous = previous_capture_shard(second, {first, second})
            images, features, labels = load_examples(second, image_shape=frames.shape[1:], previous_path=previous)
        self.assertEqual(images[:, 0, 0, 3].tolist(), [2, 8])
        self.assertEqual(features[:, 12].tolist(), [1, 1])
        self.assertEqual(labels[:, 1].tolist(), [0.5, 0.5])


if __name__ == "__main__":
    unittest.main()
