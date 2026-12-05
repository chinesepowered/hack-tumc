"""Offline, NumPy-only policies for the distillation starter."""

from pathlib import Path

import numpy as np

from simulation.grand_prix.policy import Action, Observation


ROWS, COLS = 16, 32
INPUTS = ROWS * COLS * 3 + 1
STUDENT = (INPUTS, 48, 32, 2)
TEACHER = (INPUTS, 512, 512, 512, 2)
CHECKPOINT = "distill.weights.npz"
STEERING_SCALE = 0.4
SPEED_SCALE = 5.4


def pool(frame: np.ndarray) -> np.ndarray:
    """Pool the part of the image that contains the near and upcoming road."""
    height, width = frame.shape[:2]
    block_h, block_w = max(1, height // 32), max(1, width // COLS)
    if height >= block_h * ROWS and width >= block_w * COLS:
        top = (height - block_h * ROWS) // 2
        left = (width - block_w * COLS) // 2
        patch = frame[top:top + ROWS * block_h, left:left + COLS * block_w]
        return patch.reshape(ROWS, block_h, COLS, block_w, 3).mean(axis=(1, 3), dtype=np.float32)
    y = np.linspace(height * 0.25, height * 0.75, ROWS).astype(int).clip(0, height - 1)
    x = np.linspace(0, width - 1, COLS).astype(int)
    return frame[y[:, None], x].astype(np.float32)


def inputs(images: np.ndarray, speeds: np.ndarray) -> np.ndarray:
    pixels = images.reshape(*images.shape[:-3], -1) / np.float32(127.5) - 1
    return np.concatenate((pixels, (speeds / np.float32(SPEED_SCALE))[..., None]), axis=-1)


class Driver:
    layers = STUDENT

    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise FileNotFoundError(f"Stage {CHECKPOINT} in the weights directory")
        layers = []
        with np.load(weights_dir / CHECKPOINT, allow_pickle=False) as data:
            if data["version"].shape != () or data["version"].item() != 1:
                raise ValueError("Expected a version 1 distillation checkpoint")
            for i, (fan_in, fan_out) in enumerate(zip(self.layers, self.layers[1:])):
                weight, bias = data[f"w{i}"], data[f"b{i}"]
                if any(a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all()
                       for a, shape in ((weight, (fan_out, fan_in)), (bias, (fan_out,)))):
                    raise ValueError(f"Invalid distillation checkpoint layer {i}")
                layers.append((weight, bias))
        self.parameters = layers

    def predict(self, value: np.ndarray) -> np.ndarray:
        last = len(self.parameters) - 1
        for i, (weight, bias) in enumerate(self.parameters):
            value = np.einsum("oi,i->o", weight, value) + bias
            if i != last:
                value = np.maximum(value, 0)
        return value

    def drive(self, observation: Observation) -> Action:
        steer, speed = self.predict(inputs(pool(observation.frame), np.float32(observation.speed_mps)))
        return Action(
            float(np.clip(steer, -1, 1) * STEERING_SCALE),
            float(np.clip(speed, 0, 1) * SPEED_SCALE),
        )


class TeacherDriver(Driver):
    layers = TEACHER
