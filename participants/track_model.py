"""A small NumPy network from pooled RGB pixels to steering and speed."""

from pathlib import Path

import numpy as np


_ROWS, _COLUMNS, _HIDDEN = 15, 20, 64
_PIXELS = _ROWS * _COLUMNS * 3
STEERING_SCALE = 0.4
SPEED_SCALE = 1.5
SPEED_CENTER = 2.5
_SHAPES = ((_PIXELS,), (_PIXELS,), (_PIXELS, _HIDDEN), (_HIDDEN,), (_HIDDEN, 2), (2,))


def pixels(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    rows = ((np.arange(_ROWS * 2) + 0.5) * height / (_ROWS * 2)).astype(int)
    columns = ((np.arange(_COLUMNS * 2) + 0.5) * width / (_COLUMNS * 2)).astype(int)
    return frame[rows[:, None], columns].reshape(_ROWS, 2, _COLUMNS, 2, 3).mean(
        axis=(1, 3), dtype=np.float32,
    )


class TrackPolicy:
    def __init__(self, center, scale, w1, b1, w2, b2):
        self.center, self.scale = center, scale
        self.w1, self.b1, self.w2, self.b2 = w1, b1, w2, b2

    def act(self, frame: np.ndarray) -> tuple[float, float]:
        x = (pixels(frame).ravel() - self.center) * self.scale
        hidden = np.tanh(np.einsum("i,ij->j", x, self.w1) + self.b1)
        steer, speed = hidden @ self.w2 + self.b2
        return (
            float(np.clip(steer * STEERING_SCALE, -STEERING_SCALE, STEERING_SCALE)),
            float(np.clip(speed * SPEED_SCALE + SPEED_CENTER, 1.0, 4.0)),
        )

    def save(self, path: Path) -> None:
        with path.open("wb") as file:
            np.savez_compressed(file, version=2, **vars(self))


def fit_track_policy(
    images: list[np.ndarray], labels: list[tuple[float, float]], rng: np.random.Generator,
    *, initial: TrackPolicy | None = None,
) -> TrackPolicy:
    x = np.asarray(images, dtype=np.float32).reshape(-1, _PIXELS)
    y = np.asarray(labels, dtype=np.float32)
    y[:, 0] /= STEERING_SCALE
    y[:, 1] = (y[:, 1] - SPEED_CENTER) / SPEED_SCALE
    if initial is None:
        center = x.mean(axis=0)
        scale = 1 / np.maximum(x.std(axis=0), 16.0)
        w1 = rng.standard_normal((_PIXELS, _HIDDEN), dtype=np.float32) / np.sqrt(np.float32(_PIXELS))
        w2 = rng.standard_normal((_HIDDEN, 2), dtype=np.float32) / np.sqrt(np.float32(_HIDDEN))
        b1, b2 = np.zeros(_HIDDEN, dtype=np.float32), np.zeros(2, dtype=np.float32)
    else:
        center, scale = initial.center, initial.scale
        w1, b1, w2, b2 = (array.copy() for array in (initial.w1, initial.b1, initial.w2, initial.b2))
    x = (x - center) * scale

    parameters = (w1, b1, w2, b2)
    first = [np.zeros_like(p) for p in parameters]
    second = [np.zeros_like(p) for p in parameters]
    step = 0
    for epoch in range(55):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 256):
            index = order[start:start + 256]
            batch = x[index]
            hidden = np.tanh(batch @ w1 + b1)
            error = (hidden @ w2 + b2 - y[index]) / len(index)
            delta = (error @ w2.T) * (1 - hidden ** 2)
            gradients = (batch.T @ delta, delta.sum(axis=0), hidden.T @ error, error.sum(axis=0))
            step += 1
            rate = (0.003 if epoch < 35 else 0.001) * np.sqrt(1 - 0.999 ** step) / (1 - 0.9 ** step)
            for parameter, m, v, gradient in zip(parameters, first, second, gradients):
                m *= 0.9
                m += 0.1 * gradient
                v *= 0.999
                v += 0.001 * gradient ** 2
                parameter -= rate * m / (np.sqrt(v) + 1e-8)
    return TrackPolicy(center, scale, *parameters)


def load_track_policy(path: Path) -> TrackPolicy:
    with np.load(path, allow_pickle=False) as checkpoint:
        if checkpoint["version"].shape != () or checkpoint["version"].item() != 2:
            raise ValueError("Expected a version 2 track checkpoint")
        arrays = tuple(checkpoint[name] for name in ("center", "scale", "w1", "b1", "w2", "b2"))
    if any(a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all()
           for a, shape in zip(arrays, _SHAPES)):
        raise ValueError("Invalid track checkpoint parameters")
    return TrackPolicy(*arrays)
