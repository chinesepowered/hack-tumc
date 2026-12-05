"""Trainable starter policy: regress teacher steering on camera and speed features."""

import json
from pathlib import Path

import numpy as np

from . import config
from .sim_adapter import Observation

_ROWS = (0.51, 0.59, 0.69, 0.80, 0.91)
_FEATURE_COUNT = len(_ROWS) * 2 + 2


def features(obs: Observation) -> np.ndarray:
    height, width, _ = obs.frame.shape
    rows = obs.frame[[int(height * fraction) for fraction in _ROWS]].astype(np.int16)
    stripe = (rows[:, :, 0] > 175) & (rows[:, :, 1] > 125) & (rows[:, :, 2] < 90)
    count = stripe.sum(axis=1)
    horizontal = np.linspace(-1.0, 1.0, width)
    centers = (stripe @ horizontal) / np.maximum(count, 1)
    return np.r_[1.0, obs.speed_mps / config.TARGET_SPEED_MPS, centers, count > 0]


class LinearPolicy:
    def __init__(self, coefficients: np.ndarray):
        self.coefficients = coefficients

    def act(self, obs: Observation) -> float:
        steering = features(obs) @ self.coefficients
        return float(np.clip(steering, -1.0, 1.0))


def make_policy(weights_path: str | Path) -> LinearPolicy:
    checkpoint = json.loads(Path(weights_path).read_text(encoding="utf-8"))
    if not isinstance(checkpoint, dict) or checkpoint.get("version") != 1:
        raise ValueError("Expected a version 1 starter checkpoint")
    coefficients = np.asarray(checkpoint.get("coefficients"), dtype=float)
    if coefficients.shape != (_FEATURE_COUNT,) or not np.isfinite(coefficients).all():
        raise ValueError(f"Expected {_FEATURE_COUNT} finite coefficients")
    return LinearPolicy(coefficients)
