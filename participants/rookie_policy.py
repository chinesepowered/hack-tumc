"""Compact behavior-cloned policy using ground-plane features from RGB."""

from pathlib import Path

import numpy as np

from simulation.grand_prix.policy import Action, Observation

from .cv_planner import _centerline


CHECKPOINT_NAME = "rookie.weights.npz"
_MIN_VISIBLE_ROAD_SPEED = 1.0
_NEAR = np.arange(1.0, 2.01, 0.25)
_AHEAD = np.arange(1.0, 10.01, 1.0)
_FEATURES = len(_NEAR) + 2 * len(_AHEAD) - 3 + 4
_CROSS = np.triu_indices(_FEATURES)
_COEFFICIENTS = 1 + _FEATURES + len(_CROSS[0])


def camera_features(frame: np.ndarray, speed: float) -> tuple[np.ndarray, np.ndarray] | None:
    x, y = _centerline(frame)
    if not len(x):
        return None
    near = np.interp(_NEAR, x, y)
    ahead = np.interp(_AHEAD, x, y)
    slope = np.diff(ahead)
    bends = np.diff(np.arctan(slope))
    lookahead = np.clip(0.9 + 0.16 * speed, 1.0, 1.75)
    forward = min(lookahead, x[-1])
    lateral = float(np.interp(forward, x, y))
    pursuit = 2 * lateral / (forward ** 2 + lateral ** 2)
    features = np.r_[near, slope, bends, x[-1], speed, lateral, pursuit]
    reflected = np.r_[-near, -slope, -bends, x[-1], speed, -lateral, -pursuit]
    return features, reflected


def _basis(features: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    value = np.clip((features - center) / scale, -6.0, 6.0)
    a, b = _CROSS
    return np.concatenate((np.ones((*value.shape[:-1], 1)), value, value[..., a] * value[..., b]), axis=-1)


class Policy:
    def __init__(self, center: np.ndarray, scale: np.ndarray, weights: np.ndarray) -> None:
        self.center, self.scale, self.weights = center, scale, weights

    def predict(self, features: np.ndarray, reflected: np.ndarray) -> tuple[float, float]:
        normal = _basis(features, self.center, self.scale) @ self.weights
        mirror = _basis(reflected, self.center, self.scale) @ self.weights
        steering = (normal[0] - mirror[0]) * 0.5
        speed = (normal[1] + mirror[1]) * 0.5
        return (
            float(np.clip(steering, -0.4, 0.4)),
            float(np.clip(speed, _MIN_VISIBLE_ROAD_SPEED, 5.4)),
        )

    def save(self, path: Path) -> None:
        with path.open("wb") as stream:
            np.savez_compressed(stream, version=1, center=self.center, scale=self.scale, weights=self.weights)

    @classmethod
    def load(cls, path: Path) -> "Policy":
        with np.load(path, allow_pickle=False) as archive:
            if archive["version"].shape != () or archive["version"].item() != 1:
                raise ValueError("Expected a version 1 Rookie checkpoint")
            center, scale, weights = (archive[key] for key in ("center", "scale", "weights"))
        arrays = (center, scale, weights)
        shapes = ((_FEATURES,), (_FEATURES,), (_COEFFICIENTS, 2))
        if any(array.shape != shape or array.dtype != np.float64 or not np.isfinite(array).all()
               for array, shape in zip(arrays, shapes)) or np.any(scale <= 0):
            raise ValueError("Invalid Rookie checkpoint parameters")
        return cls(center, scale, weights)


def fit_policy(features: np.ndarray, actions: np.ndarray, initial: Policy | None = None) -> Policy:
    if not len(features):
        raise ValueError("No usable road features in demonstrations")
    if initial is None:
        center, scale = features.mean(axis=0), np.maximum(features.std(axis=0), 0.05)
    else:
        center, scale = initial.center, initial.scale
    matrix = _basis(features, center, scale)
    rhs = matrix.T @ actions
    if initial is None:
        penalty = np.eye(matrix.shape[1])
        penalty[0, 0] = 0
    else:
        penalty = 0.5 * len(matrix) * np.eye(matrix.shape[1])
        rhs += penalty @ initial.weights
    weights = np.linalg.solve(matrix.T @ matrix + penalty, rhs)
    return Policy(center, scale, weights)


class Driver:
    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise ValueError(f"Supply a directory containing {CHECKPOINT_NAME}")
        self.policy = Policy.load(weights_dir / CHECKPOINT_NAME)

    def drive(self, observation: Observation) -> Action:
        features = camera_features(observation.frame, observation.speed_mps)
        if features is None:
            return Action(0.0, 0.0)
        return Action(*self.policy.predict(*features))
