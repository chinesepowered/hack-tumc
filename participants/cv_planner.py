"""Camera geometry and speed planning for the official solo time trial."""

from functools import lru_cache
import math

import numpy as np

from simulation.grand_prix.policy import Action, Observation


_DISTANCES = np.arange(1.0, 10.25, 0.25)
_LATERAL = np.linspace(-7.0, 7.0, 561)
_HALF_WIDTH = 1.1
_MAX_SPEED = 6.8
_LATERAL_ACCEL = 4.2
_BRAKING = 3.4
_REACTION_S = 0.25


@lru_cache(maxsize=4)
def _ground_pixels(height: int, width: int, hfov_deg=100, pitch_deg=8, camera_height=0.20,
                   camera_forward=0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    focal = width / (2 * math.tan(math.radians(hfov_deg / 2)))
    pitch = math.radians(pitch_deg)
    distance = _DISTANCES - camera_forward
    depth = distance * math.cos(pitch) + camera_height * math.sin(pitch)
    rows = height / 2 + focal * (camera_height * math.cos(pitch) - distance * math.sin(pitch)) / depth
    cols = width / 2 - focal * _LATERAL[None, :] / depth[:, None]
    visible = (cols >= 0) & (cols < width) & (rows[:, None] >= 0) & (rows[:, None] < height)
    return np.clip(rows.astype(int), 0, height - 1), np.clip(cols.astype(int), 0, width - 1), visible


def _centerline(frame: np.ndarray, calibration=()) -> tuple[np.ndarray, np.ndarray]:
    rows, cols, visible = _ground_pixels(*frame.shape[:2], *calibration)
    samples = frame[rows[:, None], cols].astype(np.int16)
    red, green, blue = samples.transpose(2, 0, 1)
    road = visible & (np.abs(red - green) <= 23) & (np.abs(blue - green) <= 26)
    road &= (green >= 14) & (green <= 245)

    centers = []
    previous = 0.0
    for strip, in_view in zip(road, visible):
        edges = np.flatnonzero(np.diff(strip, prepend=False, append=False))
        gaps = edges[2::2] - edges[1:-1:2]
        join = np.flatnonzero(gaps <= 5)
        edges = np.delete(edges, np.ravel(np.column_stack((2 * join + 1, 2 * join + 2))))
        lows = _LATERAL[edges[::2]]
        highs = _LATERAL[edges[1::2] - 1]
        broad = highs - lows >= 0.35
        lows, highs = lows[broad], highs[broad]
        if not len(lows):
            break
        gap = np.maximum(lows - previous, previous - highs)
        index = np.argmin(gap + 0.15 * np.abs((lows + highs) / 2 - previous))
        if gap[index] > 0.4:
            break
        low, high = lows[index], highs[index]
        first, last = _LATERAL[in_view][[0, -1]]
        if low == first and high == last:
            minimum_center = high - _HALF_WIDTH
            maximum_center = low + _HALF_WIDTH
            center = (np.clip(previous, minimum_center, maximum_center)
                      if minimum_center <= maximum_center else previous)
        elif low == first:
            center = high - _HALF_WIDTH
        elif high == last:
            center = low + _HALF_WIDTH
        else:
            center = (low + high) / 2
        if centers and abs(center - previous) > 0.65:
            break
        centers.append(center)
        previous = center
    return _DISTANCES[:len(centers)], np.asarray(centers)


def _target_speed(x: np.ndarray, y: np.ndarray, current_speed: float) -> float:
    # Curvature from triples of projected centers spaced one metre apart.
    dx = np.diff(x[::4])
    dy = np.diff(y[::4])
    lengths = np.hypot(dx, dy)
    headings = np.arctan2(dy, dx)
    curvature = np.abs(np.diff(headings)) / ((lengths[:-1] + lengths[1:]) / 2)
    limits = np.sqrt(_LATERAL_ACCEL / np.maximum(curvature, 1e-4))
    distance = np.r_[x[::4][1:-1], x[-1]]
    limits = np.r_[limits, 1.6 if x[-1] < _DISTANCES[-1] else _MAX_SPEED]
    available = np.maximum(0.0, distance - max(0.0, current_speed) * _REACTION_S - 0.6)
    return float(min(_MAX_SPEED, np.min(np.sqrt(limits**2 + 2 * _BRAKING * available))))


class Driver:
    camera_calibration = ()

    def drive(self, observation: Observation) -> Action:
        x, y = _centerline(observation.frame, self.camera_calibration)
        if not len(x):
            return Action(0.0, 0.0)
        lookahead = np.clip(0.90 + 0.16 * observation.speed_mps, 1.0, 1.75)
        forward = min(lookahead, x[-1])
        lateral = float(np.interp(forward, x, y))
        curvature = 2 * lateral / (forward**2 + lateral**2)
        steer = float(np.clip(math.atan(0.33 * curvature), -0.4, 0.4))
        local_limit = math.sqrt(_LATERAL_ACCEL / max(abs(curvature), 1e-4))
        speed = min(local_limit, _target_speed(x, y, observation.speed_mps))
        return Action(steer, speed)


drive = Driver().drive
