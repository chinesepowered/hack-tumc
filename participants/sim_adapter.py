"""Provisional camera and vehicle adapter for a flat circular practice track."""

import math
from dataclasses import dataclass

import numpy as np

from . import config


@dataclass(frozen=True)
class Observation:
    frame: np.ndarray
    speed_mps: float


@dataclass(frozen=True)
class Step:
    completed: bool
    on_track: bool
    progress: float


class PracticeSim:
    radius = 18.0
    half_width = 2.5
    wheelbase = 2.5
    max_steer_rad = 0.5

    def __init__(self):
        focal = config.CAMERA_WIDTH / (2 * math.tan(math.radians(config.CAMERA_HORIZONTAL_FOV_DEG / 2)))
        u, v = np.meshgrid(
            (np.arange(config.CAMERA_WIDTH) + 0.5 - config.CAMERA_WIDTH / 2) / focal,
            (np.arange(config.CAMERA_HEIGHT) + 0.5 - config.CAMERA_HEIGHT / 2) / focal,
        )
        pitch = math.radians(config.CAMERA_PITCH_DOWN_DEG)
        down = math.sin(pitch) + v * math.cos(pitch)
        self._ground = down > 0
        depth = config.CAMERA_HEIGHT_M / np.where(self._ground, down, 1)
        self._forward = depth * (math.cos(pitch) - v * math.sin(pitch))
        self._left = -depth * u

    def reset(self, *, offset=0.0, yaw_error=0.0, speed_mps=0.0, start_angle=0.0) -> Observation:
        self.x = (self.radius + offset) * math.cos(start_angle)
        self.y = (self.radius + offset) * math.sin(start_angle)
        self.yaw = start_angle + math.pi / 2 + yaw_error
        self.speed_mps = speed_mps
        self._angle = start_angle
        self._swept = 0.0
        return self.observe()

    def observe(self) -> Observation:
        cos_yaw, sin_yaw = math.cos(self.yaw), math.sin(self.yaw)
        x = self.x + self._forward * cos_yaw - self._left * sin_yaw
        y = self.y + self._forward * sin_yaw + self._left * cos_yaw
        offset = np.abs(np.hypot(x, y) - self.radius)
        frame = np.empty((config.CAMERA_HEIGHT, config.CAMERA_WIDTH, 3), dtype=np.uint8)
        frame[:] = (118, 166, 209)
        frame[self._ground] = (68, 108, 50)
        frame[self._ground & (offset <= self.half_width)] = (56, 58, 61)
        frame[self._ground & (offset <= 0.18)] = (230, 193, 41)
        frame[self._ground & (np.abs(offset - self.half_width) <= 0.10)] = (220, 220, 220)
        return Observation(frame, self.speed_mps)

    def step(self, steering: float) -> Step:
        self.speed_mps = min(config.TARGET_SPEED_MPS, self.speed_mps + config.ACCELERATION_MPS2 * config.DT_S)
        distance = self.speed_mps * config.DT_S
        turn = distance * math.tan(steering * self.max_steer_rad) / self.wheelbase
        self.x += distance * math.cos(self.yaw + turn / 2)
        self.y += distance * math.sin(self.yaw + turn / 2)
        self.yaw += turn
        angle = math.atan2(self.y, self.x)
        self._swept += math.remainder(angle - self._angle, math.tau)
        self._angle = angle
        on_track = abs(math.hypot(self.x, self.y) - self.radius) <= self.half_width
        return Step(on_track and self._swept >= math.tau, on_track, self._swept / math.tau)

    def teacher_steering(self) -> float:
        lookahead = 2.7 + 0.25 * self.speed_mps
        angle = self._angle + lookahead / self.radius
        dx = self.radius * math.cos(angle) - self.x
        dy = self.radius * math.sin(angle) - self.y
        lateral = -dx * math.sin(self.yaw) + dy * math.cos(self.yaw)
        curvature = 2 * lateral / (dx * dx + dy * dy)
        steering = math.atan(self.wheelbase * curvature) / self.max_steer_rad
        return float(np.clip(steering, -1.0, 1.0))
