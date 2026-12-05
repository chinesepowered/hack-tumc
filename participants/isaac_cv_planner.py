"""CV baseline calibrated to the Isaac Grand Prix camera."""

from math import atan, degrees

from simulation.grand_prix.isaac_usd import (
    CAMERA_APERTURE, CAMERA_FOCAL_LENGTH, CAMERA_HEIGHT, CAMERA_OFFSET, CAMERA_PITCH_DEG,
)

from .cv_planner import Driver as CVDriver


class Driver(CVDriver):
    camera_calibration = (
        degrees(2 * atan(CAMERA_APERTURE / (2 * CAMERA_FOCAL_LENGTH))),
        CAMERA_PITCH_DEG,
        CAMERA_HEIGHT,
        CAMERA_OFFSET[0],
    )
