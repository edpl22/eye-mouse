"""Head pose (yaw/pitch/roll) from MediaPipe's facial transformation matrix.

Requires a ``FaceLandmarkResult.transformation_matrix``, which is only
populated when ``FaceLandmarker`` is created with
``output_transformation_matrixes=True``.

The rotation is decomposed assuming R = Rz(yaw) @ Ry(pitch) @ Rx(roll), the
standard Tait-Bryan (Z-Y-X) convention. Axis-to-camera sign conventions
(e.g. whether a positive yaw is a left or right head turn) have not yet been
validated against a live face and may need adjustment before this is used
for gaze compensation or scrolling.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class HeadPose:
    """Head rotation in degrees, decomposed as intrinsic Z-Y-X Euler angles."""

    yaw: float
    pitch: float
    roll: float


def _rotation_to_euler_zyx(rotation: np.ndarray) -> tuple[float, float, float]:
    pitch = -np.arcsin(np.clip(rotation[2, 0], -1.0, 1.0))
    cos_pitch = np.cos(pitch)

    if abs(cos_pitch) < 1e-6:
        # Gimbal lock at pitch = +-90 degrees: yaw and roll are coupled, so
        # roll is arbitrarily fixed at 0 and yaw absorbs the full rotation.
        yaw = np.arctan2(-rotation[0, 1], rotation[1, 1])
        roll = 0.0
    else:
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        roll = np.arctan2(rotation[2, 1], rotation[2, 2])

    return np.degrees(yaw), np.degrees(pitch), np.degrees(roll)


def estimate_head_pose(transformation_matrix: np.ndarray) -> HeadPose:
    """Decompose a (4, 4) face-to-camera transformation matrix into Euler angles."""
    rotation = np.asarray(transformation_matrix)[:3, :3]
    yaw, pitch, roll = _rotation_to_euler_zyx(rotation)
    return HeadPose(yaw=yaw, pitch=pitch, roll=roll)
