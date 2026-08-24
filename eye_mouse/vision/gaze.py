"""Normalized gaze estimation from MediaPipe iris and eye-corner landmarks.

Landmark indices follow MediaPipe's canonical 478-point face mesh (face
detection with iris refinement enabled by default in FaceLandmarker), the
same convention used throughout the MediaPipe ecosystem for eye tracking.
This does not yet compensate for head rotation/translation — see the
Limitations section in the README.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RIGHT_EYE = {"outer": 33, "inner": 133, "upper": 159, "lower": 145, "iris_center": 468}
LEFT_EYE = {"outer": 263, "inner": 362, "upper": 386, "lower": 374, "iris_center": 473}


@dataclass
class GazePoint:
    """Binocular gaze estimate, normalized to roughly [0, 1] per axis.

    x: 0 = iris at the outer eye corner, 1 = iris at the inner corner.
    y: 0 = iris at the upper eyelid, 1 = iris at the lower eyelid.
    """

    x: float
    y: float


def _eye_normalized_position(landmarks: np.ndarray, eye: dict) -> tuple[float, float]:
    outer = landmarks[eye["outer"]][:2]
    inner = landmarks[eye["inner"]][:2]
    upper = landmarks[eye["upper"]][:2]
    lower = landmarks[eye["lower"]][:2]
    iris = landmarks[eye["iris_center"]][:2]

    eye_width = np.linalg.norm(inner - outer)
    eye_height = np.linalg.norm(lower - upper)
    if eye_width == 0 or eye_height == 0:
        return 0.5, 0.5

    horizontal_axis = (inner - outer) / eye_width
    vertical_axis = (lower - upper) / eye_height

    x = float(np.dot(iris - outer, horizontal_axis) / eye_width)
    y = float(np.dot(iris - upper, vertical_axis) / eye_height)
    return x, y


def estimate_gaze(landmarks: np.ndarray) -> GazePoint:
    """Average both eyes' normalized iris position into one gaze point.

    ``landmarks`` is the (478, 3) array produced by
    ``eye_mouse.vision.face_landmarks.FaceLandmarker``.
    """
    right_x, right_y = _eye_normalized_position(landmarks, RIGHT_EYE)
    left_x, left_y = _eye_normalized_position(landmarks, LEFT_EYE)
    return GazePoint(x=(right_x + left_x) / 2, y=(right_y + left_y) / 2)
