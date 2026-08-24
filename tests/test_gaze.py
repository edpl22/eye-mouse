import numpy as np
import pytest

from eye_mouse.vision.gaze import LEFT_EYE, RIGHT_EYE, _eye_normalized_position, estimate_gaze


def _landmarks_with_eye(eye: dict, iris_xy, outer=(0, 0), inner=(10, 0), upper=(5, -3), lower=(5, 3)):
    landmarks = np.zeros((478, 3), dtype=np.float32)
    landmarks[eye["outer"]][:2] = outer
    landmarks[eye["inner"]][:2] = inner
    landmarks[eye["upper"]][:2] = upper
    landmarks[eye["lower"]][:2] = lower
    landmarks[eye["iris_center"]][:2] = iris_xy
    return landmarks


@pytest.mark.parametrize("eye", [RIGHT_EYE, LEFT_EYE])
def test_iris_at_outer_upper_corner_is_zero_zero(eye):
    landmarks = _landmarks_with_eye(eye, iris_xy=(0, -3))
    x, y = _eye_normalized_position(landmarks, eye)
    assert x == pytest.approx(0.0)
    assert y == pytest.approx(0.0)


@pytest.mark.parametrize("eye", [RIGHT_EYE, LEFT_EYE])
def test_iris_at_center_is_half_half(eye):
    landmarks = _landmarks_with_eye(eye, iris_xy=(5, 0))
    x, y = _eye_normalized_position(landmarks, eye)
    assert x == pytest.approx(0.5)
    assert y == pytest.approx(0.5)


@pytest.mark.parametrize("eye", [RIGHT_EYE, LEFT_EYE])
def test_iris_at_inner_lower_corner_is_one_one(eye):
    landmarks = _landmarks_with_eye(eye, iris_xy=(10, 3))
    x, y = _eye_normalized_position(landmarks, eye)
    assert x == pytest.approx(1.0)
    assert y == pytest.approx(1.0)


def test_degenerate_eye_returns_center_fallback():
    landmarks = _landmarks_with_eye(RIGHT_EYE, iris_xy=(0, 0), outer=(3, 3), inner=(3, 3))
    x, y = _eye_normalized_position(landmarks, RIGHT_EYE)
    assert (x, y) == (0.5, 0.5)


def test_estimate_gaze_averages_both_eyes():
    landmarks = np.zeros((478, 3), dtype=np.float32)
    right = _landmarks_with_eye(RIGHT_EYE, iris_xy=(0, -3))
    left = _landmarks_with_eye(LEFT_EYE, iris_xy=(10, 3))
    for eye_indices in RIGHT_EYE.values():
        landmarks[eye_indices] = right[eye_indices]
    for eye_indices in LEFT_EYE.values():
        landmarks[eye_indices] = left[eye_indices]

    gaze = estimate_gaze(landmarks)

    assert gaze.x == pytest.approx(0.5)
    assert gaze.y == pytest.approx(0.5)
