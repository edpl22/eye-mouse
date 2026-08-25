import numpy as np
import pytest

from eye_mouse.vision.head_pose import estimate_head_pose


def _rotation_zyx(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Build R = Rz(yaw) @ Ry(pitch) @ Rx(roll), matching head_pose's convention."""
    yaw, pitch, roll = np.radians([yaw_deg, pitch_deg, roll_deg])

    rz = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1],
    ])
    ry = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0, 1, 0],
        [-np.sin(pitch), 0, np.cos(pitch)],
    ])
    rx = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)],
    ])
    return rz @ ry @ rx


def _transformation_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = _rotation_zyx(yaw_deg, pitch_deg, roll_deg)
    return matrix


def test_identity_matrix_is_zero_pose():
    pose = estimate_head_pose(np.eye(4))
    assert pose.yaw == pytest.approx(0.0, abs=1e-6)
    assert pose.pitch == pytest.approx(0.0, abs=1e-6)
    assert pose.roll == pytest.approx(0.0, abs=1e-6)


def test_pure_yaw_rotation_recovered():
    pose = estimate_head_pose(_transformation_matrix(yaw_deg=30, pitch_deg=0, roll_deg=0))
    assert pose.yaw == pytest.approx(30.0, abs=1e-4)
    assert pose.pitch == pytest.approx(0.0, abs=1e-4)
    assert pose.roll == pytest.approx(0.0, abs=1e-4)


def test_pure_pitch_rotation_recovered():
    pose = estimate_head_pose(_transformation_matrix(yaw_deg=0, pitch_deg=20, roll_deg=0))
    assert pose.yaw == pytest.approx(0.0, abs=1e-4)
    assert pose.pitch == pytest.approx(20.0, abs=1e-4)
    assert pose.roll == pytest.approx(0.0, abs=1e-4)


def test_pure_roll_rotation_recovered():
    pose = estimate_head_pose(_transformation_matrix(yaw_deg=0, pitch_deg=0, roll_deg=-15))
    assert pose.yaw == pytest.approx(0.0, abs=1e-4)
    assert pose.pitch == pytest.approx(0.0, abs=1e-4)
    assert pose.roll == pytest.approx(-15.0, abs=1e-4)


@pytest.mark.parametrize(
    ("yaw", "pitch", "roll"),
    [(25, 10, -5), (-40, 15, 20), (60, -30, 45)],
)
def test_combined_rotation_round_trips(yaw, pitch, roll):
    pose = estimate_head_pose(_transformation_matrix(yaw, pitch, roll))
    assert pose.yaw == pytest.approx(yaw, abs=1e-3)
    assert pose.pitch == pytest.approx(pitch, abs=1e-3)
    assert pose.roll == pytest.approx(roll, abs=1e-3)
