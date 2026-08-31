import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from eye_mouse.vision.head_pose import estimate_head_pose


def _transformation_matrix(pitch_deg: float, roll_deg: float, yaw_deg: float) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler(
        "xzy", [pitch_deg, roll_deg, yaw_deg], degrees=True
    ).as_matrix()
    return matrix


def test_identity_matrix_is_zero_pose():
    pose = estimate_head_pose(np.eye(4))
    assert pose.yaw == pytest.approx(0.0, abs=1e-6)
    assert pose.pitch == pytest.approx(0.0, abs=1e-6)
    assert pose.roll == pytest.approx(0.0, abs=1e-6)


def test_pure_pitch_rotation_recovered():
    pose = estimate_head_pose(_transformation_matrix(pitch_deg=20, roll_deg=0, yaw_deg=0))
    assert pose.pitch == pytest.approx(20.0, abs=1e-4)
    assert pose.roll == pytest.approx(0.0, abs=1e-4)
    assert pose.yaw == pytest.approx(0.0, abs=1e-4)


def test_pure_roll_rotation_recovered():
    pose = estimate_head_pose(_transformation_matrix(pitch_deg=0, roll_deg=-15, yaw_deg=0))
    assert pose.pitch == pytest.approx(0.0, abs=1e-4)
    assert pose.roll == pytest.approx(-15.0, abs=1e-4)
    assert pose.yaw == pytest.approx(0.0, abs=1e-4)


def test_pure_yaw_rotation_recovered():
    pose = estimate_head_pose(_transformation_matrix(pitch_deg=0, roll_deg=0, yaw_deg=30))
    assert pose.pitch == pytest.approx(0.0, abs=1e-4)
    assert pose.roll == pytest.approx(0.0, abs=1e-4)
    assert pose.yaw == pytest.approx(30.0, abs=1e-4)


@pytest.mark.parametrize(
    ("pitch", "roll", "yaw"),
    [(25, 10, -5), (-40, 15, 20), (60, -30, 45)],
)
def test_combined_rotation_round_trips(pitch, roll, yaw):
    pose = estimate_head_pose(_transformation_matrix(pitch, roll, yaw))
    assert pose.pitch == pytest.approx(pitch, abs=1e-3)
    assert pose.roll == pytest.approx(roll, abs=1e-3)
    assert pose.yaw == pytest.approx(yaw, abs=1e-3)
