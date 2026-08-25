import pytest

from eye_mouse.calibration.workflow import (
    GazeReading,
    average_gaze,
    average_head_pose,
    average_readings,
    build_calibrator_from_samples,
)
from eye_mouse.vision.gaze import GazePoint
from eye_mouse.vision.head_pose import HeadPose

NEUTRAL = HeadPose(yaw=0.0, pitch=0.0, roll=0.0)


def test_average_gaze_of_empty_sequence_is_none():
    assert average_gaze([]) is None


def test_average_gaze_averages_points():
    samples = [GazePoint(0.0, 0.0), GazePoint(1.0, 0.5), GazePoint(0.5, 1.0)]
    avg = average_gaze(samples)
    assert avg.x == pytest.approx(0.5)
    assert avg.y == pytest.approx(0.5)


def test_average_head_pose_of_empty_sequence_is_none():
    assert average_head_pose([]) is None


def test_average_head_pose_averages_components():
    poses = [HeadPose(0.0, 0.0, 0.0), HeadPose(20.0, 10.0, -10.0)]
    avg = average_head_pose(poses)
    assert avg.yaw == pytest.approx(10.0)
    assert avg.pitch == pytest.approx(5.0)
    assert avg.roll == pytest.approx(-5.0)


def test_average_readings_of_empty_sequence_is_none():
    assert average_readings([]) is None


def test_average_readings_averages_gaze_and_head_pose_together():
    readings = [
        GazeReading(GazePoint(0.0, 0.0), HeadPose(0.0, 0.0, 0.0)),
        GazeReading(GazePoint(1.0, 1.0), HeadPose(10.0, 10.0, 10.0)),
    ]
    avg = average_readings(readings)
    assert avg.gaze.x == pytest.approx(0.5)
    assert avg.head_pose.yaw == pytest.approx(5.0)


def _reading(gx, gy, yaw=0.0, pitch=0.0):
    return GazeReading(GazePoint(gx, gy), HeadPose(yaw, pitch, 0.0))


def test_build_calibrator_skips_points_with_no_samples():
    point_samples = {
        (0.0, 0.0): [_reading(0.0, 0.0)],
        (1.0, 0.0): [],  # no face detected while this point was shown
        (0.5, 1.0): [_reading(0.5, 1.0)],
        (0.0, 1.0): [_reading(0.0, 1.0)],
        (1.0, 1.0): [_reading(1.0, 1.0)],
        (0.5, 0.5): [_reading(0.5, 0.5)],
    }
    calibrator = build_calibrator_from_samples(point_samples, screen_size=(1920, 1080))
    assert calibrator.num_samples == 5
    assert calibrator.is_fitted is True


def test_build_calibrator_maps_normalized_points_to_screen_pixels():
    point_samples = {
        (0.0, 0.0): [_reading(0.0, 0.0)],
        (1.0, 0.0): [_reading(1.0, 0.0)],
        (0.0, 1.0): [_reading(0.0, 1.0)],
        (1.0, 1.0): [_reading(1.0, 1.0)],
        (0.5, 0.5): [_reading(0.5, 0.5)],
    }
    calibrator = build_calibrator_from_samples(point_samples, screen_size=(1920, 1080))

    screen_x, screen_y = calibrator.predict(GazePoint(0.5, 0.5), NEUTRAL)

    assert screen_x == pytest.approx(960, abs=1.0)
    assert screen_y == pytest.approx(540, abs=1.0)
