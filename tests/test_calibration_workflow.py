import pytest

from eye_mouse.calibration.workflow import average_gaze, build_calibrator_from_samples
from eye_mouse.vision.gaze import GazePoint


def test_average_gaze_of_empty_sequence_is_none():
    assert average_gaze([]) is None


def test_average_gaze_averages_points():
    samples = [GazePoint(0.0, 0.0), GazePoint(1.0, 0.5), GazePoint(0.5, 1.0)]
    avg = average_gaze(samples)
    assert avg.x == pytest.approx(0.5)
    assert avg.y == pytest.approx(0.5)


def test_build_calibrator_skips_points_with_no_samples():
    point_samples = {
        (0.0, 0.0): [GazePoint(0.0, 0.0)],
        (1.0, 0.0): [],  # no face detected while this point was shown
        (0.5, 1.0): [GazePoint(0.5, 1.0)],
        (0.0, 1.0): [GazePoint(0.0, 1.0)],
    }
    calibrator = build_calibrator_from_samples(point_samples, screen_size=(1920, 1080))
    assert calibrator.num_samples == 3
    assert calibrator.is_fitted is True


def test_build_calibrator_maps_normalized_points_to_screen_pixels():
    point_samples = {
        (0.0, 0.0): [GazePoint(0.0, 0.0)],
        (1.0, 0.0): [GazePoint(1.0, 0.0)],
        (0.0, 1.0): [GazePoint(0.0, 1.0)],
        (1.0, 1.0): [GazePoint(1.0, 1.0)],
    }
    calibrator = build_calibrator_from_samples(point_samples, screen_size=(1920, 1080))

    screen_x, screen_y = calibrator.predict(GazePoint(0.5, 0.5))

    assert screen_x == pytest.approx(960, abs=1.0)
    assert screen_y == pytest.approx(540, abs=1.0)
