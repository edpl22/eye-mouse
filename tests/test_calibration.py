import pytest

from eye_mouse.calibration.calibrate import CalibrationError, GazeCalibrator
from eye_mouse.vision.gaze import GazePoint

# A simple known mapping: screen = (1920 * gaze_x, 1080 * gaze_y)
KNOWN_GAZE_POINTS = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5)]


def _calibrator_fit_to_known_scale() -> GazeCalibrator:
    calibrator = GazeCalibrator()
    for gx, gy in KNOWN_GAZE_POINTS:
        calibrator.add_sample(GazePoint(gx, gy), (gx * 1920, gy * 1080))
    calibrator.fit()
    return calibrator


def test_add_sample_increments_count():
    calibrator = GazeCalibrator()
    calibrator.add_sample(GazePoint(0.1, 0.2), (100, 200))
    assert calibrator.num_samples == 1
    assert calibrator.is_fitted is False


def test_fit_raises_with_too_few_samples():
    calibrator = GazeCalibrator()
    calibrator.add_sample(GazePoint(0.0, 0.0), (0, 0))
    calibrator.add_sample(GazePoint(1.0, 1.0), (1920, 1080))
    with pytest.raises(CalibrationError):
        calibrator.fit()


def test_predict_raises_before_fit():
    calibrator = GazeCalibrator()
    with pytest.raises(CalibrationError):
        calibrator.predict(GazePoint(0.5, 0.5))


def test_fit_recovers_known_linear_mapping():
    calibrator = _calibrator_fit_to_known_scale()

    screen_x, screen_y = calibrator.predict(GazePoint(0.25, 0.75))

    assert screen_x == pytest.approx(0.25 * 1920, abs=1e-6)
    assert screen_y == pytest.approx(0.75 * 1080, abs=1e-6)


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "calibration.json"
    original = _calibrator_fit_to_known_scale()
    original.save(path)

    loaded = GazeCalibrator.load(path)

    assert loaded.num_samples == original.num_samples
    assert loaded.is_fitted is True
    screen_x, screen_y = loaded.predict(GazePoint(0.4, 0.6))
    assert screen_x == pytest.approx(0.4 * 1920, abs=1e-6)
    assert screen_y == pytest.approx(0.6 * 1080, abs=1e-6)
