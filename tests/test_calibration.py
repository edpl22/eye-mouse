import pytest

from eye_mouse.calibration.calibrate import (
    CalibrationError,
    GazeCalibrator,
    list_calibrated_profiles,
)
from eye_mouse.vision.gaze import GazePoint
from eye_mouse.vision.head_pose import HeadPose

NEUTRAL = HeadPose(yaw=0.0, pitch=0.0, roll=0.0)

# A simple known mapping: screen = (1920 * gaze_x, 1080 * gaze_y), head pose held neutral.
KNOWN_GAZE_POINTS = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5)]


def _calibrator_fit_to_known_scale() -> GazeCalibrator:
    calibrator = GazeCalibrator()
    for gx, gy in KNOWN_GAZE_POINTS:
        calibrator.add_sample(GazePoint(gx, gy), NEUTRAL, (gx * 1920, gy * 1080))
    calibrator.fit()
    return calibrator


def test_add_sample_increments_count():
    calibrator = GazeCalibrator()
    calibrator.add_sample(GazePoint(0.1, 0.2), NEUTRAL, (100, 200))
    assert calibrator.num_samples == 1
    assert calibrator.is_fitted is False


def test_fit_raises_with_too_few_samples():
    calibrator = GazeCalibrator()
    calibrator.add_sample(GazePoint(0.0, 0.0), NEUTRAL, (0, 0))
    calibrator.add_sample(GazePoint(1.0, 1.0), NEUTRAL, (1920, 1080))
    with pytest.raises(CalibrationError):
        calibrator.fit()


def test_predict_raises_before_fit():
    calibrator = GazeCalibrator()
    with pytest.raises(CalibrationError):
        calibrator.predict(GazePoint(0.5, 0.5), NEUTRAL)


def test_fit_recovers_known_linear_mapping():
    calibrator = _calibrator_fit_to_known_scale()

    screen_x, screen_y = calibrator.predict(GazePoint(0.25, 0.75), NEUTRAL)

    assert screen_x == pytest.approx(0.25 * 1920, abs=1e-6)
    assert screen_y == pytest.approx(0.75 * 1080, abs=1e-6)


def test_fit_learns_head_pose_compensation():
    # Gaze stays fixed; only yaw varies, and screen_x shifts linearly with it.
    calibrator = GazeCalibrator()
    for yaw in [-20.0, -10.0, 0.0, 10.0, 20.0]:
        screen_x = 1920 * 0.5 + 40 * yaw
        calibrator.add_sample(GazePoint(0.5, 0.5), HeadPose(yaw, 0.0, 0.0), (screen_x, 540))
    calibrator.fit()

    screen_x, _ = calibrator.predict(GazePoint(0.5, 0.5), HeadPose(15.0, 0.0, 0.0))

    assert screen_x == pytest.approx(1920 * 0.5 + 40 * 15.0, abs=1e-3)


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "calibration.json"
    original = _calibrator_fit_to_known_scale()
    original.save(path)

    loaded = GazeCalibrator.load(path)

    assert loaded.num_samples == original.num_samples
    assert loaded.is_fitted is True
    screen_x, screen_y = loaded.predict(GazePoint(0.4, 0.6), NEUTRAL)
    assert screen_x == pytest.approx(0.4 * 1920, abs=1e-6)
    assert screen_y == pytest.approx(0.6 * 1080, abs=1e-6)


def test_list_calibrated_profiles_returns_empty_for_missing_dir(tmp_path):
    assert list_calibrated_profiles(tmp_path / "does_not_exist") == []


def test_list_calibrated_profiles_returns_empty_for_empty_dir(tmp_path):
    assert list_calibrated_profiles(tmp_path) == []


def test_list_calibrated_profiles_lists_saved_calibrations_sorted(tmp_path):
    _calibrator_fit_to_known_scale().save(tmp_path / "bob.json")
    _calibrator_fit_to_known_scale().save(tmp_path / "alice.json")
    (tmp_path / "notes.txt").write_text("not a calibration file")

    assert list_calibrated_profiles(tmp_path) == ["alice", "bob"]
