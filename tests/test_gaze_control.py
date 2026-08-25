import pytest

from eye_mouse.calibration.calibrate import CalibrationError, GazeCalibrator
from eye_mouse.control.gaze_control import GazeCursorMapper
from eye_mouse.control.smoothing import ExponentialSmoother
from eye_mouse.vision.gaze import GazePoint
from eye_mouse.vision.head_pose import HeadPose

NEUTRAL = HeadPose(yaw=0.0, pitch=0.0, roll=0.0)


def _fitted_identity_scale_calibrator() -> GazeCalibrator:
    calibrator = GazeCalibrator()
    for gx, gy in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5)]:
        calibrator.add_sample(GazePoint(gx, gy), NEUTRAL, (gx * 1920, gy * 1080))
    calibrator.fit()
    return calibrator


def test_rejects_unfitted_calibrator():
    with pytest.raises(CalibrationError):
        GazeCursorMapper(GazeCalibrator())


def test_first_update_returns_calibrated_point_unsmoothed():
    mapper = GazeCursorMapper(_fitted_identity_scale_calibrator(), ExponentialSmoother(alpha=0.5))
    x, y = mapper.update(GazePoint(0.5, 0.5), NEUTRAL)
    assert x == pytest.approx(960, abs=1.0)
    assert y == pytest.approx(540, abs=1.0)


def test_second_update_is_smoothed_toward_new_target():
    mapper = GazeCursorMapper(_fitted_identity_scale_calibrator(), ExponentialSmoother(alpha=0.5))
    mapper.update(GazePoint(0.0, 0.0), NEUTRAL)
    x, y = mapper.update(GazePoint(1.0, 1.0), NEUTRAL)
    # alpha=0.5 halfway between the previous (0, 0) and the new (1920, 1080)
    assert x == pytest.approx(960, abs=1.0)
    assert y == pytest.approx(540, abs=1.0)


def test_default_smoother_is_used_when_none_given():
    mapper = GazeCursorMapper(_fitted_identity_scale_calibrator())
    x, y = mapper.update(GazePoint(0.25, 0.75), NEUTRAL)
    assert x == pytest.approx(0.25 * 1920, abs=1.0)
    assert y == pytest.approx(0.75 * 1080, abs=1.0)
