from unittest.mock import MagicMock, patch

import pytest

from eye_mouse.calibration.calibrate import CalibrationError
from eye_mouse.camera.capture import CameraError
from eye_mouse.config import Config
from eye_mouse.main import main, run_calibrate, validate_smoothing_alpha


@pytest.mark.parametrize("value", [0.01, 0.35, 1.0])
def test_accepts_values_in_valid_range(value):
    validate_smoothing_alpha(value)  # should not raise


@pytest.mark.parametrize("value", [0.0, -0.5, 1.1, 2.0])
def test_rejects_values_outside_valid_range(value):
    with pytest.raises(ValueError):
        validate_smoothing_alpha(value)


@patch("eye_mouse.main.run_calibration")
@patch("eye_mouse.main.FaceLandmarker")
@patch("eye_mouse.main.WebcamCapture")
def test_run_calibrate_exits_cleanly_when_too_few_points_captured(
    mock_webcam_cls, mock_landmarker_cls, mock_run_calibration, tmp_path
):
    mock_webcam_cls.return_value.__enter__.return_value = MagicMock()
    mock_landmarker_cls.return_value.__enter__.return_value = MagicMock()
    mock_run_calibration.side_effect = CalibrationError("Need at least 5 samples, got 2")

    config = Config(calibration_dir=str(tmp_path))

    with pytest.raises(SystemExit):
        run_calibrate(0, config)


@patch("eye_mouse.main.run_control")
def test_main_exits_cleanly_when_camera_fails_to_open(mock_run_control):
    mock_run_control.side_effect = CameraError("Could not open camera at device index 0")

    with pytest.raises(SystemExit):
        main(["--control"])


@patch("eye_mouse.main.run")
def test_main_exits_cleanly_when_model_file_is_missing(mock_run):
    mock_run.side_effect = FileNotFoundError("MediaPipe model not found")

    with pytest.raises(SystemExit):
        main([])
