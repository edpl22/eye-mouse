from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from eye_mouse.camera.capture import CameraError, WebcamCapture
from eye_mouse.config import CameraConfig


def _mock_cv2_capture(is_opened: bool = True, read_ok: bool = True, frame=None):
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = is_opened
    mock_cap.read.return_value = (read_ok, frame if frame is not None else np.zeros((2, 2, 3)))
    return mock_cap


@patch("eye_mouse.camera.capture.cv2.VideoCapture")
def test_open_succeeds_when_camera_available(mock_video_capture):
    mock_video_capture.return_value = _mock_cv2_capture(is_opened=True)

    cam = WebcamCapture(CameraConfig(device_index=0))
    cam.open()

    assert cam.is_opened is True
    cam.release()


@patch("eye_mouse.camera.capture.cv2.VideoCapture")
def test_open_raises_when_camera_unavailable(mock_video_capture):
    mock_video_capture.return_value = _mock_cv2_capture(is_opened=False)

    cam = WebcamCapture(CameraConfig(device_index=5))
    with pytest.raises(CameraError):
        cam.open()


@patch("eye_mouse.camera.capture.cv2.VideoCapture")
def test_read_returns_frame(mock_video_capture):
    expected_frame = np.ones((4, 4, 3), dtype=np.uint8)
    mock_video_capture.return_value = _mock_cv2_capture(read_ok=True, frame=expected_frame)

    with WebcamCapture() as cam:
        frame = cam.read()

    assert np.array_equal(frame, expected_frame)


@patch("eye_mouse.camera.capture.cv2.VideoCapture")
def test_read_raises_on_failed_grab(mock_video_capture):
    mock_video_capture.return_value = _mock_cv2_capture(read_ok=False)

    with WebcamCapture() as cam, pytest.raises(CameraError):
        cam.read()


def test_read_before_open_raises():
    cam = WebcamCapture()
    with pytest.raises(CameraError):
        cam.read()


@patch("eye_mouse.camera.capture.cv2.VideoCapture")
def test_context_manager_releases_on_exit(mock_video_capture):
    mock_cap = _mock_cv2_capture(is_opened=True)
    mock_video_capture.return_value = mock_cap

    with WebcamCapture() as cam:
        assert cam.is_opened is True

    mock_cap.release.assert_called_once()
