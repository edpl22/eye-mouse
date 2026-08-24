"""Thin, testable wrapper around cv2.VideoCapture."""

from __future__ import annotations

import cv2
import numpy as np

from eye_mouse.config import CameraConfig


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened or read from."""


class WebcamCapture:
    """Opens a webcam and yields BGR frames.

    Wraps cv2.VideoCapture behind a small interface so it can be mocked
    in tests without touching real hardware.
    """

    def __init__(self, config: CameraConfig | None = None, backend: int | None = None):
        self._config = config or CameraConfig()
        self._backend = backend if backend is not None else cv2.CAP_ANY
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> WebcamCapture:
        self._cap = cv2.VideoCapture(self._config.device_index, self._backend)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.height)
        self._cap.set(cv2.CAP_PROP_FPS, self._config.fps)
        if not self._cap.isOpened():
            raise CameraError(
                f"Could not open camera at device index {self._config.device_index}"
            )
        return self

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def read(self) -> np.ndarray:
        if not self.is_opened:
            raise CameraError("Camera is not open; call open() first")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise CameraError("Failed to read frame from camera")
        return frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> WebcamCapture:
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
