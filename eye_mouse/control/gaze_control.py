"""Combines a fitted gaze calibration with smoothing into cursor targets."""

from __future__ import annotations

from eye_mouse.calibration.calibrate import CalibrationError, GazeCalibrator
from eye_mouse.control.smoothing import ExponentialSmoother
from eye_mouse.vision.gaze import GazePoint
from eye_mouse.vision.head_pose import HeadPose


class GazeCursorMapper:
    """Turns a raw gaze reading into a smoothed on-screen cursor target."""

    def __init__(self, calibrator: GazeCalibrator, smoother: ExponentialSmoother | None = None):
        if not calibrator.is_fitted:
            raise CalibrationError("calibrator must be fit before it can drive the cursor")
        self._calibrator = calibrator
        self._smoother = smoother or ExponentialSmoother()

    def update(self, gaze: GazePoint, head_pose: HeadPose) -> tuple[float, float]:
        screen_point = self._calibrator.predict(gaze, head_pose)
        return self._smoother.update(screen_point)
