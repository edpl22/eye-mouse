"""Maps normalized gaze coordinates and head pose to screen pixel coordinates.

Fits an affine transform (least squares) from gaze plus head yaw/pitch to
a screen point, from samples gathered by asking the user to look at known
screen locations. Including head yaw/pitch as regression inputs lets the
fit absorb whatever gaze-shifting effect head movement has for this
specific user and camera setup, without hand-tuning a compensation
formula or needing to know which direction is "positive" yaw/pitch.

This only works if calibration samples actually vary in head pose — if the
user holds their head still while calibrating, the yaw/pitch coefficients
are underdetermined (least squares picks the minimum-norm, near-zero
solution) and little compensation is learned.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from eye_mouse.vision.gaze import GazePoint
from eye_mouse.vision.head_pose import HeadPose


class CalibrationError(RuntimeError):
    """Raised when calibration is used or fit in an invalid state."""


MIN_SAMPLES = 5


@dataclass
class CalibrationSample:
    gaze_x: float
    gaze_y: float
    head_yaw: float
    head_pitch: float
    screen_x: float
    screen_y: float


class GazeCalibrator:
    def __init__(self):
        self._samples: list[CalibrationSample] = []
        self._transform: np.ndarray | None = None  # shape (2, 5)

    @property
    def num_samples(self) -> int:
        return len(self._samples)

    @property
    def is_fitted(self) -> bool:
        return self._transform is not None

    def add_sample(
        self, gaze: GazePoint, head_pose: HeadPose, screen_point: tuple[float, float]
    ) -> None:
        screen_x, screen_y = screen_point
        self._samples.append(
            CalibrationSample(gaze.x, gaze.y, head_pose.yaw, head_pose.pitch, screen_x, screen_y)
        )

    def fit(self) -> None:
        if len(self._samples) < MIN_SAMPLES:
            raise CalibrationError(
                f"Need at least {MIN_SAMPLES} samples to fit a calibration, "
                f"got {len(self._samples)}"
            )
        design = np.array(
            [[s.gaze_x, s.gaze_y, s.head_yaw, s.head_pitch, 1.0] for s in self._samples]
        )
        target_x = np.array([s.screen_x for s in self._samples])
        target_y = np.array([s.screen_y for s in self._samples])
        coef_x, *_ = np.linalg.lstsq(design, target_x, rcond=None)
        coef_y, *_ = np.linalg.lstsq(design, target_y, rcond=None)
        self._transform = np.vstack([coef_x, coef_y])

    def predict(self, gaze: GazePoint, head_pose: HeadPose) -> tuple[float, float]:
        if self._transform is None:
            raise CalibrationError("Calibration has not been fit yet; call fit() first")
        vec = np.array([gaze.x, gaze.y, head_pose.yaw, head_pose.pitch, 1.0])
        screen = self._transform @ vec
        return float(screen[0]), float(screen[1])

    def to_dict(self) -> dict:
        return {
            "samples": [asdict(s) for s in self._samples],
            "transform": self._transform.tolist() if self._transform is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict) -> GazeCalibrator:
        calibrator = cls()
        calibrator._samples = [CalibrationSample(**s) for s in data.get("samples", [])]
        transform = data.get("transform")
        calibrator._transform = np.array(transform) if transform is not None else None
        return calibrator

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Path | str) -> GazeCalibrator:
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def list_calibrated_profiles(calibration_dir: Path | str) -> list[str]:
    """Names of profiles with a saved calibration file in ``calibration_dir``."""
    directory = Path(calibration_dir)
    if not directory.exists():
        return []
    return sorted(p.stem for p in directory.glob("*.json"))
