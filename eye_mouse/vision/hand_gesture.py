"""Wrapper around MediaPipe's GestureRecognizer task for canned hand gestures.

Uses the Tasks API, requiring a downloaded model bundle (see
scripts/download_models.py). Recognizes MediaPipe's built-in gesture set
(Thumb_Up, Thumb_Down, Open_Palm, Closed_Fist, Pointing_Up, Victory,
ILoveYou, None) with no custom training needed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from mediapipe import Image, ImageFormat
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
    VisionTaskRunningMode,
)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "gesture_recognizer.task"


class HandGestureResult:
    """The top-ranked recognized gesture for one hand."""

    __slots__ = ("category_name", "score")

    def __init__(self, category_name: str, score: float):
        self.category_name = category_name
        self.score = score


class HandGestureRecognizer:
    """Recognizes canned hand gestures in video frames using MediaPipe."""

    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH, num_hands: int = 1):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe model not found at {model_path}. "
                "Run `python scripts/download_models.py` first."
            )
        options = mp_vision.GestureRecognizerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=VisionTaskRunningMode.VIDEO,
            num_hands=num_hands,
        )
        self._recognizer = mp_vision.GestureRecognizer.create_from_options(options)

    def recognize(self, frame_bgr: np.ndarray, timestamp_ms: int) -> HandGestureResult | None:
        """Run recognition on a single BGR frame; None if no hand/gesture found."""
        rgb = frame_bgr[:, :, ::-1]
        mp_image = Image(image_format=ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._recognizer.recognize_for_video(mp_image, timestamp_ms)
        return self._to_result(result)

    @staticmethod
    def _to_result(result) -> HandGestureResult | None:
        if not result.gestures or not result.gestures[0]:
            return None
        top = result.gestures[0][0]
        return HandGestureResult(top.category_name, top.score)

    def close(self) -> None:
        self._recognizer.close()

    def __enter__(self) -> HandGestureRecognizer:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
