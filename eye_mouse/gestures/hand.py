"""Thumbs-up/down scroll gestures from MediaPipe's canned hand gestures.

Level-triggered like head-tilt/gaze-edge scrolling: the event stays True
every frame the recognized gesture is held above the confidence
threshold, so a bound scroll action fires every frame too — continuous
scrolling that starts and stops with the hand gesture, not a one-shot
click. Unlike head-tilt or gaze-edge, holding up a thumb is a deliberate
action essentially impossible to trigger by accident during ordinary use.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class HandGestureEvent:
    thumbs_up: bool
    thumbs_down: bool


class HandGestureScrollDetector:
    """Reports whether the current hand gesture is a confident thumbs up/down."""

    def __init__(self, min_score: float = 0.6):
        if not (0.0 < min_score <= 1.0):
            raise ValueError("min_score must be in (0, 1]")
        self._min_score = min_score

    def update(self, category_name: str | None, score: float) -> HandGestureEvent:
        if category_name is None or score < self._min_score:
            return HandGestureEvent(thumbs_up=False, thumbs_down=False)
        return HandGestureEvent(
            thumbs_up=category_name == "Thumb_Up",
            thumbs_down=category_name == "Thumb_Down",
        )
