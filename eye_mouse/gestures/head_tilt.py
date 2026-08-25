"""Head-tilt scroll gestures from head pose pitch.

Unlike blink/eyebrow, these are level-triggered rather than debounced: the
event stays True every frame the head remains tilted past the threshold,
so the bound scroll action fires every frame too — giving continuous
scrolling that starts and stops with the tilt, not a one-shot click.

Requires a HeadPose from eye_mouse.vision.head_pose, whose pitch sign
convention (which direction is positive) has not yet been validated
against a live face — see the README Limitations before enabling this.
"""

from __future__ import annotations

from dataclasses import dataclass

from eye_mouse.vision.head_pose import HeadPose


@dataclass
class HeadTiltEvent:
    up: bool
    down: bool


class HeadTiltScrollDetector:
    """Reports whether head pitch currently exceeds a tilt threshold."""

    def __init__(self, pitch_threshold: float = 15.0):
        if pitch_threshold <= 0:
            raise ValueError("pitch_threshold must be positive")
        self._pitch_threshold = pitch_threshold

    def update(self, pose: HeadPose) -> HeadTiltEvent:
        return HeadTiltEvent(
            up=pose.pitch >= self._pitch_threshold,
            down=pose.pitch <= -self._pitch_threshold,
        )
