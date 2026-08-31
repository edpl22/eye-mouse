"""Scroll gestures from gaze position near the top/bottom screen edge.

Unlike head-tilt (eye_mouse.gestures.head_tilt), this doesn't use head
pose at all — it reuses the gaze-to-screen prediction already computed
for cursor control, checking how close it is to the top/bottom edge of
the screen. This sidesteps head-tilt's core problem: normal head
movement during ordinary gaze-controlled use (encouraged during
calibration, since it helps head-pose compensation) can accidentally
cross a head-pitch threshold. Looking near a screen edge is a more
deliberate, self-contained signal — it's about where the cursor already
is, not a separate sensor prone to firing during unrelated movement.

Level-triggered like head-tilt: the event stays True every frame the
predicted position is within the edge margin, so the bound action fires
every frame too, giving continuous scrolling that starts and stops with
where you're looking.
"""

from __future__ import annotations

from dataclasses import dataclass

from eye_mouse.control.screen import VirtualScreenBounds


@dataclass
class GazeScrollEvent:
    up: bool
    down: bool


class GazeEdgeScrollDetector:
    """Reports whether a predicted screen position is near the top/bottom edge."""

    def __init__(self, screen_bounds: VirtualScreenBounds, margin_fraction: float = 0.1):
        if not (0.0 < margin_fraction < 0.5):
            raise ValueError("margin_fraction must be in (0, 0.5)")
        self._top = screen_bounds.y
        self._bottom = screen_bounds.y + screen_bounds.height
        self._margin = screen_bounds.height * margin_fraction

    def update(self, screen_y: float) -> GazeScrollEvent:
        return GazeScrollEvent(
            up=screen_y <= self._top + self._margin,
            down=screen_y >= self._bottom - self._margin,
        )
