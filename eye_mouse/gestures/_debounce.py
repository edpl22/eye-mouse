"""Shared edge-trigger debouncing for gesture score thresholds."""

from __future__ import annotations


class ThresholdEdgeTrigger:
    """Turns a per-frame score into a debounced, edge-triggered boolean event.

    Fires True only on the frame the score has stayed at or above
    ``threshold`` for ``consecutive_frames`` consecutive updates; stays
    False on every subsequent frame until the score drops back below
    threshold and rises again.
    """

    def __init__(self, threshold: float, consecutive_frames: int):
        self._threshold = threshold
        self._consecutive_frames = consecutive_frames
        self._streak = 0
        self._active = False

    def update(self, score: float) -> bool:
        above = score >= self._threshold
        self._streak = self._streak + 1 if above else 0

        if not above:
            self._active = False
            return False
        if self._streak >= self._consecutive_frames and not self._active:
            self._active = True
            return True
        return False
