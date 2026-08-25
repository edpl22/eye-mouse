"""Blink detection from MediaPipe's eyeBlink blendshape scores.

Requires FaceLandmarker to be created with ``output_blendshapes=True``
(the default) so ``FaceLandmarkResult.blendshapes`` contains
``eyeBlinkLeft``/``eyeBlinkRight`` scores in [0, 1], higher meaning more
closed.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BlinkEvent:
    """Edge-triggered blink flags: True only on the frame each blink starts."""

    left: bool
    right: bool
    both: bool


class _EyeBlinkTracker:
    """Debounces one eye's blink score into an edge-triggered close event."""

    def __init__(self, threshold: float, consecutive_frames: int):
        self._threshold = threshold
        self._consecutive_frames = consecutive_frames
        self._streak = 0
        self._active = False

    def update(self, score: float) -> bool:
        closed = score >= self._threshold
        self._streak = self._streak + 1 if closed else 0

        if not closed:
            self._active = False
            return False
        if self._streak >= self._consecutive_frames and not self._active:
            self._active = True
            return True
        return False


class BlinkDetector:
    """Tracks both eyes and reports a debounced blink event per update.

    A blink is reported once its eye's score has stayed at or above
    ``threshold`` for ``consecutive_frames`` consecutive updates, and only
    on the frame that streak is first reached — not on every frame the eye
    stays closed.
    """

    def __init__(self, threshold: float = 0.5, consecutive_frames: int = 2):
        self._left = _EyeBlinkTracker(threshold, consecutive_frames)
        self._right = _EyeBlinkTracker(threshold, consecutive_frames)

    def update(self, blendshapes: dict) -> BlinkEvent:
        left = self._left.update(blendshapes.get("eyeBlinkLeft", 0.0))
        right = self._right.update(blendshapes.get("eyeBlinkRight", 0.0))
        return BlinkEvent(left=left, right=right, both=left and right)
