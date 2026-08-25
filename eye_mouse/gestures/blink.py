"""Blink detection from MediaPipe's eyeBlink blendshape scores.

Requires FaceLandmarker to be created with ``output_blendshapes=True``
(the default) so ``FaceLandmarkResult.blendshapes`` contains
``eyeBlinkLeft``/``eyeBlinkRight`` scores in [0, 1], higher meaning more
closed.
"""

from __future__ import annotations

from dataclasses import dataclass

from eye_mouse.gestures._debounce import ThresholdEdgeTrigger


@dataclass
class BlinkEvent:
    """Edge-triggered blink flags: True only on the frame each blink starts."""

    left: bool
    right: bool
    both: bool


class BlinkDetector:
    """Tracks both eyes and reports a debounced blink event per update.

    A blink is reported once its eye's score has stayed at or above
    ``threshold`` for ``consecutive_frames`` consecutive updates, and only
    on the frame that streak is first reached — not on every frame the eye
    stays closed.
    """

    def __init__(self, threshold: float = 0.5, consecutive_frames: int = 2):
        self._left = ThresholdEdgeTrigger(threshold, consecutive_frames)
        self._right = ThresholdEdgeTrigger(threshold, consecutive_frames)

    def update(self, blendshapes: dict) -> BlinkEvent:
        left = self._left.update(blendshapes.get("eyeBlinkLeft", 0.0))
        right = self._right.update(blendshapes.get("eyeBlinkRight", 0.0))
        return BlinkEvent(left=left, right=right, both=left and right)
