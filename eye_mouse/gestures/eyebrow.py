"""Eyebrow-raise detection from MediaPipe's brow blendshape scores.

Requires FaceLandmarker to be created with ``output_blendshapes=True``
(the default) so ``FaceLandmarkResult.blendshapes`` contains
``browInnerUp``/``browOuterUpLeft``/``browOuterUpRight`` scores in [0, 1].
"""

from __future__ import annotations

from eye_mouse.gestures._debounce import ThresholdEdgeTrigger

BROW_KEYS = ("browInnerUp", "browOuterUpLeft", "browOuterUpRight")


class EyebrowRaiseDetector:
    """Debounces the combined brow-raise score into an edge-triggered event.

    Averages the brow blendshape scores and reports True once that average
    has stayed at or above ``threshold`` for ``consecutive_frames`` updates,
    only on the frame that streak is first reached.
    """

    def __init__(self, threshold: float = 0.35, consecutive_frames: int = 3):
        self._trigger = ThresholdEdgeTrigger(threshold, consecutive_frames)

    def update(self, blendshapes: dict) -> bool:
        score = sum(blendshapes.get(key, 0.0) for key in BROW_KEYS) / len(BROW_KEYS)
        return self._trigger.update(score)
