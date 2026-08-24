"""Signal smoothing for noisy gaze/cursor coordinates."""

from __future__ import annotations


class ExponentialSmoother:
    """Exponential moving average smoother for 2D points.

    ``alpha`` in (0, 1]. Lower values produce smoother but laggier motion;
    1.0 disables smoothing entirely.
    """

    def __init__(self, alpha: float = 0.35):
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0, 1]")
        self._alpha = alpha
        self._state: tuple[float, float] | None = None

    def reset(self) -> None:
        self._state = None

    def update(self, point: tuple[float, float]) -> tuple[float, float]:
        x, y = point
        if self._state is None:
            self._state = (x, y)
            return self._state
        prev_x, prev_y = self._state
        smoothed = (
            self._alpha * x + (1 - self._alpha) * prev_x,
            self._alpha * y + (1 - self._alpha) * prev_y,
        )
        self._state = smoothed
        return smoothed
