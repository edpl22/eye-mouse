"""Mouse control backed by pyautogui, with a fail-safe and screen clamping."""

from __future__ import annotations

import pyautogui


class MouseController:
    """Moves and clicks the system mouse.

    The pyautogui corner fail-safe is left enabled: dragging the physical
    mouse to a screen corner raises ``pyautogui.FailSafeException`` and
    aborts programmatic control, which is the emergency stop for this app.
    """

    def __init__(self, backend=pyautogui):
        self._backend = backend
        self._backend.FAILSAFE = True

    @property
    def screen_size(self) -> tuple[int, int]:
        return tuple(self._backend.size())

    def _clamp(self, x: float, y: float) -> tuple[int, int]:
        width, height = self.screen_size
        return (
            int(max(0, min(width - 1, x))),
            int(max(0, min(height - 1, y))),
        )

    def move_to(self, x: float, y: float, duration: float = 0.0) -> None:
        clamped_x, clamped_y = self._clamp(x, y)
        self._backend.moveTo(clamped_x, clamped_y, duration=duration)

    def left_click(self) -> None:
        self._backend.click(button="left")

    def right_click(self) -> None:
        self._backend.click(button="right")

    def scroll(self, amount: int) -> None:
        self._backend.scroll(amount)
