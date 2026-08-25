"""Mouse control backed by pyautogui, with a fail-safe and screen clamping."""

from __future__ import annotations

import pyautogui

from eye_mouse.control.screen import VirtualScreenBounds, get_virtual_screen_bounds


class MouseController:
    """Moves and clicks the system mouse.

    Movement is clamped to the full virtual desktop (every connected
    monitor), not just the primary one, so multi-monitor setups work.

    The pyautogui corner fail-safe is left enabled: dragging the physical
    mouse to a screen corner raises ``pyautogui.FailSafeException`` and
    aborts programmatic control, which is the emergency stop for this app.
    """

    def __init__(self, backend=pyautogui, screen_bounds: VirtualScreenBounds | None = None):
        self._backend = backend
        self._backend.FAILSAFE = True
        self._screen_bounds = screen_bounds or get_virtual_screen_bounds(backend)

    @property
    def screen_bounds(self) -> VirtualScreenBounds:
        return self._screen_bounds

    def _clamp(self, x: float, y: float) -> tuple[int, int]:
        b = self._screen_bounds
        return (
            int(max(b.x, min(b.x + b.width - 1, x))),
            int(max(b.y, min(b.y + b.height - 1, y))),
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
