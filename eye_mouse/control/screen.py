"""Multi-monitor-aware screen bounds.

MouseController and calibration need the full virtual desktop's bounds —
spanning every connected monitor, potentially with a negative origin for a
monitor placed left of or above the primary one — not just the primary
monitor's resolution that ``pyautogui.size()`` returns.
"""

from __future__ import annotations

import platform
from collections.abc import Callable
from dataclasses import dataclass

import pyautogui

# Windows SM_* GetSystemMetrics indices for the virtual desktop bounding box.
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79


@dataclass
class VirtualScreenBounds:
    """Bounding box, in pixels, of every connected monitor combined."""

    x: int
    y: int
    width: int
    height: int


def _real_get_system_metrics(index: int) -> int:
    import ctypes

    return ctypes.windll.user32.GetSystemMetrics(index)


def get_virtual_screen_bounds(
    backend=pyautogui,
    get_system_metrics: Callable[[int], int] | None = None,
    is_windows: bool | None = None,
) -> VirtualScreenBounds:
    """Full virtual-desktop bounds spanning all monitors.

    On Windows, uses GetSystemMetrics for the true multi-monitor bounding
    box. Elsewhere, falls back to the primary monitor only
    (``backend.size()``, origin (0, 0)) — there's no dependency-free
    cross-platform equivalent here yet.
    """
    if is_windows is None:
        is_windows = platform.system() == "Windows"

    if is_windows:
        metrics = get_system_metrics or _real_get_system_metrics
        return VirtualScreenBounds(
            x=metrics(SM_XVIRTUALSCREEN),
            y=metrics(SM_YVIRTUALSCREEN),
            width=metrics(SM_CXVIRTUALSCREEN),
            height=metrics(SM_CYVIRTUALSCREEN),
        )

    width, height = backend.size()
    return VirtualScreenBounds(x=0, y=0, width=width, height=height)
