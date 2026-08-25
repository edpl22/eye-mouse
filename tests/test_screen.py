from unittest.mock import MagicMock

from eye_mouse.control.screen import (
    SM_CXVIRTUALSCREEN,
    SM_CYVIRTUALSCREEN,
    SM_XVIRTUALSCREEN,
    SM_YVIRTUALSCREEN,
    VirtualScreenBounds,
    get_virtual_screen_bounds,
)


def test_non_windows_falls_back_to_backend_primary_monitor():
    backend = MagicMock()
    backend.size.return_value = (1920, 1080)

    bounds = get_virtual_screen_bounds(backend=backend, is_windows=False)

    assert bounds == VirtualScreenBounds(x=0, y=0, width=1920, height=1080)


def test_windows_uses_system_metrics_for_full_virtual_desktop():
    metrics = {
        SM_XVIRTUALSCREEN: -1920,
        SM_YVIRTUALSCREEN: 0,
        SM_CXVIRTUALSCREEN: 3840,
        SM_CYVIRTUALSCREEN: 1080,
    }

    bounds = get_virtual_screen_bounds(
        is_windows=True, get_system_metrics=lambda index: metrics[index]
    )

    assert bounds == VirtualScreenBounds(x=-1920, y=0, width=3840, height=1080)


def test_windows_bounds_can_have_negative_origin_for_a_left_monitor():
    metrics = {
        SM_XVIRTUALSCREEN: -2560,
        SM_YVIRTUALSCREEN: -200,
        SM_CXVIRTUALSCREEN: 5120,
        SM_CYVIRTUALSCREEN: 1440,
    }

    bounds = get_virtual_screen_bounds(
        is_windows=True, get_system_metrics=lambda index: metrics[index]
    )

    assert bounds.x < 0
    assert bounds.y < 0
