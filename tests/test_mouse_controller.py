from unittest.mock import MagicMock

from eye_mouse.control.mouse_controller import MouseController
from eye_mouse.control.screen import VirtualScreenBounds


def _controller_with_fake_backend(bounds=None):
    backend = MagicMock()
    bounds = bounds or VirtualScreenBounds(0, 0, 1920, 1080)
    return MouseController(backend=backend, screen_bounds=bounds), backend


def test_enables_failsafe_on_backend():
    _, backend = _controller_with_fake_backend()
    assert backend.FAILSAFE is True


def test_disables_pause_on_backend():
    # pyautogui's default PAUSE (0.1s after every call) caps the whole
    # control loop's frame rate since move_to() runs every frame.
    _, backend = _controller_with_fake_backend()
    assert backend.PAUSE == 0.0


def test_move_to_within_bounds_passes_through():
    controller, backend = _controller_with_fake_backend()
    controller.move_to(500, 300)
    backend.moveTo.assert_called_once_with(500, 300, duration=0.0)


def test_move_to_clamps_to_screen_bounds():
    controller, backend = _controller_with_fake_backend()
    controller.move_to(-50, 5000)
    backend.moveTo.assert_called_once_with(0, 1079, duration=0.0)


def test_move_to_clamps_within_a_multi_monitor_bounds_with_negative_origin():
    controller, backend = _controller_with_fake_backend(
        VirtualScreenBounds(x=-1920, y=0, width=3840, height=1080)
    )

    controller.move_to(-5000, 300)  # past the left edge of the left monitor
    backend.moveTo.assert_called_once_with(-1920, 300, duration=0.0)


def test_move_to_reaches_a_secondary_monitor_to_the_left():
    controller, backend = _controller_with_fake_backend(
        VirtualScreenBounds(x=-1920, y=0, width=3840, height=1080)
    )

    controller.move_to(-960, 300)  # middle of the secondary monitor
    backend.moveTo.assert_called_once_with(-960, 300, duration=0.0)


def test_default_screen_bounds_are_resolved_when_not_given():
    backend = MagicMock()
    backend.size.return_value = (1920, 1080)

    controller = MouseController(backend=backend)

    assert controller.screen_bounds.width > 0
    assert controller.screen_bounds.height > 0


def test_left_click_delegates_to_backend():
    controller, backend = _controller_with_fake_backend()
    controller.left_click()
    backend.click.assert_called_once_with(button="left")


def test_right_click_delegates_to_backend():
    controller, backend = _controller_with_fake_backend()
    controller.right_click()
    backend.click.assert_called_once_with(button="right")


def test_scroll_delegates_to_backend():
    controller, backend = _controller_with_fake_backend()
    controller.scroll(10)
    backend.scroll.assert_called_once_with(10)
