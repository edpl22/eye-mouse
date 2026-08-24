from unittest.mock import MagicMock

from eye_mouse.control.mouse_controller import MouseController


def _controller_with_fake_backend(screen_size=(1920, 1080)):
    backend = MagicMock()
    backend.size.return_value = screen_size
    return MouseController(backend=backend), backend


def test_enables_failsafe_on_backend():
    _, backend = _controller_with_fake_backend()
    assert backend.FAILSAFE is True


def test_move_to_within_bounds_passes_through():
    controller, backend = _controller_with_fake_backend((1920, 1080))
    controller.move_to(500, 300)
    backend.moveTo.assert_called_once_with(500, 300, duration=0.0)


def test_move_to_clamps_to_screen_bounds():
    controller, backend = _controller_with_fake_backend((1920, 1080))
    controller.move_to(-50, 5000)
    backend.moveTo.assert_called_once_with(0, 1079, duration=0.0)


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
