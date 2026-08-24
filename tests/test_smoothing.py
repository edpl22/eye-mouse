import pytest

from eye_mouse.control.smoothing import ExponentialSmoother


def test_first_update_returns_input_unchanged():
    smoother = ExponentialSmoother(alpha=0.3)
    assert smoother.update((10.0, 20.0)) == (10.0, 20.0)


def test_second_update_moves_toward_new_point():
    smoother = ExponentialSmoother(alpha=0.5)
    smoother.update((0.0, 0.0))
    x, y = smoother.update((10.0, 10.0))
    assert x == pytest.approx(5.0)
    assert y == pytest.approx(5.0)


def test_alpha_one_disables_smoothing():
    smoother = ExponentialSmoother(alpha=1.0)
    smoother.update((0.0, 0.0))
    assert smoother.update((7.0, -3.0)) == (7.0, -3.0)


def test_reset_clears_state():
    smoother = ExponentialSmoother(alpha=0.4)
    smoother.update((5.0, 5.0))
    smoother.reset()
    assert smoother.update((1.0, 1.0)) == (1.0, 1.0)


@pytest.mark.parametrize("bad_alpha", [0.0, -0.1, 1.1])
def test_invalid_alpha_raises(bad_alpha):
    with pytest.raises(ValueError):
        ExponentialSmoother(alpha=bad_alpha)
