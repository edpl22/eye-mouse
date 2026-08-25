import pytest

from eye_mouse.main import validate_smoothing_alpha


@pytest.mark.parametrize("value", [0.01, 0.35, 1.0])
def test_accepts_values_in_valid_range(value):
    validate_smoothing_alpha(value)  # should not raise


@pytest.mark.parametrize("value", [0.0, -0.5, 1.1, 2.0])
def test_rejects_values_outside_valid_range(value):
    with pytest.raises(ValueError):
        validate_smoothing_alpha(value)
