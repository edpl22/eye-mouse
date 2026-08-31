import pytest

from eye_mouse.control.screen import VirtualScreenBounds
from eye_mouse.gestures.gaze_edge import GazeEdgeScrollDetector

BOUNDS = VirtualScreenBounds(x=0, y=0, width=1920, height=1080)


def test_center_triggers_nothing():
    detector = GazeEdgeScrollDetector(BOUNDS, margin_fraction=0.1)
    event = detector.update(540)
    assert (event.up, event.down) == (False, False)


def test_near_top_edge_triggers_up():
    detector = GazeEdgeScrollDetector(BOUNDS, margin_fraction=0.1)
    event = detector.update(50)
    assert (event.up, event.down) == (True, False)


def test_near_bottom_edge_triggers_down():
    detector = GazeEdgeScrollDetector(BOUNDS, margin_fraction=0.1)
    event = detector.update(1050)
    assert (event.up, event.down) == (False, True)


def test_exactly_at_margin_boundary_triggers():
    detector = GazeEdgeScrollDetector(BOUNDS, margin_fraction=0.1)
    event = detector.update(108)  # 10% of 1080
    assert event.up is True


def test_is_level_triggered_not_debounced():
    detector = GazeEdgeScrollDetector(BOUNDS, margin_fraction=0.1)
    first = detector.update(20)
    second = detector.update(20)
    assert first.up is True
    assert second.up is True


def test_respects_a_nonzero_screen_origin():
    bounds = VirtualScreenBounds(x=-1920, y=100, width=3840, height=1080)
    detector = GazeEdgeScrollDetector(bounds, margin_fraction=0.1)
    assert detector.update(100 + 50).up is True  # near top of this bounds' y range
    assert detector.update(100 + 1080 - 50).down is True  # near bottom


@pytest.mark.parametrize("margin", [0.0, 0.5, 0.6, -0.1])
def test_rejects_invalid_margin_fraction(margin):
    with pytest.raises(ValueError):
        GazeEdgeScrollDetector(BOUNDS, margin_fraction=margin)
