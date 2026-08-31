import pytest

from eye_mouse.gestures.hand import HandGestureScrollDetector


def test_no_hand_triggers_nothing():
    detector = HandGestureScrollDetector(min_score=0.6)
    event = detector.update(None, 0.0)
    assert (event.thumbs_up, event.thumbs_down) == (False, False)


def test_confident_thumbs_up_triggers_up():
    detector = HandGestureScrollDetector(min_score=0.6)
    event = detector.update("Thumb_Up", 0.75)
    assert (event.thumbs_up, event.thumbs_down) == (True, False)


def test_confident_thumbs_down_triggers_down():
    detector = HandGestureScrollDetector(min_score=0.6)
    event = detector.update("Thumb_Down", 0.75)
    assert (event.thumbs_up, event.thumbs_down) == (False, True)


def test_low_confidence_gesture_triggers_nothing():
    detector = HandGestureScrollDetector(min_score=0.6)
    event = detector.update("Thumb_Up", 0.4)
    assert (event.thumbs_up, event.thumbs_down) == (False, False)


def test_other_gestures_trigger_nothing():
    detector = HandGestureScrollDetector(min_score=0.6)
    event = detector.update("Open_Palm", 0.9)
    assert (event.thumbs_up, event.thumbs_down) == (False, False)


def test_is_level_triggered_not_debounced():
    detector = HandGestureScrollDetector(min_score=0.6)
    first = detector.update("Thumb_Up", 0.8)
    second = detector.update("Thumb_Up", 0.8)
    assert first.thumbs_up is True
    assert second.thumbs_up is True


@pytest.mark.parametrize("score", [0.0, -0.1, 1.1])
def test_rejects_invalid_min_score(score):
    with pytest.raises(ValueError):
        HandGestureScrollDetector(min_score=score)
