from types import SimpleNamespace

from eye_mouse.vision.hand_gesture import HandGestureRecognizer


def test_to_result_returns_top_gesture():
    result = SimpleNamespace(
        gestures=[[SimpleNamespace(category_name="Thumb_Up", score=0.77)]]
    )
    parsed = HandGestureRecognizer._to_result(result)
    assert parsed.category_name == "Thumb_Up"
    assert parsed.score == 0.77


def test_to_result_returns_none_when_no_hand():
    result = SimpleNamespace(gestures=[])
    assert HandGestureRecognizer._to_result(result) is None


def test_to_result_returns_none_when_hand_has_no_gestures():
    result = SimpleNamespace(gestures=[[]])
    assert HandGestureRecognizer._to_result(result) is None
