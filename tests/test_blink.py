from eye_mouse.gestures.blink import BlinkDetector


def _scores(left=0.0, right=0.0):
    return {"eyeBlinkLeft": left, "eyeBlinkRight": right}


def test_no_blink_when_eyes_open():
    detector = BlinkDetector(threshold=0.5, consecutive_frames=2)
    event = detector.update(_scores(left=0.1, right=0.1))
    assert (event.left, event.right, event.both) == (False, False, False)


def test_single_frame_above_threshold_does_not_trigger_with_debounce():
    detector = BlinkDetector(threshold=0.5, consecutive_frames=2)
    event = detector.update(_scores(left=0.9, right=0.9))
    assert event.left is False
    assert event.right is False


def test_blink_triggers_once_streak_reaches_consecutive_frames():
    detector = BlinkDetector(threshold=0.5, consecutive_frames=2)
    detector.update(_scores(left=0.9, right=0.9))  # streak 1
    event = detector.update(_scores(left=0.9, right=0.9))  # streak 2: trigger
    assert (event.left, event.right, event.both) == (True, True, True)


def test_sustained_closed_eye_triggers_only_once_until_reopened():
    detector = BlinkDetector(threshold=0.5, consecutive_frames=2)
    detector.update(_scores(left=0.9))
    first = detector.update(_scores(left=0.9))
    still_closed = detector.update(_scores(left=0.9))
    assert first.left is True
    assert still_closed.left is False


def test_reopening_and_reclosing_triggers_a_second_blink():
    detector = BlinkDetector(threshold=0.5, consecutive_frames=2)
    detector.update(_scores(left=0.9))
    detector.update(_scores(left=0.9))  # first blink triggers here
    detector.update(_scores(left=0.0))  # eye reopens
    detector.update(_scores(left=0.9))
    second = detector.update(_scores(left=0.9))
    assert second.left is True


def test_score_below_threshold_never_triggers():
    detector = BlinkDetector(threshold=0.5, consecutive_frames=2)
    for _ in range(5):
        event = detector.update(_scores(left=0.49, right=0.49))
    assert (event.left, event.right) == (False, False)


def test_eyes_are_independent():
    detector = BlinkDetector(threshold=0.5, consecutive_frames=1)
    event = detector.update(_scores(left=0.9, right=0.1))
    assert event.left is True
    assert event.right is False
    assert event.both is False


def test_missing_blendshape_keys_treated_as_open():
    detector = BlinkDetector(threshold=0.5, consecutive_frames=1)
    event = detector.update({})
    assert (event.left, event.right, event.both) == (False, False, False)
