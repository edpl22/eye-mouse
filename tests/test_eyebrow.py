from eye_mouse.gestures.eyebrow import EyebrowRaiseDetector


def _scores(inner=0.0, outer_left=0.0, outer_right=0.0):
    return {
        "browInnerUp": inner,
        "browOuterUpLeft": outer_left,
        "browOuterUpRight": outer_right,
    }


def test_no_raise_when_brows_relaxed():
    detector = EyebrowRaiseDetector(threshold=0.35, consecutive_frames=2)
    assert detector.update(_scores()) is False


def test_raise_triggers_once_streak_reaches_consecutive_frames():
    detector = EyebrowRaiseDetector(threshold=0.35, consecutive_frames=2)
    scores = _scores(inner=0.9, outer_left=0.9, outer_right=0.9)
    assert detector.update(scores) is False
    assert detector.update(scores) is True


def test_sustained_raise_triggers_only_once_until_relaxed():
    detector = EyebrowRaiseDetector(threshold=0.35, consecutive_frames=1)
    scores = _scores(inner=0.9, outer_left=0.9, outer_right=0.9)
    assert detector.update(scores) is True
    assert detector.update(scores) is False


def test_averages_across_the_three_brow_regions():
    detector = EyebrowRaiseDetector(threshold=0.35, consecutive_frames=1)
    # Average of (1.0, 0.1, 0.1) = 0.4, above the 0.35 threshold.
    assert detector.update(_scores(inner=1.0, outer_left=0.1, outer_right=0.1)) is True


def test_missing_blendshape_keys_treated_as_zero():
    detector = EyebrowRaiseDetector(threshold=0.35, consecutive_frames=1)
    assert detector.update({}) is False
