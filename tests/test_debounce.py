from eye_mouse.gestures._debounce import ThresholdEdgeTrigger


def test_below_threshold_never_fires():
    trigger = ThresholdEdgeTrigger(threshold=0.5, consecutive_frames=2)
    for _ in range(5):
        assert trigger.update(0.49) is False


def test_fires_once_streak_reaches_consecutive_frames():
    trigger = ThresholdEdgeTrigger(threshold=0.5, consecutive_frames=2)
    assert trigger.update(0.9) is False
    assert trigger.update(0.9) is True


def test_stays_false_while_sustained_above_threshold():
    trigger = ThresholdEdgeTrigger(threshold=0.5, consecutive_frames=2)
    trigger.update(0.9)
    trigger.update(0.9)
    assert trigger.update(0.9) is False
    assert trigger.update(0.9) is False


def test_fires_again_after_dropping_and_rising():
    trigger = ThresholdEdgeTrigger(threshold=0.5, consecutive_frames=2)
    trigger.update(0.9)
    trigger.update(0.9)  # first fire
    trigger.update(0.1)  # drop below threshold
    trigger.update(0.9)
    assert trigger.update(0.9) is True


def test_broken_streak_resets_count():
    trigger = ThresholdEdgeTrigger(threshold=0.5, consecutive_frames=3)
    trigger.update(0.9)
    trigger.update(0.1)  # breaks the streak
    trigger.update(0.9)
    assert trigger.update(0.9) is False  # only 2 consecutive since the break


def test_consecutive_frames_of_one_fires_immediately():
    trigger = ThresholdEdgeTrigger(threshold=0.5, consecutive_frames=1)
    assert trigger.update(0.9) is True
