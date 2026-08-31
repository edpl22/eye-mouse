import pytest

from eye_mouse.gestures.head_tilt import HeadTiltScrollDetector
from eye_mouse.vision.head_pose import HeadPose


def _pose(pitch):
    return HeadPose(yaw=0.0, pitch=pitch, roll=0.0)


def test_neutral_pitch_triggers_nothing():
    detector = HeadTiltScrollDetector(pitch_threshold=15.0)
    event = detector.update(_pose(0.0))
    assert (event.up, event.down) == (False, False)


def test_negative_pitch_above_threshold_triggers_up():
    # Confirmed live: negative pitch = chin up.
    detector = HeadTiltScrollDetector(pitch_threshold=15.0)
    event = detector.update(_pose(-20.0))
    assert (event.up, event.down) == (True, False)


def test_positive_pitch_above_threshold_triggers_down():
    # Confirmed live: positive pitch = chin down.
    detector = HeadTiltScrollDetector(pitch_threshold=15.0)
    event = detector.update(_pose(20.0))
    assert (event.up, event.down) == (False, True)


def test_is_level_triggered_not_debounced():
    detector = HeadTiltScrollDetector(pitch_threshold=15.0)
    first = detector.update(_pose(20.0))
    second = detector.update(_pose(20.0))
    assert first.down is True
    assert second.down is True


def test_exactly_at_threshold_triggers():
    detector = HeadTiltScrollDetector(pitch_threshold=15.0)
    event = detector.update(_pose(15.0))
    assert event.down is True


def test_rejects_non_positive_threshold():
    with pytest.raises(ValueError):
        HeadTiltScrollDetector(pitch_threshold=0.0)
