from unittest.mock import MagicMock

import pytest

from eye_mouse.gestures.dispatch import GestureDispatcher, build_action_registry


def test_action_registry_wires_clicks_and_scroll_to_the_mouse():
    mouse = MagicMock()
    actions = build_action_registry(mouse)

    actions["left_click"]()
    actions["right_click"]()
    actions["scroll_up"]()
    actions["scroll_down"]()

    mouse.left_click.assert_called_once()
    mouse.right_click.assert_called_once()
    assert mouse.scroll.call_args_list[0].args[0] > 0
    assert mouse.scroll.call_args_list[1].args[0] < 0


def test_rejects_unknown_action_names():
    with pytest.raises(ValueError):
        GestureDispatcher({"blink_both": "triple_click"}, actions={"left_click": lambda: None})


def test_fires_bound_action_for_true_event():
    calls = []
    actions = {"left_click": lambda: calls.append("left_click")}
    dispatcher = GestureDispatcher({"blink_both": "left_click"}, actions)

    fired = dispatcher.dispatch({"blink_both": True})

    assert calls == ["left_click"]
    assert fired == "left_click"


def test_does_not_fire_for_false_or_missing_event():
    calls = []
    actions = {"left_click": lambda: calls.append("left_click")}
    dispatcher = GestureDispatcher({"blink_both": "left_click"}, actions)

    assert dispatcher.dispatch({"blink_both": False}) is None
    assert dispatcher.dispatch({}) is None
    assert calls == []


def test_none_binding_never_fires():
    actions = {"left_click": lambda: pytest.fail("should not be called")}
    dispatcher = GestureDispatcher({"blink_both": "none"}, actions)

    fired = dispatcher.dispatch({"blink_both": True})

    assert fired is None


def test_different_gestures_can_map_to_the_same_action():
    calls = []
    actions = {"left_click": lambda: calls.append("left_click")}
    dispatcher = GestureDispatcher(
        {"blink_both": "left_click", "head_up": "left_click"}, actions
    )

    dispatcher.dispatch({"head_up": True})

    assert calls == ["left_click"]


def test_only_the_first_true_binding_fires_arbitration():
    calls = []
    actions = {
        "left_click": lambda: calls.append("left_click"),
        "right_click": lambda: calls.append("right_click"),
    }
    dispatcher = GestureDispatcher(
        {"blink_both": "left_click", "eyebrow_raise": "right_click"}, actions
    )

    fired = dispatcher.dispatch({"blink_both": True, "eyebrow_raise": True})

    assert fired == "left_click"
    assert calls == ["left_click"]


def test_binding_order_decides_arbitration_priority():
    calls = []
    actions = {
        "left_click": lambda: calls.append("left_click"),
        "right_click": lambda: calls.append("right_click"),
    }
    # eyebrow_raise listed first this time, so it should win the tie instead.
    dispatcher = GestureDispatcher(
        {"eyebrow_raise": "right_click", "blink_both": "left_click"}, actions
    )

    fired = dispatcher.dispatch({"blink_both": True, "eyebrow_raise": True})

    assert fired == "right_click"
    assert calls == ["right_click"]


def test_lower_priority_event_still_fires_alone():
    calls = []
    actions = {
        "left_click": lambda: calls.append("left_click"),
        "right_click": lambda: calls.append("right_click"),
    }
    dispatcher = GestureDispatcher(
        {"blink_both": "left_click", "eyebrow_raise": "right_click"}, actions
    )

    fired = dispatcher.dispatch({"eyebrow_raise": True})

    assert fired == "right_click"
    assert calls == ["right_click"]


def test_rejects_negative_cooldown():
    with pytest.raises(ValueError):
        GestureDispatcher({}, {}, cooldown_seconds=-0.1)


def _clicker_dispatcher(cooldown_seconds, clock):
    calls = []
    actions = {
        "left_click": lambda: calls.append("left_click"),
        "right_click": lambda: calls.append("right_click"),
    }
    dispatcher = GestureDispatcher(
        {"blink_both": "left_click", "eyebrow_raise": "right_click"},
        actions,
        cooldown_seconds=cooldown_seconds,
        clock=clock,
    )
    return dispatcher, calls


def test_cross_frame_cooldown_blocks_a_different_click_soon_after():
    times = iter([0.0, 0.05])  # 50ms apart, under a 150ms cooldown
    dispatcher, calls = _clicker_dispatcher(0.15, lambda: next(times))

    dispatcher.dispatch({"blink_both": True})
    fired = dispatcher.dispatch({"eyebrow_raise": True})

    assert fired is None
    assert calls == ["left_click"]


def test_cross_frame_cooldown_allows_click_after_it_expires():
    times = iter([0.0, 0.5])  # 500ms apart, past a 150ms cooldown
    dispatcher, calls = _clicker_dispatcher(0.15, lambda: next(times))

    dispatcher.dispatch({"blink_both": True})
    fired = dispatcher.dispatch({"eyebrow_raise": True})

    assert fired == "right_click"
    assert calls == ["left_click", "right_click"]


def test_zero_cooldown_never_blocks():
    times = iter([0.0, 0.0])
    dispatcher, calls = _clicker_dispatcher(0.0, lambda: next(times))

    dispatcher.dispatch({"blink_both": True})
    fired = dispatcher.dispatch({"eyebrow_raise": True})

    assert fired == "right_click"
    assert calls == ["left_click", "right_click"]


def test_cooldown_does_not_apply_to_scroll_actions():
    calls = []
    actions = {"scroll_up": lambda: calls.append("scroll_up")}
    times = iter([0.0, 0.01, 0.02])
    dispatcher = GestureDispatcher(
        {"head_tilt_up": "scroll_up"},
        actions,
        cooldown_seconds=10.0,  # would block clicks for 10s, but scroll is exempt
        clock=lambda: next(times),
    )

    for _ in range(3):
        dispatcher.dispatch({"head_tilt_up": True})

    assert calls == ["scroll_up", "scroll_up", "scroll_up"]


def test_scrolling_does_not_starve_out_a_click():
    calls = []
    actions = {
        "scroll_up": lambda: calls.append("scroll_up"),
        "left_click": lambda: calls.append("left_click"),
    }
    times = iter([0.0, 0.01, 0.02])
    dispatcher = GestureDispatcher(
        {"head_tilt_up": "scroll_up", "blink_both": "left_click"},
        actions,
        cooldown_seconds=10.0,
        clock=lambda: next(times),
    )

    dispatcher.dispatch({"head_tilt_up": True})  # scroll fires, doesn't touch cooldown
    dispatcher.dispatch({"head_tilt_up": True})  # scroll again
    fired = dispatcher.dispatch({"blink_both": True})  # click still fires immediately

    assert fired == "left_click"
    assert calls == ["scroll_up", "scroll_up", "left_click"]
