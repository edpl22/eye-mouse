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
