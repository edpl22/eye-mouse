"""Fires user-configured actions for named gesture events.

Gesture detectors (blink, eyebrow, head-tilt) report named boolean events
(e.g. "blink_both", "head_tilt_up") rather than calling a mouse action
directly. Which action each event triggers is decided by
``Config.gestures.bindings``, so different users can map different physical
gestures to the same action (e.g. blink vs. a head nod for a left click)
without changing the control loop.
"""

from __future__ import annotations

from collections.abc import Callable

from eye_mouse.control.mouse_controller import MouseController

Action = Callable[[], None]

NO_ACTION = "none"

# Scroll units passed to pyautogui per triggering frame; arbitrary but small
# so continuous scrolling (the event fires every frame while held) doesn't
# fly past content.
SCROLL_STEP = 3


def build_action_registry(mouse: MouseController) -> dict[str, Action]:
    return {
        "left_click": mouse.left_click,
        "right_click": mouse.right_click,
        "scroll_up": lambda: mouse.scroll(SCROLL_STEP),
        "scroll_down": lambda: mouse.scroll(-SCROLL_STEP),
    }


class GestureDispatcher:
    """Fires at most one bound action per dispatch() call — gesture arbitration.

    If more than one bound event is true in the same call (e.g. a blink and
    an eyebrow raise triggering the same frame — anatomically correlated
    facial movements, not independent signals), only the first one in
    ``bindings`` iteration order fires; the rest are skipped for that call.
    This avoids firing conflicting actions (e.g. left_click and right_click)
    from what was really one physical event. Put whichever gesture should
    win ties first in ``Config.gestures.bindings``.
    """

    def __init__(self, bindings: dict[str, str], actions: dict[str, Action]):
        unknown = {name for name in bindings.values() if name != NO_ACTION} - actions.keys()
        if unknown:
            raise ValueError(f"Unknown action(s) in gesture bindings: {sorted(unknown)}")
        self._bindings = bindings
        self._actions = actions

    def dispatch(self, events: dict[str, bool]) -> str | None:
        """Fire the highest-priority true event's action; return its name, or None."""
        for gesture_name, action_name in self._bindings.items():
            if action_name != NO_ACTION and events.get(gesture_name):
                self._actions[action_name]()
                return action_name
        return None
