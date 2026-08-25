"""Fires user-configured actions for named gesture events.

Gesture detectors (blink, eyebrow, head-tilt) report named boolean events
(e.g. "blink_both", "head_tilt_up") rather than calling a mouse action
directly. Which action each event triggers is decided by
``Config.gestures.bindings``, so different users can map different physical
gestures to the same action (e.g. blink vs. a head nod for a left click)
without changing the control loop.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from eye_mouse.control.mouse_controller import MouseController

Action = Callable[[], None]

NO_ACTION = "none"

# Scroll units passed to pyautogui per triggering frame; arbitrary but small
# so continuous scrolling (the event fires every frame while held) doesn't
# fly past content.
SCROLL_STEP = 3

# Actions the cross-frame cooldown applies to (see GestureDispatcher). Scroll
# is deliberately excluded: it's meant to fire every frame while a gesture is
# held, and letting it participate would let continuous scrolling starve out
# every other action for as long as it's held.
DEFAULT_COOLDOWN_ACTIONS: frozenset[str] = frozenset({"left_click", "right_click"})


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
    Put whichever gesture should win ties first in ``Config.gestures.bindings``.

    ``cooldown_seconds`` extends that across frames too: once a
    ``cooldown_actions`` action fires, no other ``cooldown_actions`` action
    can fire again until that much time has passed — covering a blink and a
    correlated eyebrow raise landing on adjacent frames instead of the exact
    same one. Actions outside ``cooldown_actions`` (scroll, by default) are
    unaffected either way.
    """

    def __init__(
        self,
        bindings: dict[str, str],
        actions: dict[str, Action],
        cooldown_seconds: float = 0.0,
        cooldown_actions: frozenset[str] = DEFAULT_COOLDOWN_ACTIONS,
        clock: Callable[[], float] = time.monotonic,
    ):
        unknown = {name for name in bindings.values() if name != NO_ACTION} - actions.keys()
        if unknown:
            raise ValueError(f"Unknown action(s) in gesture bindings: {sorted(unknown)}")
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be >= 0")
        self._bindings = bindings
        self._actions = actions
        self._cooldown_seconds = cooldown_seconds
        self._cooldown_actions = cooldown_actions
        self._clock = clock
        self._last_cooldown_action_at: float | None = None

    def dispatch(self, events: dict[str, bool]) -> str | None:
        """Fire the highest-priority eligible true event's action; return its name."""
        now = self._clock()
        for gesture_name, action_name in self._bindings.items():
            if action_name == NO_ACTION or not events.get(gesture_name):
                continue
            in_cooldown_group = action_name in self._cooldown_actions
            if (
                in_cooldown_group
                and self._last_cooldown_action_at is not None
                and now - self._last_cooldown_action_at < self._cooldown_seconds
            ):
                continue
            self._actions[action_name]()
            if in_cooldown_group:
                self._last_cooldown_action_at = now
            return action_name
        return None
