"""Application configuration, loadable from and savable to a JSON file."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_CONFIG_PATH = Path.home() / ".eye_mouse" / "config.json"


@dataclass
class CameraConfig:
    device_index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30


@dataclass
class SmoothingConfig:
    # Exponential smoothing factor in (0, 1]; lower = smoother but laggier.
    alpha: float = 0.35


@dataclass
class GestureConfig:
    # MediaPipe eyeBlinkLeft/Right blendshape score; higher means more closed.
    blink_score_threshold: float = 0.5
    blink_consecutive_frames: int = 2
    eyebrow_raise_threshold: float = 0.35
    eyebrow_consecutive_frames: int = 3
    # Head pitch (degrees) past which head_tilt_up/down events fire. This is
    # an absolute threshold against raw pitch, not relative to the user's
    # resting head position — live-tested and found to misfire continuously
    # for a resting pitch that happens to sit past the threshold (camera
    # angle/height dependent), so head_tilt_* isn't in the default bindings
    # below yet. Needs a per-session neutral-baseline offset before it's
    # reliable enough to enable by default; see README Roadmap.
    head_tilt_pitch_threshold: float = 15.0
    # Fraction of screen height/width treated as the "edge zone" for
    # gaze_scroll_up/down — looking within this fraction of the top/bottom
    # edge fires the event. Doesn't depend on head pose at all, so it isn't
    # affected by the natural head movement gaze-controlled use already
    # involves, unlike head-tilt above.
    gaze_scroll_margin_fraction: float = 0.1
    # Confidence score (MediaPipe's canned Gesture Recognizer) required for
    # thumbs_up/thumbs_down events to fire. Live-tested around 0.75-0.77 for
    # a genuine thumbs up, well above this default.
    hand_gesture_min_score: float = 0.6
    # Run hand gesture recognition every Nth frame rather than every frame.
    # Live-tested: running MediaPipe's face and hand pipelines together
    # every frame dropped the control loop from ~29fps (face-only baseline)
    # to ~5fps, noticeably laggier cursor movement. A held gesture (thumbs
    # up/down is meant to be held, not flicked) doesn't need per-frame
    # precision — checking every 8th frame recovered ~29fps in testing
    # while still catching a gesture held for any meaningful duration.
    hand_gesture_frame_interval: int = 8
    # Minimum time between two click actions firing, even from different
    # gestures — a blink and a correlated eyebrow raise landing on adjacent
    # frames shouldn't fire both a left and a right click. Does not affect
    # scroll. See eye_mouse.gestures.dispatch.GestureDispatcher.
    click_cooldown_seconds: float = 0.15
    # Maps a gesture event name (e.g. "blink_both") to an action name
    # (e.g. "left_click"); see eye_mouse.gestures.dispatch. Different users
    # want different physical gestures for the same action, so this is
    # user-editable rather than fixed in code. thumbs_up/thumbs_down (hand
    # gestures) rather than head-tilt or gaze-edge are the default scroll
    # trigger: holding up a thumb is deliberate enough to be very unlikely
    # to fire by accident, unlike the other two (see README Limitations).
    bindings: dict[str, str] = field(
        default_factory=lambda: {
            "blink_both": "left_click",
            "eyebrow_raise": "right_click",
            "thumbs_up": "scroll_up",
            "thumbs_down": "scroll_down",
        }
    )


DEFAULT_PROFILE = "default"


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    gestures: GestureConfig = field(default_factory=GestureConfig)
    # Directory holding one saved GazeCalibrator JSON file per profile, so
    # multiple people sharing a machine can each keep their own calibration
    # (eye geometry varies enough per person that one calibration doesn't
    # generalize) instead of overwriting a single shared file.
    calibration_dir: str = str(Path.home() / ".eye_mouse" / "calibrations")

    def calibration_path(self, profile: str = DEFAULT_PROFILE) -> Path:
        """Path to a named profile's saved calibration file."""
        return Path(self.calibration_dir) / f"{profile}.json"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Config:
        return cls(
            camera=CameraConfig(**data.get("camera", {})),
            smoothing=SmoothingConfig(**data.get("smoothing", {})),
            gestures=GestureConfig(**data.get("gestures", {})),
            calibration_dir=data.get("calibration_dir", cls().calibration_dir),
        )

    @classmethod
    def load(cls, path: Path | str = DEFAULT_CONFIG_PATH) -> Config:
        path = Path(path)
        if not path.exists():
            return cls()
        with path.open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def save(self, path: Path | str = DEFAULT_CONFIG_PATH) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
