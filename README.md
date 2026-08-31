# Eye Mouse

Control your mouse using gaze, facial gestures and head pose, tracked through
a regular webcam.

## Features

- Real-time facial landmark detection via MediaPipe's FaceLandmarker.
- Webcam capture wrapped behind a small, testable interface.
- Normalized binocular gaze estimation from iris and eye-corner landmarks.
- 9-point on-screen calibration, fitting a per-user gaze-to-screen mapping
  that also learns to compensate for head movement (see Calibration),
  saved under named profiles so multiple people can share one machine.
- Gaze-controlled cursor movement, using the calibrated mapping with
  exponential smoothing.
- Head pose (yaw/pitch/roll) estimation from MediaPipe's facial
  transformation matrix, with axis assignment and sign conventions
  validated live against real head motion (see Calibration).
- Configurable gesture-driven clicks: blinking both eyes and raising your
  eyebrows are bound to left/right click by default during gaze control.
- Thumbs-up/down scrolling, via MediaPipe's canned hand Gesture
  Recognizer — bound to scroll by default, live-tested to not misfire
  during ordinary gaze-controlled use.
- Head-tilt and gaze-edge scrolling also exist as alternative scroll
  triggers (not bound by default) — see Gestures.
- Multi-monitor cursor movement: clamped to the full virtual desktop
  (every connected monitor, via Windows' `GetSystemMetrics`) rather than
  just the primary display.

The project currently ships the full pipeline from camera capture through
calibrated, head-pose-compensated, gaze-controlled cursor movement with
configurable gesture clicks and scrolling.

## Demo / Screenshots

Not available yet.

## Architecture

```text
eye_mouse/
├── camera/        # Webcam capture (cv2.VideoCapture wrapper)
├── vision/         # Face/hand landmark detection, gaze, and head pose estimation
├── control/        # Mouse control, multi-monitor screen bounds, smoothing
├── gestures/        # Blink/eyebrow/hand/head/gaze-edge detection, gesture dispatch
├── calibration/      # Gaze-to-screen mapping and on-screen calibration workflow
├── config.py        # Loadable/savable app configuration
└── main.py          # Debug entry point
```

## Requirements

- Python 3.10+
- A webcam
- Windows, macOS, or Linux (developed and tested on Windows)

## Installation

```bash
git clone <repository-url>
cd eye-mouse
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # macOS/Linux

pip install -e ".[dev]"
python scripts/download_models.py
```

MediaPipe's face landmark (`models/face_landmarker.task`, ~3.7 MB) and hand
gesture (`models/gesture_recognizer.task`, ~8 MB) models are downloaded
separately rather than committed to the repository.

## Usage

Run the debug pipeline, which opens the webcam and prints detected face
landmarks:

```bash
eye-mouse --show
```

`--show` opens a preview window with the detected nose position drawn on the
frame; press `q` to quit, or `Ctrl+C` in either mode. `--camera-index N`
selects a specific webcam if you have more than one.

## Calibration

```bash
eye-mouse --calibrate
```

Shows 9 points across the screen in turn; look at each one as it appears.
Gaze and head pose (yaw/pitch) are sampled together and averaged per
point, then fit to a per-user affine mapping from gaze + head pose to
screen pixels, saved to `~/.eye_mouse/calibrations/default.json`. Including
head pose lets the fit compensate for whatever gaze-shift your head
movement causes — but only for movement it actually sees: small, natural
head movement while you look at each dot gives it something to learn
from; holding your head rigidly still calibrates gaze only, same as
before.

Head pose's own axis assignment and sign conventions
(`eye_mouse.vision.head_pose`) were determined by recording real nod and
head-turn motion and testing which of the 12 possible Euler angle
conventions actually separated them cleanly — a first hand-rolled
decomposition had pitch and roll mixed together, confirmed live before
being fixed. Confirmed: pitch is positive when the chin is down, negative
when up; yaw is positive turning to the person's own left, negative to
their right.

If multiple people share this machine, give each person their own
calibration profile:

```bash
eye-mouse --calibrate --profile alice
```

See who's already calibrated on this machine:

```bash
eye-mouse --list-profiles
```

Then control the cursor with your gaze (add `--profile alice` to use that
profile instead of the default one):

```bash
eye-mouse --control
```

Requires a calibration to already exist for the profile in use. See Safety
below before running this. While it's running, blinking both eyes
left-clicks (see Gestures). Add `--smoothing-alpha 0.2` (any value in
`(0, 1]`; lower = smoother but laggier) to override
`Config.smoothing.alpha` for that run without editing your config file.

## Gestures

Gesture detectors report named events (e.g. `blink_both`, `eyebrow_raise`);
which action each event triggers is a configurable binding
(`Config.gestures.bindings`, default `{"blink_both": "left_click",
"eyebrow_raise": "right_click", "thumbs_up": "scroll_up", "thumbs_down":
"scroll_down"}`), not fixed in code — different people want different
physical gestures for the same action. Available actions: `left_click`,
`right_click`, `scroll_up`, `scroll_down`, `none`.

At most one action fires per frame (gesture arbitration): if two bound
events are true at once — a blink and an eyebrow raise triggering the
same frame is common, since those facial movements are correlated, not
independent — only the first one listed in `bindings` fires. Order your
bindings dict with whichever gesture should win ties listed first.

Arbitration also extends across frames for clicks:
`Config.gestures.click_cooldown_seconds` (default 0.15s) blocks a
*different* click action from firing too soon after the last one, so a
blink and a slightly-delayed correlated eyebrow raise landing on adjacent
frames still can't fire both a left and a right click. Scrolling is
exempt, so it isn't interrupted by this and doesn't trigger it either.

- Blink: `blink_left` / `blink_right` / `blink_both` events, active during
  `--control`. Detected via MediaPipe's `eyeBlinkLeft`/`eyeBlinkRight`
  blendshape scores, debounced over
  `Config.gestures.blink_consecutive_frames` frames so a single noisy frame
  doesn't fire a click; each event triggers once per closed-eye streak.
- Eyebrow raise: `eyebrow_raise` event. Averages
  `browInnerUp`/`browOuterUpLeft`/`browOuterUpRight`, debounced over
  `Config.gestures.eyebrow_consecutive_frames` frames the same way as
  blink.
- Thumbs up/down: `thumbs_up` / `thumbs_down` events, **bound to scroll by
  default**. Recognized via MediaPipe's canned hand Gesture Recognizer
  (needs `models/gesture_recognizer.task`; no custom training), requiring
  `Config.gestures.hand_gesture_min_score` confidence (live-tested around
  0.75-0.77 for a genuine thumbs up). Like head-tilt, this is
  level-triggered — holding the gesture scrolls continuously. Chosen as
  the default over head-tilt/gaze-edge specifically because holding up a
  thumb is a deliberate action essentially impossible to trigger by
  accident, live-tested to stay silent during ~11s of ordinary gaze-only
  use before firing cleanly on the actual gesture. Running MediaPipe's
  hand pipeline every frame alongside the face pipeline dropped the
  control loop from ~29fps to ~5fps in testing, so it only runs every
  `Config.gestures.hand_gesture_frame_interval` frames (default 8) — a
  held gesture doesn't need per-frame precision.
- Head tilt: `head_tilt_up` / `head_tilt_down` events, True every frame
  head pitch exceeds `Config.gestures.head_tilt_pitch_threshold` in either
  direction (not debounced, so the bound action fires every frame —
  continuous scrolling while tilted). Direction is confirmed (chin
  down → `head_tilt_down`, chin up → `head_tilt_up`), but **not in the
  default bindings** — the threshold compares raw pitch, not pitch
  relative to your resting position, so it can fire continuously at rest
  depending on your camera angle/height; see Limitations.
- Gaze-edge: `gaze_scroll_up` / `gaze_scroll_down` events, True every
  frame the calibrated cursor position predicts within
  `Config.gestures.gaze_scroll_margin_fraction` (default 10%) of the
  top/bottom screen edge. Doesn't depend on head pose, but **not in the
  default bindings** either — live-tested and found to fire for several
  continuous seconds during what was meant to be ordinary use (unclear
  whether the user was genuinely looking near the edge, e.g. at a
  terminal/IDE, or the calibration just wasn't accurate enough there);
  superseded by thumbs up/down as the default for this reason.

## Safety

`--control` takes over your real mouse cursor. `pyautogui`'s corner
fail-safe is enabled: dragging the physical mouse cursor into a screen
corner raises `pyautogui.FailSafeException`, which `eye-mouse` catches to
stop gaze control immediately. `Ctrl+C` also stops it.

## Configuration

`eye_mouse.config.Config` holds camera, smoothing, and gesture settings —
including `gestures.bindings`, the gesture-to-action map described in
Gestures. The CLI loads it from `~/.eye_mouse/config.json` on every run (or
uses defaults if that file doesn't exist yet), so editing that file is how
you customize gesture bindings, thresholds, or smoothing.

## Tests

```bash
pytest
ruff check .
```

Tests mock the camera, MediaPipe results, and mouse backend, so they run
without hardware or the downloaded model file.

## Privacy

Webcam frames are processed locally and are not uploaded or persisted by
this project. Per-user calibration data (once implemented) and downloaded
model files are excluded from version control (see `.gitignore`).

## Limitations

- `--control` was live-tested end to end and worked well enough to be
  usable (subjective positive feedback) once calibrated with real gaze
  and head variation across all 9 points — a first, hastier calibration
  attempt (barely any horizontal gaze/pitch variation) predicted cursor
  positions 1.5-3x outside actual screen dimensions, confirming
  calibration quality matters a lot; a redo with deliberate variation
  fixed it. Absolute head pitch also drifts substantially with sitting
  position and distance from the camera (the same setup read roughly -6°
  during one calibration and -25° minutes later with no deliberate head
  movement) — recalibrating close in time to when you use `--control`,
  in the same position, avoids this for now; a permanent fix (baselining
  head pose against a per-session neutral reading) is still on the
  Roadmap and would also fix head-tilt scrolling below.
- Cursor jitter feedback led to two fixes: `pyautogui.PAUSE` (0.1s added
  after every pyautogui call) was silently capping the whole control
  loop at ~10fps regardless of anything else, since `move_to()` runs
  every frame — set to 0 in `MouseController`, recovering the full
  ~29fps face-detection rate live-tested elsewhere. Smoothing itself
  (`--smoothing-alpha`) is separately still untuned against live gaze
  control.
- Head-tilt scrolling's threshold is an absolute pitch value, not
  relative to the user's resting head position — live-tested and found
  to sit continuously past the default 15° threshold for at least one
  camera setup/sitting position, meaning it can misfire (or never fire
  correctly) depending on your own setup. This is why it's not in the
  default bindings. A per-session neutral-baseline offset (subtract the
  first few frames' pitch before comparing to the threshold) would fix
  this but isn't implemented yet.
- Blink/eyebrow-raise thresholds and the click cooldown (`Config.gestures`)
  are live-tested at rest only (see Calibration for the head-pose testing
  session) — brow-raise separation looked clean (near 0 at rest, 0.65+
  when raised), blink less so (rest sometimes reached 0.4-0.5, close to
  the 0.5 threshold), and the 0.15s cooldown window hasn't been evaluated
  against real double-clicking. A cooldown that's too long could delay or
  drop a legitimate quick second click.
- On-screen calibration only shows its dots on the primary monitor — the
  fitted mapping still lets the cursor reach a secondary monitor during
  `--control` (nothing clamps it out), but that region is extrapolated
  beyond the calibrated range rather than directly calibrated, so accuracy
  there is unverified.
- True multi-monitor bounds detection is Windows-only
  (`GetSystemMetrics`); other platforms fall back to the primary monitor,
  same as before.
- Single-face tracking only.
- Not tested on macOS or Linux yet.

## Roadmap

- Neutral-baseline offset for head pose (subtract a per-session resting
  reading before using pitch/yaw), needed for both head-tilt scrolling
  and to stop head-pose drift from throwing off gaze calibration if you
  don't recalibrate right before using `--control` — see Limitations
- Investigate improving raw horizontal gaze sensitivity
  (`eye_mouse.vision.gaze`) — a good calibration currently leans heavily
  on head yaw for horizontal accuracy since gaze_x itself showed very
  little live-tested variation even with deliberate eye movement
- Show calibration dots across every monitor, not just the primary one
- macOS/Linux virtual-desktop bounds detection (currently Windows-only)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, code style, and test
conventions.

## License

MIT — see [LICENSE](LICENSE).
