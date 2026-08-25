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
  transformation matrix.
- Configurable gesture-driven clicks: blinking both eyes and raising your
  eyebrows are bound to left/right click by default during gaze control.
- Head-tilt scrolling, built but **opt-in** (not in the default bindings)
  until its pitch sign convention is validated live — see Limitations.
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
├── vision/         # Face landmark detection, gaze, and head pose estimation
├── control/        # Mouse control, multi-monitor screen bounds, smoothing
├── gestures/        # Blink/eyebrow detection and configurable gesture dispatch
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

The MediaPipe face landmark model (`models/face_landmarker.task`, ~3.7 MB) is
downloaded separately rather than committed to the repository.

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
"eyebrow_raise": "right_click"}`), not fixed in code — different people
want different physical gestures for the same action. Available actions:
`left_click`, `right_click`, `scroll_up`, `scroll_down`, `none`.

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
- Head tilt: `head_tilt_up` / `head_tilt_down` events, True every frame
  head pitch exceeds `Config.gestures.head_tilt_pitch_threshold` (not
  debounced, so the bound action fires every frame — continuous scrolling
  while tilted). **Not in the default bindings** — add e.g.
  `"head_tilt_up": "scroll_up"` to your config yourself once you've
  confirmed, live, which tilt direction is positive for you (see
  Limitations).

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

- Head-pose gaze compensation is only as good as the head-pose variation
  present during calibration (see Calibration) — it's not been validated
  live end-to-end, and a calibration done with a rigidly still head won't
  compensate for movement during control. Head pose's own axis sign
  conventions (e.g. whether positive yaw is a left or right turn) also
  haven't been validated live, though the compensation regression doesn't
  actually depend on knowing that — it fits whatever relationship the
  calibration data shows, sign included.
- Cursor smoothing's default (`Config.smoothing.alpha` = 0.35) is untuned
  against live gaze control; override it per-run with `--smoothing-alpha`
  (see Usage) to find what feels right.
- Blink/eyebrow-raise thresholds and the click cooldown (`Config.gestures`)
  are untuned against a live face — the logic is unit-tested, but the
  actual blendshape score behavior for a real blink or brow raise, and
  whether 0.15s is the right cooldown window, haven't been observed yet.
  A cooldown that's too long could delay or drop a legitimate quick
  second click.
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

- Validate head-pose compensation and head-tilt scroll direction live,
  and enable head-tilt scrolling by default once confirmed
- Show calibration dots across every monitor, not just the primary one
- macOS/Linux virtual-desktop bounds detection (currently Windows-only)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, code style, and test
conventions.

## License

MIT — see [LICENSE](LICENSE).
