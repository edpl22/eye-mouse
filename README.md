# Eye Mouse

Control your mouse using gaze, facial gestures and head pose, tracked through
a regular webcam.

## Features

- Real-time facial landmark detection via MediaPipe's FaceLandmarker.
- Webcam capture wrapped behind a small, testable interface.
- Normalized binocular gaze estimation from iris and eye-corner landmarks.
- 9-point on-screen calibration, fitting a per-user gaze-to-screen mapping.
- Gaze-controlled cursor movement, using the calibrated mapping with
  exponential smoothing.
- Head pose (yaw/pitch/roll) estimation from MediaPipe's facial
  transformation matrix — not yet used by anything (see Limitations).
- **Planned:** blink-based clicking, eyebrow-raise gestures, head-pose
  scrolling, head-pose gaze compensation.

The project currently ships the full pipeline from camera capture through
calibrated, gaze-controlled cursor movement; gesture-driven clicks,
head-pose scrolling, and using head pose to compensate gaze are not
implemented yet.

## Demo / Screenshots

Not available yet.

## Architecture

```text
eye_mouse/
├── camera/        # Webcam capture (cv2.VideoCapture wrapper)
├── vision/         # Face landmark detection, gaze, and head pose estimation
├── control/        # Mouse control (pyautogui) and signal smoothing
├── gestures/        # Planned: blink/eyebrow gesture detection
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
Gaze samples are averaged per point and fit to a per-user affine mapping
from normalized gaze to screen pixels, saved to
`~/.eye_mouse/calibration.json`.

Then control the cursor with your gaze:

```bash
eye-mouse --control
```

Requires a calibration to already exist. See Safety below before running
this.

## Gestures

**Planned.** No gestures are wired to mouse actions yet. The intended set:

- Blink: left click
- Eyebrow raise: right click
- Head pitch: scroll

## Safety

`--control` takes over your real mouse cursor. `pyautogui`'s corner
fail-safe is enabled: dragging the physical mouse cursor into a screen
corner raises `pyautogui.FailSafeException`, which `eye-mouse` catches to
stop gaze control immediately. `Ctrl+C` also stops it.

## Configuration

`eye_mouse.config.Config` holds camera, smoothing, and gesture-threshold
settings and can be saved to / loaded from a JSON file (defaults to
`~/.eye_mouse/config.json`). It is not yet wired into the CLI.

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

- Gaze estimation does not compensate for head rotation/translation yet;
  moving your head changes the reading even if your eyes stay fixed on the
  same point, which limits both calibration and control accuracy. Head
  pose estimation exists (`eye_mouse.vision.head_pose`) but isn't wired
  into gaze compensation yet, and its axis sign conventions (e.g. whether
  positive yaw is a left or right turn) haven't been validated live.
- Cursor smoothing uses a fixed default (`Config.smoothing.alpha`); it is
  not yet tuned or exposed as a CLI option.
- Single-face tracking only.
- Not tested on macOS or Linux yet.

## Roadmap

- Head-pose compensation for gaze estimation
- Blink-based left click
- Eyebrow-raise right click
- Head-pose-based scrolling
- Gesture arbitration (avoiding conflicting simultaneous gestures)
- Multi-monitor support
- Per-user calibration profiles

## Contributing

Not documented yet; the project is in early development.

## License

MIT — see [LICENSE](LICENSE).
