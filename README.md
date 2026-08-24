# Eye Mouse

Control your mouse using gaze, facial gestures and head pose, tracked through
a regular webcam.

## Features

- Real-time facial landmark detection via MediaPipe's FaceLandmarker.
- Webcam capture wrapped behind a small, testable interface.
- Normalized binocular gaze estimation from iris and eye-corner landmarks.
- 9-point on-screen calibration, fitting a per-user gaze-to-screen mapping.
- **Planned:** using that mapping to actually move the cursor, blink-based
  clicking, eyebrow-raise gestures, head-pose scrolling, cursor smoothing.

The project currently ships camera capture, face-landmark detection, gaze
estimation, and screen calibration end to end; the calibrated mapping is
not yet wired to move the mouse, and gesture-driven clicks and head-pose
scrolling are not implemented yet.

## Demo / Screenshots

Not available yet.

## Architecture

```text
eye_mouse/
├── camera/        # Webcam capture (cv2.VideoCapture wrapper)
├── vision/         # MediaPipe face landmark detection and gaze estimation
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
`~/.eye_mouse/calibration.json`. This mapping is not yet used to move the
cursor — see Limitations.

## Gestures

**Planned.** No gestures are wired to mouse actions yet. The intended set:

- Blink: left click
- Eyebrow raise: right click
- Head pitch: scroll

## Safety

`pyautogui`'s corner fail-safe is enabled: dragging the physical mouse
cursor into a screen corner raises `pyautogui.FailSafeException` and halts
programmatic control immediately. This is the emergency stop once
gesture-driven control is implemented.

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

- The calibrated gaze-to-screen mapping is not yet used to move the cursor;
  `--calibrate` only produces and saves the mapping.
- Gaze estimation does not compensate for head rotation/translation yet;
  moving your head changes the reading even if your eyes stay fixed on the
  same point, which also limits calibration accuracy.
- Single-face tracking only.
- Not tested on macOS or Linux yet.

## Roadmap

- Wire calibrated gaze mapping to actual cursor movement
- Head-pose compensation for gaze estimation
- Cursor smoothing tuned for gaze input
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
