# Eye Mouse

Control your mouse using gaze, facial gestures and head pose, tracked through
a regular webcam.

## Features

- Real-time facial landmark detection via MediaPipe's FaceLandmarker.
- Webcam capture wrapped behind a small, testable interface.
- Normalized binocular gaze estimation from iris and eye-corner landmarks.
- **Planned:** gaze-to-cursor mapping, screen calibration, blink-based
  clicking, eyebrow-raise gestures, head-pose scrolling, cursor smoothing.

The project currently ships the camera, face-landmark detection, and gaze
estimation pipeline end to end (`eye-mouse` debug runner below); mapping
gaze to screen coordinates, calibration, gesture-driven clicks, and
head-pose scrolling are not implemented yet.

## Demo / Screenshots

Not available yet.

## Architecture

```text
eye_mouse/
├── camera/        # Webcam capture (cv2.VideoCapture wrapper)
├── vision/         # MediaPipe face landmark detection and gaze estimation
├── control/        # Mouse control (pyautogui) and signal smoothing
├── gestures/        # Planned: blink/eyebrow gesture detection
├── calibration/      # Planned: screen calibration workflow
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

**Planned.** No calibration workflow exists yet; gaze is not currently mapped
to screen coordinates.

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

- No gaze-to-cursor mapping or calibration yet — the debug runner only
  reports normalized gaze coordinates, not screen positions.
- Gaze estimation does not compensate for head rotation/translation yet;
  moving your head changes the reading even if your eyes stay fixed on the
  same point.
- Single-face tracking only.
- Not tested on macOS or Linux yet.

## Roadmap

- Head-pose compensation for gaze estimation
- Gaze-to-screen coordinate mapping
- Screen calibration workflow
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
