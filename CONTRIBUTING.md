# Contributing

Thanks for taking a look at eye-mouse. This project is in early, active
development — expect gaps, and see the README's Roadmap and Limitations
sections for what's known to be missing or unvalidated.

## Setup

```bash
git clone <repository-url>
cd eye-mouse
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # macOS/Linux

pip install -e ".[dev]"
python scripts/download_models.py
```

## Before opening a PR

```bash
pytest
ruff check .
```

Both run in CI on every push and pull request (see
`.github/workflows/tests.yml`). CI runs on Linux under a virtual display
(`xvfb-run`) since `pyautogui` needs one at import time; that's not
something you need to set up locally.

## Code style

- No comments unless they explain a non-obvious *why* (a workaround, an
  invariant, a hard-to-derive design reason) — not what the code already
  says through naming.
- Keep modules that touch hardware or OS APIs (webcam, MediaPipe, the
  real mouse, screen bounds) behind small, injectable interfaces, the way
  `WebcamCapture`, `MouseController`, and `get_virtual_screen_bounds` do —
  it's what makes almost everything else in this project unit-testable
  without a webcam or a real display attached.
- Prefer extending an existing small module over adding a new
  abstraction; most of `eye_mouse/gestures/` is intentionally similar
  small classes (`BlinkDetector`, `EyebrowRaiseDetector`,
  `HeadTiltScrollDetector`) built on the same `ThresholdEdgeTrigger`
  primitive.

## Tests

Nearly everything is unit-tested with mocked hardware — see
`tests/test_camera.py`, `tests/test_mouse_controller.py`, and
`tests/test_face_landmarks.py` for the pattern. The exception is
`eye_mouse/main.py`'s `run`/`run_calibrate`/`run_control` and
`eye_mouse/calibration/workflow.py`'s `run_calibration`: these drive a
real webcam, MediaPipe pipeline, and cv2 window in a loop, so they're
exercised manually rather than in the test suite. If you change one,
actually run it (`eye-mouse --show`, `--calibrate`, `--control`) before
opening a PR.

## Commit style

This repo follows [Conventional Commits](https://www.conventionalcommits.org/)
(`feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `chore:`, `perf:`,
`build:`, `ci:`), one logical unit of work per commit.
