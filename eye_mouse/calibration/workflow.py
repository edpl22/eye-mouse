"""Interactive on-screen calibration: show points, average gaze while they're up.

The gaze-averaging and calibrator-fitting logic is pure and unit-tested;
``run_calibration`` itself drives a real cv2 window and a live gaze sampler,
so it is exercised manually rather than in the test suite (like
``eye_mouse.main``).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence

import cv2
import numpy as np

from eye_mouse.calibration.calibrate import GazeCalibrator
from eye_mouse.vision.gaze import GazePoint

DEFAULT_POINTS: tuple[tuple[float, float], ...] = (
    (0.1, 0.1), (0.5, 0.1), (0.9, 0.1),
    (0.1, 0.5), (0.5, 0.5), (0.9, 0.5),
    (0.1, 0.9), (0.5, 0.9), (0.9, 0.9),
)

GazeSampler = Callable[[], GazePoint | None]


def average_gaze(samples: Sequence[GazePoint]) -> GazePoint | None:
    """Average a batch of gaze readings, or None if there are none to average."""
    if not samples:
        return None
    return GazePoint(
        x=sum(g.x for g in samples) / len(samples),
        y=sum(g.y for g in samples) / len(samples),
    )


def build_calibrator_from_samples(
    point_samples: dict[tuple[float, float], Sequence[GazePoint]],
    screen_size: tuple[int, int],
) -> GazeCalibrator:
    """Fit a GazeCalibrator from per-point batches of raw gaze samples.

    ``point_samples`` maps a target point, given as a normalized screen
    fraction (fx, fy) in [0, 1], to the raw gaze readings captured while
    that point was shown. Points with no successful readings are skipped.
    """
    calibrator = GazeCalibrator()
    width, height = screen_size
    for (fx, fy), samples in point_samples.items():
        gaze = average_gaze(samples)
        if gaze is not None:
            calibrator.add_sample(gaze, (fx * width, fy * height))
    calibrator.fit()
    return calibrator


def run_calibration(
    gaze_sampler: GazeSampler,
    screen_size: tuple[int, int],
    points: Iterable[tuple[float, float]] = DEFAULT_POINTS,
    dwell_seconds: float = 1.5,
    warmup_fraction: float = 0.4,
) -> GazeCalibrator:
    """Show each calibration point full-screen and sample gaze while it's up.

    Returns a fitted GazeCalibrator built from what was actually captured.
    """
    width, height = screen_size
    window = "eye-mouse calibration"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    point_samples: dict[tuple[float, float], list[GazePoint]] = {}
    try:
        for fx, fy in points:
            point_samples[(fx, fy)] = _show_point_and_collect(
                window, (fx, fy), (width, height), gaze_sampler, dwell_seconds, warmup_fraction
            )
    finally:
        cv2.destroyWindow(window)

    return build_calibrator_from_samples(point_samples, (width, height))


def _show_point_and_collect(
    window: str,
    point: tuple[float, float],
    screen_size: tuple[int, int],
    gaze_sampler: GazeSampler,
    dwell_seconds: float,
    warmup_fraction: float,
) -> list[GazePoint]:
    width, height = screen_size
    fx, fy = point
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.circle(canvas, (int(fx * width), int(fy * height)), 18, (0, 200, 0), -1)
    cv2.imshow(window, canvas)

    samples: list[GazePoint] = []
    start = time.monotonic()
    warmup_end = start + dwell_seconds * warmup_fraction
    while time.monotonic() - start < dwell_seconds:
        cv2.waitKey(1)
        if time.monotonic() >= warmup_end:
            gaze = gaze_sampler()
            if gaze is not None:
                samples.append(gaze)
    return samples
