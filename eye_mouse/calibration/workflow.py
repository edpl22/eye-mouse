"""Interactive on-screen calibration: show points, average readings while they're up.

The averaging and calibrator-fitting logic is pure and unit-tested;
``run_calibration`` itself drives a real cv2 window and a live sampler, so
it is exercised manually rather than in the test suite (like
``eye_mouse.main``).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from eye_mouse.calibration.calibrate import GazeCalibrator
from eye_mouse.vision.gaze import GazePoint
from eye_mouse.vision.head_pose import HeadPose

DEFAULT_POINTS: tuple[tuple[float, float], ...] = (
    (0.1, 0.1), (0.5, 0.1), (0.9, 0.1),
    (0.1, 0.5), (0.5, 0.5), (0.9, 0.5),
    (0.1, 0.9), (0.5, 0.9), (0.9, 0.9),
)


@dataclass
class GazeReading:
    """One frame's gaze and head pose, sampled together for calibration."""

    gaze: GazePoint
    head_pose: HeadPose


GazeSampler = Callable[[], GazeReading | None]


def average_gaze(samples: Sequence[GazePoint]) -> GazePoint | None:
    """Average a batch of gaze readings, or None if there are none to average."""
    if not samples:
        return None
    return GazePoint(
        x=sum(g.x for g in samples) / len(samples),
        y=sum(g.y for g in samples) / len(samples),
    )


def average_head_pose(poses: Sequence[HeadPose]) -> HeadPose | None:
    """Average a batch of head poses, or None if there are none to average."""
    if not poses:
        return None
    return HeadPose(
        yaw=sum(p.yaw for p in poses) / len(poses),
        pitch=sum(p.pitch for p in poses) / len(poses),
        roll=sum(p.roll for p in poses) / len(poses),
    )


def average_readings(readings: Sequence[GazeReading]) -> GazeReading | None:
    """Average a batch of gaze+head-pose readings, or None if there are none."""
    if not readings:
        return None
    gaze = average_gaze([r.gaze for r in readings])
    head_pose = average_head_pose([r.head_pose for r in readings])
    return GazeReading(gaze=gaze, head_pose=head_pose)


def build_calibrator_from_samples(
    point_samples: dict[tuple[float, float], Sequence[GazeReading]],
    screen_size: tuple[int, int],
) -> GazeCalibrator:
    """Fit a GazeCalibrator from per-point batches of raw readings.

    ``point_samples`` maps a target point, given as a normalized screen
    fraction (fx, fy) in [0, 1], to the raw readings captured while that
    point was shown. Points with no successful readings are skipped.
    """
    calibrator = GazeCalibrator()
    width, height = screen_size
    for (fx, fy), readings in point_samples.items():
        reading = average_readings(readings)
        if reading is not None:
            calibrator.add_sample(reading.gaze, reading.head_pose, (fx * width, fy * height))
    calibrator.fit()
    return calibrator


def run_calibration(
    gaze_sampler: GazeSampler,
    screen_size: tuple[int, int],
    points: Iterable[tuple[float, float]] = DEFAULT_POINTS,
    dwell_seconds: float = 1.5,
    warmup_fraction: float = 0.4,
) -> GazeCalibrator:
    """Show each calibration point full-screen and sample readings while it's up.

    Returns a fitted GazeCalibrator built from what was actually captured.
    """
    width, height = screen_size
    window = "eye-mouse calibration"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    point_samples: dict[tuple[float, float], list[GazeReading]] = {}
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
) -> list[GazeReading]:
    width, height = screen_size
    fx, fy = point
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.circle(canvas, (int(fx * width), int(fy * height)), 18, (0, 200, 0), -1)
    cv2.imshow(window, canvas)

    readings: list[GazeReading] = []
    start = time.monotonic()
    warmup_end = start + dwell_seconds * warmup_fraction
    while time.monotonic() - start < dwell_seconds:
        cv2.waitKey(1)
        if time.monotonic() >= warmup_end:
            reading = gaze_sampler()
            if reading is not None:
                readings.append(reading)
    return readings
