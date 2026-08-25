"""Wrapper around MediaPipe's FaceLandmarker task.

Uses the Tasks API (``mediapipe.tasks.python.vision``), which requires a
downloaded model bundle (see ``scripts/download_models.py``) rather than
the older ``mp.solutions`` API removed in recent MediaPipe releases.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from mediapipe import Image, ImageFormat
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
    VisionTaskRunningMode,
)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "face_landmarker.task"


class FaceLandmarkResult:
    """A single detected face's landmarks as an (N, 3) array of x, y, z.

    x and y are normalized to [0, 1] relative to image width/height; z is
    roughly relative depth, with smaller (more negative) values closer to
    the camera. ``transformation_matrix`` is the (4, 4) face-to-camera
    matrix from MediaPipe's face geometry pipeline, or None unless the
    FaceLandmarker was created with ``output_transformation_matrixes=True``.
    """

    __slots__ = ("blendshapes", "landmarks", "transformation_matrix")

    def __init__(
        self,
        landmarks: np.ndarray,
        blendshapes: dict | None = None,
        transformation_matrix: np.ndarray | None = None,
    ):
        self.landmarks = landmarks
        self.blendshapes = blendshapes or {}
        self.transformation_matrix = transformation_matrix


class FaceLandmarker:
    """Detects facial landmarks in video frames using MediaPipe."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        num_faces: int = 1,
        output_blendshapes: bool = True,
        output_transformation_matrixes: bool = False,
    ):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe model not found at {model_path}. "
                "Run `python scripts/download_models.py` first."
            )
        options = mp_vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=VisionTaskRunningMode.VIDEO,
            num_faces=num_faces,
            output_face_blendshapes=output_blendshapes,
            output_facial_transformation_matrixes=output_transformation_matrixes,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[FaceLandmarkResult]:
        """Run detection on a single BGR frame, returning zero or more faces."""
        rgb = frame_bgr[:, :, ::-1]
        mp_image = Image(image_format=ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        return self._to_results(result)

    @staticmethod
    def _to_results(result) -> list[FaceLandmarkResult]:
        faces = []
        blendshapes_per_face = result.face_blendshapes or []
        matrices_per_face = result.facial_transformation_matrixes or []
        for i, face_landmarks in enumerate(result.face_landmarks):
            points = np.array(
                [[lm.x, lm.y, lm.z] for lm in face_landmarks], dtype=np.float32
            )
            blendshapes = {}
            if i < len(blendshapes_per_face):
                blendshapes = {c.category_name: c.score for c in blendshapes_per_face[i]}
            matrix = np.array(matrices_per_face[i]) if i < len(matrices_per_face) else None
            faces.append(FaceLandmarkResult(points, blendshapes, matrix))
        return faces

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> FaceLandmarker:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
