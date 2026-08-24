from types import SimpleNamespace

import numpy as np

from eye_mouse.vision.face_landmarks import FaceLandmarker


def _fake_result(num_faces=1, num_landmarks=3):
    face_landmarks = [
        [SimpleNamespace(x=0.1 * i, y=0.2 * i, z=-0.01 * i) for i in range(num_landmarks)]
        for _ in range(num_faces)
    ]
    face_blendshapes = [
        [SimpleNamespace(category_name="eyeBlinkLeft", score=0.8)] for _ in range(num_faces)
    ]
    return SimpleNamespace(face_landmarks=face_landmarks, face_blendshapes=face_blendshapes)


def test_to_results_converts_landmarks_and_blendshapes():
    result = _fake_result(num_faces=1, num_landmarks=4)

    faces = FaceLandmarker._to_results(result)

    assert len(faces) == 1
    assert faces[0].landmarks.shape == (4, 3)
    assert np.isclose(faces[0].landmarks[1], [0.1, 0.2, -0.01]).all()
    assert faces[0].blendshapes["eyeBlinkLeft"] == 0.8


def test_to_results_handles_no_faces():
    result = SimpleNamespace(face_landmarks=[], face_blendshapes=[])
    assert FaceLandmarker._to_results(result) == []


def test_to_results_handles_missing_blendshapes():
    result = SimpleNamespace(
        face_landmarks=[[SimpleNamespace(x=0.0, y=0.0, z=0.0)]],
        face_blendshapes=None,
    )
    faces = FaceLandmarker._to_results(result)
    assert faces[0].blendshapes == {}
