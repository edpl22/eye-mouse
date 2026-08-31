"""Download the MediaPipe model bundles this project needs.

Model files are large binaries and are intentionally not committed to git
(see .gitignore); run this script once after cloning the repository.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

MODELS = {
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    ),
    "gesture_recognizer.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
    ),
}


def download_models() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in MODELS.items():
        dest = MODELS_DIR / filename
        if dest.exists():
            print(f"skip (already present): {dest}")
            continue
        print(f"downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
        print(f"done: {dest}")


if __name__ == "__main__":
    download_models()
