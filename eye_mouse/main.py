"""Debug entry point: shows live face-landmark detection from the webcam.

Gaze-to-cursor mapping, calibration and gesture-driven control are not
wired up yet (see README Roadmap); this currently verifies that the
camera and MediaPipe pipeline work end to end.
"""

from __future__ import annotations

import argparse
import time

import cv2

from eye_mouse.camera.capture import CameraError, WebcamCapture
from eye_mouse.config import CameraConfig
from eye_mouse.vision.face_landmarks import FaceLandmarker

# Landmark index for the tip of the nose, used as a simple visual anchor.
NOSE_TIP_INDEX = 1


def run(camera_index: int, show: bool) -> None:
    camera_config = CameraConfig(device_index=camera_index)
    start_time = time.monotonic()

    with WebcamCapture(camera_config) as cam, FaceLandmarker() as landmarker:
        print("Camera and face landmarker ready. Press Ctrl+C to stop"
              + (" (or 'q' in the preview window)." if show else "."))
        while True:
            try:
                frame = cam.read()
            except CameraError as exc:
                print(f"camera error: {exc}")
                break

            timestamp_ms = int((time.monotonic() - start_time) * 1000)
            faces = landmarker.detect(frame, timestamp_ms)

            if faces:
                h, w = frame.shape[:2]
                nose_x, nose_y, _ = faces[0].landmarks[NOSE_TIP_INDEX]
                print(f"face detected: nose=({nose_x:.3f}, {nose_y:.3f})", end="\r")
                if show:
                    cv2.circle(frame, (int(nose_x * w), int(nose_y * h)), 4, (0, 255, 0), -1)
            elif show:
                print("no face detected", end="\r")

            if show:
                cv2.imshow("eye-mouse debug", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    if show:
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Eye Mouse debug runner")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--show", action="store_true", help="open a preview window")
    args = parser.parse_args()

    try:
        run(args.camera_index, args.show)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
