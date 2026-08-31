"""Entry point: debug view, on-screen gaze calibration, or gaze cursor control."""

from __future__ import annotations

import argparse
import time

import cv2
import pyautogui

from eye_mouse.calibration.calibrate import (
    CalibrationError,
    GazeCalibrator,
    list_calibrated_profiles,
)
from eye_mouse.calibration.workflow import GazeReading, run_calibration
from eye_mouse.camera.capture import CameraError, WebcamCapture
from eye_mouse.config import DEFAULT_PROFILE, CameraConfig, Config
from eye_mouse.control.gaze_control import GazeCursorMapper
from eye_mouse.control.mouse_controller import MouseController
from eye_mouse.control.smoothing import ExponentialSmoother
from eye_mouse.gestures.blink import BlinkDetector
from eye_mouse.gestures.dispatch import GestureDispatcher, build_action_registry
from eye_mouse.gestures.eyebrow import EyebrowRaiseDetector
from eye_mouse.gestures.gaze_edge import GazeEdgeScrollDetector
from eye_mouse.gestures.hand import HandGestureEvent, HandGestureScrollDetector
from eye_mouse.gestures.head_tilt import HeadTiltScrollDetector
from eye_mouse.vision.face_landmarks import FaceLandmarker
from eye_mouse.vision.gaze import estimate_gaze
from eye_mouse.vision.hand_gesture import HandGestureRecognizer
from eye_mouse.vision.head_pose import HeadPose, estimate_head_pose

NEUTRAL_HEAD_POSE = HeadPose(yaw=0.0, pitch=0.0, roll=0.0)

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


def run_calibrate(camera_index: int, config: Config, profile: str = DEFAULT_PROFILE) -> None:
    camera_config = CameraConfig(device_index=camera_index)
    start_time = time.monotonic()

    with WebcamCapture(camera_config) as cam, FaceLandmarker(
        output_transformation_matrixes=True
    ) as landmarker:

        def sample_reading():
            try:
                frame = cam.read()
            except CameraError:
                return None
            timestamp_ms = int((time.monotonic() - start_time) * 1000)
            faces = landmarker.detect(frame, timestamp_ms)
            if not faces or faces[0].transformation_matrix is None:
                return None
            gaze = estimate_gaze(faces[0].landmarks)
            head_pose = estimate_head_pose(faces[0].transformation_matrix)
            return GazeReading(gaze=gaze, head_pose=head_pose)

        print(f"Calibrating profile '{profile}'. "
              "Look at each green dot as it appears; small, natural head "
              "movements while you do help the fit compensate for them "
              "later. Press Ctrl+C to abort.")
        try:
            calibrator = run_calibration(sample_reading, pyautogui.size())
        except CalibrationError as exc:
            raise SystemExit(
                f"{exc} Too few points captured your face reliably — check "
                "lighting and that you're facing the camera, then try again."
            ) from exc

    calibration_path = config.calibration_path(profile)
    calibrator.save(calibration_path)
    print(f"Calibration saved to {calibration_path} "
          f"({calibrator.num_samples} points captured)")


def run_control(camera_index: int, config: Config, profile: str = DEFAULT_PROFILE) -> None:
    calibration_path = config.calibration_path(profile)
    if not calibration_path.exists():
        raise SystemExit(
            f"No calibration found for profile '{profile}' at {calibration_path}. "
            f"Run `eye-mouse --calibrate --profile {profile}` first."
        )
    calibrator = GazeCalibrator.load(calibration_path)
    mouse = MouseController()
    try:
        mapper = GazeCursorMapper(calibrator, ExponentialSmoother(alpha=config.smoothing.alpha))
        blink_detector = BlinkDetector(
            threshold=config.gestures.blink_score_threshold,
            consecutive_frames=config.gestures.blink_consecutive_frames,
        )
        eyebrow_detector = EyebrowRaiseDetector(
            threshold=config.gestures.eyebrow_raise_threshold,
            consecutive_frames=config.gestures.eyebrow_consecutive_frames,
        )
        head_tilt_detector = HeadTiltScrollDetector(
            pitch_threshold=config.gestures.head_tilt_pitch_threshold
        )
        gaze_scroll_detector = GazeEdgeScrollDetector(
            mouse.screen_bounds, margin_fraction=config.gestures.gaze_scroll_margin_fraction
        )
        hand_gesture_detector = HandGestureScrollDetector(
            min_score=config.gestures.hand_gesture_min_score
        )
        dispatcher = GestureDispatcher(
            config.gestures.bindings,
            build_action_registry(mouse),
            cooldown_seconds=config.gestures.click_cooldown_seconds,
        )
    except CalibrationError as exc:
        raise SystemExit(f"{exc} Run `eye-mouse --calibrate` again.") from exc
    except ValueError as exc:
        raise SystemExit(f"{exc} Check your config file.") from exc
    camera_config = CameraConfig(device_index=camera_index)
    start_time = time.monotonic()

    hand_frame_interval = max(1, config.gestures.hand_gesture_frame_interval)
    last_hand_event = HandGestureEvent(thumbs_up=False, thumbs_down=False)
    frame_count = 0

    with (
        WebcamCapture(camera_config) as cam,
        FaceLandmarker(output_transformation_matrixes=True) as landmarker,
        HandGestureRecognizer() as hand_recognizer,
    ):
        print("Gaze control active. "
              "Drag the mouse into a screen corner or press Ctrl+C to stop.")
        while True:
            try:
                frame = cam.read()
            except CameraError as exc:
                print(f"camera error: {exc}")
                break

            timestamp_ms = int((time.monotonic() - start_time) * 1000)
            faces = landmarker.detect(frame, timestamp_ms)
            if not faces:
                continue

            pose = (
                estimate_head_pose(faces[0].transformation_matrix)
                if faces[0].transformation_matrix is not None
                else NEUTRAL_HEAD_POSE
            )
            gaze = estimate_gaze(faces[0].landmarks)
            target_x, target_y = mapper.update(gaze, pose)
            try:
                mouse.move_to(target_x, target_y)
            except pyautogui.FailSafeException:
                print("Fail-safe triggered; stopping.")
                break

            blink = blink_detector.update(faces[0].blendshapes)
            eyebrow_raised = eyebrow_detector.update(faces[0].blendshapes)
            tilt = head_tilt_detector.update(pose)
            gaze_scroll = gaze_scroll_detector.update(target_y)

            frame_count += 1
            if frame_count % hand_frame_interval == 0:
                hand_gesture = hand_recognizer.recognize(frame, timestamp_ms)
                last_hand_event = hand_gesture_detector.update(
                    hand_gesture.category_name if hand_gesture else None,
                    hand_gesture.score if hand_gesture else 0.0,
                )
            hand = last_hand_event

            dispatcher.dispatch({
                "blink_left": blink.left,
                "blink_right": blink.right,
                "blink_both": blink.both,
                "eyebrow_raise": eyebrow_raised,
                "head_tilt_up": tilt.up,
                "head_tilt_down": tilt.down,
                "gaze_scroll_up": gaze_scroll.up,
                "gaze_scroll_down": gaze_scroll.down,
                "thumbs_up": hand.thumbs_up,
                "thumbs_down": hand.thumbs_down,
            })


def validate_smoothing_alpha(value: float) -> None:
    if not (0.0 < value <= 1.0):
        raise ValueError(f"--smoothing-alpha must be in (0, 1], got {value}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Eye Mouse")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--show", action="store_true", help="open a debug preview window")
    parser.add_argument(
        "--calibrate", action="store_true", help="run on-screen gaze calibration and save it"
    )
    parser.add_argument(
        "--control", action="store_true", help="move the cursor using calibrated gaze"
    )
    parser.add_argument(
        "--profile",
        default=DEFAULT_PROFILE,
        help="calibration profile name, for multiple people sharing a machine",
    )
    parser.add_argument(
        "--list-profiles",
        action="store_true",
        help="list profiles with a saved calibration, then exit",
    )
    parser.add_argument(
        "--smoothing-alpha",
        type=float,
        default=None,
        help="override cursor smoothing, (0, 1]; lower = smoother but laggier "
        "(default: value from config)",
    )
    args = parser.parse_args(argv)

    if args.smoothing_alpha is not None:
        try:
            validate_smoothing_alpha(args.smoothing_alpha)
        except ValueError as exc:
            parser.error(str(exc))

    config = Config.load()
    if args.smoothing_alpha is not None:
        config.smoothing.alpha = args.smoothing_alpha

    if args.list_profiles:
        profiles = list_calibrated_profiles(config.calibration_dir)
        if profiles:
            print("Calibrated profiles:")
            for name in profiles:
                print(f"  {name}")
        else:
            print(f"No calibrated profiles found in {config.calibration_dir}")
        return

    try:
        if args.calibrate:
            run_calibrate(args.camera_index, config, args.profile)
        elif args.control:
            run_control(args.camera_index, config, args.profile)
        else:
            run(args.camera_index, args.show)
    except KeyboardInterrupt:
        pass
    except (CameraError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
