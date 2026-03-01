import argparse
import sys

import cv2

from src.detectors.face import FaceDetector
from src.detectors.face_mesh import FaceMeshDetector
from src.detectors.hands import HandTracker
from src.detectors.pose import PoseDetector
from src.detectors.holistic import HolisticDetector
from src.utils.fps import FPSCounter
from src.utils.drawing import put_fps

MODES = ["face", "mesh", "hands", "pose", "holistic", "fingers", "volume", "angles"]


def _run_detector(detector_cls, window_title: str, camera_index: int, **kwargs) -> None:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Error: cannot open camera {camera_index}", file=sys.stderr)
        return

    fps_counter = FPSCounter()

    with detector_cls(**kwargs) as detector:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: frame capture failed, stopping.", file=sys.stderr)
                break

            frame = cv2.flip(frame, 1)
            result = detector.process(frame)
            output = result[0] if isinstance(result, tuple) else result
            fps = fps_counter.tick()
            put_fps(output, fps)

            cv2.imshow(window_title, output)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                filename = window_title.lower().replace(" ", "_") + "_screenshot.png"
                cv2.imwrite(filename, output)
                print(f"Screenshot saved: {filename}")

    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MediaPipe Vision Toolkit — real-time computer vision suite.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "modes:\n"
            "  face      face detection with bounding boxes and keypoints\n"
            "  mesh      face mesh with 468 landmarks and iris tracking\n"
            "  hands     hand tracking with per-finger state\n"
            "  pose      body pose estimation with 33 landmarks\n"
            "  holistic  combined face, hand, and pose pipeline\n"
            "  fingers   finger counting application\n"
            "  volume    pinch-gesture volume control (Windows)\n"
            "  angles    joint angle display overlay\n"
            "\ncontrols:\n"
            "  q         quit\n"
            "  s         save screenshot\n"
        ),
    )
    parser.add_argument("mode", choices=MODES, help="Detection mode to run")
    parser.add_argument(
        "--camera", type=int, default=0, metavar="INDEX", help="Camera index (default: 0)"
    )
    parser.add_argument(
        "--max-faces",
        type=int,
        default=2,
        metavar="N",
        help="Maximum faces for mesh/holistic (default: 2)",
    )
    parser.add_argument(
        "--max-hands",
        type=int,
        default=2,
        metavar="N",
        help="Maximum hands to track (default: 2)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        metavar="FLOAT",
        help="Minimum detection confidence 0–1 (default: 0.5)",
    )
    parser.add_argument(
        "--complexity",
        type=int,
        default=1,
        choices=[0, 1, 2],
        help="Pose model complexity 0–2 (default: 1)",
    )

    args = parser.parse_args()

    if args.mode == "face":
        _run_detector(
            FaceDetector,
            "Face Detection",
            args.camera,
            min_detection_confidence=args.confidence,
        )
    elif args.mode == "mesh":
        _run_detector(
            FaceMeshDetector,
            "Face Mesh",
            args.camera,
            max_num_faces=args.max_faces,
            min_detection_confidence=args.confidence,
        )
    elif args.mode == "hands":
        _run_detector(
            HandTracker,
            "Hand Tracking",
            args.camera,
            max_num_hands=args.max_hands,
            min_detection_confidence=args.confidence,
        )
    elif args.mode == "pose":
        _run_detector(
            PoseDetector,
            "Pose Detection",
            args.camera,
            model_complexity=args.complexity,
            min_detection_confidence=args.confidence,
        )
    elif args.mode == "holistic":
        _run_detector(
            HolisticDetector,
            "Holistic Detection",
            args.camera,
            min_detection_confidence=args.confidence,
        )
    elif args.mode == "fingers":
        from apps.finger_counter import run
        run(args.camera)
    elif args.mode == "volume":
        from apps.volume_control import run
        run(args.camera)
    elif args.mode == "angles":
        from apps.pose_angles import run
        run(args.camera)


if __name__ == "__main__":
    main()
