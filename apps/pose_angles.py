import cv2

from src.detectors.pose import PoseDetector, JOINT_ANGLES
from src.utils.fps import FPSCounter
from src.utils.drawing import put_fps


def run(camera_index: int = 0) -> None:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_index}")

    fps_counter = FPSCounter()

    with PoseDetector(model_complexity=1) as detector:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame, pose_result = detector.process(frame, show_angles=True)
            fps = fps_counter.tick()
            put_fps(frame, fps)

            if pose_result:
                lms = pose_result.landmarks
                display_joints = [
                    ("L Elbow", (11, 13, 15)),
                    ("R Elbow", (12, 14, 16)),
                    ("L Knee", (23, 25, 27)),
                    ("R Knee", (24, 26, 28)),
                    ("L Shoulder", (13, 11, 23)),
                    ("R Shoulder", (14, 12, 24)),
                ]
                panel_lines = []
                for name, (a, b, c) in display_joints:
                    if lms[a][2] > 0.4 and lms[b][2] > 0.4 and lms[c][2] > 0.4:
                        angle = detector.calculate_angle(lms, a, b, c)
                        panel_lines.append(f"{name}: {int(angle)}")

                for i, text in enumerate(panel_lines):
                    cv2.putText(
                        frame,
                        text,
                        (10, 60 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

            cv2.imshow("Pose Angles", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                cv2.imwrite("pose_angles_screenshot.png", frame)

    cap.release()
    cv2.destroyAllWindows()
