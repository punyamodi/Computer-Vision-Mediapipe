import cv2

from src.detectors.hands import HandTracker
from src.utils.fps import FPSCounter
from src.utils.drawing import put_fps

FINGER_LABELS = {0: "Zero", 1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}


def run(camera_index: int = 0) -> None:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_index}")

    fps_counter = FPSCounter()

    with HandTracker(max_num_hands=2) as tracker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame, hand_results = tracker.process(frame)
            fps = fps_counter.tick()
            put_fps(frame, fps)

            for i, hand in enumerate(hand_results):
                label = FINGER_LABELS.get(hand.finger_count, str(hand.finger_count))
                cv2.putText(
                    frame,
                    f"{hand.handedness}: {label} ({hand.finger_count})",
                    (10, 60 + i * 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow("Finger Counter", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                cv2.imwrite("finger_counter_screenshot.png", frame)

    cap.release()
    cv2.destroyAllWindows()
