import math
import sys
from typing import Optional, Tuple

import cv2
import numpy as np

from src.detectors.hands import HandTracker
from src.utils.fps import FPSCounter
from src.utils.drawing import put_fps


def _init_volume_control() -> Tuple[Optional[object], float, float]:
    if sys.platform != "win32":
        return None, 0.0, 100.0
    try:
        from ctypes import cast, POINTER
        from comtypes import CLSCTX_ALL
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

        devices = AudioUtilities.GetSpeakers()
        interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        volume = cast(interface, POINTER(IAudioEndpointVolume))
        vol_range = volume.GetVolumeRange()
        return volume, float(vol_range[0]), float(vol_range[1])
    except Exception:
        return None, -65.25, 0.0


def run(camera_index: int = 0) -> None:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_index}")

    fps_counter = FPSCounter()
    volume_ctrl, vol_min, vol_max = _init_volume_control()

    with HandTracker(max_num_hands=1) as tracker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame, hand_results = tracker.process(frame)
            fps = fps_counter.tick()
            put_fps(frame, fps)

            if hand_results:
                hand = hand_results[0]
                thumb = hand.landmarks[4]
                index = hand.landmarks[8]

                cx = (thumb[0] + index[0]) // 2
                cy = (thumb[1] + index[1]) // 2
                dist = math.hypot(index[0] - thumb[0], index[1] - thumb[1])

                cv2.circle(frame, thumb[:2], 10, (255, 0, 255), -1)
                cv2.circle(frame, index[:2], 10, (255, 0, 255), -1)
                cv2.line(frame, thumb[:2], index[:2], (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 8, (0, 255, 0), -1)

                vol_pct = float(np.interp(dist, [20.0, 220.0], [0.0, 100.0]))
                vol_db = float(np.interp(dist, [20.0, 220.0], [vol_min, vol_max]))

                if volume_ctrl is not None:
                    try:
                        volume_ctrl.SetMasterVolumeLevel(vol_db, None)
                    except Exception:
                        pass

                bar_x, bar_y, bar_w, bar_h = 30, 100, 28, 200
                filled = int(bar_h * vol_pct / 100)
                cv2.rectangle(
                    frame,
                    (bar_x, bar_y),
                    (bar_x + bar_w, bar_y + bar_h),
                    (180, 180, 180),
                    2,
                )
                cv2.rectangle(
                    frame,
                    (bar_x, bar_y + bar_h - filled),
                    (bar_x + bar_w, bar_y + bar_h),
                    (0, 230, 0),
                    -1,
                )
                cv2.putText(
                    frame,
                    f"{int(vol_pct)}%",
                    (bar_x - 5, bar_y + bar_h + 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

                if volume_ctrl is None:
                    cv2.putText(
                        frame,
                        "Volume API unavailable",
                        (10, frame.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 100, 255),
                        1,
                        cv2.LINE_AA,
                    )

            cv2.imshow("Volume Control", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                cv2.imwrite("volume_control_screenshot.png", frame)

    cap.release()
    cv2.destroyAllWindows()
