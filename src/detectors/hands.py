from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from .base import BaseDetector

FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_PIPS = [3, 6, 10, 14, 18]


@dataclass
class HandResult:
    landmarks: List[Tuple[int, int, float]]
    handedness: str
    fingers_up: List[bool]

    @property
    def finger_count(self) -> int:
        return sum(self.fingers_up)


def _compute_fingers_up(
    landmarks: List[Tuple[int, int, float]], handedness: str
) -> List[bool]:
    fingers: List[bool] = []
    if handedness == "Right":
        fingers.append(landmarks[FINGER_TIPS[0]][0] > landmarks[FINGER_PIPS[0]][0])
    else:
        fingers.append(landmarks[FINGER_TIPS[0]][0] < landmarks[FINGER_PIPS[0]][0])
    for i in range(1, 5):
        fingers.append(landmarks[FINGER_TIPS[i]][1] < landmarks[FINGER_PIPS[i]][1])
    return fingers


class HandTracker(BaseDetector):
    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
    ):
        self._mp_hands = mp.solutions.hands
        self._draw = mp.solutions.drawing_utils
        self._tracker = self._mp_hands.Hands(
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, List[HandResult]]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._tracker.process(rgb)
        output = frame.copy()
        hand_results: List[HandResult] = []

        if results.multi_hand_landmarks:
            h, w = frame.shape[:2]
            for idx, hand_lms in enumerate(results.multi_hand_landmarks):
                self._draw.draw_landmarks(
                    output, hand_lms, self._mp_hands.HAND_CONNECTIONS
                )
                handedness = results.multi_handedness[idx].classification[0].label
                lms: List[Tuple[int, int, float]] = [
                    (int(lm.x * w), int(lm.y * h), float(lm.z))
                    for lm in hand_lms.landmark
                ]
                fingers = _compute_fingers_up(lms, handedness)
                hand_results.append(
                    HandResult(landmarks=lms, handedness=handedness, fingers_up=fingers)
                )
                cx, cy = lms[0][0], lms[0][1]
                cv2.putText(
                    output,
                    f"{handedness}: {sum(fingers)}",
                    (cx - 30, max(0, cy - 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

        return output, hand_results

    def get_landmark(
        self, landmarks: List[Tuple[int, int, float]], landmark_id: int
    ) -> Optional[Tuple[int, int, float]]:
        if 0 <= landmark_id < len(landmarks):
            return landmarks[landmark_id]
        return None

    def release(self) -> None:
        self._tracker.close()
