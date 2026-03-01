from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from .base import BaseDetector


@dataclass
class PoseResult:
    landmarks: List[Tuple[int, int, float]]
    world_landmarks: List[Tuple[float, float, float]]


def _calculate_angle(
    a: Tuple[int, int, float],
    b: Tuple[int, int, float],
    c: Tuple[int, int, float],
) -> float:
    pa = np.array(a[:2], dtype=float)
    pb = np.array(b[:2], dtype=float)
    pc = np.array(c[:2], dtype=float)
    ba = pa - pb
    bc = pc - pb
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


JOINT_ANGLES: List[Tuple[str, Tuple[int, int, int]]] = [
    ("L Elbow", (11, 13, 15)),
    ("R Elbow", (12, 14, 16)),
    ("L Shoulder", (13, 11, 23)),
    ("R Shoulder", (14, 12, 24)),
    ("L Hip", (11, 23, 25)),
    ("R Hip", (12, 24, 26)),
    ("L Knee", (23, 25, 27)),
    ("R Knee", (24, 26, 28)),
]


class PoseDetector(BaseDetector):
    def __init__(
        self,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        self._mp_pose = mp.solutions.pose
        self._draw = mp.solutions.drawing_utils
        self._draw_styles = mp.solutions.drawing_styles
        self._detector = self._mp_pose.Pose(
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process(
        self, frame: np.ndarray, show_angles: bool = False
    ) -> Tuple[np.ndarray, Optional[PoseResult]]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._detector.process(rgb)
        output = frame.copy()

        if not results.pose_landmarks:
            return output, None

        self._draw.draw_landmarks(
            output,
            results.pose_landmarks,
            self._mp_pose.POSE_CONNECTIONS,
            self._draw_styles.get_default_pose_landmarks_style(),
        )

        h, w = frame.shape[:2]
        lms: List[Tuple[int, int, float]] = [
            (int(lm.x * w), int(lm.y * h), float(lm.visibility))
            for lm in results.pose_landmarks.landmark
        ]
        world_lms: List[Tuple[float, float, float]] = [
            (lm.x, lm.y, lm.z)
            for lm in results.pose_world_landmarks.landmark
        ]

        if show_angles:
            for _, (a, b, c) in JOINT_ANGLES:
                if lms[a][2] > 0.5 and lms[b][2] > 0.5 and lms[c][2] > 0.5:
                    angle = _calculate_angle(lms[a], lms[b], lms[c])
                    cv2.putText(
                        output,
                        f"{int(angle)}",
                        (lms[b][0], lms[b][1]),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )

        return output, PoseResult(landmarks=lms, world_landmarks=world_lms)

    def calculate_angle(
        self,
        landmarks: List[Tuple[int, int, float]],
        a: int,
        b: int,
        c: int,
    ) -> float:
        return _calculate_angle(landmarks[a], landmarks[b], landmarks[c])

    def release(self) -> None:
        self._detector.close()
