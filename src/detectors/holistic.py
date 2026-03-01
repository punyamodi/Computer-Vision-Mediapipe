from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from .base import BaseDetector


@dataclass
class HolisticResult:
    pose_landmarks: Optional[List[Tuple[int, int, float]]]
    left_hand_landmarks: Optional[List[Tuple[int, int, float]]]
    right_hand_landmarks: Optional[List[Tuple[int, int, float]]]
    face_landmarks: Optional[List[Tuple[int, int, float]]]


class HolisticDetector(BaseDetector):
    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        self._mp_holistic = mp.solutions.holistic
        self._draw = mp.solutions.drawing_utils
        self._draw_styles = mp.solutions.drawing_styles
        self._detector = self._mp_holistic.Holistic(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, HolisticResult]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._detector.process(rgb)
        output = frame.copy()

        if results.pose_landmarks:
            self._draw.draw_landmarks(
                output,
                results.pose_landmarks,
                self._mp_holistic.POSE_CONNECTIONS,
                self._draw_styles.get_default_pose_landmarks_style(),
            )

        if results.left_hand_landmarks:
            self._draw.draw_landmarks(
                output,
                results.left_hand_landmarks,
                self._mp_holistic.HAND_CONNECTIONS,
                self._draw.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4),
                self._draw.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2),
            )

        if results.right_hand_landmarks:
            self._draw.draw_landmarks(
                output,
                results.right_hand_landmarks,
                self._mp_holistic.HAND_CONNECTIONS,
                self._draw.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=4),
                self._draw.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2),
            )

        if results.face_landmarks:
            self._draw.draw_landmarks(
                output,
                results.face_landmarks,
                self._mp_holistic.FACEMESH_CONTOURS,
                self._draw.DrawingSpec(color=(80, 110, 10), thickness=1, circle_radius=1),
                self._draw.DrawingSpec(color=(80, 256, 121), thickness=1, circle_radius=1),
            )

        h, w = frame.shape[:2]

        def to_pixels(lms_proto) -> Optional[List[Tuple[int, int, float]]]:
            if lms_proto is None:
                return None
            return [
                (
                    int(lm.x * w),
                    int(lm.y * h),
                    float(lm.visibility) if hasattr(lm, "visibility") else 1.0,
                )
                for lm in lms_proto.landmark
            ]

        active = sum(
            x is not None
            for x in [
                results.pose_landmarks,
                results.left_hand_landmarks,
                results.right_hand_landmarks,
                results.face_landmarks,
            ]
        )
        cv2.putText(
            output,
            f"Active detectors: {active}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )

        return output, HolisticResult(
            pose_landmarks=to_pixels(results.pose_landmarks),
            left_hand_landmarks=to_pixels(results.left_hand_landmarks),
            right_hand_landmarks=to_pixels(results.right_hand_landmarks),
            face_landmarks=to_pixels(results.face_landmarks),
        )

    def release(self) -> None:
        self._detector.close()
