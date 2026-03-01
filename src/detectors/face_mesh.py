from dataclasses import dataclass
from typing import List, Tuple

import cv2
import mediapipe as mp
import numpy as np

from .base import BaseDetector


@dataclass
class FaceMeshResult:
    landmarks: List[Tuple[int, int, float]]


class FaceMeshDetector(BaseDetector):
    def __init__(
        self,
        max_num_faces: int = 2,
        refine_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        self._mp_face_mesh = mp.solutions.face_mesh
        self._draw = mp.solutions.drawing_utils
        self._detector = self._mp_face_mesh.FaceMesh(
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._contour_spec = self._draw.DrawingSpec(
            color=(0, 255, 0), thickness=1, circle_radius=1
        )
        self._landmark_spec = self._draw.DrawingSpec(
            color=(0, 180, 0), thickness=1, circle_radius=1
        )
        self._iris_spec = self._draw.DrawingSpec(
            color=(0, 165, 255), thickness=1, circle_radius=1
        )

    def process(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, List[FaceMeshResult]]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._detector.process(rgb)
        output = frame.copy()
        face_results: List[FaceMeshResult] = []

        if results.multi_face_landmarks:
            h, w = frame.shape[:2]
            for face_lms in results.multi_face_landmarks:
                self._draw.draw_landmarks(
                    output,
                    face_lms,
                    self._mp_face_mesh.FACEMESH_CONTOURS,
                    self._landmark_spec,
                    self._contour_spec,
                )
                if hasattr(self._mp_face_mesh, "FACEMESH_IRISES"):
                    self._draw.draw_landmarks(
                        output,
                        face_lms,
                        self._mp_face_mesh.FACEMESH_IRISES,
                        None,
                        self._iris_spec,
                    )
                lms = [
                    (int(lm.x * w), int(lm.y * h), float(lm.z))
                    for lm in face_lms.landmark
                ]
                face_results.append(FaceMeshResult(landmarks=lms))

            cv2.putText(
                output,
                f"Faces: {len(results.multi_face_landmarks)}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )

        return output, face_results

    def release(self) -> None:
        self._detector.close()
