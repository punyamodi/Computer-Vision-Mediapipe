from dataclasses import dataclass, field
from typing import List, Tuple

import cv2
import mediapipe as mp
import numpy as np

from .base import BaseDetector


@dataclass
class FaceDetectionResult:
    bbox: Tuple[int, int, int, int]
    confidence: float
    keypoints: List[Tuple[int, int]] = field(default_factory=list)


class FaceDetector(BaseDetector):
    def __init__(self, model_selection: int = 0, min_detection_confidence: float = 0.5):
        self._mp_face = mp.solutions.face_detection
        self._draw = mp.solutions.drawing_utils
        self._detector = self._mp_face.FaceDetection(
            model_selection=model_selection,
            min_detection_confidence=min_detection_confidence,
        )

    def process(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, List[FaceDetectionResult]]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._detector.process(rgb)
        output = frame.copy()
        detections: List[FaceDetectionResult] = []

        if results.detections:
            h, w = frame.shape[:2]
            for det in results.detections:
                self._draw.draw_detection(output, det)
                bb = det.location_data.relative_bounding_box
                x = max(0, int(bb.xmin * w))
                y = max(0, int(bb.ymin * h))
                bw = int(bb.width * w)
                bh = int(bb.height * h)
                confidence = float(det.score[0])
                kps = [
                    (int(kp.x * w), int(kp.y * h))
                    for kp in det.location_data.relative_keypoints
                ]
                detections.append(
                    FaceDetectionResult(
                        bbox=(x, y, bw, bh),
                        confidence=confidence,
                        keypoints=kps,
                    )
                )
                cv2.putText(
                    output,
                    f"{confidence:.2f}",
                    (x, max(0, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )

        if detections:
            cv2.putText(
                output,
                f"Faces: {len(detections)}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )

        return output, detections

    def release(self) -> None:
        self._detector.close()
