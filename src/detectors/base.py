from abc import ABC, abstractmethod

import numpy as np


class BaseDetector(ABC):
    @abstractmethod
    def process(self, frame: np.ndarray):
        pass

    @abstractmethod
    def release(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
