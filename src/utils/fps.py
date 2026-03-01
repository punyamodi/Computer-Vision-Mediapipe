import time


class FPSCounter:
    def __init__(self):
        self._prev_time = time.perf_counter()
        self._fps = 0.0

    def tick(self) -> float:
        now = time.perf_counter()
        elapsed = now - self._prev_time
        self._prev_time = now
        if elapsed > 0:
            self._fps = 1.0 / elapsed
        return self._fps

    @property
    def fps(self) -> float:
        return self._fps
