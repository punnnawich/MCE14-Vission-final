import time
from collections import deque

__all__ = ["LatencyProfiler"]


class LatencyProfiler:
    def __init__(self, window_size=30):
        self.window_size = window_size
        self.stages = {}
        self.history = {}
        self.frame_start = None

    def start_frame(self):
        self.frame_start = time.perf_counter()
        self.stages.clear()

    def start_stage(self, stage_name):
        self.stages[stage_name] = time.perf_counter()

    def end_stage(self, stage_name):
        if stage_name in self.stages:
            duration_ms = (time.perf_counter() - self.stages[stage_name]) * 1000.0
            if stage_name not in self.history:
                self.history[stage_name] = deque(maxlen=self.window_size)
            self.history[stage_name].append(duration_ms)

    def end_frame(self):
        if self.frame_start is not None:
            duration_ms = (time.perf_counter() - self.frame_start) * 1000.0
            stage_name = "Total Pipeline"
            if stage_name not in self.history:
                self.history[stage_name] = deque(maxlen=self.window_size)
            self.history[stage_name].append(duration_ms)

    def get_latest(self):
        latest = {}
        for name, deq in self.history.items():
            if len(deq) > 0:
                latest[name] = deq[-1]
        return latest


if __name__ == "__main__":
    pass
