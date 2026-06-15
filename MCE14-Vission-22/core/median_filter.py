from collections import deque
import numpy as np

from constants import MEDIAN_FILTER_WINDOW

__all__ = ["MedianFilter3D"]


class MedianFilter3D:
    def __init__(self, window_size=MEDIAN_FILTER_WINDOW):
        self.window_size = window_size
        self.buffer = deque(maxlen=window_size)

    def update(self, point_3d):
        if point_3d is None:
            return None
        self.buffer.append(point_3d)
        if len(self.buffer) < 2:
            return point_3d
        arr = np.array(self.buffer)
        return np.median(arr, axis=0)

    def reset(self):
        self.buffer.clear()


if __name__ == "__main__":
    pass
