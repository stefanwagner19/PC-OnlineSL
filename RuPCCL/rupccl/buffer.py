from __future__ import annotations

import random
from collections import deque

import numpy as np

from .sum_tree import SumTree


class Buffer:
    def __init__(self, buffer_size: int, eviction: str = "fifo"):
        if buffer_size <= 0:
            raise ValueError("buffer_size must be positive")
        if eviction not in {"fifo", "weighted"}:
            raise ValueError("eviction must be 'fifo' or 'weighted'")

        self.buffer_size = int(buffer_size)
        self.eviction = eviction
        if eviction == "weighted":
            self.buffer = SumTree(self.buffer_size)
        else:
            self.buffer = deque()

    def add(self, points: np.ndarray) -> None:
        if isinstance(points, np.ndarray) and points.ndim == 1:
            points = points[np.newaxis, :]
        elif not (isinstance(points, np.ndarray) and points.ndim == 2):
            raise ValueError("Expected 1D or 2D numpy array")

        if len(points) > self.buffer_size:
            points = points[-self.buffer_size :]

        overflow = len(self.buffer) + len(points) - self.buffer_size

        for point in points:
            if self.eviction == "fifo":
                if overflow > 0:
                    self.evict(1)
                    overflow -= 1
                self.buffer.append(point)
            else:
                if overflow > 0:
                    update_idx = self.evict(1)
                    overflow -= 1
                    self.buffer.update(update_idx, 0)
                    self.buffer.values[update_idx] = point
                else:
                    self.buffer.add(point, 0)

        if self.eviction == "weighted":
            self.buffer.increment_weights()

    def evict(self, num_evictions: int):
        if self.eviction == "weighted":
            if self.buffer.weights[0] == 0:
                return self.buffer.write
            return self.buffer.retrieve(random.uniform(0, self.buffer.weights[0]))

        for _ in range(min(num_evictions, len(self.buffer))):
            self.buffer.popleft()
        return None

    def get_data(self) -> np.ndarray:
        if self.eviction == "fifo":
            return np.array(self.buffer)
        return self.buffer.get_values()

    def clear(self) -> None:
        if self.eviction == "weighted":
            self.buffer = SumTree(self.buffer_size)
        else:
            self.buffer.clear()


__all__ = ["Buffer"]
