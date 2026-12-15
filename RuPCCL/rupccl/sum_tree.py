from __future__ import annotations

import numpy as np


class SumTree:
    def __init__(self, capacity: int):
        self.capacity = 1 << (capacity - 1).bit_length()
        self.weights = np.zeros(self.capacity * 2 - 1)
        self.values = np.full(
            shape=self.capacity * 2 - 1,
            fill_value=None,
            dtype=object,
        )
        self.write = self.capacity - 1

    def retrieve(self, target: float) -> int:
        cur = 0
        left = cur * 2 + 1
        right = cur * 2 + 2
        end = self.capacity * 2 - 1
        while left < end:
            if target < self.weights[left]:
                cur = left
            else:
                cur = right
                target -= self.weights[left]
            left = cur * 2 + 1
            right = cur * 2 + 2
        return cur

    def add(self, value: np.ndarray, weight: float) -> None:
        self.values[self.write] = value
        self.update(self.write, weight)
        self.write += 1

    def update(self, idx: int, weight: float) -> None:
        self.weights[idx] = weight
        parent = (idx - 1) // 2

        while parent >= 0:
            left = 2 * parent + 1
            right = 2 * parent + 2
            self.weights[parent] = self.weights[left] + self.weights[right]
            parent = (parent - 1) // 2

    def increment_weights(self) -> None:
        for i in range(self.capacity - 1, self.capacity * 2 - 1):
            if self.values[i] is not None:
                self.weights[i] += 1

        end = self.capacity * 2 - 1
        for i in range(self.capacity * 2 - 2, -1, -1):
            left = 2 * i + 1
            right = 2 * i + 2
            if left >= end:
                continue
            self.weights[i] = self.weights[left] + self.weights[right]

    def get_values(self) -> np.ndarray:
        vals = self.values[self.capacity - 1 : self.write]
        valid = [v for v in vals if v is not None]
        return np.vstack(valid) if valid else np.empty((0,), dtype=float)

    def __len__(self) -> int:
        return self.write - (self.capacity - 1)


__all__ = ["SumTree"]
