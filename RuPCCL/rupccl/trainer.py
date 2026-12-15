"""Parameter-budget training used by the experiment suites."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


BATCH_SIZE = 256
SPLIT_DEPTH = 1


@dataclass(frozen=True)
class BudgetStepResult:
    phase: str
    split_count: int
    merge_count: int


class UpscaleDownscaleTrainer:
    """Implement the phase schedule in Paper Algorithm 1.

    ``phase == "upscale"`` is the paper's ``splitting`` flag. The two stored
    thresholds correspond to ``N_max`` and ``N_downsize``. See
    ``docs/PSEUDOCODE_MAP.md`` for a line-by-line mapping.
    """

    def __init__(
        self,
        circuit: Any,
        *,
        max_param_size: int,
        upscaling_param_float: float,
        downscaling_param_float: float,
        decay_factor: float,
    ):
        if max_param_size <= 0:
            raise ValueError("max_param_size must be positive.")
        if upscaling_param_float < 1.0:
            raise ValueError("upscaling_param_float must be at least 1.")
        if not 0.0 < downscaling_param_float <= 1.0:
            raise ValueError("downscaling_param_float must be in (0, 1].")
        if not 0.0 <= decay_factor <= 1.0:
            raise ValueError("decay_factor must be in [0, 1].")

        self.circuit = circuit
        self.upscale_threshold = (
            int(max_param_size) * float(upscaling_param_float)
        )
        self.downscale_threshold = (
            int(max_param_size) * float(downscaling_param_float)
        )
        self.decay_factor = float(decay_factor)
        self.phase = "upscale"
        self.steps = 0

    def step(self, chunk: np.ndarray) -> BudgetStepResult:
        split_count = 0
        merge_count = 0

        if self.steps > 0:
            # Paper Algorithm 1, line 14. Applying decay immediately before the
            # next structural action is equivalent to applying it after the
            # preceding update: every sufficient statistic receives the same
            # multiplicative factor before it is used by split or merge.
            self.circuit.decay_statistics(self.decay_factor)
            parameters = self.circuit.count_parameters()
            if self.phase == "downscale" or parameters > self.upscale_threshold:
                # Paper Algorithm 1, lines 7--12: leave the splitting phase above
                # N_max, merge once per step, and resume below N_downsize.
                self.phase = "downscale"
                merge_count = self.circuit.merge()
                if self.circuit.count_parameters() <= self.downscale_threshold:
                    self.phase = "upscale"
            else:
                # Paper Algorithm 1, lines 3--6. ``Circuit.split`` consumes the
                # (edge, variable) candidate found during the preceding update.
                self.circuit.split(max_depth=SPLIT_DEPTH)
                split_count = 1

        # Paper Algorithm 1, lines 2 and 13. The first chunk only initializes the
        # statistics because no split candidate exists before any data arrive.
        train_circuit_on_data(self.circuit, chunk)
        self.steps += 1
        return BudgetStepResult(
            phase=self.phase,
            split_count=split_count,
            merge_count=merge_count,
        )


def train_circuit_on_data(circuit: Any, data: np.ndarray) -> None:
    """Update a circuit in the suite's fixed 256-row batches."""
    for start in range(0, data.shape[0], BATCH_SIZE):
        circuit.update(data[start : start + BATCH_SIZE])


__all__ = [
    "BudgetStepResult",
    "UpscaleDownscaleTrainer",
    "train_circuit_on_data",
]
