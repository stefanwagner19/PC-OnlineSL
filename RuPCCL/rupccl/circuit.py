"""Small Python façade for the RuPCCL native circuit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._core_loader import RustCircuitCore
from .vtree import VTree


@dataclass(frozen=True)
class _Initialization:
    max_splits: int
    minimum_iterations_until_merge: int
    minimum_iterations_until_repeat_split: int
    weight_pseudocount: float
    max_merges_per_merge: int
    expected_n_variables: int


class Circuit:
    """An online probabilistic circuit backed by Rust."""

    def __init__(
        self,
        core: RustCircuitCore | None,
        delayed_initialization: _Initialization | None = None,
    ):
        self._core = core
        self._delayed_initialization = delayed_initialization

    @staticmethod
    def init_from_vtree(
        vtree: VTree,
        *,
        max_splits: int = 200,
        minimum_iterations_until_merge: int = 50,
        minimum_iterations_until_repeat_split: int = 50,
        clt_initialization: bool = False,
        weight_pseudocount: float = 0.0,
        max_merges_per_merge: int = 1,
    ) -> "Circuit":
        """Initialize from an explicit vtree as described in Paper Section 3.1.

        ``clt_initialization`` selects the CLT-shaped circuit construction used
        by the random-CLT experiment; it does not change the supplied vtree.
        """
        weight_pseudocount = _non_negative_finite(
            "weight_pseudocount",
            weight_pseudocount,
        )
        core = RustCircuitCore.init_from_vtree(
            vtree._core,
            int(max_splits),
            int(minimum_iterations_until_merge),
            int(minimum_iterations_until_repeat_split),
            bool(clt_initialization),
            weight_pseudocount,
            int(max_merges_per_merge),
        )
        return Circuit(core)

    @staticmethod
    def init_data_clt(
        n_variables: int,
        *,
        max_splits: int = 200,
        minimum_iterations_until_merge: int = 50,
        minimum_iterations_until_repeat_split: int = 50,
        weight_pseudocount: float = 0.0,
        max_merges_per_merge: int = 1,
    ) -> "Circuit":
        """Initialize the Paper Section 3.1 data CLT on the first batch."""
        n_variables = int(n_variables)
        if n_variables <= 0:
            raise ValueError("n_variables must be positive.")
        return Circuit(
            None,
            _Initialization(
                max_splits=int(max_splits),
                minimum_iterations_until_merge=int(
                    minimum_iterations_until_merge
                ),
                minimum_iterations_until_repeat_split=int(
                    minimum_iterations_until_repeat_split
                ),
                weight_pseudocount=_non_negative_finite(
                    "weight_pseudocount",
                    weight_pseudocount,
                ),
                max_merges_per_merge=int(max_merges_per_merge),
                expected_n_variables=n_variables,
            ),
        )

    def update(self, x: Any) -> None:
        """Update sufficient statistics and weights from a binary batch."""
        batch = _binary_matrix(x)
        self._ensure_core(batch).update(batch)

    def _initialize_data_clt(self, x: Any) -> None:
        """Construct a delayed data CLT without applying a learning update."""

        batch = _binary_matrix(x)
        if self._core is not None or self._delayed_initialization is None:
            raise RuntimeError("Only an uninitialized data CLT can be seeded.")
        self._ensure_core(batch)

    def forward_log(self, x: Any) -> np.ndarray:
        """Evaluate row-wise log probabilities without changing the circuit."""
        batch = _binary_matrix(x)
        return np.asarray(
            self._ensure_core().forward_log(batch),
            dtype=np.float64,
        )

    def split(self, max_depth: int = 1) -> None:
        """Apply one fixed-depth split selected during the latest update."""
        self._ensure_core().split(int(max_depth))

    def merge(self) -> int:
        """Merge the eligible pair with the smallest normalized JD."""
        return int(self._ensure_core().merge())

    def decay_statistics(self, decay_factor: float) -> None:
        """Multiply accumulated sufficient statistics by ``decay_factor``."""
        decay_factor = float(decay_factor)
        if not np.isfinite(decay_factor) or not 0.0 <= decay_factor <= 1.0:
            raise ValueError("decay_factor must be finite and in [0, 1].")
        self._ensure_core().decay_statistics(decay_factor)

    def count_parameters(self) -> int:
        """Count stored weights on unique reachable sum nodes."""
        return int(self._ensure_core().count_parameters())

    def count_nodes(self) -> int:
        return int(self._ensure_core().count_nodes())

    def _ensure_core(
        self,
        first_batch: np.ndarray | None = None,
    ) -> RustCircuitCore:
        if self._core is not None:
            return self._core
        if self._delayed_initialization is None or first_batch is None:
            raise RuntimeError(
                "The data CLT is initialized by its first update batch."
            )

        initialization = self._delayed_initialization
        if first_batch.shape[1] != initialization.expected_n_variables:
            raise ValueError(
                "Update width does not match the configured variable count: "
                f"expected {initialization.expected_n_variables}, "
                f"got {first_batch.shape[1]}."
            )
        vtree = VTree._from_data(first_batch)
        self._core = Circuit.init_from_vtree(
            vtree,
            max_splits=initialization.max_splits,
            minimum_iterations_until_merge=(
                initialization.minimum_iterations_until_merge
            ),
            minimum_iterations_until_repeat_split=(
                initialization.minimum_iterations_until_repeat_split
            ),
            clt_initialization=True,
            weight_pseudocount=initialization.weight_pseudocount,
            max_merges_per_merge=initialization.max_merges_per_merge,
        )._core
        self._delayed_initialization = None
        return self._core


def _binary_matrix(x: Any) -> np.ndarray:
    array = np.asarray(x)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError(
            f"Expected a 1D or 2D binary array, got shape {array.shape!r}."
        )
    if array.shape[1] == 0:
        raise ValueError("Binary input must contain at least one variable.")
    if array.dtype == np.bool_:
        output = array
    else:
        if not np.all((array == 0) | (array == 1)):
            raise ValueError("Binary input entries must be zero or one.")
        output = array.astype(np.int8, copy=False)
    return (
        output
        if output.flags.c_contiguous
        else np.ascontiguousarray(output)
    )


def _non_negative_finite(name: str, value: float) -> float:
    value = float(value)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return value
