"""Building blocks shared by the experiment scripts.

The learner itself lives in the ``rupccl`` package (see ``RuPCCL/``). This
module only adds what the experiments need around it: the three circuit
initializations, the training schedules, evaluation in bits per dimension,
and result logging.
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

try:
    from rupccl import Buffer, Circuit, UpscaleDownscaleTrainer, VTree, train_circuit_on_data
    from rupccl.trainer import BATCH_SIZE, SPLIT_DEPTH
except ImportError as error:  # pragma: no cover - installation hint
    raise SystemExit(
        "The rupccl package is not installed. From the repository root, run:\n"
        "    pip install ./RuPCCL\n"
        f"({error})"
    ) from error


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

# Settings shared by all experiments in the paper.
EVALUATION_BATCH_SIZE = 4096
WEIGHT_PSEUDOCOUNT = 1e-8
MIN_UPDATES_BEFORE_MERGE = 5     # updates before the branches of a new split may be merged
MIN_UPDATES_BEFORE_RESPLIT = 20  # passed on as in the paper; the current core does not apply it
MAX_SPLITS = 1_000_000           # effectively unlimited; size is capped by N_max

INITIALIZATIONS = ("random_vtree", "random_vtree_clt", "data_clt")


def seed_everything(seed: int) -> None:
    """Seed the generators that determine the random vtree initialization."""

    random.seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Circuit initialization (paper: "Circuit Initialization")
# ---------------------------------------------------------------------------

def make_circuit(
    initialization: str,
    n_variables: int,
    *,
    min_updates_before_resplit: int = MIN_UPDATES_BEFORE_RESPLIT,
    min_updates_before_merge: int = MIN_UPDATES_BEFORE_MERGE,
) -> Circuit:
    """Create an initial circuit.

    ``random_vtree``      fully factorized circuit over a random balanced vtree
    ``random_vtree_clt``  random vtree compiled with CLT-style conditioning
    ``data_clt``          Chow-Liu tree learned from data; call
                          :func:`fit_data_clt` with the first chunk before
                          training
    """

    settings = {
        "max_splits": MAX_SPLITS,
        "minimum_iterations_until_merge": min_updates_before_merge,
        "minimum_iterations_until_repeat_split": min_updates_before_resplit,
        "weight_pseudocount": WEIGHT_PSEUDOCOUNT,
        "max_merges_per_merge": 1,
    }
    if initialization == "random_vtree":
        return Circuit.init_from_vtree(
            VTree.random_balanced_vtree(n_variables),
            clt_initialization=False,
            **settings,
        )
    if initialization == "random_vtree_clt":
        return Circuit.init_from_vtree(
            VTree.random_vtree(n_variables),
            clt_initialization=True,
            **settings,
        )
    if initialization == "data_clt":
        return Circuit.init_data_clt(n_variables, **settings)
    raise ValueError(f"Unknown initialization: {initialization}")


def fit_data_clt(circuit: Circuit, first_chunk: np.ndarray) -> None:
    """Build the data-driven CLT structure from the first chunk of the stream.

    Offline this is the whole training set; in a stream it is only the first
    chunk, because later data is not available yet.
    """

    circuit._initialize_data_clt(first_chunk)


# ---------------------------------------------------------------------------
# Training schedules (paper: Algorithm 1)
# ---------------------------------------------------------------------------

class SplitOnlyTrainer:
    """Algorithm 1 without the merge branch: grow until ``n_max`` is exceeded."""

    def __init__(self, circuit: Circuit, *, n_max: int, decay: float) -> None:
        self.circuit = circuit
        self.n_max = n_max
        self.decay = decay
        self.phase = "upscale"
        self.steps = 0

    def step(self, chunk: np.ndarray) -> tuple[int, int]:
        """Process one chunk and return the number of (splits, merges)."""

        splits = 0
        if self.steps:
            self.circuit.decay_statistics(self.decay)
            if self.circuit.count_parameters() <= self.n_max:
                self.circuit.split(max_depth=SPLIT_DEPTH)
                splits = 1
            else:
                self.phase = "size_limit"
        train_circuit_on_data(self.circuit, chunk)
        self.steps += 1
        return splits, 0


class SplitMergeTrainer:
    """Algorithm 1: split up to ``n_max``, then merge down to ``n_downsize``.

    Thin wrapper around :class:`rupccl.UpscaleDownscaleTrainer`, which holds
    the commented implementation of the pseudocode.
    """

    def __init__(
        self,
        circuit: Circuit,
        *,
        n_max: int,
        n_downsize: int,
        decay: float,
    ) -> None:
        if not 0 < n_downsize <= n_max:
            raise ValueError("Merging needs 0 < n_downsize <= n_max.")
        self._trainer = UpscaleDownscaleTrainer(
            circuit,
            max_param_size=n_max,
            upscaling_param_float=1.0,
            downscaling_param_float=n_downsize / n_max,
            decay_factor=decay,
        )
        # The library derives this threshold from a ratio; pin the exact value.
        self._trainer.downscale_threshold = n_downsize

    @property
    def phase(self) -> str:
        return self._trainer.phase

    def step(self, chunk: np.ndarray) -> tuple[int, int]:
        result = self._trainer.step(chunk)
        return result.split_count, result.merge_count


class FixedStructureTrainer:
    """Control: update parameters only and never change the structure."""

    phase = "fixed_structure"

    def __init__(self, circuit: Circuit, *, decay: float) -> None:
        self.circuit = circuit
        self.decay = decay
        self.steps = 0

    def step(self, chunk: np.ndarray) -> tuple[int, int]:
        if self.steps:
            self.circuit.decay_statistics(self.decay)
        train_circuit_on_data(self.circuit, chunk)
        self.steps += 1
        return 0, 0


class HistoricalReplayTrainer:
    """Control: recompute all flow statistics exactly from the full history.

    The regular learner redistributes its stored statistics when it splits,
    which approximates the joint flows. This control instead discards the
    statistics after every step and recomputes them from every row presented
    so far, so it isolates the effect of that approximation. Its cost grows
    with the length of the stream.
    """

    phase = "upscale"

    def __init__(self, circuit: Circuit, *, n_max: int) -> None:
        self.circuit = circuit
        self.n_max = n_max
        self.history: list[np.ndarray] = []

    def step(self, chunk: np.ndarray) -> tuple[int, int]:
        splits = 0
        if self.history:
            if self.circuit.count_parameters() <= self.n_max:
                self.circuit.split(max_depth=SPLIT_DEPTH)
                splits = 1
            else:
                self.phase = "size_limit"
        self.history.append(chunk)
        self.circuit.decay_statistics(0.0)
        # The learner counts update calls as iterations. Use as many calls as
        # a regular step on this chunk would, so that counter is unchanged.
        n_updates = -(-chunk.shape[0] // BATCH_SIZE)
        for rows in np.array_split(np.concatenate(self.history), n_updates):
            self.circuit.update(rows)
        return splits, 0


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def log_likelihoods(circuit: Circuit, data: np.ndarray) -> np.ndarray:
    """Return the natural-log likelihood of every row."""

    result = np.empty(data.shape[0], dtype=np.float64)
    for start in range(0, data.shape[0], EVALUATION_BATCH_SIZE):
        stop = start + EVALUATION_BATCH_SIZE
        result[start:stop] = circuit.forward_log(data[start:stop])
    return result


def bpd(log_likelihoods_: np.ndarray, n_variables: int) -> float:
    """Convert log likelihoods to bits per dimension (lower is better)."""

    if log_likelihoods_.size == 0:
        return float("nan")
    if np.any(np.isneginf(log_likelihoods_)):
        return float("inf")
    return float(-log_likelihoods_.mean() / (np.log(2.0) * n_variables))


# ---------------------------------------------------------------------------
# Result logging
# ---------------------------------------------------------------------------

class Run:
    """One output directory holding ``config.json`` and ``metrics.csv``.

    ``summary.json`` is written by :meth:`finish` and marks the run as
    complete, which is what ``--skip-existing`` looks for.
    """

    def __init__(self, directory: Path, config: dict, *, skip_existing: bool = False) -> None:
        self.directory = Path(directory)
        if skip_existing and self.is_complete(self.directory):
            print(f"Skipping completed run: {self.directory}")
            raise SystemExit(0)
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "summary.json").unlink(missing_ok=True)
        _write_json(self.directory / "config.json", config)
        self._handles: dict[str, object] = {}
        self._writers: dict[str, csv.DictWriter] = {}
        self._last_row: dict[str, object] = {}
        print(f"Writing results to {self.directory}")

    @staticmethod
    def is_complete(directory: Path) -> bool:
        return (Path(directory) / "summary.json").is_file()

    def log(self, row: dict[str, object], filename: str = "metrics.csv") -> None:
        """Append one row; the first row of a file defines its columns."""

        if filename not in self._writers:
            handle = (self.directory / filename).open("w", newline="", encoding="utf-8")
            self._handles[filename] = handle
            self._writers[filename] = csv.DictWriter(handle, fieldnames=list(row))
            self._writers[filename].writeheader()
        self._writers[filename].writerow(row)
        self._handles[filename].flush()
        if filename == "metrics.csv":
            self._last_row = row

    def finish(self, **summary: object) -> None:
        """Close the result files and record the final metrics."""

        for handle in self._handles.values():
            handle.close()
        _write_json(self.directory / "summary.json", {**summary, "final": self._last_row})


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def config_from_args(args, **extra: object) -> dict:
    """Record the command line and resolved settings of a run."""

    return {"command": " ".join(sys.argv), **vars(args), **extra}
