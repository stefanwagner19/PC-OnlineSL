#!/usr/bin/env python3
"""Merging efficiency: repeated split/merge passes at a fixed final size.

The circuit first completes ``--passes`` upscale/downscale passes between
``--n-max`` and ``--n-downsize``. It then grows to ``--n-target``, its
structure is frozen, and its parameters settle for ``--settle-epochs`` passes
over the full training set. Comparing different numbers of passes at the same
final size shows what merging contributes (Figures 5, 6, 12 and 13).

Examples
--------
    python cli/run_merging_ablation.py --dataset plants --passes 0
    python cli/run_merging_ablation.py --dataset plants --passes 2

Results go to
``results/merging/<dataset>/nmax<N>_ndownsize<N>/passes_<k>/seed_<seed>/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from common import (
    RESULTS_DIR,
    SPLIT_DEPTH,
    Run,
    bpd,
    config_from_args,
    log_likelihoods,
    make_circuit,
    seed_everything,
    train_circuit_on_data,
)
from datasets import DATA_DIR, load_debd
from streams import STREAMS, Stream


class SplitMergePassesTrainer:
    """Run a fixed number of split/merge passes, then grow to a target size.

    Phases: ``upscale`` (split until ``n_max`` is exceeded), ``downscale``
    (merge down to ``n_downsize``), ``final_upscale`` (split up to
    ``n_target``) and ``frozen`` (parameter updates only).
    """

    def __init__(
        self,
        circuit,
        *,
        passes: int,
        n_target: int,
        n_max: int,
        n_downsize: int,
        decay: float,
    ) -> None:
        self.circuit = circuit
        self.passes = passes
        self.n_target = n_target
        self.n_max = n_max
        self.n_downsize = n_downsize
        self.decay = decay
        self.passes_completed = 0
        self.phase = "final_upscale" if passes == 0 else "upscale"
        self.steps = 0

    @property
    def frozen(self) -> bool:
        return self.phase == "frozen"

    def step(self, chunk: np.ndarray) -> tuple[int, int]:
        """Process one chunk and return the number of (splits, merges)."""

        splits = merges = 0
        if self.steps:
            self.circuit.decay_statistics(self.decay)
            if self.phase == "frozen":
                pass
            elif self.phase == "final_upscale":
                if self.circuit.count_parameters() < self.n_target:
                    self.circuit.split(max_depth=SPLIT_DEPTH)
                    splits = 1
                if self.circuit.count_parameters() >= self.n_target:
                    self.phase = "frozen"
            elif self.phase == "downscale" or self.circuit.count_parameters() > self.n_max:
                self.phase = "downscale"
                merges = self.circuit.merge()
                if self.circuit.count_parameters() <= self.n_downsize:
                    self.passes_completed += 1
                    self.phase = (
                        "final_upscale"
                        if self.passes_completed >= self.passes
                        else "upscale"
                    )
            else:
                self.circuit.split(max_depth=SPLIT_DEPTH)
                splits = 1
        train_circuit_on_data(self.circuit, chunk)
        self.steps += 1
        return splits, merges


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", required=True, help="DEBD dataset name, e.g. plants")
    parser.add_argument("--passes", type=int, default=1, help="split/merge passes before the final growth")
    parser.add_argument("--n-target", type=int, default=10_000, help="final circuit size N_target")
    parser.add_argument("--n-max", type=int, default=12_000, help="size N_max at which merging starts")
    parser.add_argument("--n-downsize", type=int, default=8_000, help="size N_downsize at which merging stops")
    parser.add_argument("--settle-epochs", type=int, default=100, help="full-data epochs after the structure is frozen")
    parser.add_argument("--stream", choices=STREAMS, default="clustered")
    parser.add_argument("--decay", type=float, default=0.99, help="decay factor lambda")
    parser.add_argument("--max-steps", type=int, help="stop the structural phase early (for a trial run)")
    parser.add_argument("--seed", type=int, default=42, help="seed of the random initialization")
    parser.add_argument("--stream-seed", type=int, default=42, help="seed of the data ordering")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--skip-existing", action="store_true", help="do nothing if the run is complete")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run = Run(
        args.results_dir
        / "merging"
        / args.dataset
        / f"nmax{args.n_max}_ndownsize{args.n_downsize}"
        / f"passes_{args.passes}"
        / f"seed_{args.seed}",
        config_from_args(args),
        skip_existing=args.skip_existing,
    )

    train, test = load_debd(args.dataset, args.data_dir)
    n_variables = train.shape[1]
    stream = Stream(args.stream, train, test, np.random.default_rng(args.stream_seed))

    seed_everything(args.seed)
    circuit = make_circuit("random_vtree", n_variables)
    trainer = SplitMergePassesTrainer(
        circuit,
        passes=args.passes,
        n_target=args.n_target,
        n_max=args.n_max,
        n_downsize=args.n_downsize,
        decay=args.decay,
    )

    seen_train = np.zeros(train.shape[0], dtype=np.bool_)
    seen_test = np.zeros(test.shape[0], dtype=np.bool_)
    counters = {"step": 0, "n_splits": 0, "n_merges": 0, "train_seconds": 0.0}

    def train_and_log(chunk: np.ndarray, phase: str | None = None, **columns: int) -> None:
        start = perf_counter()
        splits, merges = trainer.step(chunk)
        counters["train_seconds"] += perf_counter() - start
        counters["step"] += 1
        counters["n_splits"] += splits
        counters["n_merges"] += merges
        train_ll = log_likelihoods(circuit, train)
        test_ll = log_likelihoods(circuit, test)
        row = {
            "step": counters["step"],
            **columns,
            "phase": phase or trainer.phase,
            "passes_completed": trainer.passes_completed,
            "n_splits": counters["n_splits"],
            "n_merges": counters["n_merges"],
            "n_parameters": circuit.count_parameters(),
            "n_nodes": circuit.count_nodes(),
            "train_bpd": bpd(train_ll, n_variables),
            "test_bpd": bpd(test_ll, n_variables),
            "seen_train_bpd": bpd(train_ll[seen_train], n_variables),
            "seen_test_bpd": bpd(test_ll[seen_test], n_variables),
            "train_seconds": counters["train_seconds"],
        }
        run.log(row)
        print(
            f"step {row['step']:>5}  {row['phase']:<13} params {row['n_parameters']:>6}  "
            f"seen train BPD {row['seen_train_bpd']:.4f}  test BPD {row['test_bpd']:.4f}"
        )

    # Structural phase: split/merge passes followed by growth to the target.
    epoch = 0
    stopped_early = False
    while not trainer.frozen and not stopped_early:
        epoch += 1
        for position, rows in enumerate(stream.epoch()):
            seen_train[rows] = True
            seen_test[stream.test_rows(position)] = True
            train_and_log(np.ascontiguousarray(train[rows]), epoch=epoch, settle_epoch=0)
            stopped_early = args.max_steps is not None and counters["step"] >= args.max_steps
            if trainer.frozen or stopped_early:
                break

    # Settling phase: the structure is fixed; only parameters are updated.
    settle_epochs = 0
    if trainer.frozen:
        seen_train[:] = True
        seen_test[:] = True
        for settle_epochs in range(1, args.settle_epochs + 1):
            train_and_log(train, phase="settle", epoch=epoch, settle_epoch=settle_epochs)
    else:
        print("The structure did not reach the target size; skipping the settling phase.")

    run.finish(steps=counters["step"], settle_epochs=settle_epochs)


if __name__ == "__main__":
    main()
