#!/usr/bin/env python3
"""Continual learning on MNIST, presented one digit at a time.

The 14x14 binarized digits arrive in a fixed order (the digit farthest from
the mean image first, then always the nearest unseen digit). Every digit is
shown for ``--epochs-per-digit`` steps before the stream moves on, so earlier
digits are forgotten unless the decay factor or a replay buffer retains them
(Figures 3 and 11).

Examples
--------
    python cli/run_mnist.py --decay 0.9
    python cli/run_mnist.py --decay 0.9 --buffer weighted
    python cli/run_mnist.py --decay 1.0 --no-merging

Results go to ``results/mnist/<name>/seed_<seed>/``. ``metrics.csv`` holds one
row per step; ``digit_bpd.csv`` holds the BPD of every digit at every step.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from common import (
    RESULTS_DIR,
    Buffer,
    Run,
    SplitMergeTrainer,
    SplitOnlyTrainer,
    bpd,
    config_from_args,
    log_likelihoods,
    make_circuit,
    seed_everything,
    train_circuit_on_data,
)
from datasets import DATA_DIR, load_mnist


IMAGE_SIZE = 14
BINARIZATION_THRESHOLD = 127
BUFFER_CAPACITY_FRACTION = 0.25      # of the training set
BUFFER_ADMISSION_PROBABILITY = 0.1   # per presented row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--decay", type=float, default=0.9, help="decay factor lambda (paper: 0.8, 0.9, 1.0)")
    parser.add_argument(
        "--buffer",
        choices=("none", "weighted"),
        default="none",
        help="replay buffer with age-weighted eviction",
    )
    parser.add_argument(
        "--merging",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="merge down to --n-downsize whenever --n-max is exceeded",
    )
    parser.add_argument("--n-max", type=int, default=25_000, help="parameter budget N_max")
    parser.add_argument("--n-downsize", type=int, default=23_750, help="size N_downsize at which merging stops")
    parser.add_argument("--epochs-per-digit", type=int, default=50, help="steps spent on every digit")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-per-label", type=int, help="use only N training images per digit (for a trial run)")
    parser.add_argument("--test-per-label", type=int, help="use only N test images per digit (for a trial run)")
    parser.add_argument("--name", help="result directory name (default: derived from the options)")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--skip-existing", action="store_true", help="do nothing if the run is complete")
    return parser.parse_args()


def default_name(args: argparse.Namespace) -> str:
    """Describe the configuration, e.g. ``decay0.9_buffer_weighted``."""

    name = f"decay{args.decay:g}_buffer_{args.buffer}"
    return name if args.merging else name + "_no_merging"


def replay(circuit, buffer: Buffer, chunk: np.ndarray, rng: np.random.Generator) -> None:
    """Admit a random tenth of the chunk, then update on the whole buffer."""

    admitted = rng.random(chunk.shape[0]) < BUFFER_ADMISSION_PROBABILITY
    if np.any(admitted):
        buffer.add(chunk[admitted])
    stored = buffer.get_data()
    if stored.size:
        train_circuit_on_data(circuit, np.ascontiguousarray(stored.astype(np.bool_, copy=False)))


def main() -> None:
    args = parse_args()
    name = args.name or default_name(args)
    run = Run(
        args.results_dir / "mnist" / name / f"seed_{args.seed}",
        config_from_args(args, name=name),
        skip_existing=args.skip_existing,
    )

    data = load_mnist(
        args.data_dir,
        size=IMAGE_SIZE,
        threshold=BINARIZATION_THRESHOLD,
        train_per_label=args.train_per_label,
        test_per_label=args.test_per_label,
    )
    n_variables = data.train.shape[1]
    train_rows = {digit: np.flatnonzero(data.train_labels == digit) for digit in data.label_order}
    train_by_digit = {digit: np.ascontiguousarray(data.train[rows]) for digit, rows in train_rows.items()}
    test_by_digit = {
        digit: np.ascontiguousarray(data.test[data.test_labels == digit])
        for digit in data.label_order
    }
    print("Digit order:", " ".join(str(digit) for digit in data.label_order))

    seed_everything(args.seed)
    shuffle_rng = np.random.default_rng(args.seed)
    replay_rng = np.random.default_rng(args.seed + 1_000_003)
    circuit = make_circuit("random_vtree", n_variables)
    if args.merging:
        trainer = SplitMergeTrainer(
            circuit,
            n_max=args.n_max,
            n_downsize=args.n_downsize,
            decay=args.decay,
        )
    else:
        trainer = SplitOnlyTrainer(circuit, n_max=args.n_max, decay=args.decay)
    buffer = None
    if args.buffer == "weighted":
        capacity = max(1, int(BUFFER_CAPACITY_FRACTION * data.train.shape[0]))
        buffer = Buffer(capacity, eviction="weighted")

    step = n_splits = n_merges = 0
    train_seconds = 0.0
    for position, digit in enumerate(data.label_order, start=1):
        for digit_epoch in range(1, args.epochs_per_digit + 1):
            step += 1
            rows = train_rows[digit].copy()
            shuffle_rng.shuffle(rows)
            chunk = np.ascontiguousarray(data.train[rows])

            start = perf_counter()
            splits, merges = trainer.step(chunk)
            if buffer is not None:
                replay(circuit, buffer, chunk, replay_rng)
            train_seconds += perf_counter() - start
            n_splits += splits
            n_merges += merges

            # Evaluate every digit separately; the overall BPD is their
            # row-weighted mean.
            train_total = test_total = 0.0
            for eval_position, eval_digit in enumerate(data.label_order, start=1):
                digit_train_bpd = bpd(log_likelihoods(circuit, train_by_digit[eval_digit]), n_variables)
                digit_test_bpd = bpd(log_likelihoods(circuit, test_by_digit[eval_digit]), n_variables)
                train_total += digit_train_bpd * train_by_digit[eval_digit].shape[0]
                test_total += digit_test_bpd * test_by_digit[eval_digit].shape[0]
                run.log(
                    {
                        "step": step,
                        "trained_digit": digit,
                        "eval_digit": eval_digit,
                        "eval_digit_seen": eval_position <= position,
                        "train_bpd": digit_train_bpd,
                        "test_bpd": digit_test_bpd,
                    },
                    filename="digit_bpd.csv",
                )
            row = {
                "step": step,
                "digit": digit,
                "digit_epoch": digit_epoch,
                "phase": trainer.phase,
                "n_splits": n_splits,
                "n_merges": n_merges,
                "n_parameters": circuit.count_parameters(),
                "n_nodes": circuit.count_nodes(),
                "train_bpd": train_total / data.train.shape[0],
                "test_bpd": test_total / data.test.shape[0],
                "train_seconds": train_seconds,
            }
            run.log(row)
            print(
                f"step {step:>4}  digit {digit} ({digit_epoch:>2}/{args.epochs_per_digit})  "
                f"{row['phase']:<10} params {row['n_parameters']:>6}  "
                f"train BPD {row['train_bpd']:.4f}  test BPD {row['test_bpd']:.4f}"
            )

    run.finish(steps=step, digit_order=data.label_order)


if __name__ == "__main__":
    main()
