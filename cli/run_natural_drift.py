#!/usr/bin/env python3
"""Online structure learning on a real stream with natural concept drift.

The ELEC2 or SpamAssassin stream is processed once, in chronological order,
as 1,000 consecutive chunks. The learner splits (without merging) while the
circuit has at most ``--n-max`` parameters (Figure 4).

Three metrics are recorded every ``--eval-every`` steps:

* ``seen_bpd``         BPD of all rows presented so far;
* ``recent_bpd``       BPD of the most recent ``--recent-chunks`` chunks;
* ``prequential_bpd``  BPD of the incoming chunk *before* it is learned from,
                       and its running average ``cumulative_prequential_bpd``.

Examples
--------
    python cli/run_natural_drift.py --dataset elec2
    python cli/run_natural_drift.py --dataset spam --decay 1.0

Results go to ``results/natural_drift/<dataset>/decay<lambda>/seed_<seed>/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from common import (
    RESULTS_DIR,
    Run,
    SplitOnlyTrainer,
    bpd,
    config_from_args,
    log_likelihoods,
    make_circuit,
    seed_everything,
)
from datasets import DATA_DIR, DRIFT_DATASETS, load_drift


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", choices=DRIFT_DATASETS, required=True)
    parser.add_argument("--decay", type=float, default=0.99, help="decay factor lambda (paper: 0.99 and 1.0)")
    parser.add_argument("--n-max", type=int, default=30_000, help="parameter budget N_max")
    parser.add_argument("--chunks", type=int, default=1000, help="number of chunks the stream is cut into")
    parser.add_argument("--steps", type=int, help="stop after this many chunks (for a trial run)")
    parser.add_argument("--eval-every", type=int, default=5, help="evaluate every N steps")
    parser.add_argument("--recent-chunks", type=int, default=200, help="window of the recent-data metric")
    parser.add_argument("--seed", type=int, default=42, help="seed of the random initialization")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--skip-existing", action="store_true", help="do nothing if the run is complete")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run = Run(
        args.results_dir / "natural_drift" / args.dataset / f"decay{args.decay:g}" / f"seed_{args.seed}",
        config_from_args(args),
        skip_existing=args.skip_existing,
    )

    data, warmup_rows = load_drift(args.dataset, args.data_dir)
    n_variables = data.shape[1]
    chunks = np.array_split(data, args.chunks)
    # ends[i] is the number of rows contained in the first i chunks.
    ends = np.concatenate(([0], np.cumsum([len(chunk) for chunk in chunks])))
    steps = args.chunks if args.steps is None else min(args.steps, args.chunks)

    seed_everything(args.seed)
    circuit = make_circuit("random_vtree", n_variables)
    trainer = SplitOnlyTrainer(circuit, n_max=args.n_max, decay=args.decay)

    n_splits = 0
    train_seconds = 0.0
    prequential_sum = 0.0   # summed log-likelihood of chunks scored on arrival
    prequential_rows = 0
    for step, chunk in enumerate(chunks[:steps], start=1):
        evaluate = step % args.eval_every == 0

        # Prequential ("test, then train"): score the chunk before learning
        # from it. The first few rows only warm the model up.
        chunk_prequential_bpd = None
        if evaluate and ends[step - 1] >= warmup_rows:
            arrival_ll = log_likelihoods(circuit, chunk)
            prequential_sum += float(arrival_ll.sum())
            prequential_rows += len(chunk)
            chunk_prequential_bpd = bpd(arrival_ll, n_variables)

        start = perf_counter()
        splits, _ = trainer.step(chunk)
        train_seconds += perf_counter() - start
        n_splits += splits
        if not evaluate:
            continue

        seen_rows = int(ends[step])
        recent_start = int(ends[max(0, step - args.recent_chunks)])
        seen_ll = log_likelihoods(circuit, data[:seen_rows])
        row = {
            "step": step,
            "seen_rows": seen_rows,
            "phase": trainer.phase,
            "n_splits": n_splits,
            "n_parameters": circuit.count_parameters(),
            "n_nodes": circuit.count_nodes(),
            "seen_bpd": bpd(seen_ll, n_variables),
            "recent_bpd": bpd(seen_ll[recent_start:], n_variables),
            "prequential_bpd": chunk_prequential_bpd,
            "cumulative_prequential_bpd": (
                -prequential_sum / (prequential_rows * n_variables * np.log(2.0))
                if prequential_rows
                else None
            ),
            "prequential_rows": prequential_rows,
            "train_seconds": train_seconds,
        }
        run.log(row)
        print(
            f"step {step:>5}  params {row['n_parameters']:>6}  seen BPD {row['seen_bpd']:.4f}  "
            f"recent BPD {row['recent_bpd']:.4f}  "
            + (
                f"prequential BPD {row['cumulative_prequential_bpd']:.4f}"
                if prequential_rows
                else "prequential BPD -"
            )
        )

    run.finish(steps=steps)


if __name__ == "__main__":
    main()
