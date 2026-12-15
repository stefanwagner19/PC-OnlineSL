#!/usr/bin/env python3
"""Online structure learning on a density-estimation benchmark dataset.

Covers the offline setting, the static stream and the non-static stream of
the paper (Figure 2, the initialization comparison in Figure 7 and the
per-dataset Figures 8-10), for every initialization, with or without merging,
plus the three Data CLT controls of Figure 2.

Examples
--------
    python cli/run_debd.py --dataset plants --stream stationary
    python cli/run_debd.py --dataset plants --stream clustered --merging
    python cli/run_debd.py --dataset plants --stream offline --init data_clt

Results go to ``results/debd/<stream>/<dataset>/<name>/seed_<seed>/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from common import (
    INITIALIZATIONS,
    RESULTS_DIR,
    FixedStructureTrainer,
    HistoricalReplayTrainer,
    Run,
    SplitMergeTrainer,
    SplitOnlyTrainer,
    bpd,
    config_from_args,
    fit_data_clt,
    log_likelihoods,
    make_circuit,
    seed_everything,
)
from datasets import DATA_DIR, load_debd
from streams import PAPER_DECAY, STREAMS, Stream


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", required=True, help="DEBD dataset name, e.g. plants")
    parser.add_argument(
        "--stream",
        choices=STREAMS,
        default="stationary",
        help=(
            "offline: full training set every step; stationary: 100 random "
            "chunks per epoch (static stream); clustered: 100 ordered k-means "
            "clusters per epoch (non-static stream)"
        ),
    )
    parser.add_argument("--init", choices=INITIALIZATIONS, default="random_vtree")
    parser.add_argument(
        "--merging",
        action="store_true",
        help="merge down to --n-downsize whenever --n-max is exceeded",
    )
    parser.add_argument("--steps", type=int, default=1000, help="number of chunks to process")
    parser.add_argument("--max-hours", type=float, help="stop early after this much wall-clock time")
    parser.add_argument(
        "--decay",
        type=float,
        help="decay factor lambda (default: 0 offline, 0.99 for the two streams)",
    )
    parser.add_argument("--n-max", type=int, default=30_000, help="parameter budget N_max")
    parser.add_argument(
        "--n-downsize",
        type=int,
        default=24_000,
        help="size N_downsize at which merging stops (only with --merging)",
    )
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument(
        "--historical-replay",
        action="store_true",
        help="control: recompute statistics from the full history after every step",
    )
    controls.add_argument(
        "--fixed-structure",
        action="store_true",
        help="control: never split (the paper pairs this with --decay 1)",
    )
    parser.add_argument("--seed", type=int, default=42, help="seed of the random initialization")
    parser.add_argument("--stream-seed", type=int, default=42, help="seed of the data ordering")
    parser.add_argument("--eval-every", type=int, default=1, help="evaluate every N steps")
    parser.add_argument("--name", help="result directory name (default: derived from the options)")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--skip-existing", action="store_true", help="do nothing if the run is complete")
    args = parser.parse_args()
    if args.merging and (args.historical_replay or args.fixed_structure):
        parser.error("--merging cannot be combined with a control")
    return args


def default_name(args: argparse.Namespace) -> str:
    """Describe the configuration, e.g. ``random_vtree_merging``."""

    name = args.init
    if args.merging:
        name += "_merging"
    if args.historical_replay:
        name += "_historical_replay"
    if args.fixed_structure:
        name += "_fixed_structure"
    if args.decay is not None and not args.historical_replay:
        name += f"_decay{args.decay:g}"
    return name


def main() -> None:
    args = parse_args()
    decay = PAPER_DECAY[args.stream] if args.decay is None else args.decay
    if args.historical_replay:
        decay = None  # statistics are recomputed from the history, never decayed
    name = args.name or default_name(args)
    run = Run(
        args.results_dir / "debd" / args.stream / args.dataset / name / f"seed_{args.seed}",
        config_from_args(args, decay=decay, name=name),
        skip_existing=args.skip_existing,
    )

    train, test = load_debd(args.dataset, args.data_dir)
    n_variables = train.shape[1]
    stream = Stream(args.stream, train, test, np.random.default_rng(args.stream_seed))

    seed_everything(args.seed)
    circuit = make_circuit(args.init, n_variables)
    if args.fixed_structure:
        trainer = FixedStructureTrainer(circuit, decay=decay)
    elif args.historical_replay:
        trainer = HistoricalReplayTrainer(circuit, n_max=args.n_max)
    elif args.merging:
        trainer = SplitMergeTrainer(
            circuit,
            n_max=args.n_max,
            n_downsize=args.n_downsize,
            decay=decay,
        )
    else:
        trainer = SplitOnlyTrainer(circuit, n_max=args.n_max, decay=decay)

    # "Seen" metrics only score rows whose chunk (or, for held-out data, whose
    # matching cluster) has already been presented to the learner.
    seen_train = np.zeros(train.shape[0], dtype=np.bool_)
    seen_test = np.zeros(test.shape[0], dtype=np.bool_)
    step = epoch = n_splits = n_merges = 0
    train_seconds = 0.0
    started = perf_counter()
    out_of_time = False
    while step < args.steps and not out_of_time:
        epoch += 1
        for position, rows in enumerate(stream.epoch()):
            step += 1
            chunk = np.ascontiguousarray(train[rows])
            if step == 1 and args.init == "data_clt":
                fit_data_clt(circuit, chunk)

            start = perf_counter()
            splits, merges = trainer.step(chunk)
            train_seconds += perf_counter() - start
            n_splits += splits
            n_merges += merges
            seen_train[rows] = True
            seen_test[stream.test_rows(position)] = True

            if step % args.eval_every == 0 or step == args.steps:
                train_ll = log_likelihoods(circuit, train)
                test_ll = log_likelihoods(circuit, test)
                row = {
                    "step": step,
                    "epoch": epoch,
                    "phase": trainer.phase,
                    "n_splits": n_splits,
                    "n_merges": n_merges,
                    "n_parameters": circuit.count_parameters(),
                    "n_nodes": circuit.count_nodes(),
                    "train_bpd": bpd(train_ll, n_variables),
                    "test_bpd": bpd(test_ll, n_variables),
                    "seen_train_bpd": bpd(train_ll[seen_train], n_variables),
                    "seen_test_bpd": bpd(test_ll[seen_test], n_variables),
                    "train_seconds": train_seconds,
                }
                run.log(row)
                print(
                    f"step {step:>5}  {row['phase']:<10} params {row['n_parameters']:>6}  "
                    f"train BPD {row['train_bpd']:.4f}  test BPD {row['test_bpd']:.4f}"
                )
            out_of_time = (
                args.max_hours is not None
                and perf_counter() - started >= args.max_hours * 3600
            )
            if step == args.steps or out_of_time:
                break

    if out_of_time:
        print(f"Stopped after {step} steps: the --max-hours limit was reached.")
    run.finish(steps=step, stopped_by_time_limit=out_of_time)


if __name__ == "__main__":
    main()
