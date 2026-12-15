#!/usr/bin/env python3
"""Runtime of one online structure-learning iteration (Table 1).

For every dataset and seed, a random-vtree circuit receives one warm-up
update and then runs ``--iterations`` timed iterations. One iteration is
decay -> split -> parameter update on a random batch of ``--batch-size``
training rows. Nothing limits the circuit size, so the circuit grows with
every iteration and later iterations are slower than earlier ones.

Examples
--------
    python cli/run_runtime_benchmark.py --datasets nltcs plants
    python cli/run_runtime_benchmark.py            # all 20 datasets

Every dataset gets ``results/runtime/<dataset>/metrics.csv`` (one row per
timed iteration) and ``summary.json``. ``results/runtime/table.csv`` collects
the summaries of all finished datasets in the layout of Table 1.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from statistics import fmean, stdev
from time import perf_counter

import numpy as np

from datasets import DATA_DIR, DEBD_DATASETS, load_debd


TABLE_COLUMNS = (
    "dataset",
    "n_variables",
    "mean_iteration_seconds",
    "max_iteration_seconds",
    "total_seconds_mean",
    "total_seconds_std",
    "final_parameters_mean",
    "final_parameters_std",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--datasets", nargs="+", default=list(DEBD_DATASETS), metavar="NAME")
    parser.add_argument("--batch-size", type=int, default=256, help="rows per iteration")
    parser.add_argument("--iterations", type=int, default=500, help="timed iterations per seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="initialization seeds")
    parser.add_argument("--batch-seed", type=int, default=42, help="seed of the batch sampling (shared by all seeds)")
    parser.add_argument("--decay", type=float, default=0.99, help="decay factor lambda")
    parser.add_argument("--threads", type=int, default=1, help="threads used by the native library")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=None, help="default: results/")
    parser.add_argument("--skip-existing", action="store_true", help="skip datasets that are complete")
    return parser.parse_args()


def sample_batch(data: np.ndarray, rng: np.random.Generator, batch_size: int) -> np.ndarray:
    """Draw distinct rows (with replacement only if the dataset is too small)."""

    rows = rng.choice(data.shape[0], size=batch_size, replace=data.shape[0] < batch_size)
    return np.ascontiguousarray(data[rows])


def write_table(directory: Path) -> None:
    """Collect every finished dataset into ``table.csv`` and print it."""

    summaries = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*/summary.json"))
    ]
    with (directory / "table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TABLE_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
    print(f"\n{'dataset':<12}{'vars':>6}{'mean s/iter':>13}{'max s/iter':>12}{'total s':>20}{'final parameters':>24}")
    for row in summaries:
        total = f"{row['total_seconds_mean']:.2f} ± {row['total_seconds_std']:.2f}"
        parameters = f"{row['final_parameters_mean']:.0f} ± {row['final_parameters_std']:.0f}"
        print(
            f"{row['dataset']:<12}{row['n_variables']:>6}{row['mean_iteration_seconds']:>13.4f}"
            f"{row['max_iteration_seconds']:>12.4f}{total:>20}{parameters:>24}"
        )
    print(f"\nWrote {directory / 'table.csv'}")


def main() -> None:
    args = parse_args()
    # The native library reads its thread count when it is first used, so the
    # limit has to be in place before ``rupccl`` is imported (by ``common``).
    os.environ["RUPCCL_THREADS"] = str(args.threads)
    from common import RESULTS_DIR, SPLIT_DEPTH, Run, config_from_args, make_circuit, seed_everything

    runtime_dir = (args.results_dir or RESULTS_DIR) / "runtime"
    for dataset in args.datasets:
        directory = runtime_dir / dataset
        if args.skip_existing and Run.is_complete(directory):
            print(f"Skipping completed run: {directory}")
            continue
        run = Run(directory, config_from_args(args, dataset=dataset))
        train, _ = load_debd(dataset, args.data_dir)
        n_variables = train.shape[1]

        iteration_seconds: list[float] = []
        total_seconds: list[float] = []
        final_parameters: list[int] = []
        for seed in args.seeds:
            seed_everything(seed)
            # Every seed sees the same batches; only the initial vtree differs.
            rng = np.random.default_rng(args.batch_seed + 1009 * args.batch_size)
            warmup_batch = sample_batch(train, rng, args.batch_size)
            # Both cooldown settings are 0; every timed iteration performs a split.
            circuit = make_circuit(
                "random_vtree",
                n_variables,
                min_updates_before_resplit=0,
                min_updates_before_merge=0,
            )
            circuit.update(warmup_batch)

            seed_seconds = 0.0
            for iteration in range(1, args.iterations + 1):
                batch = sample_batch(train, rng, args.batch_size)

                start = perf_counter()
                circuit.decay_statistics(args.decay)
                after_decay = perf_counter()
                circuit.split(max_depth=SPLIT_DEPTH)
                after_split = perf_counter()
                circuit.update(batch)
                end = perf_counter()

                seed_seconds += end - start
                iteration_seconds.append(end - start)
                run.log(
                    {
                        "seed": seed,
                        "iteration": iteration,
                        "iteration_seconds": end - start,
                        "decay_seconds": after_decay - start,
                        "split_seconds": after_split - after_decay,
                        "update_seconds": end - after_split,
                        "n_parameters": circuit.count_parameters(),
                        "n_nodes": circuit.count_nodes(),
                    }
                )
            total_seconds.append(seed_seconds)
            final_parameters.append(circuit.count_parameters())
            print(
                f"{dataset}  seed {seed}  {args.iterations} iterations in {seed_seconds:.2f} s  "
                f"final parameters {final_parameters[-1]}"
            )

        several = len(args.seeds) > 1
        run.finish(
            dataset=dataset,
            n_variables=n_variables,
            n_train_rows=train.shape[0],
            mean_iteration_seconds=fmean(iteration_seconds),
            max_iteration_seconds=max(iteration_seconds),
            total_seconds_mean=fmean(total_seconds),
            total_seconds_std=stdev(total_seconds) if several else 0.0,
            final_parameters_mean=fmean(final_parameters),
            final_parameters_std=stdev(final_parameters) if several else 0.0,
        )

    write_table(runtime_dir)


if __name__ == "__main__":
    main()
