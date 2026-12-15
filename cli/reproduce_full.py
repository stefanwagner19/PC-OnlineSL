#!/usr/bin/env python3
"""Run every experiment of the paper, one command after another.

This script only builds the list of commands; each command is an ordinary
call of one of the ``run_*.py`` scripts in this directory, so any of them can
be copied out and run by hand or submitted to a cluster. Look at the plan
before starting, because the complete grid takes a long time:

    python cli/reproduce_full.py --dry-run
    python cli/reproduce_full.py --stages debd --datasets nltcs plants
    python cli/reproduce_full.py

Stages
------
data      download DEBD and MNIST
debd      offline, static-stream and non-static-stream runs for every
          initialization, with and without merging   (Figures 2, 7, 8-10)
controls  the three Data CLT controls on the two streams (Figures 2, 9, 10)
merging   split/merge passes at a fixed final size       (Figures 5, 6, 12, 13)
mnist     digit-by-digit continual learning                 (Figures 3, 11)
drift     ELEC2 and SpamAssassin streams                          (Figure 4)
runtime   time per online iteration                                (Table 1)

Finished runs are skipped, so an interrupted reproduction can be restarted
with the same command.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from datasets import DATA_DIR, DEBD_DATASETS, DRIFT_DATASETS


CLI_DIR = Path(__file__).resolve().parent
STAGES = ("data", "debd", "controls", "merging", "mnist", "drift", "runtime")

# The settings below are the ones used in the paper.
SEEDS = (42, 43, 44)
MERGING_THRESHOLDS = ((12_000, 8_000), (13_000, 7_000), (11_000, 9_000))  # (N_max, N_downsize)
MERGING_PASSES = (0, 1, 2, 3)
MNIST_DECAYS = (0.8, 0.9, 1.0)
DRIFT_DECAYS = (0.99, 1.0)
# Historical replay revisits the whole stream at every step, so its cost grows
# quadratically. The paper's runs were stopped after three hours.
HISTORICAL_REPLAY_HOURS = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DEBD_DATASETS,
        default=list(DEBD_DATASETS),
        metavar="NAME",
        help="DEBD datasets used by the data, debd, controls, merging and runtime stages",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=5,
        help="evaluation interval of the debd and controls stages (the paper plots every 5th step)",
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results-dir", type=Path, help="default: results/")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    return parser.parse_args()


def build_commands(args: argparse.Namespace) -> list[tuple[str, list[str]]]:
    """Return ``(stage, command)`` pairs for the selected stages."""

    shared = ["--data-dir", str(args.data_dir)]
    if args.results_dir is not None:
        shared += ["--results-dir", str(args.results_dir)]
    commands: list[tuple[str, list[str]]] = []

    def add(stage: str, script: str, *options: object, resumable: bool = True) -> None:
        command = [sys.executable, str(CLI_DIR / script), *map(str, options)]
        if resumable:
            command += [*shared, "--skip-existing"]
        commands.append((stage, command))

    if "data" in args.stages:
        add(
            "data", "download_data.py", "--datasets", *args.datasets, "--mnist",
            "--data-dir", args.data_dir, resumable=False,
        )

    if "debd" in args.stages:
        for stream in ("offline", "stationary", "clustered"):
            for dataset in args.datasets:
                run = ("--dataset", dataset, "--stream", stream, "--eval-every", args.eval_every)
                for seed in SEEDS:
                    add("debd", "run_debd.py", *run, "--init", "random_vtree", "--seed", seed)
                    add("debd", "run_debd.py", *run, "--init", "random_vtree_clt", "--seed", seed)
                    add("debd", "run_debd.py", *run, "--init", "random_vtree", "--merging", "--seed", seed)
                # The data-driven CLT is deterministic and needs a single run.
                add("debd", "run_debd.py", *run, "--init", "data_clt")

    if "controls" in args.stages:
        for stream in ("stationary", "clustered"):
            for dataset in args.datasets:
                run = (
                    "--dataset", dataset, "--stream", stream, "--init", "data_clt",
                    "--eval-every", args.eval_every,
                )
                add("controls", "run_debd.py", *run, "--decay", 1.0)
                add("controls", "run_debd.py", *run, "--historical-replay", "--max-hours", HISTORICAL_REPLAY_HOURS)
                add("controls", "run_debd.py", *run, "--fixed-structure", "--decay", 1.0)

    if "merging" in args.stages:
        for dataset in args.datasets:
            for n_max, n_downsize in MERGING_THRESHOLDS:
                for passes in MERGING_PASSES:
                    for seed in SEEDS:
                        add(
                            "merging", "run_merging_ablation.py", "--dataset", dataset,
                            "--n-max", n_max, "--n-downsize", n_downsize,
                            "--passes", passes, "--seed", seed,
                        )

    if "mnist" in args.stages:
        for decay in MNIST_DECAYS:
            for buffer in ("weighted", "none"):  # Figure 3 and Figure 11
                add("mnist", "run_mnist.py", "--decay", decay, "--buffer", buffer)

    if "drift" in args.stages:
        for dataset in DRIFT_DATASETS:
            for decay in DRIFT_DECAYS:
                for seed in SEEDS:
                    add("drift", "run_natural_drift.py", "--dataset", dataset, "--decay", decay, "--seed", seed)

    if "runtime" in args.stages:
        add("runtime", "run_runtime_benchmark.py", "--datasets", *args.datasets)

    return commands


def main() -> None:
    args = parse_args()
    commands = build_commands(args)
    for stage in STAGES:
        count = sum(1 for name, _ in commands if name == stage)
        if count:
            print(f"{stage:<9} {count:>5} command(s)")
    print()
    for index, (stage, command) in enumerate(commands, start=1):
        print(f"[{index}/{len(commands)}] {stage}: {shlex.join(command)}", flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
