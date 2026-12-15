#!/usr/bin/env python3
"""Quick example: check the installation with two short runs.

Downloads the small NLTCS dataset and learns a circuit on its static stream
twice, once only splitting and once with merging. The parameter budget is
reduced to 300 so that the merging phase is reached within seconds.

    python cli/reproduce.py

This is an execution check, not a paper result. Use ``reproduce_full.py`` for
the experiments of the paper.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from datasets import DATA_DIR


CLI_DIR = Path(__file__).resolve().parent
ROOT = CLI_DIR.parent
DATASET = "nltcs"
SETTINGS = ["--dataset", DATASET, "--stream", "stationary", "--steps", "150", "--n-max", "300", "--n-downsize", "240"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "example")
    parser.add_argument("--no-download", action="store_true", help="the dataset is already in --data-dir")
    return parser.parse_args()


def run(script: str, *options: str) -> None:
    command = [sys.executable, str(CLI_DIR / script), *options]
    print("$ python cli/" + script + " " + " ".join(options), flush=True)
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)


def main() -> None:
    args = parse_args()
    paths = ["--data-dir", str(args.data_dir), "--results-dir", str(args.results_dir)]
    if not args.no_download:
        run("download_data.py", "--datasets", DATASET, "--data-dir", str(args.data_dir))
    run("run_debd.py", *SETTINGS, "--name", "split_only", *paths)
    run("run_debd.py", *SETTINGS, "--name", "merging", "--merging", *paths)

    print(f"\n{'run':<12}{'splits':>8}{'merges':>8}{'parameters':>12}{'train BPD':>11}{'test BPD':>10}")
    for name in ("split_only", "merging"):
        directory = args.results_dir / "debd" / "stationary" / DATASET / name / "seed_42"
        final = json.loads((directory / "summary.json").read_text(encoding="utf-8"))["final"]
        print(
            f"{name:<12}{final['n_splits']:>8}{final['n_merges']:>8}{final['n_parameters']:>12}"
            f"{final['train_bpd']:>11.4f}{final['test_bpd']:>10.4f}"
        )
    print(f"\nPer-step metrics: {args.results_dir}/debd/stationary/{DATASET}/<run>/seed_42/metrics.csv")


if __name__ == "__main__":
    main()
