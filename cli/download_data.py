#!/usr/bin/env python3
"""Download the DEBD benchmark datasets and MNIST into ``data/``.

Files that are already present are not downloaded again.

    python cli/download_data.py                      # everything
    python cli/download_data.py --datasets plants    # one DEBD dataset
    python cli/download_data.py --datasets --mnist   # MNIST only
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

DEBD_DATASETS = (
    "accidents", "ad", "baudio", "bbc", "bnetflix", "book", "c20ng", "cr52",
    "cwebkb", "dna", "jester", "kdd", "kosarek", "msnbc", "msweb", "nltcs",
    "plants", "pumsb_star", "tmovie", "tretail",
)
# Pinned revision of https://github.com/UCLA-StarAI/Density-Estimation-Datasets
DEBD_URL = (
    "https://raw.githubusercontent.com/UCLA-StarAI/Density-Estimation-Datasets/"
    "37d53c1a8ba488d0a39e8c64bd3387577080b143/datasets"
)
MNIST_URL = "https://storage.googleapis.com/cvdf-datasets/mnist"
MNIST_FILES = (
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
)


def fetch(url: str, destination: Path) -> None:
    """Download ``url`` unless the file already exists."""

    if destination.is_file():
        print(f"ok        {destination.name}")
        return
    print(f"download  {destination.name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")  # renamed once complete
    with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as handle:
        announced = response.headers.get("Content-Length")
        shutil.copyfileobj(response, handle)
    if announced is not None and partial.stat().st_size != int(announced):
        partial.unlink()
        raise SystemExit(f"Incomplete download of {url}. Run the command again.")
    partial.replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--datasets",
        nargs="*",
        choices=DEBD_DATASETS,
        default=list(DEBD_DATASETS),
        metavar="NAME",
        help="DEBD datasets to download (default: all 20)",
    )
    parser.add_argument(
        "--mnist",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="download MNIST (default: only when --datasets is not given)",
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    if args.mnist is None:
        args.mnist = len(args.datasets) == len(DEBD_DATASETS)

    for dataset in args.datasets:
        for split in ("train", "test"):
            name = f"{dataset}.{split}.data"
            fetch(f"{DEBD_URL}/{dataset}/{name}", args.data_dir / name)
    if args.mnist:
        for name in MNIST_FILES:
            fetch(f"{MNIST_URL}/{name}", args.data_dir / "mnist" / name)


if __name__ == "__main__":
    main()
