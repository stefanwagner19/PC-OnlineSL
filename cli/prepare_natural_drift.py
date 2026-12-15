#!/usr/bin/env python3
"""Rebuild a natural-drift matrix in ``data/natural_drift`` from its original ARFF file.

Both matrices are included in the repository. This script shows how they were
made from ELEC2 (Harries 1999; Bifet et al. 2010) and the SpamAssassin stream
(Katakis et al. 2006; Wang et al. 2022).

    python cli/prepare_natural_drift.py elec2 elecNormNew.arff.zip
    python cli/prepare_natural_drift.py spam spam_corpus_x2_feature_selected.arff
"""

from __future__ import annotations

import argparse
import csv
import io
import math
from pathlib import Path
from zipfile import ZipFile, is_zipfile

import numpy as np


DRIFT_DIR = Path(__file__).resolve().parents[1] / "data" / "natural_drift"

# The last column of both files is the class label.
ELEC2_COLUMNS = ("date", "day", "period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer", "class")
ELEC2_CONTINUOUS = ("period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer")


def read_arff_rows(path: Path) -> list[list[str]]:
    """Return the data rows of an ARFF file, zipped or not."""

    if is_zipfile(path):
        with ZipFile(path) as archive:
            content = archive.read(next(name for name in archive.namelist() if name.endswith(".arff")))
    else:
        content = path.read_bytes()
    with io.StringIO(content.decode("utf-8-sig")) as stream:
        for line in stream:
            if line.strip().lower() == "@data":
                break
        else:
            raise ValueError(f"{path} has no ARFF @data section.")
        return [row for row in csv.reader(stream) if row]


def encode_elec2(rows: list[list[str]]) -> np.ndarray:
    """One-hot encode the weekday; one bit per quartile of every continuous column.

    A bit is set when the value exceeds the quartile of the whole stream. The
    date and the class label are not used.
    """

    table = np.asarray([row[:-1] for row in rows], dtype=np.float64)
    columns = [table[:, [ELEC2_COLUMNS.index("day")]] == np.arange(1, 8)]
    for name in ELEC2_CONTINUOUS:
        values = table[:, ELEC2_COLUMNS.index(name)]
        quartiles = np.unique(np.quantile(values, (0.25, 0.5, 0.75)))
        columns.append(values[:, None] > quartiles)
    return np.concatenate(columns, axis=1)


def encode_spam(rows: list[list[str]]) -> np.ndarray:
    """Keep the 500 binary word features and drop the class label."""

    values = np.asarray([row[:-1] for row in rows], dtype=np.uint8)
    if np.any(values > 1):
        raise ValueError("Expected binary features.")
    return values.astype(np.bool_)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", choices=("elec2", "spam"))
    parser.add_argument("source", type=Path, help="original file (ELEC2: ZIP, SpamAssassin: ARFF)")
    parser.add_argument("--output", type=Path, help="NPZ file to write (default: <dataset>_rebuilt.npz)")
    args = parser.parse_args()

    rows = read_arff_rows(args.source)
    features = encode_elec2(rows) if args.dataset == "elec2" else encode_spam(rows)
    scoring_warmup_rows = math.ceil(len(rows) * 0.002)  # not scored prequentially

    output = args.output or Path(f"{args.dataset}_rebuilt.npz")
    np.savez_compressed(
        output,
        X=features,
        labels=np.asarray([row[-1] for row in rows], dtype=np.str_),
        scoring_warmup_rows=np.asarray(scoring_warmup_rows, dtype=np.int64),
    )

    with np.load(DRIFT_DIR / f"{args.dataset}.npz", allow_pickle=False) as shipped:
        identical = (
            np.array_equal(features, shipped["X"])
            and int(shipped["scoring_warmup_rows"]) == scoring_warmup_rows
        )
    print(f"{output}: {features.shape[0]} rows x {features.shape[1]} variables")
    print(f"{'identical to' if identical else 'DIFFERENT from'} data/natural_drift/{args.dataset}.npz")
    if not identical:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
