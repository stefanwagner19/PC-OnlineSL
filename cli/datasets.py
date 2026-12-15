"""Loaders for the three kinds of data used in the paper.

* the 20 binary density-estimation benchmark datasets (DEBD);
* MNIST, downsized to 14x14 and binarized; and
* the ELEC2 and SpamAssassin streams with natural concept drift.

Run ``python cli/download_data.py`` to fetch DEBD and MNIST. The two drift
streams are small and ship with the repository in ``data/natural_drift``.
"""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

DEBD_DATASETS = (
    "accidents", "ad", "baudio", "bbc", "bnetflix", "book", "c20ng", "cr52",
    "cwebkb", "dna", "jester", "kdd", "kosarek", "msnbc", "msweb", "nltcs",
    "plants", "pumsb_star", "tmovie", "tretail",
)
DRIFT_DATASETS = ("elec2", "spam")


# ---------------------------------------------------------------------------
# DEBD
# ---------------------------------------------------------------------------

def load_debd(name: str, data_dir: Path = DATA_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Return the published train and test splits as Boolean matrices."""

    splits = []
    for split in ("train", "test"):
        path = Path(data_dir) / f"{name}.{split}.data"
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} is missing. Run: python cli/download_data.py "
                f"--datasets {name}"
            )
        data = np.loadtxt(path, delimiter=",", dtype=np.int8, ndmin=2)
        splits.append(np.ascontiguousarray(data.astype(np.bool_)))
    return splits[0], splits[1]


# ---------------------------------------------------------------------------
# ELEC2 and SpamAssassin
# ---------------------------------------------------------------------------

def load_drift(name: str, data_dir: Path = DATA_DIR) -> tuple[np.ndarray, int]:
    """Return a chronologically ordered Boolean matrix and its warm-up length.

    The first ``warmup`` rows are learned from but not used for prequential
    scoring. ``cli/prepare_natural_drift.py`` shows how both matrices were
    made from their original files. Both streams ship with the repository, so
    that copy is used when ``data_dir`` points to a directory without them.
    """

    path = Path(data_dir) / "natural_drift" / f"{name}.npz"
    if not path.is_file():
        path = DATA_DIR / "natural_drift" / f"{name}.npz"
    with np.load(path, allow_pickle=False) as archive:
        return np.ascontiguousarray(archive["X"]), int(archive["scoring_warmup_rows"])


# ---------------------------------------------------------------------------
# MNIST
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Mnist:
    """Binarized images, their labels, and the order in which digits are shown."""

    train: np.ndarray
    train_labels: np.ndarray
    test: np.ndarray
    test_labels: np.ndarray
    label_order: list[int]


def load_mnist(
    data_dir: Path = DATA_DIR,
    *,
    size: int = 14,
    threshold: int = 127,
    train_per_label: int | None = None,
    test_per_label: int | None = None,
) -> Mnist:
    """Load MNIST, resize it to ``size`` x ``size`` and binarize it.

    ``train_per_label`` and ``test_per_label`` keep only the first few images
    of every digit, which is useful for a quick trial run.
    """

    directory = Path(data_dir) / "mnist"
    train_images = _read_idx(directory / "train-images-idx3-ubyte.gz")
    train_labels = _read_idx(directory / "train-labels-idx1-ubyte.gz")
    test_images = _read_idx(directory / "t10k-images-idx3-ubyte.gz")
    test_labels = _read_idx(directory / "t10k-labels-idx1-ubyte.gz")

    train_images, train_labels = _first_per_label(train_images, train_labels, train_per_label)
    test_images, test_labels = _first_per_label(test_images, test_labels, test_per_label)
    train = _binarize(_resize_bilinear(train_images, size), threshold)
    test = _binarize(_resize_bilinear(test_images, size), threshold)
    return Mnist(
        train,
        train_labels,
        test,
        test_labels,
        _label_order(train, train_labels),
    )


def _read_idx(path: Path) -> np.ndarray:
    """Read a gzip-compressed IDX image tensor or label vector."""

    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing. Run: python cli/download_data.py"
        )
    with gzip.open(path, "rb") as handle:
        magic, count = struct.unpack(">II", handle.read(8))
        if magic == 2051:  # images
            rows, columns = struct.unpack(">II", handle.read(8))
            values = np.frombuffer(handle.read(), dtype=np.uint8)
            return values.reshape(count, rows, columns)
        if magic == 2049:  # labels
            return np.frombuffer(handle.read(), dtype=np.uint8).astype(np.int64)
    raise ValueError(f"{path} is not an MNIST IDX file.")


def _first_per_label(
    images: np.ndarray,
    labels: np.ndarray,
    limit: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    if limit is None:
        return images, labels
    indices = np.concatenate(
        [np.flatnonzero(labels == label)[:limit] for label in sorted(np.unique(labels))]
    )
    return images[indices], labels[indices]


def _resize_bilinear(images: np.ndarray, size: int) -> np.ndarray:
    """Resize square images with centre-aligned bilinear interpolation."""

    count, source_rows, source_columns = images.shape
    if source_rows == size and source_columns == size:
        return images

    source_y = (np.arange(size, dtype=np.float64) + 0.5) * source_rows / size - 0.5
    source_x = (np.arange(size, dtype=np.float64) + 0.5) * source_columns / size - 0.5
    source_y = np.clip(source_y, 0.0, source_rows - 1.0)
    source_x = np.clip(source_x, 0.0, source_columns - 1.0)
    y0 = np.floor(source_y).astype(np.int64)
    x0 = np.floor(source_x).astype(np.int64)
    y1 = np.minimum(y0 + 1, source_rows - 1)
    x1 = np.minimum(x0 + 1, source_columns - 1)
    y_weight = (source_y - y0)[None, :, None]
    x_weight = (source_x - x0)[None, None, :]

    values = images.astype(np.float64, copy=False)
    top = (
        values[:, y0[:, None], x0[None, :]] * (1.0 - x_weight)
        + values[:, y0[:, None], x1[None, :]] * x_weight
    )
    bottom = (
        values[:, y1[:, None], x0[None, :]] * (1.0 - x_weight)
        + values[:, y1[:, None], x1[None, :]] * x_weight
    )
    return top * (1.0 - y_weight) + bottom * y_weight


def _binarize(images: np.ndarray, threshold: int) -> np.ndarray:
    """Mark pixels brighter than ``threshold`` and flatten every image."""

    binary = images > threshold
    return np.ascontiguousarray(binary.reshape(binary.shape[0], -1))


def _label_order(data: np.ndarray, labels: np.ndarray) -> list[int]:
    """Order the digits like the clustered stream orders its clusters.

    Start with the digit whose mean image is farthest from the global mean,
    then repeatedly move to the nearest digit that has not been visited.
    """

    unique_labels = sorted(int(label) for label in np.unique(labels))
    values = data.astype(np.float64, copy=False)
    centroids = np.asarray(
        [values[labels == label].mean(axis=0) for label in unique_labels]
    )
    distance_from_mean = np.sum((centroids - values.mean(axis=0)) ** 2, axis=1)
    order = [int(np.lexsort((np.arange(len(unique_labels)), -distance_from_mean))[0])]
    remaining = set(range(len(unique_labels))) - set(order)
    while remaining:
        candidates = np.asarray(sorted(remaining), dtype=np.int64)
        distances = np.sum((centroids[candidates] - centroids[order[-1]]) ** 2, axis=1)
        order.append(int(candidates[np.lexsort((candidates, distances))[0]]))
        remaining.remove(order[-1])
    return [unique_labels[position] for position in order]
