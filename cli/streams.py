"""Data streams used in the DEBD experiments.

Each stream turns a training matrix into a sequence of chunks (the batches
``B_t`` of Algorithm 1). One pass over all chunks is one epoch.

``offline``     one chunk holding the whole training set
``stationary``  a fresh random partition into 100 chunks every epoch
``clustered``   100 balanced k-means clusters visited in a fixed order that
                starts farthest from the data mean and then always moves to
                the nearest unvisited centroid (simulated concept drift)
"""

from __future__ import annotations

import numpy as np


STREAMS = ("offline", "stationary", "clustered")
CHUNKS_PER_EPOCH = {"offline": 1, "stationary": 100, "clustered": 100}
PAPER_DECAY = {"offline": 0.0, "stationary": 0.99, "clustered": 0.99}
CLUSTER_ITERATIONS = 10


class Stream:
    """Yield the training-row indices of each chunk, epoch after epoch.

    For the clustered stream every test row is also assigned to one of the
    training clusters, so that held-out data can be scored on the part of the
    distribution the learner has already observed. For the other two streams
    the whole test set counts as observed from the first chunk on.
    """

    def __init__(
        self,
        kind: str,
        train: np.ndarray,
        test: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        self.train_rows = train.shape[0]
        self.rng = rng
        self.n_chunks = min(
            CHUNKS_PER_EPOCH[kind],
            train.shape[0],
            test.shape[0],
        )
        self.train_clusters = None
        self.test_clusters = None
        if kind == "clustered":
            self.train_clusters, order = balanced_clusters(
                train,
                self.n_chunks,
                rng,
            )
            self.test_clusters = matching_test_clusters(
                train,
                test,
                self.train_clusters,
                order,
            )
        self._all_test_rows = np.arange(test.shape[0], dtype=np.int64)

    def epoch(self) -> list[np.ndarray]:
        """Return the row indices of every chunk in the next epoch."""

        if self.train_clusters is not None:
            chunks = []
            for indices in self.train_clusters:
                shuffled = indices.copy()
                self.rng.shuffle(shuffled)
                chunks.append(shuffled)
            return chunks

        order = self.rng.permutation(self.train_rows)
        return [
            chunk.astype(np.int64, copy=False)
            for chunk in np.array_split(order, self.n_chunks)
            if chunk.size
        ]

    def test_rows(self, chunk_position: int) -> np.ndarray:
        """Return the test rows that belong to the chunk at this position."""

        if self.test_clusters is not None:
            return self.test_clusters[chunk_position]
        return self._all_test_rows


def balanced_clusters(
    data: np.ndarray,
    n_clusters: int,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], list[int]]:
    """Cluster rows into equally sized groups and order them for traversal.

    Returns the clusters in visiting order together with the original cluster
    index of each one.
    """

    n_rows = data.shape[0]
    n_clusters = min(max(1, n_clusters), n_rows)
    if n_clusters == 1:
        return [np.arange(n_rows, dtype=np.int64)], [0]

    values = data.astype(np.float64, copy=False)
    sizes = _cluster_sizes(n_rows, n_clusters)
    centroids = values[rng.choice(n_rows, size=n_clusters, replace=False)].copy()
    for _ in range(CLUSTER_ITERATIONS):
        assignments = _assign_balanced(
            _squared_distances(values, centroids),
            sizes,
        )
        for cluster in range(n_clusters):
            centroids[cluster] = values[assignments == cluster].mean(axis=0)

    clusters = [
        np.flatnonzero(assignments == cluster).astype(np.int64, copy=False)
        for cluster in range(n_clusters)
    ]
    centroids = np.asarray([values[indices].mean(axis=0) for indices in clusters])
    order = _traversal_order(centroids, values.mean(axis=0))
    return [clusters[cluster] for cluster in order], order


def matching_test_clusters(
    train: np.ndarray,
    test: np.ndarray,
    train_clusters: list[np.ndarray],
    order: list[int],
) -> list[np.ndarray]:
    """Assign test rows to the training centroids, in the same visiting order."""

    n_clusters = len(train_clusters)
    train_values = train.astype(np.float64, copy=False)
    centroids = np.empty((n_clusters, train.shape[1]), dtype=np.float64)
    for indices, cluster in zip(train_clusters, order, strict=True):
        centroids[cluster] = train_values[indices].mean(axis=0)

    assignments = _assign_balanced(
        _squared_distances(test.astype(np.float64, copy=False), centroids),
        _cluster_sizes(test.shape[0], n_clusters),
    )
    return [
        np.flatnonzero(assignments == cluster).astype(np.int64, copy=False)
        for cluster in order
    ]


def _cluster_sizes(n_rows: int, n_clusters: int) -> np.ndarray:
    """Return capacities that differ by at most one row."""

    base, remainder = divmod(n_rows, n_clusters)
    return np.asarray(
        [base + (cluster < remainder) for cluster in range(n_clusters)],
        dtype=np.int64,
    )


def _squared_distances(data: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    data_norm = np.sum(data * data, axis=1, keepdims=True)
    centroid_norm = np.sum(centroids * centroids, axis=1)[None, :]
    distances = data_norm + centroid_norm - 2.0 * (data @ centroids.T)
    return np.maximum(distances, 0.0)


def _assign_balanced(distances: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Greedily assign rows to their nearest cluster that still has room.

    Rows with the clearest preference are assigned first. Row and cluster
    indices break ties, so the result is deterministic.
    """

    n_rows, n_clusters = distances.shape
    preferences = np.argsort(distances, axis=1, kind="stable")
    if n_clusters == 1:
        margin = np.full(n_rows, np.inf)
    else:
        best_two = np.take_along_axis(distances, preferences[:, :2], axis=1)
        margin = best_two[:, 1] - best_two[:, 0]

    remaining = sizes.copy()
    assignments = np.full(n_rows, -1, dtype=np.int64)
    for row in np.lexsort((np.arange(n_rows), -margin)):
        for cluster in preferences[row]:
            if remaining[cluster] > 0:
                assignments[row] = cluster
                remaining[cluster] -= 1
                break
    return assignments


def _traversal_order(centroids: np.ndarray, global_mean: np.ndarray) -> list[int]:
    """Start farthest from the mean, then visit the nearest unvisited centroid."""

    n_clusters = centroids.shape[0]
    distance_from_mean = np.linalg.norm(centroids - global_mean, axis=1)
    order = [int(np.lexsort((np.arange(n_clusters), -distance_from_mean))[0])]
    remaining = set(range(n_clusters)) - set(order)
    while remaining:
        candidates = np.asarray(sorted(remaining), dtype=np.int64)
        distances = np.linalg.norm(
            centroids[candidates] - centroids[order[-1]],
            axis=1,
        )
        order.append(int(candidates[np.lexsort((candidates, distances))[0]]))
        remaining.remove(order[-1])
    return order
