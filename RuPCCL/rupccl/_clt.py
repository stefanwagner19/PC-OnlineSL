"""Data-dependent vtree construction for binary Chow--Liu trees."""

from __future__ import annotations

from collections import deque
from typing import TypeAlias

import numpy as np


_TreeSpec: TypeAlias = tuple[str, int | list["_TreeSpec"]]


def data_clt_vtree_json(data: np.ndarray, alpha: float = 1.0) -> str:
    """Build the data-driven vtree from Paper Section 3.1.

    Pairwise mutual information defines a maximum spanning tree, which is
    rooted at its Jordan center before conversion to the native vtree format.
    """
    import json

    mutual_information = _mutual_information_matrix(data, alpha)
    # Preserve the reference implementation's explicit matrix-to-cost
    # symmetrization. The second averaging pass matters for deterministic MST
    # tie-breaking on wide, highly sparse datasets.
    costs = -0.5 * (mutual_information + mutual_information.T)
    np.fill_diagonal(costs, 0.0)
    edges = _prim_mst_edges(costs)
    root = _jordan_center(mutual_information.shape[0], edges)
    children = _root_tree(mutual_information.shape[0], edges, root)
    specification = _rooted_tree_spec(children, root)

    nodes: dict[str, dict[str, object]] = {}
    next_node_id = 1

    def visit(node: _TreeSpec) -> int:
        nonlocal next_node_id
        kind, payload = node
        node_id = next_node_id
        next_node_id += 1
        if kind == "outer":
            nodes[str(node_id)] = {
                "id": node_id,
                "kind": {"Outer": {"var": int(payload)}},
            }
        else:
            child_ids = [visit(child) for child in payload]
            nodes[str(node_id)] = {
                "id": node_id,
                "kind": {"Inner": {"children": child_ids}},
            }
        return node_id

    root_id = visit(specification)
    return json.dumps(
        {
            "root": root_id,
            "nodes": nodes,
            "next_node_id": next_node_id,
        }
    )


def _mutual_information_matrix(data: np.ndarray, alpha: float) -> np.ndarray:
    """Compute the smoothed pairwise MI matrix from Paper Section 3.1."""
    raw = np.asarray(data)
    if raw.ndim != 2 or raw.shape[1] == 0:
        raise ValueError("data must have shape (n_samples, n_variables).")
    if raw.dtype != np.bool_ and not np.all((raw == 0) | (raw == 1)):
        raise ValueError("data must contain only binary values.")
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha < 0.0:
        raise ValueError("alpha must be finite and non-negative.")

    x = raw.astype(np.float64, copy=False)
    n_rows = x.shape[0]
    denominator = n_rows + 4.0 * alpha
    if denominator <= 0.0:
        raise ValueError("data must contain at least one row when alpha is zero.")

    n11 = x.T @ x
    n1 = x.sum(axis=0)
    n10 = n1[:, None] - n11
    n01 = n1[None, :] - n11
    n00 = n_rows - n1[:, None] - n1[None, :] + n11

    p00 = (n00 + alpha) / denominator
    p01 = (n01 + alpha) / denominator
    p10 = (n10 + alpha) / denominator
    p11 = (n11 + alpha) / denominator
    px0 = p00 + p01
    px1 = p10 + p11
    py0 = p00 + p10
    py1 = p01 + p11
    eps = 1e-12
    mutual_information = (
        p00 * (np.log(p00 + eps) - np.log(px0 + eps) - np.log(py0 + eps))
        + p01 * (np.log(p01 + eps) - np.log(px0 + eps) - np.log(py1 + eps))
        + p10 * (np.log(p10 + eps) - np.log(px1 + eps) - np.log(py0 + eps))
        + p11 * (np.log(p11 + eps) - np.log(px1 + eps) - np.log(py1 + eps))
    )
    mutual_information = np.maximum(
        0.5 * (mutual_information + mutual_information.T),
        0.0,
    )
    np.fill_diagonal(mutual_information, 0.0)
    return mutual_information


def _prim_mst_edges(costs: np.ndarray) -> list[tuple[int, int]]:
    """Construct the Paper Section 3.1 maximum-MI spanning tree."""
    n_variables = costs.shape[0]
    if n_variables == 1:
        return []

    visited = np.zeros(n_variables, dtype=np.bool_)
    best_weight = np.full(n_variables, np.inf, dtype=np.float64)
    best_parent = np.full(n_variables, -1, dtype=np.int64)
    visited[0] = True
    best_weight[1:] = costs[0, 1:]
    best_parent[1:] = 0

    edges: list[tuple[int, int]] = []
    for _ in range(n_variables - 1):
        candidates = [
            (float(best_weight[child]), int(best_parent[child]), child)
            for child in range(n_variables)
            if not visited[child] and best_parent[child] >= 0
        ]
        if not candidates:
            raise ValueError("Unable to construct a spanning tree.")
        _, parent, child = min(candidates)
        edges.append((parent, child))
        visited[child] = True
        for candidate in range(n_variables):
            if visited[candidate]:
                continue
            key = (float(costs[child, candidate]), child)
            current = (float(best_weight[candidate]), int(best_parent[candidate]))
            if key < current:
                best_weight[candidate] = costs[child, candidate]
                best_parent[candidate] = child
    return edges


def _adjacency(
    n_variables: int,
    edges: list[tuple[int, int]],
) -> list[list[int]]:
    adjacency = [[] for _ in range(n_variables)]
    for left, right in edges:
        adjacency[left].append(right)
        adjacency[right].append(left)
    for neighbors in adjacency:
        neighbors.sort()
    return adjacency


def _distances(adjacency: list[list[int]], root: int) -> list[int]:
    distances = [-1] * len(adjacency)
    distances[root] = 0
    queue = deque([root])
    while queue:
        node = queue.popleft()
        for neighbor in adjacency[node]:
            if distances[neighbor] < 0:
                distances[neighbor] = distances[node] + 1
                queue.append(neighbor)
    return distances


def _jordan_center(
    n_variables: int,
    edges: list[tuple[int, int]],
) -> int:
    """Select the Paper Section 3.1 Jordan-center root."""
    adjacency = _adjacency(n_variables, edges)
    return min(
        range(n_variables),
        key=lambda node: (max(_distances(adjacency, node)), node),
    )


def _root_tree(
    n_variables: int,
    edges: list[tuple[int, int]],
    root: int,
) -> list[list[int]]:
    adjacency = _adjacency(n_variables, edges)
    children = [[] for _ in range(n_variables)]
    seen = {root}
    queue = deque([root])
    while queue:
        node = queue.popleft()
        for neighbor in adjacency[node]:
            if neighbor not in seen:
                seen.add(neighbor)
                children[node].append(neighbor)
                queue.append(neighbor)
    return children


def _rooted_tree_spec(children: list[list[int]], node: int) -> _TreeSpec:
    leaf: _TreeSpec = ("outer", node + 1)
    child_subtrees = [
        _rooted_tree_spec(children, child)
        for child in children[node]
    ]
    if not child_subtrees:
        return ("inner", [leaf])
    return ("inner", [leaf, _binary_inner_tree(child_subtrees)])


def _binary_inner_tree(nodes: list[_TreeSpec]) -> _TreeSpec:
    if len(nodes) == 1:
        return nodes[0]
    midpoint = len(nodes) // 2
    return (
        "inner",
        [
            _binary_inner_tree(nodes[:midpoint]),
            _binary_inner_tree(nodes[midpoint:]),
        ],
    )
