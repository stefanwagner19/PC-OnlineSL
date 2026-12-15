"""Vtree initializers used by the experiment suites."""

from __future__ import annotations

from ._clt import data_clt_vtree_json
from ._core_loader import RustVTree


class VTree:
    """A variable tree owned by the native RuPCCL core."""

    def __init__(self, core: RustVTree):
        self._core = core

    @staticmethod
    def random_vtree(n_variables: int) -> "VTree":
        """Create a Paper Section 3.1 randomly ordered and shaped vtree."""
        return VTree(RustVTree.random_vtree(_positive_width(n_variables)))

    @staticmethod
    def random_balanced_vtree(n_variables: int) -> "VTree":
        """Create a Paper Section 3.1 randomly ordered balanced vtree."""
        return VTree(
            RustVTree.random_balanced_vtree(_positive_width(n_variables))
        )

    @staticmethod
    def _from_data(data) -> "VTree":
        return VTree(RustVTree.from_json(data_clt_vtree_json(data)))


def _positive_width(n_variables: int) -> int:
    n_variables = int(n_variables)
    if n_variables <= 0:
        raise ValueError("n_variables must be positive.")
    return n_variables
