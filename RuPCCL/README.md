# RuPCCL

RuPCCL is the Rust-backed learner behind *Online Structure Learning of
Probabilistic Circuits*. The package keeps only the operations required by the
experiments in `../cli`: binary parameter updates,
log-space forward evaluation, fixed-depth splitting, parameter-budget merging,
statistic decay, replay buffers, and three vtree initialization families.

## Install

RuPCCL requires Python 3.10 or newer and Rust/Cargo 1.85.0 or newer.

```bash
python -m pip install .
```

This compiles the Rust core with [maturin](https://www.maturin.rs). The
repository's `rust-toolchain.toml` selects the Rust version used for the paper
when Rustup is installed. Set the environment variable `RUPCCL_THREADS` to
choose the number of threads of the native core.

## Initialization modes

- `VTree.random_balanced_vtree`: random variable order with balanced shape.
- `VTree.random_vtree` plus `clt_initialization=True`: random vtree with the
  CLT circuit construction (`--init random_vtree_clt` in the experiments).
- `Circuit.init_data_clt`: a data-dependent Chow--Liu/Jordan-center vtree,
  initialized from the first update batch.

A balanced vtree may also be combined with `clt_initialization=True`.

## Minimal example

```python
import random

import numpy as np

from rupccl import Circuit, VTree, train_circuit_on_data

random.seed(42)
data = np.random.default_rng(42).integers(
    0, 2, size=(1_000, 32), dtype=np.int8
).astype(np.bool_)

circuit = Circuit.init_from_vtree(
    VTree.random_balanced_vtree(data.shape[1]),
    max_splits=1_000_000,
)

train_circuit_on_data(circuit, data)
circuit.split(max_depth=1)
log_probabilities = circuit.forward_log(data[:64])
```