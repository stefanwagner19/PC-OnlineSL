# Online Structure Learning of Probabilistic Circuits

Code for the paper *Online Structure Learning of Probabilistic Circuits* by
Stefan Wagner, Anish Kuttetira and YooJung Choi (AAAI 2027).

The method learns a deterministic, structured-decomposable probabilistic
circuit from a data stream. Every incoming batch triggers one **split** or,
once the circuit exceeds its parameter budget, one **merge**, and a decay
factor λ lets the circuit adapt to distribution shifts. The learner is in
`RuPCCL/` (a Rust core with a Python package); the experiments are plain
scripts in `cli/`.

## Setup

Requires Python 3.10 or newer and Rust ([rustup](https://rustup.rs)).

```bash
pip install -r requirements.txt
pip install ./RuPCCL             # compiles the Rust core
python cli/download_data.py      # DEBD and MNIST, 185 MB; ELEC2 and SpamAssassin are included
python cli/reproduce.py          # quick check, takes a few seconds
```

## Experiments

One call is one run. Results are written as CSV files to `results/`, and the
default options are the settings of the paper.

```bash
# DEBD: offline baseline, static and non-static stream (Figures 2 and 7-10)
python cli/run_debd.py --dataset plants --stream clustered --init random_vtree

# Label-induced shift on MNIST (Figures 3 and 11)
python cli/run_mnist.py --decay 0.9 --buffer weighted

# Natural concept drift on ELEC2 and SpamAssassin (Figure 4)
python cli/run_natural_drift.py --dataset elec2 --decay 0.99

# Merging efficiency (Figures 5, 6, 12 and 13)
python cli/run_merging_ablation.py --dataset plants --passes 2

# Runtime (Table 1)
python cli/run_runtime_benchmark.py

# Every run of the paper (1,460 runs; --dry-run only prints them)
python cli/reproduce_full.py --dry-run
```

The stream, the initialization, merging and the Data CLT controls are options
of `run_debd.py`. Every script lists its options with `--help`.

`reference_results/` contains precomputed results of the Strudel and oSLRAU
baselines. [`RuPCCL/docs/PSEUDOCODE_MAP.md`](RuPCCL/docs/PSEUDOCODE_MAP.md)
shows where the algorithms of the paper are implemented.

## Citation

```bibtex
@inproceedings{wagner2027online,
  title     = {Online Structure Learning of Probabilistic Circuits},
  author    = {Wagner, Stefan and Kuttetira, Anish and Choi, YooJung},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
