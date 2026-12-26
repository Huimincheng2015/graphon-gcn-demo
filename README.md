# GDM-GCN: demo code

This repository contains code that runs **GDM-GCN** (graphon-denoised operator shrinkage for graph
convolution) for semi-supervised node classification on the Cora citation graph.

## The method

A GCN propagates node features over the observed adjacency matrix `A`, which is one noisy draw from
a latent edge-probability matrix `P`. Propagation therefore carries sampling noise, most of all at
nodes with few observed neighbors. GDM-GCN has two steps.

**1. Graphon estimate (NCSS).** Noise-calibrated spectral smoothing estimates `P` from `A` alone,
without node features or labels.

- *Stage 1* keeps the eigencomponents of `A` with `|eigenvalue| >= τ`, where
  `τ = (2+η)·σ̂·√n`, `σ̂ = √(p̂(1−p̂))`, `p̂` is the edge density and `η = 0.01`, then clips the
  reconstruction to `[0, 1]`.
- *Stage 2* runs neighborhood smoothing on the Stage 1 estimate, with node similarities read from
  that estimate rather than from `A`.

The estimate is stored as its rank-256 eigen-approximation `B`. Rows with total weight below `1e-6`
are removed, together with their columns, until none remain.

**2. Operator shrinkage.** Each of the two GCN layers propagates with

```
S = D_s + (I − D_s) [ (I − Λ) N(A) + Λ N(B) ]
s_i = c / (c + max(d_i, 1))      self-weight of node i
λ_i = κ / (κ + d_i)              graphon share of node i's neighbor weight
```

- `N(·)` normalizes a matrix symmetrically by its own degrees, without adding self-loops, so `A` and
  `B` are normalized separately.
- `d_i` is the observed degree. A node with few observed neighbors gives the graphon a larger share
  of its neighbor weight.
- Boundary rules: a node with no observed edge places its neighbor weight on the graphon, a node
  whose graphon row was removed uses its observed edges only, and a node with neither keeps all of
  its weight on itself.

**Configuration selection.** For each split, validation accuracy selects one of 16 configurations;
ties go to the configuration listed first.

| Configuration | Self-loop weight `c` | Graphon parameter `κ` |
|---|---|---|
| `gcn` | plain GCN | no graphon |
| `k0.5`, …, `k64` | fixed at 1 | κ ∈ {0.5, 1, 2, 4, 8, 16, 64} |
| `sw_none` | learned in each layer | no graphon |
| `swk0.5`, …, `swk64` | learned in each layer | κ ∈ {0.5, 1, 2, 4, 8, 16, 64} |

## Install and run

```bash
pip install -r requirements.txt   # torch, torch_geometric, numpy, scipy
python demo_cora.py               # one split (seed 100); Cora downloads into ./data on first run
python demo_cora.py --splits 10   # ten splits (seeds 100-109)
```

The script prints the NCSS threshold and the number of retained components, then the configuration
selected on each split and its test accuracy next to plain GCN.

## Settings

Two layers, 64 hidden units, dropout 0.5, Adam with learning rate 0.01 and weight decay 5·10⁻⁴
(not applied to the learned `log c`), at most 200 epochs, early stopping on validation loss with
patience 30. Split: 20 labeled nodes per class, 500 validation nodes, 1000 test nodes.

## Files

| File | Content |
|---|---|
| `demo_cora.py` | the end-to-end run on Cora |
| `src/ncss.py` | NCSS (Stage 1 calibrated spectral thresholding, Stage 2 neighborhood smoothing) |
| `src/gdm_gcn.py` | the GDM-GCN operator and model, the rank-256 graphon target, and the 16 configurations |
| `src/train.py` | full-batch training with early stopping and the validation checkpoint |
| `src/datasets.py` | dataset loading and the random split |
| `src/graph_utils.py` | edge-index utilities |
