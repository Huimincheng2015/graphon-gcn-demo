"""GDM-GCN on Cora.

  1. Data and split   load Cora; 20 labeled nodes per class, 500 validation nodes, 1000 test nodes.
  2. NCSS graphon     estimate the edge-probability matrix P_hat from the observed graph A
                      (calibrated spectral thresholding, then neighborhood smoothing) and store
                      it at rank 256.
  3. GDM-GCN          train the 16 configurations, select one by validation accuracy, and report
                      its test accuracy next to plain GCN.

Run:
  python demo_cora.py              # one split (split seed 100)
  python demo_cora.py --splits 10  # ten splits (seeds 100-109)
"""

import argparse
import os
import sys

import numpy as np
import scipy.sparse as sp
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from src import ncss  # noqa: E402
from src.datasets import load_dataset, random_split, describe  # noqa: E402
from src.graph_utils import canonical_edge_index  # noqa: E402
from src.gdm_gcn import CONFIGS, HP, RANK, LowRankGraphon, normalized_adjacency, build_model  # noqa: E402
from src.train import train_model  # noqa: E402

ETA = 0.01


def estimate_graphon(data):
    """NCSS estimate of P from the observed graph: symmetric, in [0, 1], zero diagonal."""
    n = data.num_nodes
    ei = canonical_edge_index(data.edge_index, n).numpy()
    A = sp.coo_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n, n)).tocsr()
    A.setdiag(0.0)
    A.eliminate_zeros()
    A.data[:] = 1.0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    P, info = ncss.ncss(A, eta=ETA, backend="gpu", device=device)   # float32 path, also on a CPU
    P = np.asarray(P, dtype=np.float32)
    P = (P + P.T) / 2.0
    np.clip(P, 0.0, 1.0, out=P)
    np.fill_diagonal(P, 0.0)
    return P, info


def run_split(data, A_hat, deg, graphon, seed):
    """Train the 16 configurations on one split and select by validation accuracy (ties: first listed)."""
    masks = (data.train_mask, data.val_mask, data.test_mask)
    rows = []
    for name in CONFIGS:
        torch.manual_seed(seed)
        model = build_model(name, data, A_hat, deg, graphon)
        res = train_model(model, data.x, data.y, *masks, lr=HP["lr"], weight_decay=HP["weight_decay"],
                          max_epochs=HP["max_epochs"], patience=HP["patience"])
        rows.append(dict(config=name, val=res.val_accuracy, test=res.test_accuracy))
    best = max(rows, key=lambda r: r["val"])           # max() keeps the first of tied values
    return rows, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=1, help="number of random splits (seeds 100, 101, ...)")
    args = ap.parse_args()

    base = load_dataset("cora")
    s = describe(base)
    print(f"[1] Cora: {s['nodes']} nodes, {s['edges']} edges, average degree {s['avg_degree']:.1f}, "
          f"{s['features']} features, {s['classes']} classes")

    P, info = estimate_graphon(base)
    graphon = LowRankGraphon(torch.from_numpy(P), rank=RANK)
    print(f"[2] NCSS: threshold tau = {info['param']:.2f}, {info['rank']} spectral components kept; "
          f"graphon stored at rank {RANK}; {100 * (1 - graphon.has_row.float().mean()):.1f}% of nodes "
          f"have an empty graphon row")

    n = base.num_nodes
    A_hat, deg = normalized_adjacency(canonical_edge_index(base.edge_index, n), n)

    print("[3] GDM-GCN: 16 configurations, selected by validation accuracy")
    sel_acc, gcn_acc = [], []
    for run in range(args.splits):
        data = random_split(base.clone(), seed=100 + run)
        data.num_classes = base.num_classes
        rows, best = run_split(data, A_hat, deg, graphon, seed=run)
        sel_acc.append(100 * best["test"])
        gcn_acc.append(100 * rows[0]["test"])
        print(f"    split {run} (seed {100 + run}): selected {best['config']:8s} "
              f"test {100 * best['test']:.1f}%   plain GCN {100 * rows[0]['test']:.1f}%")
    sd = lambda v: f" ({np.std(v, ddof=1):.2f})" if len(v) > 1 else ""
    print(f"    mean test accuracy over {args.splits} split(s): GDM-GCN {np.mean(sel_acc):.2f}{sd(sel_acc)}, "
          f"plain GCN {np.mean(gcn_acc):.2f}{sd(gcn_acc)}")


if __name__ == "__main__":
    main()
