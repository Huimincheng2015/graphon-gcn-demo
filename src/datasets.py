"""Dataset loading + the Planetoid-style semi-supervised split (self-contained).

Loads a benchmark graph with PyTorch Geometric (downloading into ./data on first use) and builds
the transductive split used in the paper: 20 labelled training nodes per class, 500 validation,
1000 test, drawn at random from a fixed seed.  In the transductive setting the graph (all nodes and
edges) is fully observed; only the node *labels* are split into train/val/test.
"""

import os

import torch
from torch_geometric.datasets import Planetoid, Coauthor, Amazon

from .graph_utils import canonical_edge_index

# Raw files download here on first use (gitignored).
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def load_dataset(name):
    """Return a PyG `Data` object (x, edge_index, y, num_classes) for a benchmark graph."""
    name = name.lower()
    root = os.path.join(DATA_DIR, name)
    if name in ("cora", "citeseer", "pubmed"):
        ds = Planetoid(root=root, name=name.capitalize())
    elif name in ("cs", "physics"):
        ds = Coauthor(root=root, name="CS" if name == "cs" else "Physics")
    elif name in ("computers", "photo"):
        ds = Amazon(root=root, name="Computers" if name == "computers" else "Photo")
    else:
        raise ValueError(f"unknown dataset {name!r}")
    data = ds[0]
    data.num_classes = int(ds.num_classes)
    return data


def random_split(data, seed, num_train_per_class=20, num_val=500, num_test=1000):
    """Attach reproducible train/val/test boolean masks to `data`.

    20 nodes per class for training, then `num_val` and `num_test` from the remaining nodes,
    all drawn with a fixed-seed generator so the split is identical across runs.
    """
    g = torch.Generator().manual_seed(seed)
    n = data.num_nodes
    y = data.y
    train_mask = torch.zeros(n, dtype=torch.bool)
    for c in range(data.num_classes):
        idx = (y == c).nonzero(as_tuple=False).view(-1)
        perm = idx[torch.randperm(idx.size(0), generator=g)]
        train_mask[perm[:num_train_per_class]] = True
    remaining = (~train_mask).nonzero(as_tuple=False).view(-1)
    remaining = remaining[torch.randperm(remaining.size(0), generator=g)]
    val_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)
    val_mask[remaining[:num_val]] = True
    test_mask[remaining[num_val:num_val + num_test]] = True
    data.train_mask, data.val_mask, data.test_mask = train_mask, val_mask, test_mask
    return data


def describe(data):
    """Basic statistics of a loaded graph (undirected, self-loop-free edge count)."""
    n = int(data.num_nodes)
    edges = canonical_edge_index(data.edge_index, n).size(1) // 2
    return {"nodes": n, "edges": int(edges), "avg_degree": 2.0 * edges / n,
            "density": 2.0 * edges / (n * (n - 1)),
            "features": int(data.num_node_features), "classes": int(data.num_classes)}
