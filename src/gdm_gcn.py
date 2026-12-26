"""GDM-GCN: graphon-denoised operator shrinkage for graph convolution.

Each layer propagates node representations h with the per-node operator

    S h = D_s h + (I - D_s)(I - Lambda) A_hat h + (I - D_s) Lambda G_hat h

  A_hat   observed adjacency, symmetrically normalized by its degrees (no self-loops added)
  G_hat   NCSS graphon estimate P_hat, stored at rank r = 256 and normalized by its own degrees
  s_i      = c / (c + max(d_i, 1))   self-weight of node i (c = 1 as in GCN, or learned per layer)
  lambda_i = kappa / (kappa + d_i)    graphon share of node i's neighbor weight (kappa fixed per configuration)

with d_i the observed degree. A low-degree node gives the graphon a larger share of its neighbor
weight; a well-observed node keeps most of its neighbor weight on its observed edges. Boundary rules:
a node with no observed edge places its neighbor weight on the graphon, a node with an empty graphon
row uses its observed edges only, and a node with neither keeps all weight on itself.

The paper selects one of 16 configurations per split by validation accuracy (CONFIGS below):
plain GCN, the operator without the graphon with a learned self-weight c, and the operator with
kappa in {0.5, 1, 2, 4, 8, 16, 64}, each with c = 1 or with learned c.
"""

import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.nn.dense.linear import Linear

EMPTY = 1e-6          # graphon rows with total mass below this are treated as empty
RANK = 256            # rank at which the graphon is stored
KAPPAS = [0.5, 1, 2, 4, 8, 16, 64]
warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
HP = dict(hidden=64, dropout=0.5, lr=0.01, weight_decay=5e-4, max_epochs=200, patience=30)

# The 16 configurations, in the paper's tie-break order: name -> (self-weight, kappa)
#   self-weight "gcn" = c fixed at 1 (as in GCN), "learn" = c learned per layer
#   kappa None = no graphon
CONFIGS = {"gcn": ("gcn", None)}
CONFIGS.update({f"k{k:g}": ("gcn", k) for k in KAPPAS})
CONFIGS["sw_none"] = ("learn", None)
CONFIGS.update({f"swk{k:g}": ("learn", k) for k in KAPPAS})


# ----------------------------------------------------------------------------- operators
def normalized_adjacency(edge_index, num_nodes):
    """Sparse D^{-1/2} A D^{-1/2} (no self-loops) and the degree vector d."""
    w = torch.ones(edge_index.size(1))
    d = torch.zeros(num_nodes).index_add_(0, edge_index[0], w)
    inv = torch.where(d > 0, d.clamp_min(1e-12).rsqrt(), torch.zeros_like(d))
    A_hat = torch.sparse_coo_tensor(edge_index, inv[edge_index[0]] * w * inv[edge_index[1]],
                                    (num_nodes, num_nodes)).coalesce().to_sparse_csr()
    return A_hat, d


def drop_empty(P):
    """Zero the rows/columns of P whose mass is ~0, repeating until stable."""
    keep = P.sum(1) > EMPTY
    while True:
        P.mul_(keep[:, None]).mul_(keep[None, :])
        new = P.sum(1) > EMPTY
        if torch.equal(new, keep):
            return P, keep
        keep = new


def lowrank_factors(P, r):
    """Top-r eigenpairs (by |eigenvalue|) of the symmetric matrix P."""
    if P.size(0) <= 8000:
        e, U = torch.linalg.eigh(P.double())
        o = e.abs().argsort(descending=True)[:r]
        return U[:, o].to(P.dtype).contiguous(), e[o].to(P.dtype).contiguous()
    U, S, V = torch.svd_lowrank(P, q=r + 32, niter=6)
    sign = torch.sign((U * V).sum(0))
    o = S.argsort(descending=True)[:r]
    return U[:, o].contiguous(), (S * sign)[o].contiguous()


class LowRankGraphon:
    """G_hat h = D_g^{-1/2} U diag(e) U^T D_g^{-1/2} h, never forming the n x n matrix."""

    def __init__(self, P, rank=RANK):
        P, keep = drop_empty(P.float().clone())
        self.U, self.e = lowrank_factors(P, rank)
        g = self.U @ (self.e * (self.U.T @ torch.ones(P.size(0))))   # row sums of the rank-r graphon
        self.has_row = keep & (g > EMPTY)                               # nodes with a nonempty graphon row
        self.inv = torch.where(self.has_row, g.clamp_min(1e-30).rsqrt(), torch.zeros_like(g))

    def __matmul__(self, h):
        return self.inv[:, None] * (self.U @ (self.e[:, None] * (self.U.T @ (self.inv[:, None] * h))))


# ----------------------------------------------------------------------------- model
class GDMGCN(nn.Module):
    """Two-layer GDM-GCN for one configuration (self_mode, kappa)."""

    def __init__(self, in_dim, hidden, out_dim, dropout, A_hat, deg, graphon, self_mode="learn",
                 kappa=None, c_init=1.0):
        super().__init__()
        self.A_hat, self.G_hat, self.dropout = A_hat, graphon, dropout
        self.self_mode, self.kappa = self_mode, kappa
        self.lin1 = Linear(in_dim, hidden, bias=False, weight_initializer="glorot")
        self.lin2 = Linear(hidden, out_dim, bias=False, weight_initializer="glorot")
        self.b1, self.b2 = nn.Parameter(torch.zeros(hidden)), nn.Parameter(torch.zeros(out_dim))
        self.d = deg
        self.has_edge = (deg > 0).float()
        self.has_g = graphon.has_row.float() if kappa is not None else torch.zeros_like(deg)
        self.dc = deg.clamp_min(1.0)                      # an isolated node gets s = c/(c+1)
        # log c for each layer (named raw_lambdas so the training loop excludes it from weight decay)
        self.raw_lambdas = nn.Parameter(torch.tensor([[math.log(c_init) if self_mode == "learn" else 0.0, 0.0]] * 2))

    def c(self, layer):
        return self.raw_lambdas[layer, 0].exp() if self.self_mode == "learn" else torch.ones(())

    def weights(self, layer):
        """Per-node weights (s, r, g) on the node itself, observed neighbors, and graphon neighbors."""
        c = self.c(layer)
        s = c / (c + self.dc)
        lam = torch.zeros_like(self.d) if self.kappa is None else self.kappa / (self.kappa + self.d)
        a, b = (1 - lam) * self.has_edge, lam * self.has_g
        tot = a + b
        ok = tot > 0
        safe = torch.where(ok, tot, torch.ones_like(tot))
        r = torch.where(ok, (1 - s) * a / safe, torch.zeros_like(s))
        g = torch.where(ok, (1 - s) * b / safe, torch.zeros_like(s))
        s = torch.where(ok, s, torch.ones_like(s))
        return s, r, g

    def lambdas(self):
        """Mean graphon coefficient (1 - s_i) lambda_i per layer (g-bar in the paper)."""
        with torch.no_grad():
            return torch.stack([self.weights(l)[2].mean() for l in (0, 1)])

    def _prop(self, h, layer):
        s, r, g = self.weights(layer)
        out = s[:, None] * h + r[:, None] * (self.A_hat @ h)
        if self.kappa is not None:
            out = out + g[:, None] * (self.G_hat @ h)
        return out

    def forward(self, x):
        x = F.dropout(x, self.dropout, self.training)
        x = F.relu(self._prop(self.lin1(x), 0) + self.b1)
        x = F.dropout(x, self.dropout, self.training)
        return self._prop(self.lin2(x), 1) + self.b2


class GCN(nn.Module):
    """Plain two-layer GCN (Kipf & Welling): configuration "gcn"."""

    def __init__(self, in_dim, hidden, out_dim, dropout, edge_index):
        super().__init__()
        self.edge_index, self.dropout = edge_index, dropout
        self.conv1, self.conv2 = GCNConv(in_dim, hidden), GCNConv(hidden, out_dim)

    def forward(self, x):
        x = F.dropout(x, self.dropout, self.training)
        x = F.relu(self.conv1(x, self.edge_index))
        x = F.dropout(x, self.dropout, self.training)
        return self.conv2(x, self.edge_index)


def build_model(name, data, A_hat, deg, graphon, hidden=HP["hidden"], dropout=HP["dropout"]):
    """Model for one of the 16 configurations in CONFIGS."""
    if name == "gcn":
        return GCN(data.num_node_features, hidden, int(data.num_classes), dropout, data.edge_index)
    self_mode, kappa = CONFIGS[name]
    return GDMGCN(data.num_node_features, hidden, int(data.num_classes), dropout, A_hat, deg, graphon,
                  self_mode=self_mode, kappa=kappa)
