"""Edge-index utilities."""

import torch
from torch_geometric.utils import coalesce, to_undirected


def canonical_edge_index(edge_index, num_nodes):
    """Undirected, self-loop-free, coalesced, lexicographically sorted edge_index."""
    edge_index = to_undirected(edge_index.cpu().long(), num_nodes=num_nodes)
    mask = edge_index[0] != edge_index[1]
    edge_index = edge_index[:, mask]
    edge_index = coalesce(edge_index, num_nodes=num_nodes)
    order = torch.argsort(edge_index[0] * num_nodes + edge_index[1])
    return edge_index[:, order].contiguous()
