"""
Oversmoothing diagnostics computed on node embeddings.

All functions take a node-feature matrix `x` of shape [num_nodes, dim] (and, where
relevant, the graph `edge_index`) and return a scalar tensor. They are cheap, no-grad
diagnostics meant to be logged during validation to track how representations collapse
as depth grows.

* Dirichlet energy and MAD measure smoothness over edges (both -> 0 as features become
  constant across connected nodes, the classic oversmoothing signature).
* Effective rank measures the dimensionality of the representation (-> 1 as features
  collapse onto a single direction).
* Zero-collapse fraction and feature norm diagnose collapse to the zero vector (a
  distinct failure from collapse-to-constant).
"""

import torch
import torch.nn.functional as F
from torch import Tensor


@torch.no_grad()
def dirichlet_energy(x: Tensor, edge_index: Tensor) -> Tensor:
    """Mean squared difference of features across edges. 0 means perfectly smooth."""
    src, dst = edge_index
    diff = x[src] - x[dst]
    return diff.pow(2).sum(dim=-1).mean()


@torch.no_grad()
def mad(x: Tensor, edge_index: Tensor) -> Tensor:
    """Mean Absolute Distance (Chen et al., 2020): mean of (1 - cosine similarity) over edges."""
    src, dst = edge_index
    cos = F.cosine_similarity(x[src], x[dst], dim=-1)
    return (1.0 - cos).mean()


@torch.no_grad()
def effective_rank(x: Tensor) -> Tensor:
    """
    Effective (numerical) rank (Roy & Vetterli, 2007): exp of the Shannon entropy of the
    normalized singular value spectrum. 1.0 means all energy lies on a single direction.
    NaN if `x` is not finite: the SVD then raises an error or gives a meaningless rank of 1.
    """
    if not torch.isfinite(x).all():
        return torch.full((), float("nan"), device=x.device)
    singular_values = torch.linalg.svdvals(x.float())
    singular_values = singular_values[singular_values > 0]
    if singular_values.numel() == 0:
        return torch.ones((), device=x.device)
    p = singular_values / singular_values.sum()
    entropy = -(p * p.log()).sum()
    return entropy.exp()


@torch.no_grad()
def zero_fraction(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Fraction of feature entries that have collapsed to (near) zero — the degree of 0-collapse."""
    return (x.abs() < eps).float().mean()


@torch.no_grad()
def feature_norm(x: Tensor) -> Tensor:
    """Mean L2 norm of node embeddings; small values accompany collapse to the zero vector."""
    return x.norm(dim=-1).mean()
