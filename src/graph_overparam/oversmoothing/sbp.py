import torch
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data

from graph_overparam.oversmoothing.base import OversmoothingStrategy


class SBPStrategy(OversmoothingStrategy):
    """
    Signed graphs and Structurally Balanced Propagation (SBP).

    Builds a signed, degree-normalized adjacency matrix and interleaves a signed
    propagation step after every conv layer:

        h <- (1 - lam) * h + lam * A_signed @ h

    Edges between dissimilar nodes get a negative sign, which repels their representations
    instead of averaging them and thereby counteracts oversmoothing (structural balance
    theory: "the enemy of my friend is my enemy").

    Signs are assigned to *every* edge from feature (dis)similarity, so the (typically vast)
    majority of unlabeled nodes contribute: an edge is negative when its cosine similarity is
    below the graph's mean similarity (offset by `threshold`). The similarity is measured
    relative to the graph mean so the rule works regardless of feature scale/sign (e.g.
    PubMed's non-negative TF-IDF features, whose cosine similarity is always >= 0). Where
    both endpoints are labeled training nodes, the true label agreement overrides the
    feature-based sign (same class -> +1, different class -> -1).

    Since the signed propagation is a separate step, this strategy is agnostic to
    the conv type and works with convs that do not support edge weights (e.g. GAT).

    Args:
        lam: Mixing coefficient of the signed propagation step.
        threshold: Offset (in cosine-similarity units) added to the graph mean similarity to
            set the negative-sign cutoff: an edge is negative when its similarity is below
            `mean + threshold`. 0 signs the below-average-similarity edges; lower values sign
            fewer edges.
    """

    def __init__(self, lam: float = 0.5, threshold: float = 0.0):
        super().__init__()
        self.lam = lam
        self.threshold = threshold

    def _edge_signs(self, data: Data) -> Tensor:
        src, dst = data.edge_index

        # Feature (dis)similarity for every edge, relative to the graph mean similarity.
        x = data.x.float()
        sim = F.cosine_similarity(x[src], x[dst], dim=-1)
        signs = torch.ones(sim.size(0), device=sim.device)
        signs[sim - sim.mean() < self.threshold] = -1.0

        # Where both endpoints are labeled training nodes, trust the labels over features.
        train_mask = getattr(data, "train_mask", None)
        if train_mask is not None and data.y is not None and data.y.dim() == 1:
            known = train_mask[src] & train_mask[dst]
            same_label = data.y[src] == data.y[dst]
            signs[known & same_label] = 1.0
            signs[known & ~same_label] = -1.0

        return signs

    def begin(self, data: Data) -> None:
        num_nodes = data.num_nodes
        src = data.edge_index[0]

        # Row-normalize by the unsigned degree so propagation stays a (signed) average.
        degree = torch.zeros(num_nodes, device=data.edge_index.device)
        degree.scatter_add_(0, src, torch.ones_like(src, dtype=degree.dtype))
        weights = self._edge_signs(data) / degree[src].clamp(min=1)

        self._adj = torch.sparse_coo_tensor(data.edge_index, weights, size=(num_nodes, num_nodes)).coalesce()

    def post_conv(self, h: Tensor, h_in: Tensor, layer_idx: int) -> Tensor:
        # Sparse mm has no bf16/fp16 CUDA kernel. Disabling autocast is required (not just
        # casting h to fp32): under autocast the op's inputs would otherwise be re-cast to
        # the low-precision dtype, re-triggering the error.
        device_type = "cuda" if h.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            propagated = torch.sparse.mm(self._adj, h.float()).to(h.dtype)
        return (1 - self.lam) * h + self.lam * propagated
