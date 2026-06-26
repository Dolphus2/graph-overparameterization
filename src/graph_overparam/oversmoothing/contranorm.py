import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from graph_overparam.oversmoothing.base import OversmoothingStrategy


class ContraNormStrategy(OversmoothingStrategy):
    """
    ContraNorm (Guo et al., ICLR 2023): a normalization applied after every conv that adds
    a contrastive / uniformity term, pushing node representations apart to counteract
    oversmoothing. For node features H (N x d):

        H <- H - scale * softmax(H H^T / temp) H
        H <- LayerNorm(H)

    The softmax term is a row-stochastic self-attention over nodes; subtracting it spreads
    representations that have become too similar. A per-layer LayerNorm follows.

    Note: the H H^T term is O(N^2) in the number of nodes, so this is intended for the
    node-classification graphs (PubMed, Chameleon). On batched-graph datasets it is computed
    over all nodes in the batch.

    Args:
        scale: Strength of the contrastive (uniformity) term.
        temp: Softmax temperature.
    """

    def __init__(self, scale: float = 0.2, temp: float = 1.0):
        super().__init__()
        self.scale = scale
        self.temp = temp

    def setup(self, hidden_channels: int, num_layers: int) -> None:
        super().setup(hidden_channels, num_layers)
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_channels) for _ in range(num_layers))

    def post_conv(self, h: Tensor, h_in: Tensor, layer_idx: int) -> Tensor:
        sim = F.softmax((h @ h.transpose(-2, -1)) / self.temp, dim=-1)
        h = h - self.scale * torch.matmul(sim, h)
        return self.norms[layer_idx](h)
