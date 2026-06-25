import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Data

from graph_overparam.oversmoothing.base import OversmoothingStrategy


class BatchNormStrategy(OversmoothingStrategy):
    """Applies a BatchNorm1d over node features after every conv layer."""

    def setup(self, hidden_channels: int, num_layers: int) -> None:
        super().setup(hidden_channels, num_layers)
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden_channels) for _ in range(num_layers))

    def post_conv(self, h: Tensor, h_in: Tensor, layer_idx: int) -> Tensor:
        return self.norms[layer_idx](h)


class ResidualStrategy(OversmoothingStrategy):
    """Residual skip connections: the input of every conv layer is added to its output."""

    def post_conv(self, h: Tensor, h_in: Tensor, layer_idx: int) -> Tensor:
        return h + h_in


class UNetSkipStrategy(OversmoothingStrategy):
    """
    U-Net style long skip connections between layers at mirrored depths:
    the output of layer `i` in the first half of the network is added to the
    output of layer `num_layers - 1 - i` in the second half.
    """

    def begin(self, data: Data) -> None:
        self._stored: dict[int, Tensor] = {}

    def post_conv(self, h: Tensor, h_in: Tensor, layer_idx: int) -> Tensor:
        half = self.num_layers // 2
        if layer_idx < half:
            self._stored[layer_idx] = h
        elif layer_idx >= self.num_layers - half:
            h = h + self._stored.pop(self.num_layers - 1 - layer_idx)
        return h


class DropEdgeStrategy(OversmoothingStrategy):
    """
    DropEdge (Rong et al., 2020): randomly remove a fraction of edges at each training
    step, which slows oversmoothing and acts as a data augmentation. A single edge mask is
    sampled per forward pass and shared by all layers; dropping is disabled during
    evaluation (the strategy is an nn.Module, so it follows the model's train/eval mode).

    Args:
        drop_prob: Fraction of edges to drop during training.
    """

    def __init__(self, drop_prob: float = 0.5):
        super().__init__()
        self.drop_prob = drop_prob

    def begin(self, data: Data) -> None:
        if self.training and self.drop_prob > 0:
            keep = torch.rand(data.edge_index.size(1), device=data.edge_index.device) >= self.drop_prob
            self._keep_mask = keep
        else:
            self._keep_mask = None

    def edge_index(self, data: Data, edge_index: Tensor) -> Tensor:
        if self._keep_mask is None:
            return edge_index
        return edge_index[:, self._keep_mask]
