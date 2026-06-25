from typing import Sequence

import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Data


class OversmoothingStrategy(nn.Module):
    """
    Base class for oversmoothing mitigation strategies.

    A strategy hooks into the layer loop of a graph network:
    * `setup` is called once by the network after the conv stack is built,
      so the strategy can create per-layer modules (norms, JK aggregators, ...).
    * `begin` is called at the start of every forward pass, so the strategy can
      reset per-forward state and precompute graph-level quantities (e.g. signed adjacency).
    * `post_conv` is called after every conv + activation with the layer output `h`
      and the layer input `h_in`.
    * `finalize` is called once after the last layer, before the readout/decoder.

    The base class is a no-op, equivalent to no mitigation at all.
    """

    def setup(self, hidden_channels: int, num_layers: int) -> None:
        """Create per-layer modules. Called once by the network at build time."""
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers

    @property
    def width_multiplier(self) -> int:
        """
        Factor by which the strategy changes the width of the final node embedding
        (e.g. concatenating jumping knowledge multiplies the width by `num_layers`).
        The network uses this to size its decoder.
        """
        return 1

    def begin(self, data: Data) -> None:
        """Reset per-forward state. Called at the start of every forward pass."""

    def edge_index(self, data: Data, edge_index: Tensor) -> Tensor:
        """
        Transform the edge index used by every conv layer (called once per forward, after
        `begin`). Lets strategies rewire or drop edges (e.g. DropEdge, AFRC). The base
        class passes the graph through unchanged.
        """
        return edge_index

    def post_conv(self, h: Tensor, h_in: Tensor, layer_idx: int) -> Tensor:
        """Transform the output of layer `layer_idx`. `h_in` is the input to that layer."""
        return h

    def finalize(self, h: Tensor) -> Tensor:
        """Produce the final node embedding after the last layer."""
        return h


class NoStrategy(OversmoothingStrategy):
    """Baseline: plain layer stacking without any oversmoothing mitigation."""


class CompositeStrategy(OversmoothingStrategy):
    """
    Applies several oversmoothing mitigation strategies together. The hooks of each
    sub-strategy are chained in list order, so e.g. `[BatchNormStrategy, ResidualStrategy]`
    normalizes each layer's output and then adds the residual connection.

    Note that every sub-strategy receives the *original* layer input `h_in` in
    `post_conv` (not the partially transformed activation), so residual / U-Net skips
    still connect to the true layer input regardless of their position in the list.

    Args:
        strategies: The strategies to compose, applied in order.
    """

    def __init__(self, strategies: Sequence[OversmoothingStrategy]):
        super().__init__()
        self.strategies = nn.ModuleList(strategies)

    def setup(self, hidden_channels: int, num_layers: int) -> None:
        super().setup(hidden_channels, num_layers)
        for strategy in self.strategies:
            strategy.setup(hidden_channels, num_layers)

    @property
    def width_multiplier(self) -> int:
        multiplier = 1
        for strategy in self.strategies:
            multiplier *= strategy.width_multiplier
        return multiplier

    def begin(self, data: Data) -> None:
        for strategy in self.strategies:
            strategy.begin(data)

    def edge_index(self, data: Data, edge_index: Tensor) -> Tensor:
        for strategy in self.strategies:
            edge_index = strategy.edge_index(data, edge_index)
        return edge_index

    def post_conv(self, h: Tensor, h_in: Tensor, layer_idx: int) -> Tensor:
        for strategy in self.strategies:
            h = strategy.post_conv(h, h_in, layer_idx)
        return h

    def finalize(self, h: Tensor) -> Tensor:
        for strategy in self.strategies:
            h = strategy.finalize(h)
        return h
