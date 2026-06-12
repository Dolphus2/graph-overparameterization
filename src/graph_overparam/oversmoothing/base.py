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

    def post_conv(self, h: Tensor, h_in: Tensor, layer_idx: int) -> Tensor:
        """Transform the output of layer `layer_idx`. `h_in` is the input to that layer."""
        return h

    def finalize(self, h: Tensor) -> Tensor:
        """Produce the final node embedding after the last layer."""
        return h


class NoStrategy(OversmoothingStrategy):
    """Baseline: plain layer stacking without any oversmoothing mitigation."""
