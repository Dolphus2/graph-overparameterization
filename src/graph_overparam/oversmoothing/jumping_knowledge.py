from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.nn import JumpingKnowledge

from graph_overparam.oversmoothing.base import OversmoothingStrategy


class JumpingKnowledgeStrategy(OversmoothingStrategy):
    """
    Jumping knowledge connections (Xu et al., 2018): the outputs of all conv layers
    are collected and aggregated into the final node embedding.

    Args:
        mode: Aggregation mode, one of "cat", "max" or "lstm".
    """

    def __init__(self, mode: str = "max"):
        super().__init__()
        self.mode = mode

    def setup(self, hidden_channels: int, num_layers: int) -> None:
        super().setup(hidden_channels, num_layers)
        self.jk = JumpingKnowledge(self.mode, channels=hidden_channels, num_layers=num_layers)

    @property
    def width_multiplier(self) -> int:
        return self.num_layers if self.mode == "cat" else 1

    def begin(self, data: Data) -> None:
        self._layer_outputs: list[Tensor] = []

    def post_conv(self, h: Tensor, h_in: Tensor, layer_idx: int) -> Tensor:
        self._layer_outputs.append(h)
        return h

    def finalize(self, h: Tensor) -> Tensor:
        return self.jk(self._layer_outputs)
