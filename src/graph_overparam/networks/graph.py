from typing import Optional

import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, GCNConv, GraphConv, global_mean_pool

from graph_overparam.oversmoothing import NoStrategy, OversmoothingStrategy

CONV_TYPES = {
    "gnn": GraphConv,
    "gcn": GCNConv,
    "gat": GATConv,
}


class GraphNetwork(nn.Module):
    """
    A depth-configurable graph network supporting pluggable oversmoothing
    mitigation strategies.

    The network is a linear encoder, a stack of `num_layers` graph convolutions
    (GraphConv, GCNConv or GATConv from torch_geometric) and a linear decoder.
    An `OversmoothingStrategy` hooks into the layer loop (see `oversmoothing/`).

    Args:
        in_channels: Number of input node features.
        out_channels: Number of outputs (classes or regression targets).
        hidden_channels: Width of the hidden node embeddings.
        num_layers: Depth, i.e. number of graph conv layers.
        conv_type: One of "gnn" (GraphConv), "gcn" (GCNConv) or "gat" (GATConv).
        strategy: Oversmoothing mitigation strategy. Defaults to no mitigation.
        dropout: Dropout probability applied after every conv layer.
        heads: Number of attention heads (only used by "gat"). Must divide `hidden_channels`.
        readout: `None` for node-level outputs, "mean" for graph-level outputs
            (global mean pooling over nodes before the decoder).
        he_init: If True, (re)initialize all linear weights with He/Kaiming normal init
            (suited to the ReLU activations) instead of the convs' default initialization.
        init: `None`, or "gradfix" for the data-dependent rescaling of the conv weights before
            the first optimizer step. It needs the loss, so the lightning module runs it (see
            `gradfix_init`).
        bn_gamma_init: Initial value of the scale (gamma) of every BatchNorm layer.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int = 64,
        num_layers: int = 4,
        conv_type: str = "gcn",
        strategy: Optional[OversmoothingStrategy] = None,
        dropout: float = 0.0,
        heads: int = 1,
        readout: Optional[str] = None,
        he_init: bool = False,
        init: Optional[str] = None,
        bn_gamma_init: float = 1.0,
    ):
        super().__init__()
        assert conv_type in CONV_TYPES, f"conv_type must be one of {list(CONV_TYPES)}, got '{conv_type}'."
        assert readout in (None, "mean"), f"readout must be None or 'mean', got '{readout}'."
        assert init in (None, "gradfix"), f"init must be None or 'gradfix', got '{init}'."
        self.init = init

        self.readout = readout
        self.encoder = nn.Linear(in_channels, hidden_channels)

        if conv_type == "gat":
            assert hidden_channels % heads == 0, "hidden_channels must be divisible by heads."
            self.convs = nn.ModuleList(
                GATConv(hidden_channels, hidden_channels // heads, heads=heads) for _ in range(num_layers)
            )
        else:
            conv_cls = CONV_TYPES[conv_type]
            self.convs = nn.ModuleList(conv_cls(hidden_channels, hidden_channels) for _ in range(num_layers))

        self.strategy = strategy if strategy is not None else NoStrategy()
        self.strategy.setup(hidden_channels, num_layers)

        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.decoder = nn.Linear(hidden_channels * self.strategy.width_multiplier, out_channels)

        # The final node embedding (post conv-stack, pre-readout) of the last forward pass,
        # exposed for oversmoothing diagnostics. See OversmoothingCallback.
        self.node_embedding: Optional[Tensor] = None

        if he_init:
            self._apply_he_init()

        for module in self.modules():
            if isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, bn_gamma_init)

    def _apply_he_init(self) -> None:
        """He/Kaiming-normal init for every linear weight (encoder, decoder and conv internals)."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, data: Data) -> Tensor:
        h = self.encoder(data.x.float())
        self.strategy.begin(data)
        edge_index = self.strategy.edge_index(data, data.edge_index)

        for layer_idx, conv in enumerate(self.convs):
            h_in = h
            h = conv(h, edge_index)
            h = self.act(h)
            h = self.dropout(h)
            h = self.strategy.post_conv(h, h_in, layer_idx)

        h = self.strategy.finalize(h)
        self.node_embedding = h.detach()

        if self.readout == "mean":
            h = global_mean_pool(h, data.batch)

        return self.decoder(h)
