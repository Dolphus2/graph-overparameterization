import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Data

from graph_overparam.oversmoothing.base import OversmoothingStrategy


class SheafDiffusionStrategy(OversmoothingStrategy):
    """
    Neural Sheaf Diffusion (Bodnar et al., NeurIPS 2022), diagonal variant, adapted to the
    strategy framework. A learned cellular sheaf assigns each directed edge a diagonal
    restriction map (a per-channel gating vector) predicted from its endpoints; diffusion
    with the resulting sheaf Laplacian can separate classes across heterophilic edges and
    avoids the constant-vector collapse of ordinary graph diffusion.

    For directed edge e = (u, v) with restriction maps F_{u,e}, F_{v,e} (diagonal, learned
    from the endpoint features), the sheaf-Laplacian message into u is
        F_{u,e} ⊙ (F_{u,e} ⊙ x_u - F_{v,e} ⊙ x_v),
    aggregated over neighbours and degree-normalized, and one residual diffusion step is
        X <- X - dt * Δ_F X.

    The step is applied to the conv output (the conv provides the channel mixing), mirroring
    how `SBPStrategy` adds an explicit propagation step. This is the diagonal-stalk variant:
    it does not implement the general (non-diagonal) sheaf or the full stalk/channel
    factorization of the original architecture, which replaces the convolution entirely.

    Args:
        dt: Diffusion step size.
    """

    def __init__(self, dt: float = 1.0):
        super().__init__()
        self.dt = dt

    def setup(self, hidden_channels: int, num_layers: int) -> None:
        super().setup(hidden_channels, num_layers)
        # Per-layer map from an ordered endpoint pair to a diagonal restriction map.
        self.restriction = nn.ModuleList(nn.Linear(2 * hidden_channels, hidden_channels) for _ in range(num_layers))

    def begin(self, data: Data) -> None:
        self._edge_index = data.edge_index
        src = data.edge_index[0]
        degree = torch.zeros(data.num_nodes, device=src.device)
        degree.scatter_add_(0, src, torch.ones_like(src, dtype=degree.dtype))
        self._degree = degree.clamp(min=1).unsqueeze(-1)

    def post_conv(self, h: Tensor, h_in: Tensor, layer_idx: int) -> Tensor:
        src, dst = self._edge_index
        restriction = self.restriction[layer_idx]
        # Diagonal restriction maps for each directed edge, bounded to [-1, 1].
        f_u = torch.tanh(restriction(torch.cat([h[src], h[dst]], dim=-1)))
        f_v = torch.tanh(restriction(torch.cat([h[dst], h[src]], dim=-1)))

        message = f_u * (f_u * h[src] - f_v * h[dst])
        laplacian = torch.zeros_like(h)
        laplacian.index_add_(0, src, message)
        laplacian = laplacian / self._degree

        return h - self.dt * laplacian
