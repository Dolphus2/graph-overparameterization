from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Data

RESTRICTION_TYPES = ("diag", "general", "orthogonal")


class SheafNetwork(nn.Module):
    """
    Neural Sheaf Diffusion (Bodnar et al., NeurIPS 2022): a faithful, network-level
    implementation (as opposed to the diagonal `SheafDiffusionStrategy` add-on).

    Each node carries a `stalk_dim` (d) dimensional stalk with `hidden_channels` (f)
    feature channels, so the representation is X in R^{n x d x f}. A learned cellular
    sheaf assigns every node-edge incidence a d x d restriction map F_{v<e} (predicted
    from the endpoint features); these define the normalized sheaf Laplacian

        (Δ_F X)_v = X_v - sum_{u~v} D_v^{-1/2} F_{v<e}^T F_{u<e} D_u^{-1/2} X_u,
        D_v = sum_{e: v<e} F_{v<e}^T F_{v<e}   (per-node d x d normalizer).

    Each layer applies one diffusion step with stalk/channel mixing W1 (d x d), W2 (f x f):

        X <- X - sigma(Δ_F (I_n ⊗ W1) X W2).

    Non-trivial (non-diagonal) restriction maps let the diffusion separate classes across
    heterophilic edges and avoid the constant-vector collapse that causes oversmoothing.

    The eigendecomposition for D^{-1/2} has no bf16/fp16 kernel, so the forward pass runs in
    float32 regardless of the trainer's mixed-precision setting.

    Args:
        in_channels: Input node feature dimension.
        out_channels: Number of outputs (classes).
        hidden_channels: Channels per stalk (f).
        stalk_dim: Stalk dimension (d).
        num_layers: Number of diffusion steps.
        restriction: Restriction-map family: "diag", "general" or "orthogonal".
        dropout: Dropout on the stalk representation between layers.
        epsilon: Regularizer added to the per-node normalizer eigenvalues for stability.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int = 32,
        stalk_dim: int = 2,
        num_layers: int = 4,
        restriction: str = "general",
        dropout: float = 0.0,
        epsilon: float = 1e-6,
    ):
        super().__init__()
        assert restriction in RESTRICTION_TYPES, f"restriction must be one of {RESTRICTION_TYPES}."
        self.d = stalk_dim
        self.f = hidden_channels
        self.num_layers = num_layers
        self.restriction = restriction
        self.epsilon = epsilon

        self.encoder = nn.Linear(in_channels, stalk_dim * hidden_channels)
        self.decoder = nn.Linear(stalk_dim * hidden_channels, out_channels)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        if restriction == "diag":
            map_out = stalk_dim
        elif restriction == "general":
            map_out = stalk_dim * stalk_dim
        else:  # orthogonal: parameters of a skew-symmetric generator
            map_out = stalk_dim * (stalk_dim - 1) // 2

        # Per-layer sheaf learners (endpoint pair -> restriction map) and mixing matrices.
        self.sheaf_learners = nn.ModuleList(
            nn.Linear(2 * stalk_dim * hidden_channels, map_out) for _ in range(num_layers)
        )
        self.stalk_mix = nn.ParameterList(nn.Parameter(torch.eye(stalk_dim)) for _ in range(num_layers))
        self.channel_mix = nn.ParameterList(nn.Parameter(torch.eye(hidden_channels)) for _ in range(num_layers))

        self.node_embedding: Optional[Tensor] = None

    def _restriction_maps(self, raw: Tensor) -> Tensor:
        """Turn a sheaf learner's raw output (E, map_out) into restriction maps (E, d, d)."""
        d = self.d
        if self.restriction == "diag":
            return torch.diag_embed(torch.tanh(raw))
        if self.restriction == "general":
            return raw.view(-1, d, d)
        # orthogonal: exponential of a skew-symmetric matrix built from the raw params
        skew = torch.zeros(raw.size(0), d, d, device=raw.device, dtype=raw.dtype)
        rows, cols = torch.triu_indices(d, d, offset=1, device=raw.device)
        skew[:, rows, cols] = raw
        skew = skew - skew.transpose(-1, -2)
        return torch.linalg.matrix_exp(skew)

    def _inv_sqrt(self, blocks: Tensor, iterations: int = 10) -> Tensor:
        """
        Symmetric inverse square root of a batch of (n, d, d) PSD matrices via Newton-Schulz
        iteration. Used instead of an eigendecomposition because `torch.linalg.eigh` fails to
        converge on CUDA for matrices with repeated eigenvalues (e.g. the deg(v) * I
        normalizer produced by orthogonal restriction maps).
        """
        n, d, _ = blocks.shape
        identity = torch.eye(d, device=blocks.device, dtype=blocks.dtype).expand(n, d, d)
        regularized = blocks + self.epsilon * identity

        # Normalize so the spectral radius is <= 1 (Frobenius norm bounds it), then iterate.
        norm = regularized.norm(dim=(-2, -1), keepdim=True).clamp(min=self.epsilon)
        y = regularized / norm
        z = identity.clone()
        for _ in range(iterations):
            t = 0.5 * (3 * identity - z @ y)
            y = y @ t
            z = t @ z
        return z / norm.sqrt()

    def _diffuse(self, x: Tensor, edge_index: Tensor, layer: int) -> Tensor:
        n, d, f = x.shape
        src, dst = edge_index
        features = x.reshape(n, d * f)

        # Restriction maps for both incidences of every directed edge.
        f_src = self._restriction_maps(self.sheaf_learners[layer](torch.cat([features[src], features[dst]], dim=-1)))
        f_dst = self._restriction_maps(self.sheaf_learners[layer](torch.cat([features[dst], features[src]], dim=-1)))

        # Per-node normalizer D_v = sum_e F_{v<e}^T F_{v<e}, then D_v^{-1/2}.
        normalizer = torch.zeros(n, d, d, device=x.device, dtype=x.dtype)
        normalizer.index_add_(0, src, f_src.transpose(-1, -2) @ f_src)
        inv_sqrt = self._inv_sqrt(normalizer)

        # Stalk/channel mixing: (I ⊗ W1) X W2.
        tx = torch.einsum("ij,njf->nif", self.stalk_mix[layer], x)
        tx = torch.einsum("nif,fg->nig", tx, self.channel_mix[layer])

        # Coupling C = F_{u<e}^T F_{v<e}; message D_u^{-1/2} C D_v^{-1/2} (TX)_v.
        coupling = f_src.transpose(-1, -2) @ f_dst
        message = inv_sqrt[src] @ coupling @ inv_sqrt[dst] @ tx[dst]
        aggregated = torch.zeros_like(tx)
        aggregated.index_add_(0, src, message)

        delta = tx - aggregated  # normalized sheaf Laplacian applied to TX
        return x - self.act(delta)

    def forward(self, data: Data) -> Tensor:
        with torch.autocast(device_type="cuda" if data.x.is_cuda else "cpu", enabled=False):
            n = data.x.size(0)
            x = self.encoder(data.x.float()).reshape(n, self.d, self.f)

            for layer in range(self.num_layers):
                x = self._diffuse(x, data.edge_index, layer)
                x = self.dropout(x)

            embedding = x.reshape(n, self.d * self.f)
            self.node_embedding = embedding.detach()
            return self.decoder(embedding)
