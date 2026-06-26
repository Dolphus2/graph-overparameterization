import torch
from torch import Tensor
from torch_geometric.data import Data

from graph_overparam.oversmoothing.base import OversmoothingStrategy


class GraphCONStrategy(OversmoothingStrategy):
    """
    Graph-Coupled Oscillator Network (Rusch et al., ICML 2022). Treats the layer stack as a
    discretized system of damped coupled oscillators, which keeps the Dirichlet energy from
    decaying to zero and so resists oversmoothing.

    With the node features X as the oscillator position and a velocity Z, the continuous
    dynamics are
        X' = Z,    Z' = sigma(F(X)) - gamma * X - alpha * Z,
    where F is the coupling (here the graph conv) and sigma the activation. The network
    supplies `h = sigma(F(X_prev))` (conv + ReLU) and `h_in = X_prev`, and `post_conv`
    applies one IMEX step (implicit in the damping term, so it stays non-degenerate even at
    dt = alpha = gamma = 1):

        Z_n = (Z_{n-1} + dt * (h - gamma * X_prev)) / (1 + dt * alpha)
        X_n = X_prev + dt * Z_n

    The velocity Z is carried across layers (reset each forward) and starts at zero.

    Args:
        dt: Integration step size.
        alpha: Damping coefficient.
        gamma: Restoring-force (coupling) coefficient.
    """

    def __init__(self, dt: float = 1.0, alpha: float = 1.0, gamma: float = 1.0):
        super().__init__()
        self.dt = dt
        self.alpha = alpha
        self.gamma = gamma

    def begin(self, data: Data) -> None:
        self._velocity: Tensor | None = None

    def post_conv(self, h: Tensor, h_in: Tensor, layer_idx: int) -> Tensor:
        velocity = self._velocity if self._velocity is not None else torch.zeros_like(h)
        velocity = (velocity + self.dt * (h - self.gamma * h_in)) / (1 + self.dt * self.alpha)
        self._velocity = velocity
        return h_in + self.dt * velocity
