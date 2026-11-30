import numpy as np
import torch
from sklearn.mixture import GaussianMixture
from torch import Tensor
from torch_geometric.data import Data

from graph_overparam.oversmoothing.base import OversmoothingStrategy


def _adjacency(edge_index: Tensor, num_nodes: int) -> list[set]:
    """Undirected adjacency as a list of neighbor sets (self-loops removed)."""
    adj: list[set] = [set() for _ in range(num_nodes)]
    src, dst = edge_index.tolist()
    for u, v in zip(src, dst):
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    return adj


def augmented_forman_curvature(adj: list[set], u: int, v: int) -> int:
    """
    Augmented Forman-Ricci curvature (AFRC-3) of edge (u, v):
        4 - deg(u) - deg(v) + 3 * (number of triangles through the edge).
    Negative curvature flags over-squashing bottlenecks; high positive curvature flags
    the dense, redundant regions that drive over-smoothing.
    """
    triangles = len(adj[u] & adj[v])
    return 4 - len(adj[u]) - len(adj[v]) + 3 * triangles


def curvature_threshold_counts(edge_index: Tensor, num_nodes: int) -> tuple[int, int]:
    """
    Curvature-threshold heuristic (Fesser & Weber, 2023, Sec. 4.2) for how many edges to
    add and remove. Fits a two-component Gaussian mixture to the AFRC-3 edge curvatures,
    with N1(mu1, s1) the higher-curvature mode and N2(mu2, s2) the lower one, and sets
        lower = (s2 * mu1 + s1 * mu2) / (s1 + s2),    upper = mu1 + s1.

    Returns (num_add, num_remove): the number of edges below `lower` (each gets a supporting
    edge) and above `upper` (removed). The paper applies these in a single rewiring pass.
    """
    adj = _adjacency(edge_index, num_nodes)
    curvature = np.array(
        [augmented_forman_curvature(adj, u, v) for u in range(num_nodes) for v in adj[u] if u < v], dtype=float
    )
    gmm = GaussianMixture(n_components=2, random_state=0).fit(curvature.reshape(-1, 1))
    means, stds = gmm.means_.ravel(), np.sqrt(gmm.covariances_.ravel())
    high, low = np.argsort(means)[::-1]
    mu1, s1, mu2, s2 = means[high], stds[high], means[low], stds[low]
    lower = (s2 * mu1 + s1 * mu2) / (s1 + s2)
    upper = mu1 + s1
    return int((curvature < lower).sum()), int((curvature > upper).sum())


def afr3_rewire(edge_index: Tensor, num_nodes: int, num_iterations: int, num_add: int, num_remove: int) -> Tensor:
    """
    AFR-3 rewiring (Fesser & Weber, 2023): iteratively add supporting edges around the
    most negatively curved edges (relieving over-squashing) and remove the most positively
    curved edges (relieving over-smoothing), recomputing curvature each iteration.

    Returns a new (undirected, symmetric) edge_index. Deterministic given the input.
    """
    adj = _adjacency(edge_index, num_nodes)

    for _ in range(num_iterations):
        edges = [(u, v) for u in range(num_nodes) for v in adj[u] if u < v]
        if not edges:
            break
        curvature = [augmented_forman_curvature(adj, u, v) for u, v in edges]
        order = sorted(range(len(edges)), key=lambda i: curvature[i])

        # Support the most negatively-curved edges by adding a triangle around each.
        for i in order[:num_add]:
            u, v = edges[i]
            candidates = adj[u] - adj[v] - {v}
            if candidates:
                w = min(candidates)  # deterministic choice
                adj[v].add(w)
                adj[w].add(v)

        # Remove the most positively-curved edges (dense, over-smoothing regions).
        for i in order[len(order) - num_remove :]:
            u, v = edges[i]
            adj[u].discard(v)
            adj[v].discard(u)

    rows = [u for u in range(num_nodes) for v in adj[u]]
    cols = [v for u in range(num_nodes) for v in adj[u]]
    return torch.tensor([rows, cols], dtype=torch.long, device=edge_index.device)


class AFRCRewiringStrategy(OversmoothingStrategy):
    """
    AFRC rewiring (Fesser & Weber, 2023, "Mitigating Over-Smoothing and Over-Squashing
    using Augmentations of Forman-Ricci Curvature"). Rewires the graph once using AFR-3
    (see `afr3_rewire`) and runs every conv on the rewired graph.

    The rewiring is computed on CPU and cached. It is intended for the fixed-graph,
    node-classification setting (PubMed, Chameleon); on batched-graph datasets it is
    recomputed whenever the (num_nodes, num_edges) signature changes, which is slow.

    Args:
        num_iterations: Number of add/remove iterations.
        num_add: Supporting edges added per iteration (over-squashing relief).
        num_remove: Edges removed per iteration (over-smoothing relief).
        use_curvature_thresholds: If True, ignore `num_add`/`num_remove` and take them from
            the curvature-threshold heuristic (see `curvature_threshold_counts`). The paper
            pairs this with a single pass, so set `num_iterations=1` to match it.
    """

    def __init__(
        self, num_iterations: int = 20, num_add: int = 1, num_remove: int = 1, use_curvature_thresholds: bool = False
    ):
        super().__init__()
        self.num_iterations = num_iterations
        self.num_add = num_add
        self.num_remove = num_remove
        self.use_curvature_thresholds = use_curvature_thresholds
        self._cached_edge_index: Tensor | None = None
        self._signature: tuple[int, int] | None = None

    def begin(self, data: Data) -> None:
        signature = (data.num_nodes, data.edge_index.size(1))
        if self._cached_edge_index is None or self._signature != signature:
            edge_index = data.edge_index.cpu()
            num_add, num_remove = self.num_add, self.num_remove
            if self.use_curvature_thresholds:
                num_add, num_remove = curvature_threshold_counts(edge_index, data.num_nodes)
            rewired = afr3_rewire(edge_index, data.num_nodes, self.num_iterations, num_add, num_remove)
            self._cached_edge_index = rewired.to(data.edge_index.device)
            self._signature = signature

    def edge_index(self, data: Data, edge_index: Tensor) -> Tensor:
        return self._cached_edge_index
