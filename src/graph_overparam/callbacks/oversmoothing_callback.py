from pytorch_lightning.callbacks import Callback

from graph_overparam.oversmoothing.metrics import (
    dirichlet_energy,
    effective_rank,
    feature_norm,
    mad,
    zero_fraction,
)


class OversmoothingCallback(Callback):
    """
    Logs oversmoothing diagnostics on the final node embedding during validation:
    `dirichlet_energy`, `mad`, `effective_rank` (smoothness / rank collapse) and
    `zero_fraction`, `feature_norm` (collapse to the zero vector).

    The metrics are read from `pl_module.network.node_embedding` (set on every forward
    pass) together with the batch's `edge_index`, so they require no extra forward pass.
    Modules without a `network.node_embedding` (e.g. non-graph models) are skipped.
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        embedding = getattr(getattr(pl_module, "network", None), "node_embedding", None)
        if embedding is None or not hasattr(batch, "edge_index"):
            return

        edge_index = batch.edge_index
        metrics = {
            "dirichlet_energy": dirichlet_energy(embedding, edge_index),
            "mad": mad(embedding, edge_index),
            "effective_rank": effective_rank(embedding),
            "zero_fraction": zero_fraction(embedding, self.eps),
            "feature_norm": feature_norm(embedding),
        }
        pl_module.log_dict(metrics, on_step=False, on_epoch=True, batch_size=batch.num_nodes)
