import numpy as np
import torch
import torch.nn.functional as F
from pytorch_lightning.callbacks import Callback
from sklearn.metrics import average_precision_score
from torch import Tensor

from graph_overparam.lightning_modules import NodeClassificationModule


def multilabel_ap(logits: Tensor, target: Tensor) -> float:
    """
    Macro average precision over labels, as in the LRGB/OGB evaluator: labels without both a
    positive and a negative example are skipped.

    NaN if any prediction is not finite, since scikit-learn raises an error on those. Deep BN +
    residual models can overflow in eval mode while training normally, and logging must not stop them.
    """
    y_pred, y_true = logits.float().cpu().numpy(), target.cpu().numpy()
    if not np.isfinite(y_pred).all():
        return float("nan")
    aps = [
        average_precision_score(y_true[:, i], y_pred[:, i])
        for i in range(y_true.shape[1])
        if 0 < y_true[:, i].sum() < len(y_true)
    ]
    return float(np.mean(aps)) if aps else float("nan")


class EvalTrainMetricsCallback(Callback):
    """
    Logs training-set metrics in eval mode (BN running statistics, no dropout / DropEdge),
    once per validation epoch. The train metrics logged by `LogLossCallback` are computed in
    train mode on the batch being optimized, which differs from the fit of the model.

    * Node classification: the validation forward pass already covers the full graph in eval
      mode, so `train_acc_eval`, `train_loss_eval` and `train_error_eval` are read from its
      logits at the train mask (no extra forward pass).
    * Multilabel graph prediction (Peptides-func): one extra pass over the full training set
      logs `train_bce_eval`, `train_ap_eval`, `train_subset_acc_eval` (all labels correct) and
      `train_label_acc_eval` (per label, threshold 0). Also logs `val_ap` and `test_ap` over the
      full val/test sets.
    """

    def __init__(self):
        super().__init__()
        self._outputs: list[Tensor] = []
        self._targets: list[Tensor] = []

    @staticmethod
    def _is_multilabel(pl_module) -> bool:
        return getattr(pl_module, "task", None) == "multilabel"

    def _collect(self, pl_module, outputs, batch) -> None:
        if self._is_multilabel(pl_module):
            self._outputs.append(outputs["model_output"]["output"].detach().float())
            self._targets.append(batch.y)

    def _ap(self) -> float:
        ap = multilabel_ap(torch.cat(self._outputs), torch.cat(self._targets))
        self._outputs, self._targets = [], []
        return ap

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if isinstance(pl_module, NodeClassificationModule):
            logits = outputs["model_output"]["output"][batch.train_mask].float()
            target = batch.y[batch.train_mask]
            acc = (logits.argmax(dim=-1) == target).float().mean()
            metrics = {
                "train_loss_eval": F.cross_entropy(logits, target),
                "train_acc_eval": acc,
                "train_error_eval": 1 - acc,
            }
            pl_module.log_dict(metrics, on_step=False, on_epoch=True, batch_size=1)
        self._collect(pl_module, outputs, batch)

    def on_validation_epoch_end(self, trainer, pl_module):
        if not self._is_multilabel(pl_module):
            return
        pl_module.log("val_ap", self._ap())

        # The module is still in eval mode here (the validation loop restores train mode after).
        logits, targets = [], []
        with torch.no_grad():
            for batch in trainer.datamodule.train_dataloader():
                batch = batch.to(pl_module.device)
                logits.append(pl_module(batch)["output"].float())
                targets.append(batch.y)
        logits, targets = torch.cat(logits), torch.cat(targets)
        correct = (logits > 0) == targets.bool()
        pl_module.log_dict(
            {
                "train_bce_eval": F.binary_cross_entropy_with_logits(logits, targets.float()),
                "train_ap_eval": multilabel_ap(logits, targets),
                "train_subset_acc_eval": correct.all(dim=-1).float().mean(),
                "train_label_acc_eval": correct.float().mean(),
            }
        )

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        self._collect(pl_module, outputs, batch)

    def on_test_epoch_end(self, trainer, pl_module):
        if self._is_multilabel(pl_module):
            pl_module.log("test_ap", self._ap())
