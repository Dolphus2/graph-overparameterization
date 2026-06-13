import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data

from graph_overparam import LRSchedulerType, OptimizerType, ModelOutput, StepOutput
from graph_overparam.lightning_modules import BaseLightningModule
from graph_overparam.networks import GraphNetwork
from graph_overparam.utils import temporary_seed


class NodeClassificationModule(BaseLightningModule):
    """
    Transductive node classification (e.g. PubMed, Chameleon).
    Runs full-batch on a single graph; the train/val/test node masks of the data
    object select which nodes contribute to the loss and metrics of each stage.
    """

    def __init__(
        self,
        network: GraphNetwork,
        optimizer: OptimizerType = None,
        lr_scheduler: LRSchedulerType = None,
    ):
        super().__init__(optimizer=optimizer, lr_scheduler=lr_scheduler)
        self.network = network

    def forward(self, data: Data) -> ModelOutput:
        return ModelOutput(output=self.network(data))

    def common_step(self, batch: Data, batch_idx: int, mask_name: str = "train_mask") -> StepOutput:
        logits = self.forward(batch)["output"]
        mask = getattr(batch, mask_name)

        loss = F.cross_entropy(logits[mask], batch.y[mask])
        acc = (logits[mask].argmax(dim=-1) == batch.y[mask]).float().mean()

        return StepOutput(
            loss=loss,
            loss_output={"loss": loss, "acc": acc, "error": 1 - acc},
            model_output=ModelOutput(output=logits),
            module=self,
        )

    def training_step(self, batch: Data, batch_idx: int) -> StepOutput:
        return self.common_step(batch, batch_idx, mask_name="train_mask")

    def validation_step(self, batch: Data, batch_idx: int) -> StepOutput:
        with temporary_seed(0):
            return self.common_step(batch, batch_idx, mask_name="val_mask")

    def test_step(self, batch: Data, batch_idx: int) -> StepOutput:
        with temporary_seed(0):
            return self.common_step(batch, batch_idx, mask_name="test_mask")


class GraphPredictionModule(BaseLightningModule):
    """
    Inductive prediction on batches of graphs (e.g. the LRGB datasets).
    Supports three tasks:
    * "multiclass": cross entropy, accuracy. Works for graph-level targets
      (readout="mean") as well as node-level targets such as the superpixel
      datasets PascalVOC-SP / COCO-SP (readout=None).
    * "multilabel": binary cross entropy with logits, accuracy at threshold 0
      (e.g. Peptides-func).
    * "regression": L1 loss, MAE (e.g. Peptides-struct).
    """

    TASKS = ("multiclass", "multilabel", "regression")

    def __init__(
        self,
        network: GraphNetwork,
        task: str = "multiclass",
        optimizer: OptimizerType = None,
        lr_scheduler: LRSchedulerType = None,
    ):
        super().__init__(optimizer=optimizer, lr_scheduler=lr_scheduler)
        assert task in self.TASKS, f"task must be one of {self.TASKS}, got '{task}'."
        self.network = network
        self.task = task

    def forward(self, data: Data) -> ModelOutput:
        return ModelOutput(output=self.network(data))

    def _loss_and_metrics(self, output: Tensor, target: Tensor) -> dict[str, Tensor]:
        if self.task == "multiclass":
            loss = F.cross_entropy(output, target)
            acc = (output.argmax(dim=-1) == target).float().mean()
            return {"loss": loss, "acc": acc, "error": 1 - acc}

        if self.task == "multilabel":
            target = target.float()
            loss = F.binary_cross_entropy_with_logits(output, target)
            acc = ((output > 0) == target.bool()).float().mean()
            return {"loss": loss, "acc": acc, "error": 1 - acc}

        # regression
        loss = F.l1_loss(output, target.float())
        return {"loss": loss, "mae": loss.detach()}

    def common_step(self, batch: Data, batch_idx: int) -> StepOutput:
        output = self.forward(batch)["output"]
        loss_output = self._loss_and_metrics(output, batch.y)

        return StepOutput(
            loss=loss_output["loss"],
            loss_output=loss_output,
            model_output=ModelOutput(output=output),
            module=self,
        )
