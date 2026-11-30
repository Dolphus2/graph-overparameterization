import inspect

import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from torch import nn
import torch.nn.init as init
import torch
from graph_overparam.data_modules import BaseDM
from graph_overparam import OptimizerType, LRSchedulerType, Batch, ModelOutput, ImageType
from graph_overparam.utils import temporary_seed
from graph_overparam.lightning_modules.gradfix import gradfix_init
from torch.utils.data import Dataset
from typing import Optional


class BaseLightningModule(pl.LightningModule):
    def __init__(
        self,
        optimizer: OptimizerType = None,
        lr_scheduler: LRSchedulerType = None,
    ):
        super().__init__()
        self.partial_optimizer = optimizer
        self.partial_lr_scheduler = lr_scheduler

    @property
    def datamodule(self) -> BaseDM:
        return self.trainer.datamodule

    @property
    def trainset(self) -> Dataset:
        return self.datamodule.trainset

    @property
    def valset(self) -> Optional[Dataset]:
        return self.datamodule.valset

    @property
    def testset(self) -> Optional[Dataset]:
        return self.datamodule.testset

    @property
    def logger(self) -> WandbLogger:
        return self.trainer.logger

    def log_images(self, key: str, images: list[ImageType], **kwargs) -> None:
        logger = self.logger
        logger.log_image(key=key, images=images, step=self.global_step)

    @staticmethod
    def init_weights(model: nn.Module) -> None:
        """
        Initializes the weights of the forward and backward models
        using the Kaiming Normal initialization
        """

        @torch.no_grad()
        def initialize(m):
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.ConvTranspose2d):
                init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    init.constant_(m.bias, 0)

        # Apply initialization to networks
        model.apply(initialize)

    def on_train_start(self) -> None:
        if getattr(getattr(self, "network", None), "init", None) == "gradfix":
            batch = next(iter(self.trainer.train_dataloader)).to(self.device)
            self.logger.log_metrics(gradfix_init(self, batch), step=0)

    def common_step(self, batch: Batch, batch_idx: int) -> ModelOutput:
        """
        The common step contains the logic for both training, validation, and test steps. \n
        If train/val/test steps differ, override them in the subclass.
        """
        raise NotImplementedError("This method should be implemented in subclasses.")

    def training_step(self, batch: Batch, batch_idx: int) -> ModelOutput:
        return self.common_step(batch, batch_idx)

    def validation_step(self, batch: Batch, batch_idx: int) -> ModelOutput:
        with temporary_seed(0):
            return self.common_step(batch, batch_idx)

    def test_step(self, batch: Batch, batch_idx: int) -> ModelOutput:
        with temporary_seed(0):
            return self.common_step(batch, batch_idx)

    def configure_optimizers(self):
        assert self.partial_optimizer is not None, "Optimizer must be provided during training."
        assert self.partial_lr_scheduler is not None, "Learning rate scheduler must be provided during training."

        optim = self.partial_optimizer(self.parameters())
        scheduler_partial = self.partial_lr_scheduler.pop("scheduler")

        # Schedulers that anneal over the whole run (e.g. cosine_warmup) need the total number
        # of optimizer steps; inject it from the trainer when the scheduler asks for it.
        kwargs = {}
        if "num_training_steps" in inspect.signature(scheduler_partial).parameters:
            kwargs["num_training_steps"] = int(self.trainer.estimated_stepping_batches)

        scheduler = scheduler_partial(optim, **kwargs)
        return {
            "optimizer": optim,
            "lr_scheduler": {"scheduler": scheduler, **self.partial_lr_scheduler},
        }
