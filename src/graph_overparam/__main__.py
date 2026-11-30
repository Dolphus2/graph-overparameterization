from omegaconf import DictConfig
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import WandbLogger
from omegaconf import OmegaConf
from graph_overparam.utils import (
    instantiate_callbacks,
    get_ckpt_path,
    model_config_from_id,
)
import pytorch_lightning as pl
import os
import hydra
import torch
from pytorch_lightning import LightningDataModule, LightningModule, Callback
import wandb
import yaml
import logging
from dotenv import load_dotenv

load_dotenv()

os.environ["HYDRA_FULL_ERROR"] = "1"


def update_dict(d: dict | list[dict]) -> None:
    """
    Recursively replace PretrainedModel config with the one from the pretrained run's experiment id.
    Prevents cascading config nesting when a model is finetuned multiple times.
    """
    if isinstance(d, dict):
        if d.get("_target_", None) == "graph_overparam.networks.PretrainedModel":
            id = d["id"]
            model_keyword = d["model_keyword"]
            model_config = model_config_from_id(id, model_keyword)
            d.clear()
            d.update(model_config)
        for k, v in d.items():
            update_dict(v)
    elif isinstance(d, list):
        for v in d:
            update_dict(v)


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def my_app(cfg: DictConfig) -> None:
    logger = logging.getLogger(__name__)

    pl.seed_everything(cfg.seed)
    torch.set_float32_matmul_precision("high")

    config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    update_dict(config)

    logger.info("Config:\n%s", yaml.dump(config, default_flow_style=False, sort_keys=False))

    # For new runs, let W&B assign a unique run id (id=None). This avoids run-id collisions
    # when several agents of the same sweep run in parallel; the start time is recorded by
    # W&B as `createdAt`. An explicit id is only used to resume an existing run.
    if cfg.continue_from_id:
        id = str(cfg.continue_from_id)
        assert cfg.ckpt_filename is not None, "'ckpt_filename' must be provided when continue_from_id is set."
        ckpt_path = get_ckpt_path(id, cfg.ckpt_filename)
        logger.info(f"Continuing from id: {id}.\n Using checkpoint path: {ckpt_path}")

    elif cfg.ckpt_filename is not None:
        id = None
        assert (
            "/" in cfg.ckpt_filename
        ), "'ckpt_filename' must be in the format '<id>/<filename>' when continuing from a specific checkpoint."
        ckpt_id, filename = cfg.ckpt_filename.split("/")
        ckpt_path = get_ckpt_path(ckpt_id, filename)
        logger.info(f"Starting a new run from checkpoint path: {ckpt_path}")

    else:
        id, ckpt_path = None, None
        logger.info("Starting a new run.")

    wandblogger = WandbLogger(
        **cfg.logger,
        project=cfg.project_name,
        name=cfg.task_name,
        id=id,
        config=config,
    )

    logger.info("Instantiating callbacks..")
    callbacks: list[Callback] = instantiate_callbacks(cfg.get("callbacks", None))

    logger.info("Setting up trainer..")
    trainer = Trainer(**cfg.trainer, logger=wandblogger, callbacks=callbacks)

    logger.info("Instantiating model and datamodule..")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    if cfg.compile:
        logger.info("Compiling model..")
        logger.warning("You cannot compile models on CPU. Make sure you are using a GPU!")
        model = torch.compile(model)

    if cfg.phase == "train":
        logger.info("Beginning training..")
        trainer.fit(model, datamodule, ckpt_path=ckpt_path)
        # ModelCheckpoint's save_last only writes when a top-k checkpoint is saved (PL >= 2.6),
        # so last.ckpt is the val-best weights. Save the final-epoch weights explicitly.
        if not trainer.fast_dev_run:  # Lightning disables checkpointing under fast_dev_run too
            trainer.save_checkpoint(os.path.join(trainer.checkpoint_callback.dirpath, "final.ckpt"))

        if cfg.get("test_after_fit", False) and datamodule.test_dataloader() is not None:
            # Two experiment setups: report test metrics for the final-epoch weights and,
            # separately, for the early-stopping (val-best) checkpoint. Logged under distinct
            # `_final` / `_earlystop` summary keys so both main-results plots can be produced.
            summary = trainer.logger.experiment.summary

            logger.info("Evaluating final-epoch weights on the test set..")
            for key, value in trainer.test(model, datamodule, ckpt_path=None)[0].items():
                summary[f"{key}_final"] = value

            # Test the val-best checkpoint after, since `ckpt_path="best"` loads its weights.
            if getattr(trainer.checkpoint_callback, "best_model_path", None):
                logger.info("Evaluating early-stopping (val-best) checkpoint on the test set..")
                for key, value in trainer.test(model, datamodule, ckpt_path="best")[0].items():
                    summary[f"{key}_earlystop"] = value

    if cfg.phase == "test":
        logger.info("Beginning testing..")
        trainer.test(model, datamodule, ckpt_path=ckpt_path)

    wandb.finish()


if __name__ == "__main__":
    my_app()
