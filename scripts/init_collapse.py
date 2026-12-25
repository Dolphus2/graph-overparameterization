"""
Measure rank collapse at initialization: rebuild the untrained model of every run in the input
CSV and compute the oversmoothing metrics on its final node embedding. No training, no W&B.

Every model uses He init, whatever the `he_init` of the input row. The output has `he_init=true`
and keeps the input value as `labels_he_init`: where that is false, `train_acc`, `interpolates` and
the `logged_*` columns come from a run with another initialization than the one measured here.

One row is appended per run as soon as it is done, so an interrupted job can simply be
resubmitted: runs already in `--out` are skipped.

Usage:
    python scripts/init_collapse.py --dataset amazon_ratings --out init_collapse_amazon_ratings.csv
"""

import argparse
import csv
import logging
import math
import os
import time
from pathlib import Path

import pytorch_lightning as pl
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch_geometric.data import Data

from graph_overparam.oversmoothing import AFRCRewiringStrategy
from graph_overparam.oversmoothing.metrics import dirichlet_energy, effective_rank, feature_norm, mad, zero_fraction
from graph_overparam.utils import temporary_seed

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = ROOT / "scripts" / "init_runs.csv"
DATASETS = ("amazon_ratings", "ogbn_arxiv", "peptides_func")
METRICS = ("effective_rank", "dirichlet_energy", "mad", "zero_fraction", "feature_norm")
MODES = ("eval", "train")
RESULT_COLUMNS = [f"{name}_{mode}" for mode in MODES for name in (*METRICS, "status")]


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def compose_config(row: dict) -> DictConfig:
    """The Hydra config of a run, always with He init."""
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        return compose(
            config_name="config",
            overrides=[
                f"experiment={row['dataset']}",
                f"strategy@model.network.strategy={row['strategy']}",
                f"model.network.conv_type={row['conv_type']}",
                f"model.network.num_layers={row['num_layers']}",
                "model.network.he_init=true",
                "model.network.hidden_channels=128",
                "model.network.dropout=0.0",
                f"seed={row['seed']}",
            ],
        )


def build_model(cfg: DictConfig, device: torch.device) -> pl.LightningModule:
    """Seed and instantiate on the CPU, as in training. Nothing may use the RNG in between."""
    pl.seed_everything(cfg.seed, verbose=False)
    model = instantiate(cfg.model)
    return model.to(device)


def autocast(device: torch.device) -> torch.autocast:
    """The equivalent of the trainer's `precision: bf16-mixed`."""
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


class RewiringCache:
    """
    Shares AFRC graphs between models. The rewiring is slow but depends only on the graph and
    the strategy's settings, not on the seed, architecture or depth.
    """

    def __init__(self) -> None:
        self._graphs: dict[tuple, torch.Tensor] = {}

    def prepare(self, model: pl.LightningModule, batch: Data, batch_idx: int) -> None:
        """Make the model's next forward pass on `batch` use the cached rewired graph."""
        for module in model.modules():
            if not isinstance(module, AFRCRewiringStrategy):
                continue
            settings = (module.num_iterations, module.num_add, module.num_remove, module.use_curvature_thresholds)
            key = (batch_idx, *settings)
            # Reset first: the strategy itself only recognizes a graph by its node and edge counts.
            module._cached_edge_index = self._graphs.get(key)
            module._signature = (batch.num_nodes, batch.edge_index.size(1))
            if key not in self._graphs:
                module.begin(batch)
                self._graphs[key] = module._cached_edge_index


@torch.no_grad()
def collapse_metrics(
    model: pl.LightningModule, batches: list[Data], device: torch.device, rewiring: RewiringCache
) -> dict[str, float | str]:
    """
    Metrics on the final node embedding in the model's current train/eval mode, averaged over
    batches weighted by `num_nodes` (as `OversmoothingCallback` logs them).
    """
    totals = dict.fromkeys(METRICS, 0.0)
    num_nodes = 0
    for batch_idx, batch in enumerate(batches):
        rewiring.prepare(model, batch, batch_idx)
        with autocast(device):
            model(batch)
        x = model.network.node_embedding

        # Must come before `effective_rank`, which can return 1 (i.e. "collapsed") for such input.
        if not torch.isfinite(x).all():
            return {**dict.fromkeys(METRICS, math.nan), "status": "nonfinite"}

        values = {
            "effective_rank": effective_rank(x),
            "dirichlet_energy": dirichlet_energy(x, batch.edge_index),
            "mad": mad(x, batch.edge_index),
            "zero_fraction": zero_fraction(x),
            "feature_norm": feature_norm(x),
        }
        for name, value in values.items():
            totals[name] += value.item() * batch.num_nodes
        num_nodes += batch.num_nodes

    metrics = {name: total / num_nodes for name, total in totals.items()}
    return {**metrics, "status": "ok" if math.isfinite(metrics["effective_rank"]) else "nonfinite_rank"}


def measure(
    model: pl.LightningModule, batches: list[Data], device: torch.device, rewiring: RewiringCache
) -> dict[str, float | str]:
    """Eval-mode, then train-mode metrics. The order matters: a train-mode pass updates the BN statistics."""
    model.eval()
    results = {f"{k}_eval": v for k, v in collapse_metrics(model, batches, device, rewiring).items()}
    model.train()
    with temporary_seed(0):  # DropEdge samples edges
        results |= {f"{k}_train": v for k, v in collapse_metrics(model, batches, device, rewiring).items()}
    return results


def load_batches(cfg: DictConfig, device: torch.device) -> list[Data]:
    return [batch.to(device) for batch in instantiate(cfg.data).val_dataloader()]


def finished_runs(out: Path, columns: list[str]) -> set[str]:
    """Run ids already in `out`. Drops a last line that was cut off when a previous job was killed."""
    if not out.exists() or out.stat().st_size == 0:
        return set()
    text = out.read_bytes()
    if not text.endswith(b"\n"):
        logger.warning("Dropping an incomplete last line from %s", out)
        with open(out, "r+b") as f:
            f.truncate(text.rfind(b"\n") + 1)
    found, rows = read_csv(out)
    assert not found or found == columns, f"{out} has other columns than expected. Use a new --out."
    return {row["run_id"] for row in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--runs", default=DEFAULT_RUNS, type=Path, help="input CSV with one row per training run")
    parser.add_argument("--device", default="cuda", help="cuda (default) or cpu")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_float32_matmul_precision("high")  # as in __main__.py
    device = torch.device(args.device)

    input_columns, rows = read_csv(args.runs)
    rows = [row for row in rows if row["dataset"] == args.dataset]
    columns = [*input_columns, "labels_he_init", *RESULT_COLUMNS]

    num_stale = sum(row["he_init"] != "true" for row in rows)
    if num_stale:
        logger.warning(
            "%d of %d input runs were not trained with He init: their labels are stale", num_stale, len(rows)
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = finished_runs(args.out, columns)
    todo = [row for row in rows if row["run_id"] not in done]
    logger.info("%s: %d runs, %d already done, %d to do", args.dataset, len(rows), len(rows) - len(todo), len(todo))

    if todo:
        batches = load_batches(compose_config(todo[0]), device)
        rewiring = RewiringCache()
        with open(args.out, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
            if f.tell() == 0:
                writer.writeheader()
            for i, row in enumerate(todo, start=1):
                start = time.perf_counter()
                results = measure(build_model(compose_config(row), device), batches, device, rewiring)
                writer.writerow({**row, "he_init": "true", "labels_he_init": row["he_init"], **results})
                f.flush()
                os.fsync(f.fileno())
                logger.info(
                    "[%d/%d] %s %s L=%s seed=%s: rank eval %.2f train %.2f (%.1fs)",
                    *(i, len(todo), row["conv_type"], row["strategy"], row["num_layers"], row["seed"]),
                    *(results["effective_rank_eval"], results["effective_rank_train"], time.perf_counter() - start),
                )

    written = [row["run_id"] for row in read_csv(args.out)[1]]
    assert sorted(written) == sorted(row["run_id"] for row in rows), f"{args.out} does not match the input runs."
    logger.info("Done: %d rows in %s", len(written), args.out)


if __name__ == "__main__":
    main()
