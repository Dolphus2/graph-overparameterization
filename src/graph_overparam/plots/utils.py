import logging

import wandb

logger = logging.getLogger(__name__)

ARCH_LABELS = {"gnn": "GNN", "gcn": "GCN", "gat": "GAT"}

STRATEGY_LABELS = {
    "NoStrategy": "None",
    "BatchNormStrategy": "BatchNorm",
    "ResidualStrategy": "Residual",
    "UNetSkipStrategy": "U-Net skips",
    "JumpingKnowledgeStrategy": "Jumping knowledge",
    "SBPStrategy": "SBP",
}


def strategy_label(strategy_cfg: dict) -> str:
    """
    Human-readable label for a strategy config. Composite strategies are rendered as
    their sub-strategy labels joined with '+' (e.g. "BatchNorm + Residual").
    """
    target = strategy_cfg["_target_"].split(".")[-1]
    if target == "CompositeStrategy":
        return " + ".join(strategy_label(sub) for sub in strategy_cfg["strategies"])
    return STRATEGY_LABELS.get(target, target)


def run_record(run: "wandb.apis.public.Run") -> dict | None:
    """
    Extract a flat record (dataset, architecture, strategy, depth, seed, summary metrics)
    from a wandb run produced by this project. Returns None for runs that do not match.
    """
    config = run.config
    try:
        network = config["model"]["network"]
        record = {
            "dataset": config["task_name"],
            "arch": network["conv_type"],
            "strategy": strategy_label(network["strategy"]),
            "depth": network["num_layers"],
            "seed": config.get("seed", None),
            "run": run,
        }
    except (KeyError, TypeError):
        logger.warning("Skipping run %s: not a graph_overparam run.", run.id)
        return None

    record.update({k: v for k, v in run.summary.items() if not k.startswith("_")})
    return record


def fetch_records(entity: str | None, project: str) -> list[dict]:
    """Fetch all finished runs of a wandb project as flat records."""
    api = wandb.Api()
    path = f"{entity}/{project}" if entity else project
    runs = api.runs(path)
    records = [run_record(run) for run in runs if run.state == "finished"]
    records = [r for r in records if r is not None]
    logger.info("Fetched %d usable runs from %s.", len(records), path)
    return records
