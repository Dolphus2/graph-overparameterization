"""
Delete the failed and crashed runs of W&B sweeps, so that a resumed grid sweep runs them again.

Without `--yes` this only lists the runs. With `--yes`, it first saves their config, summary and last
log lines to `logs/deleted_runs_<time>.json`, then deletes them. Deletion cannot be undone.

Usage:
    python scripts/delete_failed_runs.py <sweep_id> [<sweep_id> ...] [--yes]
"""

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import wandb
from dotenv import load_dotenv

PROJECT = "gabrielruge-technical-university-of-denmark/graph_overparam"


def describe(run) -> dict:
    config, summary = run.config, run.summary
    with tempfile.TemporaryDirectory() as folder:
        try:
            log = Path(run.file("output.log").download(root=folder, replace=True).name).read_text(errors="replace")
        except (wandb.errors.CommError, ValueError):  # no log was uploaded
            log = ""
    return {
        "name": run.id,
        "sweepName": run.sweep.id,
        "state": run.state,
        "createdAt": run.created_at,
        "last_log_lines": log.splitlines()[-3:],
        "summary": {k: summary.get(k) for k in ("epoch", "train_acc", "train_loss", "val_loss", "_runtime")},
        "config": dict(config),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sweeps", nargs="+")
    parser.add_argument("--yes", action="store_true", help="save a backup and delete the runs")
    args = parser.parse_args()
    load_dotenv()

    api = wandb.Api(timeout=60)
    filters = {"sweep": {"$in": args.sweeps}, "state": {"$in": ["failed", "crashed"]}}
    runs = list(api.runs(PROJECT, filters))
    with ThreadPoolExecutor(8) as pool:
        records = list(pool.map(describe, runs))
    for record in records:
        network = record["config"]["model"]["network"]
        print(
            record["sweepName"], record["name"], record["state"], network["conv_type"], network["num_layers"],
            record["config"].get("strategy@model.network.strategy"), record["config"]["model"]["optimizer"]["lr"],
            record["config"]["seed"], f"epoch {record['summary']['epoch']}", (record["last_log_lines"] or [""])[-1][:60],
        )  # fmt: skip
    print(f"{len(runs)} failed or crashed runs in {', '.join(args.sweeps)}.")
    if not args.yes or not runs:
        print("Nothing deleted." + ("" if args.yes else " Add --yes to delete them."))
        return

    backup = Path("logs") / f"deleted_runs_{datetime.now():%Y-%m-%d_%H%M%S}.json"
    backup.parent.mkdir(exist_ok=True)
    backup.write_text(json.dumps(records, indent=1, default=str))
    print(f"Saved {backup}")
    for run in runs:
        run.delete()
    print(f"Deleted {len(runs)} runs.")


if __name__ == "__main__":
    main()
