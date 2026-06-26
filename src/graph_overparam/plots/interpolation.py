"""
Appendix training figure: training error curves of overparameterized graph networks,
showing that they can interpolate (reach zero training error).

Usage:
    python -m graph_overparam.plots.interpolation --project graph_overparam --dataset pubmed
"""

import argparse
import logging
import os

import matplotlib.pyplot as plt

from graph_overparam.plots.utils import (
    ARCH_LABELS,
    fetch_history_rows,
    fetch_records,
    history_series,
    load_from_disk,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entity", default=None, help="wandb entity (defaults to the logged-in entity)")
    parser.add_argument("--project", default="graph_overparam")
    parser.add_argument("--dataset", default=None, help="restrict to one dataset (task name)")
    parser.add_argument("--metric", default="train_error")
    parser.add_argument(
        "--kind",
        default="interpolation",
        help="only plot runs with this run_kind (use 'any' to disable the filter)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="max number of runs to plot history for (history is fetched per run, so this bounds runtime)",
    )
    parser.add_argument("--sweeps", nargs="*", default=None, help="restrict to these wandb sweep ids")
    parser.add_argument("--tags", nargs="*", default=None, help="restrict to runs with any of these tags")
    parser.add_argument("--cache", default=None, help="path to a backup JSON (see plots.backup); skips W&B if set")
    parser.add_argument("--output", default="plots/interpolation")
    args = parser.parse_args()

    use_cache = bool(args.cache and os.path.exists(args.cache))
    if use_cache:
        logger.info("Loading runs from cache %s", args.cache)
        records, history_map = load_from_disk(args.cache)
    else:
        records = fetch_records(args.entity, args.project, sweeps=args.sweeps, tags=args.tags)
        history_map = {}

    if args.kind != "any":
        records = [r for r in records if r.get("kind") == args.kind]
    if args.dataset:
        records = [r for r in records if r["dataset"] == args.dataset]
    records = [r for r in records if args.metric in r]
    assert records, "No matching runs found (check --kind / --dataset / --metric)."

    if len(records) > args.limit:
        logger.warning(
            "Found %d runs; plotting history for the first %d (raise --limit, or pass --dataset to narrow).",
            len(records),
            args.limit,
        )
        records = records[: args.limit]

    fig, ax = plt.subplots(figsize=(6, 4))
    for record in records:
        rows = (
            history_map[record["name"]] if use_cache else fetch_history_rows(args.entity, args.project, record["name"])
        )
        steps, values = history_series(rows, args.metric)
        if not steps:
            continue
        label = f"{ARCH_LABELS.get(record['arch'], record['arch'])}, {record['strategy']}, depth {record['depth']}"
        ax.plot(steps, values, label=label, alpha=0.8)

    ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--", label="interpolation (0 error)")
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xlabel("Step")
    ax.set_ylabel("Training error")
    title = f"Interpolation on {args.dataset}" if args.dataset else "Interpolation"
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    for ext in ("png", "pdf"):
        path = f"{args.output}.{ext}"
        fig.savefig(path, dpi=300)
        logger.info("Saved %s", path)


if __name__ == "__main__":
    main()
