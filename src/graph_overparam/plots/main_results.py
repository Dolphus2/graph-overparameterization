"""
Main results figure: an architecture-by-dataset grid of plots, each showing
predictive accuracy vs depth with one line per oversmoothing mitigation strategy.

Usage:
    python -m graph_overparam.plots.main_results --project graph_overparam --metric val_acc
"""

import argparse
import logging
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from graph_overparam.plots.utils import ARCH_LABELS, add_interpolation_metric, fetch_records, load_from_disk

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def aggregate(records: list[dict], dataset: str, arch: str, strategy: str, metric: str):
    """Mean and std of `metric` over seeds, per depth, for one (dataset, arch, strategy) cell."""
    selected = [r for r in records if r["dataset"] == dataset and r["arch"] == arch and r["strategy"] == strategy]
    depths = sorted({r["depth"] for r in selected})
    means, stds = [], []
    for depth in depths:
        values = [r[metric] for r in selected if r["depth"] == depth and metric in r]
        means.append(np.mean(values) if values else np.nan)
        stds.append(np.std(values) if values else np.nan)
    return np.array(depths), np.array(means), np.array(stds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entity", default=None, help="wandb entity (defaults to the logged-in entity)")
    parser.add_argument("--project", default="graph_overparam")
    parser.add_argument(
        "--metric",
        default="val_acc",
        help="summary metric to plot, e.g. val_acc, test_acc, or 'interpolated' (derived: fraction of runs "
        "with train_error <= --interpolation-tol)",
    )
    parser.add_argument(
        "--interpolation-tol",
        type=float,
        default=0.01,
        help="train_error tolerance for the derived 'interpolated' metric (default 0.01 = >=99%% of train fit)",
    )
    parser.add_argument(
        "--mark-best",
        action="store_true",
        help="star the (strategy, depth) with the highest mean metric in each subplot",
    )
    parser.add_argument("--datasets", nargs="*", default=None, help="datasets (task names) to include, in order")
    parser.add_argument("--sweeps", nargs="*", default=None, help="restrict to these wandb sweep ids")
    parser.add_argument("--tags", nargs="*", default=None, help="restrict to runs with any of these tags")
    parser.add_argument("--cache", default=None, help="path to a backup JSON (see plots.backup); skips W&B if set")
    parser.add_argument("--output", default="plots/main_results")
    args = parser.parse_args()

    if args.cache and os.path.exists(args.cache):
        logger.info("Loading runs from cache %s", args.cache)
        records, _ = load_from_disk(args.cache)
    else:
        records = fetch_records(args.entity, args.project, sweeps=args.sweeps, tags=args.tags)

    if args.metric == "interpolated":
        add_interpolation_metric(records, tol=args.interpolation_tol)

    # By default exclude the interpolation sweep (logged to the same project) from the main
    # grid; but an explicit --sweeps/--tags selection means the user chose exactly these runs.
    if not (args.sweeps or args.tags):
        records = [r for r in records if r.get("kind") != "interpolation"]
    records = [r for r in records if args.metric in r]
    datasets = args.datasets or sorted({r["dataset"] for r in records})
    archs = [a for a in ARCH_LABELS if any(r["arch"] == a for r in records)]
    strategies = sorted({r["strategy"] for r in records})
    assert records and datasets and archs, "No matching runs found."

    fig, axes = plt.subplots(
        len(archs),
        len(datasets),
        figsize=(3.2 * len(datasets), 2.6 * len(archs)),
        sharex="col",
        squeeze=False,
    )

    for i, arch in enumerate(archs):
        for j, dataset in enumerate(datasets):
            ax = axes[i, j]
            best_x, best_y, best_val = None, None, -np.inf
            for strategy in strategies:
                depths, means, stds = aggregate(records, dataset, arch, strategy, args.metric)
                if len(depths) == 0 or np.all(np.isnan(means)):
                    continue
                ax.plot(depths, means, marker="o", markersize=3, label=strategy)
                # Clip the band to [0, 1] since the plotted metrics (accuracy, interpolation
                # fraction, train error) are all bounded proportions.
                lower = np.clip(means - stds, 0, 1)
                upper = np.clip(means + stds, 0, 1)
                ax.fill_between(depths, lower, upper, alpha=0.2)
                if args.mark_best and not np.all(np.isnan(means)):
                    idx = int(np.nanargmax(means))
                    if means[idx] > best_val:
                        best_val = means[idx]
                        best_x, best_y = depths[idx], means[idx]

            if args.mark_best and best_x is not None:
                ax.plot(
                    best_x,
                    best_y,
                    marker="*",
                    markersize=12,
                    markerfacecolor="gold",
                    markeredgecolor="black",
                    markeredgewidth=0.5,
                    linestyle="",
                    zorder=10,
                )

            ax.set_xscale("log", base=2)
            if i == 0:
                ax.set_title(dataset)
            if i == len(archs) - 1:
                ax.set_xlabel("Depth (layers)")
            if j == 0:
                ax.set_ylabel(f"{ARCH_LABELS[arch]}\n{args.metric}")
            ax.grid(alpha=0.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if args.mark_best:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="*",
                markersize=12,
                markerfacecolor="gold",
                markeredgecolor="black",
                markeredgewidth=0.5,
                linestyle="",
            )
        )
        labels.append("best (per subplot)")
    fig.tight_layout()
    # Place the legend just below the figure and let it wrap over several rows so long
    # (composite) strategy labels are not clipped. `bbox_inches="tight"` at save time then
    # expands the canvas to include it.
    legend = fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=min(len(strategies), 5),
        frameon=False,
    )

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    for ext in ("png", "pdf"):
        path = f"{args.output}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight", bbox_extra_artists=(legend,))
        logger.info("Saved %s", path)


if __name__ == "__main__":
    main()
