"""
Learning-rate sensitivity: final accuracy over depth and learning rate, for four strategies.

The main measure is the final training score, as in the other training figures: the train-mode
`train_acc` on Amazon-ratings, and the average precision (AP) in eval mode on the full training set on
Peptides-func. The per-label accuracy of the latter (`train_acc`, averaged over the batches of the
final epoch) is stored next to it. Test scores are those of the final-epoch weights: accuracy on
Amazon-ratings, AP on Peptides-func.

"Best" learning rate means the one with the highest mean training score over the seeds, chosen per
dataset, architecture, strategy and depth. For the test figure it is chosen by validation score.
Only learning rates where all seeds finished are considered.

Some deep BN and BN + residual runs on Peptides-func have non-finite eval-mode outputs, so their
training, validation or test AP is missing. A learning rate is not eligible as "best" if any seed has
a non-finite score, and is hatched in the heatmap. In the other figures, seeds without a finite score
are left out of the mean.

Usage (data is cached as CSV in the output folder; --refresh downloads it again):
    python scripts/plot_lr_sensitivity.py [--refresh]
"""

import argparse
import csv
import json
import logging
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator

from graph_overparam.plots.utils import _dewrap_config, _gql

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

ENTITY = "gabrielruge-technical-university-of-denmark"
PROJECT = "graph_overparam"

# Per dataset: the learning-rate sweep, and the BN control with twice the epochs at the default rate.
SWEEPS = {"amazon_ratings": ("iil5hq0o", "jv1dv03o"), "peptides_func": ("2x1utb58", "xvs2jyuq")}
EPOCHS = {"amazon_ratings": 2000, "peptides_func": 100}
METRICS = ["train_score", "train_acc", "train_acc_eval", "val_score", "test_score"]
FIELDS = ["run_id", "sweep", "state", "dataset", "arch", "strategy", "depth", "lr", "seed", "epochs", "nonfinite"]

DATASETS = {"amazon_ratings": "Amazon-ratings", "peptides_func": "Peptides-func"}
TRAIN_LABELS = {"amazon_ratings": "train accuracy", "peptides_func": "training AP"}
TEST_LABELS = {"amazon_ratings": "test accuracy", "peptides_func": "test AP"}
ARCHS = {"gnn": "GraphConv", "gcn": "GCN", "gat": "GAT"}
DEPTHS = [2, 4, 8, 16, 32, 64]
LRS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
DEFAULT_LR = 1e-3
SEEDS = 2
INTERPOLATES = 0.99
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
# Label, color, marker, has BN. Colors of plots/depth_train_acc_focus_p0.pdf: gray without and blue
# with residual connections. Dashed lines and open markers have no BN.
STRATEGIES = {
    "none": ("none", "#52514e", "o", False),
    "residual": ("residual", "#2a78d6", "s", False),
    "batchnorm": ("BN", "#52514e", "o", True),
    "batchnorm_residual": ("BN + residual", "#2a78d6", "s", True),
}

RUNS_QUERY = """
query Runs($entity: String!, $project: String!, $cursor: String, $filters: JSONString) {
  project(name: $project, entityName: $entity) {
    runs(first: 250, after: $cursor, filters: $filters) {
      edges { node { name state config summaryMetrics } }
      pageInfo { hasNextPage endCursor }
    }
  }
}
"""
HISTORY_QUERY = """
query History($entity: String!, $project: String!, $run: String!, $specs: [JSONString!]!) {
  project(name: $project, entityName: $entity) { run(name: $run) { sampledHistory(specs: $specs) } }
}
"""


def fetch_sweep(sweep: str) -> list[dict]:
    runs, cursor = [], None
    while True:
        variables = {"entity": ENTITY, "project": PROJECT, "cursor": cursor, "filters": json.dumps({"sweep": sweep})}
        page = _gql(RUNS_QUERY, variables)["project"]["runs"]
        for node in (edge["node"] for edge in page["edges"]):
            config = _dewrap_config(json.loads(node["config"]))
            network, dataset = config["model"]["network"], config["task_name"]
            assert network["he_init"] and network["hidden_channels"] == 128 and network["dropout"] == 0
            run = {
                "run_id": node["name"],
                "sweep": sweep,
                "state": node["state"],
                "dataset": dataset,
                "arch": network["conv_type"],
                "strategy": config["strategy@model.network.strategy"],
                "depth": network["num_layers"],
                "lr": config["model"]["optimizer"]["lr"],
                "seed": config["seed"],
                "epochs": config["trainer"]["max_epochs"],
            }
            if node["state"] == "finished":
                summary = json.loads(node["summaryMetrics"])
                assert summary["epoch"] == run["epochs"], f"{node['name']} stopped early"
                peptides = dataset == "peptides_func"
                score = "ap" if peptides else "acc"
                run["nonfinite"] = int(not math.isfinite(float(summary["train_loss"])))
                run["train_acc"] = summary["train_acc"]
                run["train_acc_eval"] = summary["train_label_acc_eval" if peptides else "train_acc_eval"]
                run["train_score"] = float(summary["train_ap_eval" if peptides else "train_acc"])
                run["val_score"] = summary[f"val_{score}"]
                # Lightning leaves NaN test metrics out of the summary.
                run["test_score"] = summary.get(f"test_{score}_final", math.nan)
            runs.append(run)
        if not page["pageInfo"]["hasNextPage"]:
            return runs
        cursor = page["pageInfo"]["endCursor"]


def final_epoch_mean(run: dict) -> float:
    """Training accuracy averaged over the batches of the final epoch."""
    specs = [json.dumps({"keys": ["epoch", "train_acc"], "samples": 10000})]
    data = _gql(HISTORY_QUERY, {"entity": ENTITY, "project": PROJECT, "run": run["run_id"], "specs": specs})
    epochs = defaultdict(list)
    for row in data["project"]["run"]["sampledHistory"][0]:
        epochs[row["epoch"]].append(row["train_acc"])
    last = max(epochs)
    assert last == run["epochs"] - 1 and len(epochs[last]) == len(epochs[0]), run["run_id"]
    return sum(epochs[last]) / len(epochs[last])


def fetch_runs() -> list[dict]:
    with ThreadPoolExecutor(16) as pool:
        sweeps = [sweep for pair in SWEEPS.values() for sweep in pair]
        runs = [run for sweep in pool.map(fetch_sweep, sweeps) for run in sweep]
        batched = [run for run in runs if run["dataset"] == "peptides_func" and run["state"] == "finished"]
        for run, value in zip(batched, pool.map(final_epoch_mean, batched)):
            run["train_acc"] = value
    return sorted(
        runs, key=lambda r: tuple(r[k] for k in ("dataset", "epochs", "arch", "strategy", "depth", "lr", "seed"))
    )


def write_csv(path: Path, runs: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, [*FIELDS, *METRICS], lineterminator="\n")
        writer.writeheader()
        writer.writerows(runs)


def read_cells(path: Path) -> tuple[dict, dict]:
    """
    Metric values per seed: `cells[dataset, arch, strategy, depth][lr][metric]` for the sweep, and
    `budget[dataset, arch, strategy, depth][metric]` for twice the epochs. Incomplete cells are left out.
    """
    groups = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["state"] == "finished":
                doubled = int(row["epochs"]) == 2 * EPOCHS[row["dataset"]]
                key = (row["dataset"], row["arch"], row["strategy"], int(row["depth"]))
                groups[(doubled, key, float(row["lr"]))].append({m: float(row[m]) for m in METRICS})
    cells, budget = defaultdict(dict), {}
    for (doubled, key, lr), runs in groups.items():
        if len(runs) < SEEDS:
            continue
        values = {m: np.array([run[m] for run in runs]) for m in METRICS}
        if doubled:
            budget[key] = values
        else:
            cells[key][lr] = values
    return cells, budget


def best_lr(cell: dict, metric: str) -> float:
    """Learning rate with the highest mean. One with a non-finite seed only wins if all have one."""
    means = {lr: cell[lr][metric].mean() for lr in sorted(cell)}
    return max(means, key=lambda lr: means[lr] if math.isfinite(means[lr]) else -math.inf)


def style(ax: plt.Axes) -> None:
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#8a8984")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(DEPTHS))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}")


def draw(ax: plt.Axes, points: dict, color: str, marker: str, solid: bool) -> None:
    """Mean over the seeds with a finite value, with a band from the lowest to the highest seed."""
    points = {x: values[np.isfinite(values)] for x, values in points.items()}
    points = {x: values for x, values in points.items() if len(values)}
    xs = sorted(points)
    if not xs:
        return
    ax.fill_between(xs, [points[x].min() for x in xs], [points[x].max() for x in xs], color=color, alpha=0.15, lw=0)
    ax.plot(
        xs, [points[x].mean() for x in xs], color=color, linewidth=1.5, linestyle="-" if solid else (0, (3, 1.5)),
        marker=marker, markersize=4.5, markerfacecolor=color if solid else "white", markeredgewidth=1.1, zorder=3,
    )  # fmt: skip


def threshold(ax: plt.Axes) -> None:
    ax.axhline(INTERPOLATES, color="#8a8984", linewidth=0.8, linestyle=(0, (1, 1.5)), zorder=1)


def save(fig: plt.Figure, handles: list, path: Path) -> None:
    height = fig.get_figheight()
    fig.tight_layout(rect=(0, 0.35 / height, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)
    logger.info("Saved %s", path.with_suffix(".pdf"))


def plot_default_vs_best(cells: dict, metric: str, select: str, path: Path) -> None:
    """Accuracy over depth, at the default learning rate and at the best one per point."""
    fig, axes = plt.subplots(2, 6, figsize=(12.3, 4.6), sharex=True, sharey="row")
    for i, dataset in enumerate(DATASETS):
        for j, (arch, tuned) in enumerate((arch, tuned) for arch in ARCHS for tuned in (False, True)):
            ax = axes[i, j]
            style(ax)
            if metric == "train_score":
                threshold(ax)
            for strategy, (_, color, marker, solid) in STRATEGIES.items():
                points = {}
                for depth in DEPTHS:
                    cell = cells[(dataset, arch, strategy, depth)]
                    lr = best_lr(cell, select) if tuned and cell else DEFAULT_LR
                    if lr in cell:
                        points[depth] = cell[lr][metric]
                draw(ax, points, color, marker, solid)
            if i == 0:
                ax.set_title(f"{ARCHS[arch]} · {'best' if tuned else 'default'} LR", fontsize=10, color=INK)
            else:
                ax.set_xlabel("depth", fontsize=10, color=INK)
        label = (TRAIN_LABELS if metric == "train_score" else TEST_LABELS)[dataset]
        axes[i, 0].set_ylabel(f"{DATASETS[dataset]}\n{label}", fontsize=10, color=INK)
    handles = [
        Line2D([], [], color=c, marker=m, markersize=5, linewidth=1.5, label=label,
               linestyle="-" if solid else (0, (3, 1.5)), markerfacecolor=c if solid else "white")
        for label, c, m, solid in STRATEGIES.values()
    ]  # fmt: skip
    if metric == "train_score":
        handles.append(Line2D([], [], color="#8a8984", linewidth=0.8, linestyle=(0, (1, 1.5)), label="0.99"))
    save(fig, handles, path)


def plot_heatmaps(cells: dict, path: Path) -> None:
    """Training score for every learning rate and depth. Dots mark the best learning rate per depth."""
    fig = plt.figure(figsize=(12.3, 7.2))
    halves = fig.subfigures(1, 2, wspace=0)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("white")
    for half, dataset in zip(halves, DATASETS):
        axes = half.subplots(len(STRATEGIES), len(ARCHS), sharex=True, sharey=True)
        half.subplots_adjust(left=0.13, right=0.84, top=0.9, bottom=0.12, wspace=0.08, hspace=0.1)
        half.suptitle(DATASETS[dataset], fontsize=11, color=INK, x=0.485, y=0.975)
        grids = {
            (strategy, arch): np.array(
                [
                    [
                        cells[(dataset, arch, strategy, depth)].get(lr, {}).get("train_score", np.array(np.nan)).mean()
                        for lr in LRS
                    ]
                    for depth in DEPTHS
                ]
            )
            for strategy in STRATEGIES
            for arch in ARCHS
        }
        low = min(np.nanmin(grid) for grid in grids.values())
        for (i, strategy), (j, arch) in ((r, c) for r in enumerate(STRATEGIES) for c in enumerate(ARCHS)):
            ax, grid = axes[i, j], grids[strategy, arch]
            image = ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=low, vmax=1, aspect="auto", origin="lower")
            for y, x in zip(*np.where(np.isnan(grid))):
                ax.add_patch(
                    plt.Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, hatch="////", edgecolor="#b5b4ae", lw=0)
                )
            for y in range(len(DEPTHS)):
                # No dot if only one learning rate is available, or if they are all the same
                # (GraphConv models that never train).
                valid = grid[y][~np.isnan(grid[y])]
                if len(valid) > 1 and np.ptp(valid) > 0.002:
                    ax.plot(np.nanargmax(grid[y]), y, "o", ms=4, color="#eb6834", mec="white", mew=0.7)
            ax.set_xticks(range(len(LRS)), ["1e-4", "3e-4", "1e-3", "3e-3", "1e-2"], rotation=90)
            ax.set_yticks(range(len(DEPTHS)), DEPTHS)
            ax.tick_params(colors=MUTED, labelsize=8, length=2)
            ax.spines[:].set_color("#8a8984")
            if i == 0:
                ax.set_title(ARCHS[arch], fontsize=10, color=INK)
            if i == len(STRATEGIES) - 1:
                ax.set_xlabel("learning rate", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(f"{STRATEGIES[strategy][0]}\ndepth", fontsize=9, color=INK)
        bar = half.colorbar(image, cax=half.add_axes((0.865, 0.12, 0.022, 0.78)))
        bar.set_label(TRAIN_LABELS[dataset], fontsize=9, color=INK)
        bar.ax.tick_params(colors=MUTED, labelsize=8)
        bar.outline.set_edgecolor("#8a8984")
    handles = [
        Line2D([], [], color="#eb6834", marker="o", linestyle="", markersize=5, label="best learning rate per depth"),
    ]
    every = [cells[(d, a, s, depth)] for d in DATASETS for a in ARCHS for s in STRATEGIES for depth in DEPTHS]
    if any(lr not in cell or not np.isfinite(cell[lr]["train_score"]).all() for cell in every for lr in LRS):
        label = "undefined (non-finite outputs in at least one seed)"
        handles.append(Patch(facecolor="white", edgecolor="#b5b4ae", hatch="////", label=label))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)
    logger.info("Saved %s", path.with_suffix(".pdf"))


def plot_budget(cells: dict, budget: dict, path: Path) -> None:
    """BN at the default learning rate, with twice the epochs, and with the best learning rate."""
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.6), sharex=True, sharey="row")
    lines = {
        "BN, default": (MUTED, "o", True),
        "BN, 2x epochs": ("#eb6834", "D", False),
        "BN, best LR": ("#4a3aa7", "^", True),
    }
    for (i, dataset), (j, arch) in ((r, c) for r in enumerate(DATASETS) for c in enumerate(ARCHS)):
        ax = axes[i, j]
        style(ax)
        threshold(ax)
        keys = {depth: (dataset, arch, "batchnorm", depth) for depth in DEPTHS}
        points = [
            {d: cells[k][DEFAULT_LR]["train_score"] for d, k in keys.items()},
            {d: budget[k]["train_score"] for d, k in keys.items()},
            {d: cells[k][best_lr(cells[k], "train_score")]["train_score"] for d, k in keys.items()},
        ]
        for values, spec in zip(points, lines.values()):
            draw(ax, values, *spec)
        if i == 0:
            ax.set_title(ARCHS[arch], fontsize=10, color=INK)
        else:
            ax.set_xlabel("depth", fontsize=10, color=INK)
        if j == 0:
            ax.set_ylabel(f"{DATASETS[dataset]}\n{TRAIN_LABELS[dataset]}", fontsize=10, color=INK)
    handles = [
        Line2D([], [], color=c, marker=m, markersize=5, linewidth=1.5, label=label,
               linestyle="-" if solid else (0, (3, 1.5)), markerfacecolor=c if solid else "white")
        for label, (c, m, solid) in lines.items()
    ]  # fmt: skip
    save(fig, handles, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default=Path("plots/lr_sensitivity"), type=Path)
    parser.add_argument("--refresh", action="store_true", help="download the data from W&B again")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs_csv = args.output_dir / "lr_sensitivity_runs.csv"
    if args.refresh or not runs_csv.exists():
        write_csv(runs_csv, fetch_runs())
    cells, budget = read_cells(runs_csv)

    out = args.output_dir
    plot_default_vs_best(cells, "train_score", "train_score", out / "lr_sensitivity_train_acc")
    plot_default_vs_best(cells, "test_score", "val_score", out / "lr_sensitivity_test")
    plot_heatmaps(cells, out / "lr_sensitivity_heatmap")
    plot_budget(cells, budget, out / "lr_sensitivity_budget")


if __name__ == "__main__":
    main()
