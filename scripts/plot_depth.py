"""
Final training and test performance over depth for every strategy, on the three main datasets at
dropout 0. Recreates the two figures in `plots/template/` from the current W&B runs.

* Training: `train_acc` (train mode) on the node datasets, `train_ap_eval` (eval mode, full training
  set) on Peptides-func.
* Test: accuracy (AP on Peptides-func) of the final-epoch weights, not of the val-best checkpoint.

Lines are means over seeds and bands are one sample standard deviation. Filled markers interpolate:
their mean training score is at least 0.99. This holds in the test figure too.

Some deep BN + residual runs on Peptides-func overflow in eval mode, and their AP is logged as NaN.
Such seeds are left out of the mean, and a point is only drawn if at least one seed is finite. The
affected points are listed when the script runs, with the number of seeds behind each.

The same figures are also drawn with per-label accuracy instead of AP on Peptides-func (suffix
`_peptides_acc`): `train_acc` (train mode, averaged over the batches of the final epoch) and
`test_acc_final`. Accuracy is always finite, but only because a NaN output counts as a negative
prediction. Most labels are negative, so its values are high even for collapsed models.

The test figure is also drawn for the appendix datasets (`depth_test_acc_final_appendix_p0`). There,
Mirrored without BN was only run on Chameleon, and Chameleon-filtered has no BN + DropEdge, AFRC, SBP or
GraphCON. DropEdge on Roman-empire uses the original runs, since its rerun (`a5h93mir`) is incomplete.

Usage (data is cached as CSV in the output folder; --refresh downloads it again):
    python scripts/plot_depth.py [--refresh]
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
from matplotlib.ticker import FixedLocator, MultipleLocator, NullLocator

from graph_overparam.plots.utils import _dewrap_config, _gql

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

ENTITY = "gabrielruge-technical-university-of-denmark"
PROJECT = "graph_overparam"

# Per dataset: the sweeps for DropEdge, for U-Net without BN, and for everything else. If a seed was
# run more than once, the newest finished run is used.
SWEEPS = {
    "amazon_ratings": {"dropedge": ["823xw7cj"], "unet": ["2ke8n7p0"], "other": ["yb2xa3mn", "pw79rbap", "vdy86nbf"]},
    "ogbn_arxiv": {
        "dropedge": ["jcd3g8pa"],
        "unet": ["7kzqwnvh"],
        "other": ["baf7nduv", "3l6jx6gx", "jvpa8dbb", "kcl23f7f"],
    },
    "peptides_func": {"dropedge": ["0mtzjbr3"], "unet": ["pt6cor9v"], "other": ["0mtzjbr3"]},
}
APPENDIX_SWEEPS = {
    "pubmed": {"dropedge": ["rfh55mac"], "unet": [], "other": ["45l929kk", "hefjrogo", "x8k78fdz"]},
    "roman_empire": {"dropedge": ["2ueuik93", "q3x8zvgs"], "unet": [], "other": ["2ueuik93", "q3x8zvgs", "ihhnp8fx"]},
    "chameleon_filtered": {"dropedge": ["j7sbc19j"], "unet": [], "other": ["x4tmo1mi", "f3xeg25t", "mwta8l4y"]},
    "chameleon": {"dropedge": ["ncad3b7u"], "unet": ["mxh1owxj"], "other": ["mxh1owxj"]},
}
APPENDIX = {
    "pubmed": "PubMed",
    "roman_empire": "Roman-empire",
    "chameleon_filtered": "Chameleon-filtered",
    "chameleon": "Chameleon",
}
DATASETS = {"amazon_ratings": "Amazon-ratings", "ogbn_arxiv": "ogbn-arxiv", "peptides_func": "Peptides-func"}
ARCHS = {"gnn": "GraphConv", "gcn": "GCN", "gat": "GAT"}
DEPTHS = [2, 4, 8, 16, 32, 64]
SEEDS = 3
PEPTIDES_BATCHES = 85  # per epoch
INTERPOLATES = 0.99

# Strategy without BN: label, color, marker. With BN the config is `batchnorm_<strategy>`.
STRATEGIES = {
    "none": ("none / BN only", "#52514e", "o"),
    "residual": ("Residual / BN+Residual", "#2a78d6", "s"),
    "unet": ("Mirrored / BN+Mirrored", "#eb6834", "D"),
    "dropedge": ("DropEdge / BN+DropEdge", "#1baf7a", "^"),
    "afrc": ("AFRC / BN+AFRC", "#eda100", "v"),
    "sbp": ("SBP / BN+SBP", "#e87ba4", "P"),
    "graphcon": ("GraphCON / BN+GraphCON", "#008300", "X"),
}
INK, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#e6e5e0", "#8a8984"
FIELDS = ["run_id", "sweep", "dataset", "arch", "strategy", "depth", "seed", "train", "test", "train_acc", "test_acc"]

RUNS_QUERY = """
query Runs($entity: String!, $project: String!, $cursor: String, $filters: JSONString) {
  project(name: $project, entityName: $entity) {
    runs(first: 100, after: $cursor, filters: $filters) {
      edges { node { name state createdAt historyLineCount config summaryMetrics } }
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


def config_name(strategy: str, bn: int) -> str:
    if not bn:
        return strategy
    return "batchnorm" if strategy == "none" else f"batchnorm_{strategy}"


def sweeps_of(dataset: str, strategy: str) -> list[str]:
    """The sweeps from which the runs of a strategy (config name) are taken."""
    kind = "unet" if strategy == "unet" else "dropedge" if strategy.endswith("dropedge") else "other"
    return (SWEEPS | APPENDIX_SWEEPS)[dataset][kind]


def last_epoch_value(run_id: str, key: str, epochs: int) -> float:
    """The value logged in the final epoch, for metrics that are logged once per epoch."""
    specs = [json.dumps({"keys": ["epoch", key], "samples": 10000})]
    data = _gql(HISTORY_QUERY, {"entity": ENTITY, "project": PROJECT, "run": run_id, "specs": specs})
    last = max(data["project"]["run"]["sampledHistory"][0], key=lambda row: row["epoch"])
    assert last["epoch"] == epochs - 1, f"{run_id} has no {key} for the final epoch"
    return float(last[key])


def final_epoch_mean(run: dict) -> float:
    """`train_acc` averaged over the batches of the final epoch, which are the last logged steps."""
    specs = [json.dumps({"keys": ["epoch", "train_acc"], "samples": 10000, "minStep": run["steps"] - 400})]
    data = _gql(HISTORY_QUERY, {"entity": ENTITY, "project": PROJECT, "run": run["run_id"], "specs": specs})
    rows = data["project"]["run"]["sampledHistory"][0]
    values = [row["train_acc"] for row in rows if row["epoch"] == run["epochs"] - 1]
    assert len(values) == PEPTIDES_BATCHES, f"{run['run_id']}: {len(values)} batches in the final epoch"
    return sum(values) / len(values)


def fetch_sweep(sweep: str) -> list[dict]:
    runs, cursor = [], None
    # Not filtered by state here: W&B's filter leaves out a few runs whose own state is "finished".
    filters = json.dumps({"sweep": sweep})
    while True:
        variables = {"entity": ENTITY, "project": PROJECT, "cursor": cursor, "filters": filters}
        page = _gql(RUNS_QUERY, variables)["project"]["runs"]
        for node in (edge["node"] for edge in page["edges"]):
            if node["state"] != "finished":
                continue
            config = _dewrap_config(json.loads(node["config"]))
            summary = json.loads(node["summaryMetrics"])
            network, dataset = config["model"]["network"], config["task_name"]
            strategy = config["strategy@model.network.strategy"]
            if sweep not in sweeps_of(dataset, strategy):
                continue
            assert network["he_init"] and network["hidden_channels"] == 128 and network["dropout"] == 0, node["name"]
            peptides = dataset == "peptides_func"
            if not peptides and "test_acc_final" not in summary:
                logger.info("%s: marked finished but stopped before the final test, skipped", node["name"])
                continue
            train_key = "train_ap_eval" if peptides else "train_acc"
            epochs = config["trainer"]["max_epochs"]
            if summary["epoch"] == epochs:
                train = float(summary[train_key])
            else:
                # The summary of a few runs stopped updating during training. Their history is complete.
                train = last_epoch_value(node["name"], train_key, epochs)
                logger.info("%s: summary stuck at epoch %d, using history", node["name"], summary["epoch"])
            # Lightning leaves NaN test metrics out of the summary.
            test = summary.get("test_ap_final", math.nan) if peptides else summary["test_acc_final"]
            runs.append(
                {
                    "run_id": node["name"],
                    "sweep": sweep,
                    "dataset": dataset,
                    "arch": network["conv_type"],
                    "strategy": strategy,
                    "depth": network["num_layers"],
                    "seed": config["seed"],
                    "train": train,
                    "test": float(test),
                    "train_acc": train,  # replaced by the epoch mean on Peptides-func
                    "test_acc": float(summary["test_acc_final"]),
                    "epochs": epochs,
                    "steps": node["historyLineCount"],
                    "created": node["createdAt"],
                }
            )
        if not page["pageInfo"]["hasNextPage"]:
            return runs
        cursor = page["pageInfo"]["endCursor"]


def fetch_runs(selected: dict) -> list[dict]:
    sweeps = sorted({s for kinds in selected.values() for ids in kinds.values() for s in ids})
    with ThreadPoolExecutor(16) as pool:
        runs = [run for sweep in pool.map(fetch_sweep, sweeps) for run in sweep]
        newest = {}
        for run in sorted(runs, key=lambda r: r["created"]):
            newest[tuple(run[k] for k in ("dataset", "arch", "strategy", "depth", "seed"))] = run
        runs = [newest[key] for key in sorted(newest)]
        peptides = [run for run in runs if run["dataset"] == "peptides_func"]
        for run, value in zip(peptides, pool.map(final_epoch_mean, peptides)):
            run["train_acc"] = value
    return runs


def write_csv(path: Path, runs: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(runs)


def read_cells(path: Path, suffix: str = "") -> dict:
    """(dataset, arch, strategy, depth) -> {"train": scores per seed, "test": scores per seed}, read from the columns with the suffix."""
    cells = defaultdict(lambda: {"train": [], "test": []})
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            for metric in ("train", "test"):
                cells[(row["dataset"], row["arch"], row["strategy"], int(row["depth"]))][metric].append(
                    float(row[metric + suffix])
                )
    return dict(cells)


def finite(values: list[float]) -> list[float]:
    return [v for v in values if math.isfinite(v)]


def log_incomplete(cells: dict) -> None:
    for (dataset, arch, strategy, depth), scores in cells.items():
        counts = {metric: len(finite(values)) for metric, values in scores.items()}
        if min(counts.values()) < SEEDS:
            logger.info(
                "%s %s %s depth %d: finite seeds train %d/%d, test %d/%d", dataset, arch, strategy, depth,
                counts["train"], SEEDS, counts["test"], SEEDS,
            )  # fmt: skip


def plot(cells: dict, metric: str, path: Path, peptides_acc: bool = False, datasets: dict = DATASETS) -> None:
    # Layout in points, taken from the template.
    width, left, bottom, ax_w, ax_h, dx, dy = 879.0, 47.65, 88.27, 130.91, 116.73, 138.65, 127.43
    height = bottom + (len(datasets) - 1) * dy + ax_h + 20.04
    fig = plt.figure(figsize=(width / 72, height / 72))
    cols = [(arch, bn) for arch in ARCHS for bn in (0, 1)]
    for i, dataset in enumerate(datasets):
        row_means, row_axes = [], []
        for j, (arch, bn) in enumerate(cols):
            y0 = bottom + (len(datasets) - 1 - i) * dy
            ax = fig.add_axes(((left + j * dx) / width, y0 / height, ax_w / width, ax_h / height))
            row_axes.append(ax)
            ax.grid(color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(AXIS)
            ax.tick_params(colors=MUTED, labelsize=8, labelleft=j == 0, labelbottom=i == len(datasets) - 1)
            if metric == "train":
                ax.axhline(INTERPOLATES, color=AXIS, linewidth=0.8, linestyle=(0, (3.7, 1.6)), zorder=0)
            for strategy, (_, color, marker) in STRATEGIES.items():
                points = []
                for depth in DEPTHS:
                    scores = cells.get((dataset, arch, config_name(strategy, bn), depth), {"train": [], "test": []})
                    values, train = finite(scores[metric]), finite(scores["train"])
                    if values:
                        std = np.std(values, ddof=1) if len(values) > 1 else 0.0
                        filled = bool(train) and np.mean(train) >= INTERPOLATES
                        points.append((depth, np.mean(values), std, filled))
                if not points:
                    continue
                xs, mean, std, filled = (np.array(column) for column in zip(*points))
                row_means.extend(mean)
                ax.fill_between(xs, mean - std, mean + std, color=color, alpha=0.12, linewidth=0, zorder=1)
                ax.plot(xs, mean, color=color, linewidth=1.5, zorder=3)
                full, empty = filled, ~filled
                ax.scatter(
                    xs[full], mean[full], s=22, marker=marker, color=color, edgecolors="white", linewidths=0.6, zorder=4
                )
                ax.scatter(
                    xs[empty], mean[empty], s=20, marker=marker, color="white", edgecolors=color, linewidths=1.1,
                    zorder=4,
                )  # fmt: skip
            ax.set_xscale("log", base=2)
            pad = (DEPTHS[-1] / DEPTHS[0]) ** 0.05
            ax.set_xlim(DEPTHS[0] / pad, DEPTHS[-1] * pad)
            ax.xaxis.set_major_locator(FixedLocator(DEPTHS))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}")
            if i == 0:
                ax.set_title(f"{ARCHS[arch]} · {'with' if bn else 'no'} BN", fontsize=8.5, color=INK)
            if i == len(datasets) - 1:
                ax.set_xlabel("depth", fontsize=9, color=INK)
        # The limits follow the means, so wide bands may be cut off.
        margin = 0.05 * (max(row_means) - min(row_means))
        for ax in row_axes:
            ax.set_ylim(min(row_means) - margin, max(row_means) + margin)
            if dataset == "peptides_func" and peptides_acc:
                ax.yaxis.set_major_locator(MultipleLocator(0.05))  # longer tick labels do not fit
        ap = dataset == "peptides_func" and not peptides_acc
        if metric == "train":
            label = "training AP" if ap else "train accuracy"
        else:
            label = f"test {'AP' if ap else 'accuracy'} (final epoch)"
        row_axes[0].set_ylabel(f"{datasets[dataset]}\n{label}", fontsize=8, color=INK)

    handles = [
        Line2D([], [], color=color, marker=marker, linewidth=1.5, markersize=5, label=label)
        for label, color, marker in STRATEGIES.values()
    ]
    for face, label in ((MUTED, f"interpolates (≥{INTERPOLATES})"), ("white", "does not interpolate")):
        handles.append(
            Line2D([], [], color=MUTED, marker="o", linestyle="", markersize=5, markerfacecolor=face, label=label)
        )
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 3.2 / height), ncol=5, frameon=False, fontsize=8
    )  # fmt: skip
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)
    logger.info("Saved %s", path.with_suffix(".pdf"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default=Path("plots/depth"), type=Path)
    parser.add_argument("--refresh", action="store_true", help="download the data from W&B again")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    runs_csv = args.output_dir / "depth_focus_p0.csv"
    if args.refresh or not runs_csv.exists():
        write_csv(runs_csv, fetch_runs(SWEEPS))
    cells = read_cells(runs_csv)
    log_incomplete(cells)
    plot(cells, "train", args.output_dir / "depth_train_acc_focus_p0")
    plot(cells, "test", args.output_dir / "depth_test_acc_final_focus_p0")
    appendix_csv = args.output_dir / "depth_appendix_p0.csv"
    if args.refresh or not appendix_csv.exists():
        write_csv(appendix_csv, fetch_runs(APPENDIX_SWEEPS))
    cells = read_cells(appendix_csv)
    log_incomplete(cells)
    plot(cells, "test", args.output_dir / "depth_test_acc_final_appendix_p0", datasets=APPENDIX)

    cells = read_cells(runs_csv, suffix="_acc")
    plot(cells, "train", args.output_dir / "depth_train_acc_focus_p0_peptides_acc", peptides_acc=True)
    plot(cells, "test", args.output_dir / "depth_test_acc_final_focus_p0_peptides_acc", peptides_acc=True)


if __name__ == "__main__":
    main()
