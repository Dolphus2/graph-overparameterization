"""
AFRC (20 iterations, one edge added and removed per iteration) vs. AFRC heuristic (one pass, edge
counts from the curvature thresholds): final training accuracy over depth, and training accuracy
over epochs for a few paired configurations. No strategy, residual connections, BN and BN + residual are
shown for reference: each panel has the two that match its use of BN. BN alone was not run at dropout
0.5, so the dropout figure shows none, residual and BN + residual.

The accuracy is the train-mode `train_acc` (one batch per epoch). On Peptides-func, average precision
(AP) replaces accuracy everywhere, also in the `*_acc` columns of the CSVs: `train_ap_eval` (eval mode,
full training set) for training, `val_ap` and `test_ap_final` otherwise. A few BN + residual runs have
non-finite outputs and thus no AP. They are left out of the means.

Only finished runs are used. If a configuration and seed was run more than once, the run listed in
`scripts/init_runs.csv` is kept, else the newest one.

With `--metric test`, the figures show test accuracy instead. It is the
accuracy of the final-epoch weights (`test_acc_final`), not of the val-best checkpoint. Test accuracy
is only computed after training, so the curves over epochs show validation accuracy, with the final
test accuracy as markers. The paired configurations are the same as for training accuracy.

Usage (data is cached as CSV in the output folder; --refresh downloads it again):
    python scripts/plot_afrc.py [--metric {train,test}] [--refresh] [--datasets DATASET ...]
With --datasets, --refresh only replaces the rows of those datasets and keeps the others.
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
from matplotlib.ticker import FixedLocator, NullLocator

from graph_overparam.plots.utils import _dewrap_config, _gql

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

ENTITY = "gabrielruge-technical-university-of-denmark"
PROJECT = "graph_overparam"

# Per dataset and dropout: sweeps of AFRC and most references, AFRC heuristic sweep. All use width 128 and He init.
SWEEPS = {
    ("amazon_ratings", 0.0): (["yb2xa3mn", "pw79rbap", "vdy86nbf"], "0g11ra69"),
    ("ogbn_arxiv", 0.0): (["baf7nduv", "3l6jx6gx", "jvpa8dbb", "kcl23f7f"], "k2a59itr"),
    # The he_init=true rerun, not the earlier runs, which mixed both initializations.
    ("peptides_func", 0.0): (["0mtzjbr3"], "5zxvs38o"),
    ("chameleon", 0.0): (["mxh1owxj"], "8gdrams5"),
    ("chameleon_filtered", 0.0): (["x4tmo1mi", "f3xeg25t", "mwta8l4y"], "0yiz5oag"),
    ("pubmed", 0.0): (["45l929kk", "hefjrogo", "x8k78fdz"], "ltpnayvb"),
    ("roman_empire", 0.0): (["2ueuik93", "q3x8zvgs", "ihhnp8fx"], "5qzwfm0f"),
    ("amazon_ratings", 0.5): (["m61ootpx"], "z8tao2t0"),
    ("chameleon", 0.5): (["ci01o6bv"], "mq6ar7gx"),
    ("chameleon_filtered", 0.5): (["ybyq0w8x"], "oce6hwo5"),
    ("pubmed", 0.5): (["9bi9v5ce"], "5pqe6g90"),
    ("roman_empire", 0.5): (["mt4iw1zm"], "anoxin87"),
}
DATASETS = {
    "amazon_ratings": "Amazon-ratings",
    "ogbn_arxiv": "ogbn-arxiv",
    "peptides_func": "Peptides-func",
    "chameleon": "Chameleon",
    "chameleon_filtered": "Chameleon-filtered",
    "pubmed": "PubMed",
    "roman_empire": "Roman-empire",
}
FOCUS = ["amazon_ratings", "ogbn_arxiv", "peptides_func"]
ARCHS = {"gnn": "GraphConv", "gcn": "GCN", "gat": "GAT"}
DEPTHS = [2, 4, 8, 16, 32, 64]
INTERPOLATES = 0.99

# Label, color, marker, as in plots/depth_train_acc_focus_p0.pdf; the heuristic gets an unused hue.
# Every method exists without and with BN, and a panel shows the variant that matches its use of BN.
METHODS = {
    "none": ("none / BN only", "#52514e", "o"),
    "residual": ("Residual / BN+Residual", "#2a78d6", "s"),
    "afrc": ("AFRC / BN+AFRC", "#eda100", "v"),
    "afrc_heuristic": ("AFRC heuristic / BN+AFRC heuristic", "#4a3aa7", "D"),
}
# Strategy config -> method, uses BN.
STRATEGIES = {name: (name, 0) for name in METHODS} | {
    "batchnorm": ("none", 1),
    **{f"batchnorm_{name}": (name, 1) for name in METHODS if name != "none"},
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
FIELDS = ["run_id", "sweep", "dataset", "arch", "batchnorm", "method", "dropout", "depth", "seed"]

RUNS_QUERY = """
query Runs($entity: String!, $project: String!, $cursor: String, $filters: JSONString) {
  project(name: $project, entityName: $entity) {
    runs(first: 100, after: $cursor, filters: $filters) {
      edges { node { name state createdAt config summaryMetrics } }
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


def wandb_key(metric: str, dataset: str) -> str:
    """The logged metric behind an accuracy: average precision on Peptides-func."""
    if dataset == "peptides_func":
        return {"train_acc": "train_ap_eval", "val_acc": "val_ap", "test_acc": "test_ap_final"}[metric]
    return "test_acc_final" if metric == "test_acc" else metric


def metric_label(split: str, dataset: str) -> str:
    if dataset == "peptides_func":
        return f"{'training' if split == 'train' else split} AP"
    return f"{split} accuracy"


def fetch_sweep(sweep: str) -> list[dict]:
    """The finished runs of a sweep that use one of the strategies."""
    runs, cursor, dropped = [], None, 0
    while True:
        variables = {"entity": ENTITY, "project": PROJECT, "cursor": cursor, "filters": json.dumps({"sweep": sweep})}
        page = _gql(RUNS_QUERY, variables)["project"]["runs"]
        for node in (edge["node"] for edge in page["edges"]):
            config = _dewrap_config(json.loads(node["config"]))
            network = config["model"]["network"]
            strategy = config["strategy@model.network.strategy"]
            if strategy not in STRATEGIES:
                continue
            method, bn = STRATEGIES[strategy]
            if node["state"] != "finished":
                dropped += 1
                continue
            summary = json.loads(node["summaryMetrics"])
            assert summary["epoch"] == config["trainer"]["max_epochs"], f"{node['name']} stopped early"
            assert network["he_init"] and network["hidden_channels"] == 128, node["name"]
            runs.append(
                {
                    "run_id": node["name"],
                    "sweep": sweep,
                    "dataset": config["task_name"],
                    "arch": network["conv_type"],
                    "batchnorm": bn,
                    "method": method,
                    "dropout": float(network["dropout"]),
                    "depth": network["num_layers"],
                    "seed": config["seed"],
                    "train_acc": float(summary[wandb_key("train_acc", config["task_name"])]),
                    # Lightning leaves NaN test metrics out of the summary.
                    "test_acc": float(summary.get(wandb_key("test_acc", config["task_name"]), math.nan)),
                    "created": node["createdAt"],
                }
            )
        if not page["pageInfo"]["hasNextPage"]:
            break
        cursor = page["pageInfo"]["endCursor"]
    logger.info("%s: %d finished runs, %d failed or crashed", sweep, len(runs), dropped)
    return runs


def config_key(run: dict) -> tuple:
    return tuple(run[k] for k in ("dataset", "dropout", "arch", "batchnorm", "depth"))


def deduplicate(runs: list[dict]) -> list[dict]:
    with open(Path(__file__).with_name("init_runs.csv"), newline="") as f:
        preferred = {row["run_id"] for row in csv.DictReader(f)}
    best: dict[tuple, dict] = {}
    for run in sorted(runs, key=lambda r: (r["run_id"] in preferred, r["created"])):
        best[(*config_key(run), run["method"], run["seed"])] = run
    return sorted(best.values(), key=lambda r: (*config_key(r), r["method"], r["seed"]))


def fetch_epochs(run_id: str, key: str) -> dict[int, float]:
    """Accuracy per epoch, averaged over the batches of the epoch."""
    specs = [json.dumps({"keys": ["epoch", key], "samples": 10000})]
    data = _gql(HISTORY_QUERY, {"entity": ENTITY, "project": PROJECT, "run": run_id, "specs": specs})
    epochs = defaultdict(list)
    for row in data["project"]["run"]["sampledHistory"][0]:
        epochs[row["epoch"]].append(float(row[key]))  # NaN is stored as a string
    return {epoch: float(np.mean(values)) for epoch, values in sorted(epochs.items())}


def fetch_runs(datasets: list[str]) -> list[dict]:
    selected = [ids for (dataset, _), ids in SWEEPS.items() if dataset in datasets]
    sweeps = [s for afrc, heuristic in selected for s in (*afrc, heuristic)]
    with ThreadPoolExecutor(12) as pool:
        return deduplicate([run for sweep in pool.map(fetch_sweep, sweeps) for run in sweep])


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_runs(path: Path, metric: str) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row.update({k: int(row[k]) for k in ("batchnorm", "depth", "seed")})
        row.update({k: float(row[k]) for k in ("dropout", metric)})
    return rows


def style(ax: plt.Axes) -> None:
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#8a8984")
    ax.tick_params(colors=MUTED, labelsize=9)


def threshold(ax: plt.Axes) -> None:
    ax.axhline(INTERPOLATES, color="#8a8984", linewidth=0.8, linestyle=(0, (3.7, 1.6)), zorder=1)


def plot_depth(runs: list[dict], metric: str, datasets: list[str], dropout: float, path: Path) -> None:
    """Mean over seeds with a band of one standard deviation. For training accuracy, filled markers interpolate."""
    train = metric == "train_acc"
    cols = [(arch, bn) for arch in ARCHS for bn in ((0, 1) if dropout == 0 else (0,))]
    width = 12.3 if len(cols) == 6 else 7.0
    fig, axes = plt.subplots(
        len(datasets), len(cols), figsize=(width, 1.8 * len(datasets) + 0.9), sharex=True, sharey="row", squeeze=False
    )
    cells = defaultdict(list)
    for run in runs:
        cells[(*config_key(run), run["method"])].append(run[metric])

    for (i, dataset), (j, (arch, bn)) in ((r, c) for r in enumerate(datasets) for c in enumerate(cols)):
        ax = axes[i, j]
        style(ax)
        if train:
            threshold(ax)
        missing = {}
        lines = [(method, bn, "-") for method in METHODS]
        if dropout > 0:
            lines.append(("residual", 1, "--"))
        for method, line_bn, linestyle in lines:
            _, color, marker = METHODS[method]
            values = {d: cells.get((dataset, dropout, arch, line_bn, d, method), []) for d in DEPTHS}
            missing[method, line_bn] = [d for d in DEPTHS if not values[d]]
            values = {d: [v for v in values[d] if math.isfinite(v)] for d in DEPTHS}
            xs = [d for d in DEPTHS if values[d]]
            if not xs:
                continue
            mean = np.array([np.mean(values[d]) for d in xs])
            std = np.array([np.std(values[d]) for d in xs])
            ax.fill_between(xs, mean - std, np.minimum(mean + std, 1), color=color, alpha=0.15, linewidth=0)
            ax.plot(xs, mean, color=color, linewidth=1.5, linestyle=linestyle, zorder=3)
            for x, y in zip(xs, mean):
                full = not train or y >= INTERPOLATES
                ax.plot(
                    x, y, marker=marker, markersize=5.5 if marker == "v" else 4, linestyle="", zorder=4,
                    markerfacecolor=color if full else "white", markeredgecolor=color, markeredgewidth=1.1,
                )  # fmt: skip
        notes = []
        if missing["afrc", bn] == missing["afrc_heuristic", bn] == DEPTHS:
            notes.append("AFRC not run")
        elif missing["afrc_heuristic", bn]:
            notes.append(f"heuristic missing\nat depth {', '.join(map(str, missing['afrc_heuristic', bn]))}")
        others = [d for (method, _), depths in missing.items() if not method.startswith("afrc") for d in depths]
        if others:
            logger.info("%s, dropout %g, %s, BN %d: reference missing at %s", dataset, dropout, arch, bn, others)
        ax.text(0.04, 0.06, "\n".join(notes), transform=ax.transAxes, fontsize=7, color=MUTED)
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(DEPTHS))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}")
        if i == 0:
            ax.set_title(
                ARCHS[arch] + (f" · {'with' if bn else 'no'} BN" if dropout == 0 else ""), fontsize=10, color=INK
            )
        if i == len(datasets) - 1:
            ax.set_xlabel("depth", fontsize=10, color=INK)
        if j == 0:
            ax.set_ylabel(
                f"{DATASETS[dataset]}\n{metric_label('train' if train else 'test', dataset)}", fontsize=10, color=INK
            )

    handles = [
        Line2D([], [], color=color, marker=marker, linewidth=1.5, markersize=5.5,
               label=label if dropout == 0 else label.split(" / ")[0])
        for label, color, marker in METHODS.values()
    ]  # fmt: skip
    if dropout > 0:
        _, color, marker = METHODS["residual"]
        handles.append(
            Line2D(
                [], [], color=color, marker=marker, linewidth=1.5, linestyle="--", markersize=5.5, label="BN+Residual"
            )
        )
    legend = ((MUTED, f"interpolates (≥{INTERPOLATES})"), ("white", "does not interpolate")) if train else ()
    for face, label in legend:
        handles.append(Line2D([], [], color=MUTED, marker="o", linestyle="", markerfacecolor=face, label=label))
    save(fig, handles, path)


def save(fig: plt.Figure, handles: list, path: Path) -> None:
    height, two_rows = fig.get_figheight(), fig.get_figwidth() < 10 or len(handles) > 6
    fig.tight_layout(rect=(0, (0.65 if two_rows else 0.4) / height, 1, 1))
    ncol = math.ceil(len(handles) / 2) if two_rows else len(handles)
    fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False, fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)
    logger.info("Saved %s", path.with_suffix(".pdf"))


def select_pairs(runs: list[dict]) -> list[tuple[str, tuple]]:
    """
    Two configurations per main dataset, picked by rule: the largest and the median absolute gap in
    mean final accuracy, over configurations with three seeds of both methods.
    """
    cells = defaultdict(lambda: defaultdict(list))
    for run in runs:
        if run["dropout"] == 0 and run["dataset"] in FOCUS:
            cells[config_key(run)][run["method"]].append(run["train_acc"])
    picks = []
    for kind in ("largest gap", "median gap"):
        for dataset in FOCUS:
            gaps = sorted(
                (abs(np.mean(c["afrc"]) - np.mean(c["afrc_heuristic"])), key)
                for key, c in cells.items()
                if key[0] == dataset and len(c["afrc"]) == len(c["afrc_heuristic"]) == 3
            )
            picks.append((kind, gaps[-1 if kind == "largest gap" else len(gaps) // 2][1]))
    return picks


def plot_curves(runs: list[dict], metric: str, picks: list, curves: dict, path: Path) -> None:
    train = metric == "train_acc"
    fig, axes = plt.subplots(2, len(FOCUS), figsize=(12.3, 5.6), squeeze=False)
    for ax, (kind, key) in zip(axes.flat, picks):
        style(ax)
        if train:
            threshold(ax)
        dataset, _, arch, bn, depth = key
        for method, (_, color, marker) in METHODS.items():
            selected = [r for r in runs if config_key(r) == key and r["method"] == method]
            for run in selected:
                epochs = curves[run["run_id"]]
                first = run["seed"] == 42
                ax.plot(
                    [e + 1 for e in epochs], list(epochs.values()), color=color,
                    linewidth=1.5 if first else 0.8, alpha=1 if first else 0.35, zorder=3 if first else 2,
                )  # fmt: skip
            if selected and not train:
                x = (1.03 + 0.035 * list(METHODS).index(method)) * (1 + max(curves[selected[0]["run_id"]]))
                y = np.nanmean([r[metric] for r in selected])
                ax.plot(x, y, color=color, marker=marker, markersize=6, markeredgecolor="white", zorder=5)
        ax.set_title(
            f"{DATASETS[dataset]} · {ARCHS[arch]} · {'with' if bn else 'no'} BN · depth {depth}\n({kind if train else kind.replace('gap', 'training gap')})",
            fontsize=10, color=INK,
        )  # fmt: skip
    for ax in axes[-1]:
        ax.set_xlabel("epoch", fontsize=10, color=INK)
    for ax, (_, key) in zip(axes.flat, picks):
        if key[0] in (FOCUS[0], "peptides_func"):  # the first column, and the one that shows AP
            ax.set_ylabel(metric_label("train" if train else "validation", key[0]), fontsize=10, color=INK)
    handles = [Line2D([], [], color=color, linewidth=1.5, label=label) for label, color, _ in METHODS.values()]
    handles.append(Line2D([], [], color=MUTED, linewidth=1.5, label="seed 42"))
    handles.append(Line2D([], [], color=MUTED, linewidth=0.8, alpha=0.5, label="seeds 43, 44"))
    if not train:
        label = "final test score (mean)"
        handles.append(Line2D([], [], color=MUTED, marker="o", linestyle="", markersize=6, label=label))
    save(fig, handles, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metric", choices=("train", "test"), default="train")
    parser.add_argument("--output-dir", default=Path("plots/afrc"), type=Path)
    parser.add_argument("--refresh", action="store_true", help="download the data from W&B again")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS), help="datasets to refresh")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    metric = f"{args.metric}_acc"
    curve_metric = "train_acc" if args.metric == "train" else "val_acc"
    train_csv = args.output_dir / "afrc_final_train_acc.csv"
    runs_csv = args.output_dir / f"afrc_final_{metric}.csv"
    assert args.metric == "train" or train_csv.exists(), "Run with --metric train first: it selects the pairs."
    if args.refresh or not runs_csv.exists():
        kept = read_runs(runs_csv, metric) if runs_csv.exists() else []
        kept = [run for run in kept if run["dataset"] not in args.datasets]
        fetched = fetch_runs(args.datasets if runs_csv.exists() else list(DATASETS))
        rows = sorted([*kept, *fetched], key=lambda r: (*config_key(r), r["method"], r["seed"]))
        write_csv(runs_csv, [*FIELDS, metric], rows)
    runs = read_runs(runs_csv, metric)

    picks = select_pairs(read_runs(train_csv, "train_acc"))
    paired = [run for run in runs if config_key(run) in {key for _, key in picks}]
    curves_csv = args.output_dir / f"afrc_epoch_{curve_metric}.csv"
    if args.refresh or not curves_csv.exists():
        with ThreadPoolExecutor(16) as pool:
            fetched = pool.map(lambda r: fetch_epochs(r["run_id"], wandb_key(curve_metric, r["dataset"])), paired)
            rows = [
                {"run_id": run["run_id"], "epoch": epoch, curve_metric: acc}
                for run, epochs in zip(paired, fetched)
                for epoch, acc in epochs.items()
            ]
        write_csv(curves_csv, ["run_id", "epoch", curve_metric], rows)
    curves = defaultdict(dict)
    with open(curves_csv, newline="") as f:
        for row in csv.DictReader(f):
            curves[row["run_id"]][int(row["epoch"])] = float(row[curve_metric])
    if args.metric == "train":
        for run in paired:
            last = curves[run["run_id"]][max(curves[run["run_id"]])]
            assert np.isclose(last, run["train_acc"], rtol=0, atol=1e-6, equal_nan=True), (
                f"{run['run_id']}: history and final accuracy differ"
            )

    others = [d for d in DATASETS if d not in FOCUS]
    stem = f"afrc_depth_{metric}"
    plot_depth(runs, metric, FOCUS, 0.0, args.output_dir / f"{stem}_focus")
    plot_depth(runs, metric, others, 0.0, args.output_dir / f"{stem}_other")
    plot_depth(runs, metric, ["amazon_ratings", *others], 0.5, args.output_dir / f"{stem}_dropout")
    plot_curves(runs, metric, picks, curves, args.output_dir / f"afrc_epoch_{curve_metric}")


if __name__ == "__main__":
    main()
