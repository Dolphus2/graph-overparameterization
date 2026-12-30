"""
Effective rank during training for all runs on the three main datasets at dropout 0, grouped by batch
normalization (BN) and by whether the strategy has an identity path (residual, U-Net, GraphCON).
Recreates `plots/template/fig5_all_runs_bn_identity_km.pdf` from the current W&B runs.

* Top: median effective rank of the final layer with a 25-75% band, at depths 8 to 64.
* (a) Runs that start collapsed (rank <= 3 at the first measurement, depth >= 8): share that reached
  rank >= 10 at least once, as 1 - Kaplan-Meier with a log-log 95% band. The legend instead gives the
  share with rank >= 10 at the end (median over the last 2% of training) and its Wilson 95% interval.
* (b) log10 of the gradient norm of the first over that of the last convolution, at the first step.
  Runs with a zero or non-finite norm are left out.
* (c) Share of runs with a final training score >= 0.99 (accuracy, AP on Peptides-func), with Wilson
  95% intervals. Runs with an undefined (NaN) AP are left out.

The rank is NaN when the embeddings overflow, which most deep BN + residual runs on Peptides-func do
after a few epochs. A run counts towards the median only where its rank is known: gaps of up to 5% of
training are bridged, longer ones are not.

The n in the panel titles counts all finished runs. Two runs never finished, both GAT on ogbn-arxiv:
one AFRC seed at depth 32 and one BN + residual seed at depth 64.

The runs are those in `plots/depth/depth_focus_p0.csv`, written by `scripts/plot_depth.py`.

Usage (data is cached in the output folder; --refresh downloads it again):
    python scripts/plot_rank_recovery.py [--refresh]
"""

import argparse
import csv
import json
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator
from scipy.stats import chi2

from graph_overparam.plots.utils import _gql

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

ENTITY = "gabrielruge-technical-university-of-denmark"
PROJECT = "graph_overparam"
EPOCHS = {"amazon_ratings": 2000, "ogbn_arxiv": 2000, "peptides_func": 100}
GRID = np.linspace(0, 1, 201)
MAX_GAP = 0.05
COLLAPSED, RECOVERED, INTERPOLATES = 3, 10, 0.99
DEPTHS = [2, 4, 8, 16, 32, 64]
Z = 1.96

# Label, color, marker, line style.
GROUPS = [
    ("BN + identity path", "#2a78d6", "s", (0, (3.7, 1.6))),
    ("identity path", "#1b9e77", "D", (0, (6.4, 1.6, 1, 1.6))),
    ("BN + other", "#9b5fc0", "^", (0, (1, 1.65))),
    ("all other (no BN, no identity path)", "#eb6834", "o", "-"),
]
IDENTITY_PATH = ("residual", "unet", "graphcon")
INK, MUTED, GRID_COLOR, AXIS = "#0b0b0b", "#52514e", "#e6e5e0", "#8a8984"
CONV_PARAMETERS = {
    "gnn": ["lin_rel.weight", "lin_rel.bias", "lin_root.weight"],
    "gcn": ["lin.weight", "bias"],
    "gat": ["lin.weight", "bias", "att_src", "att_dst"],
}
FIELDS = ["run_id", "dataset", "arch", "strategy", "depth", "seed", "train", "start", "reached_at", "end", "g0"]

HISTORY_QUERY = """
query History($entity: String!, $project: String!, $run: String!, $specs: [JSONString!]!) {
  project(name: $project, entityName: $entity) { run(name: $run) { sampledHistory(specs: $specs) } }
}
"""


def group_of(strategy: str) -> int:
    bn, identity = strategy.startswith("batchnorm"), strategy.split("_")[-1] in IDENTITY_PATH
    return (0 if identity else 2) if bn else (1 if identity else 3)


def on_grid(x: np.ndarray, log_rank: np.ndarray) -> np.ndarray:
    """Interpolate to the grid, with NaN where the surrounding measurements are too far apart."""
    values = np.interp(GRID, x, log_rank)
    right = np.searchsorted(x, GRID)
    before = np.where(right > 0, x[np.maximum(right - 1, 0)], GRID)
    after = np.where(right < len(x), x[np.minimum(right, len(x) - 1)], GRID)
    values[after - before > MAX_GAP] = np.nan
    return values


def summarize(dataset: str, epochs: np.ndarray, rank: np.ndarray, first: float, last: float) -> tuple[dict, np.ndarray]:
    finite = np.isfinite(rank)
    x, rank = epochs[finite] / (EPOCHS[dataset] - 1), rank[finite]
    reached = rank >= RECOVERED
    usable = math.isfinite(first) and math.isfinite(last) and first > 0 and last > 0
    summary = {
        "start": rank[0],
        "reached_at": x[reached.argmax()] if reached.any() else math.nan,
        "end": np.median(rank[x >= 0.98]) if x[-1] >= 0.98 else math.nan,
        "g0": math.log10(first / last) if usable else math.nan,
    }
    return summary, on_grid(x, np.log10(rank))


def fetch_run(run: dict) -> tuple[dict, np.ndarray]:
    specs = [{"keys": ["epoch", "effective_rank"], "samples": 10000}]
    for layer in (0, int(run["depth"]) - 1):
        keys = [f"grad_2.0_norm/network.convs.{layer}.{name}" for name in CONV_PARAMETERS[run["arch"]]]
        specs.append({"keys": ["_step", *keys], "samples": 20, "maxStep": 12})
    variables = {
        "entity": ENTITY, "project": PROJECT, "run": run["run_id"], "specs": [json.dumps(spec) for spec in specs],
    }  # fmt: skip
    for attempt in range(4):
        try:
            history, *gradients = _gql(HISTORY_QUERY, variables)["project"]["run"]["sampledHistory"]
            break
        except OSError:  # includes HTTP errors and timeouts
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    norms = [math.sqrt(sum(float(v) ** 2 for k, v in rows[0].items() if k != "_step")) for rows in gradients]
    epochs = np.array([row["epoch"] for row in history])
    rank = np.array([float(row["effective_rank"]) for row in history])
    summary, curve = summarize(run["dataset"], epochs, rank, *norms)
    return run | summary, curve


def wilson(k: int, n: int) -> tuple[float, float]:
    p, denominator = k / n, 1 + Z**2 / n
    center = (p + Z**2 / (2 * n)) / denominator
    half = Z * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / denominator
    return max(center - half, 0), min(center + half, 1)


def kaplan_meier(times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1 - KM on the grid, with a log-log 95% band. Runs without an event have time NaN (censored at the end)."""
    n = len(times)
    # All censoring is at the end, so KM is the empirical survival and Greenwood's sum is (1 - S) / (n S).
    share = np.array([(times <= x).sum() for x in GRID]) / n
    survival, low, high = 1 - share, share.copy(), share.copy()
    inner = (share > 0) & (share < 1)
    s = survival[inner]
    width = Z * np.sqrt((1 - s) / (n * s)) / np.abs(np.log(s))
    low[inner], high[inner] = 1 - s ** np.exp(-width), 1 - s ** np.exp(width)
    return share, low, high


def log_rank(samples: list[np.ndarray]) -> float:
    """P-value of the log-rank test for equal recovery in all groups."""
    k = len(samples)
    difference, covariance = np.zeros(k), np.zeros((k, k))
    pooled = np.concatenate(samples)
    for t in np.unique(pooled[np.isfinite(pooled)]):
        at_risk = np.array([len(s) - (s < t).sum() for s in samples], float)
        events = np.array([(s == t).sum() for s in samples], float)
        n, d = at_risk.sum(), events.sum()
        difference += events - d * at_risk / n
        if n > 1:
            covariance += (
                d * (n - d) / (n - 1) * (np.diag(at_risk) / n - np.outer(at_risk, at_risk) / n**2)
            )  # fmt: skip
    difference, covariance = difference[:-1], covariance[:-1, :-1]
    return float(chi2.sf(difference @ np.linalg.solve(covariance, difference), k - 1))


def style(ax: plt.Axes) -> None:
    ax.grid(color=GRID_COLOR, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(which="both", colors=MUTED, labelsize=8)


def plot_rank(ax: plt.Axes, runs: list[dict], curves: np.ndarray, depth: int) -> None:
    counts = []
    for group, (_, color, _, line) in enumerate(GROUPS):
        selected = np.array([r["depth"] == depth and r["group"] == group for r in runs])
        counts.append(selected.sum())
        low, median, high = 10 ** np.nanquantile(curves[selected], [0.25, 0.5, 0.75], axis=0)
        ax.fill_between(GRID, low, high, color=color, alpha=0.12, linewidth=0, zorder=0.4)
        ax.plot(GRID, median, color=color, linewidth=2, linestyle=line)
    ax.axhline(COLLAPSED, color=AXIS, linewidth=0.7, linestyle=":")
    ax.axhline(RECOVERED, color=AXIS, linewidth=0.7, linestyle="--")
    ax.set_yscale("log")
    ax.set_ylim(0.788, 150.7)
    ax.set_xlim(-0.05, 1.05)
    ax.grid(False, which="minor")
    ax.set_xlabel("fraction of training", fontsize=9, color=INK)
    ax.set_title(f"depth {depth}  (n = {' / '.join(map(str, counts))} runs)", fontsize=7.5, color=INK)


def plot_recovery(ax: plt.Axes, runs: list[dict]) -> None:
    samples, handles = [], []
    ax.axhline(0, color="#c3c2b7", linewidth=0.8, zorder=0.4)
    for group, (label, color, _, line) in enumerate(GROUPS):
        started = [r for r in runs if r["group"] == group and r["depth"] >= 8 and r["start"] <= COLLAPSED]
        samples.append(np.array([r["reached_at"] for r in started]))
        share, low, high = kaplan_meier(samples[-1])
        ax.fill_between(GRID, low, high, step="post", color=color, alpha=0.15, linewidth=0, zorder=0.4)
        ax.step(GRID, share, where="post", color=color, linewidth=2, linestyle=line)
        n, k = len(started), sum(r["end"] >= RECOVERED for r in started)
        low, high = wilson(k, n)
        text = f"{label}: n={n}, {100 * k / n:.0f}% [{100 * low:.0f}–{100 * high:.0f}]"
        handles.append(Line2D([], [], color=color, linewidth=2, linestyle=line, label=text))
        logger.info("(a) %s; ever reached: %.1f%%", text, 100 * share[-1])
    p = log_rank(samples)
    logger.info("(a) log-rank p = %.2g", p)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.52, 1.02)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.075, 0), frameon=False, fontsize=6.3)
    ax.set_xlabel("fraction of training", fontsize=9, color=INK)
    ax.set_ylabel(f"share that reached rank ≥ {RECOVERED}", fontsize=9, color=INK)
    ax.set_title(
        f"(a) runs that start collapsed: recovery (1 − KM)\nlog-rank p = {p:.0e}", fontsize=8.5, color=INK
    )  # fmt: skip


def depth_axis(ax: plt.Axes, margin: float) -> None:
    ax.xaxis.set_major_locator(FixedLocator(range(len(DEPTHS))))
    ax.set_xticklabels(DEPTHS)
    ax.set_xlim(-margin, len(DEPTHS) - 1 + margin)
    ax.set_xlabel("depth", fontsize=9, color=INK)


def plot_gradients(ax: plt.Axes, runs: list[dict]) -> None:
    rng = np.random.default_rng(0)
    ax.axhspan(-2, 2, color="#eeede8", zorder=0.3)
    for group, (label, color, marker, _) in enumerate(GROUPS):
        for i, depth in enumerate(DEPTHS):
            values = np.array([r["g0"] for r in runs if r["group"] == group and r["depth"] == depth])
            values = values[np.isfinite(values)]
            x = i + (group - 1.5) * 0.18
            jitter = rng.uniform(-0.045, 0.045, len(values))
            ax.scatter(x + jitter, values, s=6, marker=marker, color=color, alpha=0.5, linewidths=0, zorder=2)
            ax.hlines(np.median(values), x - 0.075, x + 0.075, color=INK, linewidth=1.3, zorder=3)
        ax.plot([], [], color=color, marker=marker, linestyle="", markersize=4, label=label)
    ax.legend(loc="lower left", frameon=False, fontsize=7)
    depth_axis(ax, 0.63)
    ax.set_ylabel("g₀ at initialization", fontsize=9, color=INK)
    ax.set_title("(b) gradient ratio at initialization (all runs)", fontsize=8.5, color=INK)


def plot_interpolation(ax: plt.Axes, runs: list[dict]) -> None:
    for group, (label, color, marker, line) in enumerate(GROUPS):
        xs, shares, errors, counts = [], [], [], []
        for i, depth in enumerate(DEPTHS):
            scores = [r["train"] for r in runs if r["group"] == group and r["depth"] == depth]
            scores = [s for s in scores if math.isfinite(s)]
            k, n = sum(s >= INTERPOLATES for s in scores), len(scores)
            low, high = wilson(k, n)
            xs.append(i + (group - 1.5) * 0.08)
            shares.append(k / n)
            errors.append((k / n - low, high - k / n))
            counts.append(f"{k}/{n}")
        ax.errorbar(
            xs, shares, yerr=np.maximum(np.transpose(errors), 0), color=color, marker=marker, markersize=4.5,
            linewidth=1.6, linestyle=line, capsize=2, capthick=1,
        )  # fmt: skip
        logger.info("(c) %s: %s", label, ", ".join(counts))
    depth_axis(ax, 0.383)
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("share of runs that interpolate", fontsize=9, color=INK)
    ax.set_title(
        f"(c) interpolation (train acc. / AP ≥ {INTERPOLATES}), Wilson 95% CI", fontsize=8.5, color=INK
    )  # fmt: skip


def plot(runs: list[dict], curves: np.ndarray, path: Path) -> None:
    # Layout in points, taken from the template.
    width, height = 793.1, 477.6
    fig = plt.figure(figsize=(width / 72, height / 72))

    def add(x: float, y: float, w: float, h: float) -> plt.Axes:
        ax = fig.add_axes((x / width, y / height, w / width, h / height))
        style(ax)
        return ax

    for i, depth in enumerate((8, 16, 32, 64)):
        ax = add(52.0 + i * 190.62, 270.2, 153.55, 141.46)
        plot_rank(ax, runs, curves, depth)
        if i == 0:
            ax.set_ylabel("effective rank, final layer\n(median, 25–75%)", fontsize=9, color=INK)
    plot_recovery(add(52.0, 34.7, 217.1, 148.5), runs)
    plot_gradients(add(306.2, 34.7, 217.1, 148.5), runs)
    plot_interpolation(add(560.3, 34.7, 217.1, 148.5), runs)

    handles = [
        Line2D([], [], color=color, marker=marker, markersize=5, linewidth=2, linestyle=line, label=label)
        for label, color, marker, line in GROUPS
    ]
    center = (0.5, 442.8 / height)
    fig.legend(handles=handles, loc="center", bbox_to_anchor=center, ncol=4, frameon=False, fontsize=8)
    title = "All runs, by BN and identity path: main datasets"
    fig.text(0.5, 462.8 / height, title, ha="center", fontsize=10, color=INK)
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)
    logger.info("Saved %s", path.with_suffix(".pdf"))


def load(csv_path: Path, npz_path: Path) -> tuple[list[dict], np.ndarray]:
    with open(csv_path, newline="") as f:
        runs = list(csv.DictReader(f))
    for run in runs:
        run["depth"], run["group"] = int(run["depth"]), group_of(run["strategy"])
        run.update({k: float(run[k]) for k in ("train", "start", "reached_at", "end", "g0")})
    curves = np.load(npz_path)["log10_rank"]
    assert len(runs) == len(curves)
    return runs, curves


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default=Path("plots/depth/depth_focus_p0.csv"), type=Path)
    parser.add_argument("--output-dir", default=Path("plots/fig5"), type=Path)
    parser.add_argument("--refresh", action="store_true", help="download the data from W&B again")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    csv_path, npz_path = args.output_dir / "fig5_runs.csv", args.output_dir / "fig5_rank_curves.npz"
    if args.refresh or not (csv_path.exists() and npz_path.exists()):
        with open(args.runs, newline="") as f:
            rows = list(csv.DictReader(f))
        with ThreadPoolExecutor(40) as pool:
            results = list(pool.map(fetch_run, rows))
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, FIELDS, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(run for run, _ in results)
        np.savez_compressed(npz_path, log10_rank=np.array([curve for _, curve in results], dtype=np.float32))
    plot(*load(csv_path, npz_path), args.output_dir / "fig5_all_runs_bn_identity_km")


if __name__ == "__main__":
    main()
