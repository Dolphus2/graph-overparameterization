"""
Two summaries of which configurations interpolate, on the three main datasets at dropout 0.
Recreates `trainability_frontier` and `tau_sensitivity` in `plots/template/` from the current runs.

* trainability_frontier: the deepest depth at which each configuration interpolates (color), and its
  training score at depth 64 (text, cut off after two decimals so that .99 means the threshold is met).
* tau_sensitivity: share of the 9 dataset-architecture settings that interpolate at depth 64, as a
  function of the threshold.

A configuration interpolates if its training score, averaged over seeds, is at least 0.99. The score is
accuracy on the node datasets and average precision (AP) on Peptides-func. Seeds with an undefined AP
(non-finite outputs) are left out of the mean. If no seed has a value, the text is "n/a" and the
configuration counts as not interpolating.

Reads `plots/depth/depth_focus_p0.csv`, written by `scripts/plot_depth.py`.

Usage:
    python scripts/plot_interpolation.py
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from plot_depth import (
    ARCHS,
    AXIS,
    DATASETS,
    DEPTHS,
    GRID,
    INK,
    INTERPOLATES,
    MUTED,
    STRATEGIES,
    config_name,
    read_cells,
)

FOLDER = Path("plots/depth")
THRESHOLDS = [0.95, 0.97, 0.98, 0.99, 1.0]
SETTINGS = [(dataset, arch) for dataset in DATASETS for arch in ARCHS]
NEVER = "#efeee9"
DEPTH_COLORS = dict(zip(DEPTHS, ["#dbe8f8", "#b9d2f2", "#8db6ea", "#5d96df", "#2a78d6", "#174f97"]))


def label_of(strategy: str, bn: int) -> str:
    name = STRATEGIES[strategy][0].split(" / ")[bn]
    return "BN" if name == "BN only" else name


def mean_scores(cells: dict) -> dict:
    """(dataset, arch, strategy, depth) -> train score averaged over the seeds with a finite value."""
    finite = {key: [v for v in scores["train"] if math.isfinite(v)] for key, scores in cells.items()}
    return {key: float(np.mean(values)) if values else math.nan for key, values in finite.items()}


def deepest(means: dict, dataset: str, arch: str, strategy: str) -> int | None:
    depths = [d for d in DEPTHS if means[(dataset, arch, strategy, d)] >= INTERPOLATES]
    return max(depths, default=None)


def score_text(score: float) -> str:
    if math.isnan(score):
        return "n/a"
    score = math.floor(round(score, 3) * 100 + 1e-9) / 100
    return "1.0" if score == 1 else f"{score:.2f}"[1:]


def shares(means: dict, strategy: str) -> list[float]:
    scores = np.array([means[(dataset, arch, strategy, DEPTHS[-1])] for dataset, arch in SETTINGS])
    return [float(np.mean(scores >= threshold)) for threshold in THRESHOLDS]


def save(fig: plt.Figure, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FOLDER / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print(f"Saved {FOLDER / name}.pdf")


def plot_frontier(means: dict) -> None:
    # Layout in points, taken from the template.
    width, height, cell_w, cell_h, dx, dy = 494.0, 278.1, 35.65, 12.43, 38.75, 13.514
    lefts, tops = (127.2, 250.4, 373.7), (246.95, 147.63)
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    for bn, top in enumerate(tops):
        bottom = top - (len(STRATEGIES) - 1) * dy - cell_h
        ax.plot([17.3, 17.3], [bottom, top], color=MUTED, linewidth=0.8)
        side = f"{'with' if bn else 'without'} BN"
        ax.text(10, (top + bottom) / 2, side, rotation=90, ha="center", va="center", fontsize=7, color=MUTED)
        for i, strategy in enumerate(STRATEGIES):
            y = top - i * dy - cell_h
            label = label_of(strategy, bn)
            ax.text(lefts[0] - 3.5, y + cell_h / 2, label, ha="right", va="center_baseline", fontsize=7, color=MUTED)
            for j, (dataset, arch) in enumerate(SETTINGS):
                config = config_name(strategy, bn)
                depth = deepest(means, dataset, arch, config)
                x = lefts[j // len(ARCHS)] + j % len(ARCHS) * dx
                ax.add_patch(Rectangle((x, y), cell_w, cell_h, color=DEPTH_COLORS.get(depth, NEVER), linewidth=0))
                ax.text(
                    x + cell_w / 2, y + cell_h / 2, score_text(means[(dataset, arch, config, DEPTHS[-1])]),
                    ha="center", va="center_baseline", fontsize=6.5, color="white" if (depth or 0) >= 16 else INK,
                )  # fmt: skip
    for left, dataset in zip(lefts, DATASETS.values()):
        ax.text(left + dx + cell_w / 2, 264.8, dataset, ha="center", fontsize=8, fontweight="bold", color=INK)
        for j, arch in enumerate(ARCHS.values()):
            ax.text(left + j * dx + cell_w / 2, 252.3, arch, ha="center", fontsize=7, color=MUTED)
    handles = [Patch(facecolor=NEVER, edgecolor="#c9c8c2", linewidth=0.5, label="never")]
    handles += [Patch(facecolor=color, label=str(depth)) for depth, color in DEPTH_COLORS.items()]
    center = (lefts[0] + lefts[-1] + 2 * dx + cell_w) / 2
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(center / width, 4 / height), ncol=len(handles),
        frameon=False, fontsize=7, handlelength=1.4, columnspacing=1.2, title_fontsize=7,
        title=f"deepest interpolating depth (train acc. ≥ {INTERPOLATES}; Peptides-func: training AP)   ·   "
        "cell text = value at depth 64",
    )  # fmt: skip
    save(fig, "trainability_frontier")


def plot_thresholds(means: dict) -> None:
    width, height, left, bottom, ax_w, ax_h = 470.4, 253.9, 51.24, 34.67, 259.56, 199.2
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes((left / width, bottom / height, ax_w / width, ax_h / height))
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)
    handles = []
    for bn in (0, 1):
        for strategy, (_, color, marker) in STRATEGIES.items():
            style = {"color": color, "marker": marker, "linewidth": 1.4, "markersize": 4.5}
            line = "-" if bn else "--"
            ax.plot(THRESHOLDS, shares(means, config_name(strategy, bn)), linestyle=line, clip_on=False, **style)
            handles.append(Line2D([], [], label=label_of(strategy, bn), **style))
    ax.set_xticks(THRESHOLDS, [f"{t:.2f}" for t in THRESHOLDS])
    ax.set_xlabel("interpolation threshold τ (seed-mean train accuracy)", fontsize=9, color=INK)
    ax.set_ylabel(f"share of focus settings\ninterpolating at depth {DEPTHS[-1]}", fontsize=9, color=INK)
    title = f"Threshold sensitivity ({len(SETTINGS)} settings = 3 datasets × 3 architectures; dashed = no BN)"
    ax.set_title(title, fontsize=8.5, color=INK)
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), ncol=2, frameon=False, fontsize=7)
    save(fig, "tau_sensitivity")


def main() -> None:
    means = mean_scores(read_cells(FOLDER / "depth_focus_p0.csv"))
    plot_frontier(means)
    plot_thresholds(means)


if __name__ == "__main__":
    main()
