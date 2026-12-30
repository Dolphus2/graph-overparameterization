"""
Tables for the gradient ratio at initialization, g0 = log10(first-layer / last-layer gradient norm).

A run is vanishing if g0 < -2, balanced if |g0| <= 2 and exploding if g0 > 2 (the gray band of the
figure), so gradients vanish or explode towards the input. Runs with a non-finite gradient norm have
no g0: they are left out of the shares and counted separately.

* gradient_regimes: share of runs per regime, and median g0, per group and depth.
* gradient_regimes_strategies: median and range of g0 per strategy and architecture at depth 64.
* gradient_regimes_interpolation: share of runs that interpolate (final training score >= 0.99) per
  regime at depth >= 16. Runs with an undefined (NaN) training AP are left out.

Reads `plots/fig5/fig5_runs.csv`, written by `scripts/plot_rank_recovery.py`.

Usage:
    python scripts/table_gradient_regimes.py
"""

import csv
import math
from pathlib import Path

import numpy as np

FOLDER = Path("plots/fig5")
THRESHOLD = 2
INTERPOLATES, MIN_DEPTH = 0.99, 16
DEPTHS = [2, 4, 8, 16, 32, 64]
IDENTITY_PATH = ("residual", "unet", "graphcon")
GROUPS = ["Without BN", "BN, no identity path", "BN + identity path"]
STRATEGIES = {
    "none": "None", "dropedge": "DropEdge", "afrc": "AFRC", "sbp": "SBP",
    "residual": "Residual", "unet": "Mirrored", "graphcon": "GraphCON",
}  # fmt: skip
ARCHS = {"gcn": "GCN", "gat": "GAT", "gnn": "GraphConv"}

# File name -> caption and label.
CAPTIONS = {
    "gradient_regimes": (
        r"Gradient regimes at initialization: vanishing ($g_0 < -2$), balanced ($|g_0| \leq 2$) and exploding "
        r"($g_0 > 2$). Percentages exclude runs with non-finite gradients, counted in the last column.",
        "tab:gradregimes",
    ),
    "gradient_regimes_strategies": (
        r"Median $g_0$ [min, max] per strategy at depth 64, over three datasets and three seeds. GraphConv without BN "
        r"is omitted, as most of its runs have non-finite gradients.",
        "tab:gradstrategies",
    ),
    "gradient_regimes_interpolation": (
        r"Share of runs at depth $\geq 16$ that interpolate, by gradient regime at initialization "
        r"(Table~\ref{tab:gradregimes}). Runs with undefined training AP are excluded.",
        "tab:gradinterpolation",
    ),
}


def group_of(strategy: str) -> str:
    if not strategy.startswith("batchnorm"):
        return GROUPS[0]
    return GROUPS[2] if strategy.split("_")[-1] in IDENTITY_PATH else GROUPS[1]


def number(x: float) -> str:
    text = f"{x:.1f}"
    return f"${'0.0' if text == '-0.0' else text}$"


def regimes(runs: list[dict]) -> list[dict]:
    rows = []
    for group in GROUPS:
        for depth in DEPTHS:
            values = np.array([r["g0"] for r in runs if group_of(r["strategy"]) == group and int(r["depth"]) == depth])
            g0 = values[np.isfinite(values)]
            low, median, high = np.quantile(g0, [0.25, 0.5, 0.75])
            rows.append(
                {
                    "group": group, "depth": depth, "runs": len(values), "non_finite": len(values) - len(g0),
                    "vanishing": np.mean(g0 < -THRESHOLD), "balanced": np.mean(np.abs(g0) <= THRESHOLD),
                    "exploding": np.mean(g0 > THRESHOLD), "median": median, "q25": low, "q75": high,
                }
            )  # fmt: skip
    return rows


def regimes_tex(rows: list[dict]) -> str:
    lines = [
        r"\begin{tabular}{lrrrrrr}", r"\toprule",
        r"Group & Depth & Vanishing & Balanced & Exploding & Median $g_0$ [25--75\%] & Non-finite \\",
    ]  # fmt: skip
    for row in rows:
        first = row["depth"] == DEPTHS[0]
        if first:
            lines.append(r"\midrule")
        shares = " & ".join(f"{100 * row[k]:.0f}\\%" for k in ("vanishing", "balanced", "exploding"))
        spread = f"{number(row['median'])} [{number(row['q25'])}, {number(row['q75'])}]"
        label = row["group"] if first else ""
        lines.append(f"{label} & {row['depth']} & {shares} & {spread} & {row['non_finite']}/{row['runs']} \\\\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def strategies_tex(runs: list[dict], depth: int = 64) -> str:
    def cell(strategy: str, arch: str) -> str:
        g0 = [
            r["g0"]
            for r in runs
            if r["strategy"] == strategy and r["arch"] == arch and int(r["depth"]) == depth and math.isfinite(r["g0"])
        ]
        return f"{number(np.median(g0))} [{number(min(g0))}, {number(max(g0))}]"

    lines = [
        r"\begin{tabular}{lrrrrr}", r"\toprule",
        r" & \multicolumn{2}{c}{Without BN} & \multicolumn{3}{c}{With BN} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-6}",
        r"Strategy & GCN & GAT & GCN & GAT & GraphConv \\", r"\midrule",
    ]  # fmt: skip
    for strategy, label in STRATEGIES.items():
        if strategy == IDENTITY_PATH[0]:
            lines.append(r"\midrule")
        with_bn = "batchnorm" if strategy == "none" else f"batchnorm_{strategy}"
        cells = [cell(strategy, a) for a in ("gcn", "gat")] + [cell(with_bn, a) for a in ARCHS]
        lines.append(f"{label} & {' & '.join(cells)} \\\\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def interpolation_tex(runs: list[dict]) -> str:
    deep = [r for r in runs if int(r["depth"]) >= MIN_DEPTH and math.isfinite(r["train"])]
    in_regime = {
        "Vanishing": lambda g0: g0 < -THRESHOLD,
        "Balanced": lambda g0: abs(g0) <= THRESHOLD,
        "Exploding": lambda g0: g0 > THRESHOLD,
        "Non-finite": lambda g0: not math.isfinite(g0),
    }
    lines = [r"\begin{tabular}{lrrr}", r"\toprule", r"Regime & All runs & Without BN & With BN \\", r"\midrule"]
    for regime, contains in in_regime.items():
        selected = [r for r in deep if contains(r["g0"])]
        with_bn = [r for r in selected if r["strategy"].startswith("batchnorm")]
        without_bn = [r for r in selected if not r["strategy"].startswith("batchnorm")]
        cells = []
        for part in (selected, without_bn, with_bn):
            k, n = sum(r["train"] >= INTERPOLATES for r in part), len(part)
            cells.append(f"{100 * k / n:.0f}\\% ({k}/{n})" if n else "--")
        lines.append(f"{regime} & {' & '.join(cells)} \\\\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def as_table(name: str, tabular: str) -> str:
    caption, label = CAPTIONS[name]
    head = "\\begin{table}[ht]\n\\centering\n\\small\n"
    return f"% Needs booktabs.\n{head}\\caption{{{caption}}}\n\\label{{{label}}}\n{tabular}\\end{{table}}\n"


def main() -> None:
    with open(FOLDER / "fig5_runs.csv", newline="") as f:
        runs = [row | {"g0": float(row["g0"]), "train": float(row["train"])} for row in csv.DictReader(f)]
    rows = regimes(runs)
    with open(FOLDER / "gradient_regimes.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tables = {
        "gradient_regimes": regimes_tex(rows),
        "gradient_regimes_strategies": strategies_tex(runs),
        "gradient_regimes_interpolation": interpolation_tex(runs),
    }
    for name, tabular in tables.items():
        (FOLDER / f"{name}.tex").write_text(as_table(name, tabular))


if __name__ == "__main__":
    main()
