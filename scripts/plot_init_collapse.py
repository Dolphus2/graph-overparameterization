"""
Figure and table of rank collapse at initialization, from the CSVs written by `init_collapse.py`.

A run is collapsed if its effective rank is <= 3. Runs without a finite rank are left out of all
rates and averages, and counted separately. Results are per dataset, never pooled across datasets.

If some runs of a dataset were not trained with He init (`labels_he_init` is false), its
interpolation labels do not belong to the measured models, and its results for interpolating runs
are left out.

Usage:
    python scripts/plot_init_collapse.py --mode eval \
        --inputs init_collapse_amazon_ratings.csv init_collapse_ogbn_arxiv.csv init_collapse_peptides_func.csv
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

THRESHOLD = 3.0
DATASETS = {"amazon_ratings": "Amazon-ratings", "ogbn_arxiv": "ogbn-arxiv", "peptides_func": "Peptides-func"}
IDENTITY_PATH = ("batchnorm_residual", "batchnorm_unet", "batchnorm_graphcon")
GROUPS = {"No BN": "#0072B2", "BN": "#D55E00", "BN + identity path": "#009E73"}
RATE_LINES = {"All runs": ("#333333", "o", "-"), "Interpolating runs": ("#CC79A7", "s", "--")}
TABLE_ROWS = {
    "collapse_rate": "Collapse rate",
    "collapse_rate_interpolating": "Collapse rate, interpolating runs",
    "mean_effective_rank": "Mean effective rank",
}


def group(strategy: str) -> str:
    if strategy in IDENTITY_PATH:
        return "BN + identity path"
    return "BN" if strategy.startswith("batchnorm") else "No BN"


def stale_datasets(runs: list[dict]) -> set[str]:
    return {run["dataset"] for run in runs if run["stale"]}


def load(paths: list[Path], mode: str) -> list[dict]:
    runs = []
    for path in paths:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                rank = float(row[f"effective_rank_{mode}"])
                runs.append(
                    {
                        "run_id": row["run_id"],
                        "dataset": row["dataset"],
                        "depth": int(row["num_layers"]),
                        "group": group(row["strategy"]),
                        "interpolates": row["interpolates"] == "1",
                        "stale": row["labels_he_init"] != "true",
                        "rank": rank,
                        "finite": row[f"status_{mode}"] == "ok" and math.isfinite(rank),
                    }
                )
    assert len({run["run_id"] for run in runs}) == len(runs), "The inputs contain duplicate runs."
    unknown = {run["dataset"] for run in runs} - set(DATASETS)
    assert not unknown, f"Unknown datasets: {unknown}"
    for dataset in stale_datasets(runs):
        num_stale = sum(run["stale"] for run in runs if run["dataset"] == dataset)
        print(f"WARNING: {dataset}: {num_stale} runs were not trained with He init. No results for interpolating runs.")
        for run in runs:
            if run["dataset"] == dataset:
                run["interpolates"] = False
    return runs


def collapse_rate(runs: list[dict]) -> float:
    return float(np.mean([run["rank"] <= THRESHOLD for run in runs])) if runs else math.nan


def summarize(runs: list[dict]) -> dict:
    """Table entries for a set of runs of one dataset."""
    finite = [run for run in runs if run["finite"]]
    interpolating = [run for run in finite if run["interpolates"]]
    return {
        "collapse_rate": collapse_rate(finite),
        "collapse_rate_interpolating": collapse_rate(interpolating),
        "mean_effective_rank": float(np.mean([run["rank"] for run in finite])) if finite else math.nan,
        "num_runs": len(runs),
        "num_nonfinite": len(runs) - len(finite),
        "num_interpolating": len(interpolating),
        "num_interpolating_nonfinite": sum(run["interpolates"] and not run["finite"] for run in runs),
    }


def plot(runs: list[dict], datasets: list[str], mode: str, path: Path, center: str = "median") -> None:
    fig, axes = plt.subplots(2, len(datasets), figsize=(3.4 * len(datasets), 5.4), sharex=True, sharey="row")
    axes = axes.reshape(2, len(datasets))

    for col, dataset in enumerate(datasets):
        top, bottom = axes[:, col]
        selected = [run for run in runs if run["dataset"] == dataset]
        depths = sorted({run["depth"] for run in selected})
        finite = [run for run in selected if run["finite"]]

        for label, (color, marker, linestyle) in RATE_LINES.items():
            line = finite if label == "All runs" else [run for run in finite if run["interpolates"]]
            points = [(d, [run for run in line if run["depth"] == d]) for d in depths]
            points = [(d, at_depth) for d, at_depth in points if at_depth]
            top.plot(
                [d for d, _ in points],
                [collapse_rate(at_depth) for _, at_depth in points],
                color=color, marker=marker, linestyle=linestyle, markersize=4, label=label,
            )  # fmt: skip
        # Number of interpolating runs behind each point, in a strip above the data.
        for depth in depths:
            count = sum(run["interpolates"] and run["depth"] == depth for run in finite)
            top.text(
                depth,
                1.07,
                "n/a" if dataset in stale_datasets(runs) else str(count),
                ha="center",
                va="bottom",
                fontsize=7,
                color="#CC79A7",
            )
        top.set_title(DATASETS[dataset])
        top.set_ylim(-0.04, 1.18)
        top.set_yticks([0, 0.25, 0.5, 0.75, 1])

        for name, color in GROUPS.items():
            points = [(d, [r["rank"] for r in finite if r["depth"] == d and r["group"] == name]) for d in depths]
            points = [(d, ranks) for d, ranks in points if ranks]
            if not points:
                continue
            xs = [d for d, _ in points]
            q25, q75 = np.array([np.percentile(ranks, [25, 75]) for _, ranks in points]).T
            line = [getattr(np, center)(ranks) for _, ranks in points]
            bottom.plot(xs, line, color=color, marker="o", markersize=4, label=name)
            bottom.fill_between(xs, q25, q75, color=color, alpha=0.18, linewidth=0)
        bottom.axhline(THRESHOLD, color="black", linestyle=":", linewidth=1)
        bottom.set_yscale("log")
        bottom.set_xscale("log", base=2)
        bottom.xaxis.set_major_locator(FixedLocator(depths))
        bottom.xaxis.set_minor_locator(NullLocator())
        bottom.xaxis.set_major_formatter(ScalarFormatter())
        bottom.set_xlabel("Depth (layers)")
        for ax in (top, bottom):
            ax.grid(alpha=0.3)

    axes[0, 0].set_ylabel(f"Collapse rate at init\n(effective rank ≤ {THRESHOLD:g})")
    axes[1, 0].set_ylabel(f"Effective rank at init ({mode} mode)\n{center}, 25–75%")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    # Collect by label, since a dataset may lack a line (e.g. no interpolating runs).
    by_label = {h.get_label(): h for ax in axes.flat for h in ax.get_lines() if not h.get_label().startswith("_")}
    handles = [by_label[label] for label in (*RATE_LINES, *GROUPS) if label in by_label]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.text(0.995, 0.995, "Pink numbers: interpolating runs per depth", ha="right", va="top", fontsize=6)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def write_tables(runs: list[dict], datasets: list[str], mode: str, stem: Path) -> None:
    depths = sorted({run["depth"] for run in runs})
    summaries = {
        (depth, dataset): summarize(
            [run for run in runs if run["dataset"] == dataset and depth in ("all", run["depth"])]
        )
        for depth in ("all", *depths)
        for dataset in datasets
    }

    with open(stem.with_suffix(".csv"), "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["depth", "quantity", *datasets])
        for depth in ("all", *depths):
            for quantity in summaries["all", datasets[0]]:
                writer.writerow([depth, quantity, *(summaries[depth, dataset][quantity] for dataset in datasets)])

    def cell(quantity: str, value: float) -> str:
        if math.isnan(value):
            return "--"
        return f"{value:.1f}" if quantity == "mean_effective_rank" else f"{100 * value:.1f}\\%"

    lines = [
        f"% Rank collapse at initialization, {mode} mode. Collapsed: effective rank <= {THRESHOLD:g}.",
        "\\begin{tabular}{l" + "r" * len(datasets) + "}",
        "\\toprule",
        " & ".join(["", *(DATASETS[dataset] for dataset in datasets)]) + " \\\\",
        "\\midrule",
        *(
            " & ".join([label, *(cell(quantity, summaries["all", d][quantity]) for d in datasets)]) + " \\\\"
            for quantity, label in TABLE_ROWS.items()
        ),
        "\\bottomrule",
        "\\end{tabular}",
    ]
    stem.with_suffix(".tex").write_text("\n".join(lines) + "\n")

    # Collapse rate and mean effective rank per depth, with the pooled values in the last row.
    n = len(datasets)
    names = [DATASETS[dataset] for dataset in datasets]
    rows = [
        " & ".join(
            ["All" if depth == "all" else str(depth)]
            + [cell(q, summaries[depth, d][q]) for q in ("collapse_rate", "mean_effective_rank") for d in datasets]
        )
        + " \\\\"
        for depth in (*depths, "all")
    ]
    lines = [
        "% Requires \\usepackage{booktabs}.",
        "\\begin{table}[t]",
        "\\centering",
        (
            f"\\caption{{Rank collapse at initialization by depth ({mode} mode). A run is collapsed if its effective rank "
            f"is at most {THRESHOLD:g}. Non-finite runs are excluded.}}"
        ),
        f"\\label{{tab:init-collapse-{mode}-by-depth}}",
        "\\begin{tabular}{l" + "r" * (2 * n) + "}",
        "\\toprule",
        f" & \\multicolumn{{{n}}}{{c}}{{Collapse rate}} & \\multicolumn{{{n}}}{{c}}{{Mean effective rank}} \\\\",
        f"\\cmidrule(lr){{2-{n + 1}}} \\cmidrule(lr){{{n + 2}-{2 * n + 1}}}",
        " & ".join(["Depth", *names, *names]) + " \\\\",
        "\\midrule",
        *rows[:-1],
        "\\midrule",
        rows[-1],
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    stem.with_name(f"{stem.name}_by_depth.tex").write_text("\n".join(lines) + "\n")

    print(f"Non-finite runs, {mode} mode (left out of rates and averages; non-finite/total):")
    for dataset in datasets:
        counts = [(depth, summaries[depth, dataset]) for depth in (*depths, "all")]
        print(f"  {dataset}: " + ", ".join(f"L={d}: {s['num_nonfinite']}/{s['num_runs']}" for d, s in counts))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", nargs="+", required=True, type=Path)
    parser.add_argument("--mode", choices=("eval", "train"), default="eval")
    parser.add_argument("--center", choices=("median", "mean"), default="median", help="line in the bottom row")
    parser.add_argument("--output-dir", default=Path("plots/init_collapse"), type=Path)
    args = parser.parse_args()

    runs = load(args.inputs, args.mode)
    datasets = [dataset for dataset in DATASETS if any(run["dataset"] == dataset for run in runs)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_mean" if args.center == "mean" else ""
    plot(runs, datasets, args.mode, args.output_dir / f"init_collapse_{args.mode}{suffix}.pdf", args.center)
    write_tables(runs, datasets, args.mode, args.output_dir / f"init_collapse_table_{args.mode}")
    print(f"Saved figure and tables to {args.output_dir}")


if __name__ == "__main__":
    main()
