"""
Part (b) of the diagnostics table (AUC for predicting interpolation) on all seven datasets instead of
the three main ones, at dropout 0 and depth >= 16. See `table_diagnostics.py` for the definitions.

Strata (dataset x architecture x depth) in which all runs or no runs interpolate have no AUC and are
left out. g0 and the accuracy at 10% of training of the four other datasets are cached in
plots/diagnostics/diagnostics_auc_extra.csv.

Usage (after `table_diagnostics.py`):
    python scripts/table_diagnostics_auc_all.py [--refresh]
"""

import argparse
import csv
import json
import math
from concurrent.futures import ThreadPoolExecutor

import table_diagnostics as td
from plot_rank_recovery import CONV_PARAMETERS

CACHE = td.FOLDER / "diagnostics_auc_extra.csv"
DATASETS = tuple(dict.fromkeys(dataset for dataset, _ in td.SWEEPS))
EARLY_EPOCH, EARLY_MAX_STEP = 199, 1500  # 2000 epochs, about 3 logged steps per epoch
PREDICTORS = [
    ("family", r"Family label: number of \{BN, identity path\} (0/1/2)", lambda r: r["family"], "all models"),
    ("effective_rank", "Effective rank, final epoch", lambda r: r["effective_rank"], "all models"),
    ("effective_rank", r"\quad within BN + identity path", lambda r: r["effective_rank"], "BN + identity path"),
    ("g0", r"$-|g_0|$ (gradient ratio at init.)", lambda r: r["balance"], "all models"),
    ("g0", r"\quad within BN + identity path", lambda r: r["balance"], "BN + identity path"),
    ("early", r"\emph{Reference:} training accuracy at 10\% of the budget", None, "all models"),
]


def fetch(run: dict) -> dict:
    """g0 as in `plot_rank_recovery.py`, and the training accuracy at 10% of training (node datasets only)."""
    specs = [{"keys": ["epoch", "train_acc"], "samples": 10000, "maxStep": EARLY_MAX_STEP}]
    for layer in (0, run["depth"] - 1):
        keys = [f"grad_2.0_norm/network.convs.{layer}.{name}" for name in CONV_PARAMETERS[run["arch"]]]
        specs.append({"keys": ["_step", *keys], "samples": 20, "maxStep": 12})
    data = td.query(td.HISTORY_QUERY, run=run["run_id"], specs=[json.dumps(spec) for spec in specs])
    scores, *gradients = data["run"]["sampledHistory"]
    first, last = (math.sqrt(sum(float(v) ** 2 for k, v in g[0].items() if k != "_step")) for g in gradients)
    usable = math.isfinite(first) and math.isfinite(last) and first > 0 and last > 0
    (early,) = [float(row["train_acc"]) for row in scores if row["epoch"] == EARLY_EPOCH]
    return {"run_id": run["run_id"], "g0": math.log10(first / last) if usable else math.nan, "early_acc": early}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="download g0 and the early accuracy again")
    args = parser.parse_args()
    runs = [r for r in td.read_runs(td.FOLDER / "diagnostics_runs.csv") if r["dropout"] == 0]
    runs = [r for r in runs if r["depth"] >= td.MIN_DEPTH]
    if args.refresh or not CACHE.exists():
        with ThreadPoolExecutor(16) as pool:
            rows = list(pool.map(fetch, [r for r in runs if r["dataset"] not in td.MAIN]))
        with open(CACHE, "w", newline="") as f:
            writer = csv.DictWriter(f, ["run_id", "g0", "early_acc"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with open(CACHE, newline="") as f:
        extra = {row.pop("run_id"): {k: float(v) for k, v in row.items()} for row in csv.DictReader(f)}
    for run in runs:
        if run["dataset"] not in td.MAIN:
            run |= extra[run["run_id"]]
            run["balance"] = -abs(run["g0"])

    rows, lines = [], []
    scopes = {"all": DATASETS, "main": td.MAIN} | {dataset: (dataset,) for dataset in DATASETS}
    for name, label, predictor, subset in PREDICTORS:
        cells = []
        for metric in ("ap", "acc"):
            x = predictor or (lambda r, metric=metric: td.score(r, metric, "early"))
            for scope, datasets in scopes.items():
                try:
                    value, strata, n = td.stratified_auc(runs, metric, x, subset, datasets)
                except ZeroDivisionError:  # no stratum with both outcomes
                    value, strata, n = math.nan, 0, 0
                rows.append(
                    {"scope": scope, "peptides_metric": metric, "predictor": name, "subset": subset, "auc": value,
                     "strata": strata, "runs": n}
                )  # fmt: skip
                if scope == "all":
                    cells.append(f"{value:.2f}")
        lines += [r"    \midrule"] * (name == "early") + [f"    {label} & " + " & ".join(cells) + r" \\"]
    with open(td.FOLDER / "diagnostics_auc_all_values.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    body = "\n".join(lines)
    (td.FOLDER / "diagnostics_auc_all.tex").write_text(rf"""\begin{{tabular}}{{lcc}}
    \multicolumn{{3}}{{l}}{{\emph{{(b) Predicting interpolation (AUC), all seven datasets, $p=0$}}}}\\
    \toprule
    predictor & Peptides-func: AP & Peptides-func: accuracy \\
    \midrule
{body}
    \bottomrule
\end{{tabular}}
""")


if __name__ == "__main__":
    main()
