"""
Tables that relate the representation-collapse metrics and the gradient ratio g0 to training performance.

(a) Spearman correlation between a final-epoch metric and the final training score, computed over all
runs (strategies, depths, seeds) of a group and summarized by the median over groups. A group is a
dataset x architecture, and x dropout when the dropout 0.5 runs are included. The 95% intervals are
percentiles of a bootstrap that resamples dataset x architecture clusters.
(b) AUC for predicting that a run interpolates (final training score >= 0.99) at depth >= 16, averaged
over dataset x architecture x depth strata, weighted by their number of runs. Always computed on the
three main datasets at dropout 0.

Runs in which a metric or the training loss is not finite count as diverged and are left out of (a).
In (b), only runs with a non-finite predictor or training score are left out. DE/|h|^2 is undefined
for runs whose embedding is exactly zero.

Training score on Peptides-func: `train_ap_eval` (`ap`: eval mode, full training set) or `train_acc`
(`acc`: train mode, averaged over the batches of the epoch). The dropout 0.5 runs on Peptides-func did
not log AP, so the `ap` tables with dropout do not have these groups.

Writes to plots/diagnostics/: diagnostics[_dropout]_{all,main}_{ap,acc}.tex, a CSV with all numbers and
a CSV with the runs, which is the cache. g0 is read from `plots/fig5/fig5_runs.csv`.

Usage:
    python scripts/table_diagnostics.py [--refresh]
"""

import argparse
import csv
import json
import logging
import math
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from graph_overparam.plots.utils import _dewrap_config, _gql

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

ENTITY, PROJECT = "gabrielruge-technical-university-of-denmark", "graph_overparam"
FOLDER = Path("plots/diagnostics")
G0_CSV = Path("plots/fig5/fig5_runs.csv")

# Sweeps per dataset and dropout. If a seed was run more than once, the newest finished run is used.
SWEEPS = {
    ("amazon_ratings", 0.0): "yb2xa3mn pw79rbap vdy86nbf 823xw7cj 2ke8n7p0",
    ("ogbn_arxiv", 0.0): "baf7nduv 3l6jx6gx jvpa8dbb kcl23f7f jcd3g8pa 7kzqwnvh",
    ("peptides_func", 0.0): "0mtzjbr3 pt6cor9v",
    ("chameleon", 0.0): "mxh1owxj ncad3b7u",
    ("chameleon_filtered", 0.0): "x4tmo1mi f3xeg25t mwta8l4y j7sbc19j",
    ("pubmed", 0.0): "45l929kk hefjrogo x8k78fdz rfh55mac",
    ("roman_empire", 0.0): "2ueuik93 q3x8zvgs ihhnp8fx a5h93mir",
    ("amazon_ratings", 0.5): "bg9mwumj m61ootpx",
    ("ogbn_arxiv", 0.5): "ve4ah9sr fm6or32v fiy5slgp",
    ("peptides_func", 0.5): "3ctravew ockt1fbt hvtmicup",
    ("chameleon", 0.5): "ci01o6bv",
    ("chameleon_filtered", 0.5): "ybyq0w8x",
    ("pubmed", 0.5): "9bi9v5ce",
    ("roman_empire", 0.5): "mt4iw1zm",
}
MAIN = ("amazon_ratings", "ogbn_arxiv", "peptides_func")
STRATEGIES = ("none", "residual", "unet", "dropedge", "afrc", "sbp", "graphcon")
IDENTITY_PATH = ("residual", "unet", "graphcon")
PEPTIDES_BATCHES = 85  # per epoch
INTERPOLATES, MIN_DEPTH, EARLY = 0.99, 16, 0.1
MIN_RUNS, BOOTSTRAP = 10, 10000

LOGGED = ["effective_rank", "zero_fraction", "dirichlet_energy", "feature_norm", "mad", "train_loss"]
METRICS = {
    "effective_rank": "Effective rank",
    "zero_fraction": "Zero fraction",
    "dirichlet_energy": "Dirichlet energy",
    "de_normalized": r"DE$/\lVert h\rVert^2$",
    "feature_norm": "Feature norm",
    "mad": "MAD",
}
SUBSETS = {
    "all models": lambda s: True,
    "without BN": lambda s: not has_bn(s),
    "with BN": lambda s: has_bn(s),
    "BN + identity path": lambda s: has_bn(s) and has_identity_path(s),
}
KEYS = ["run_id", "sweep", "dataset", "arch", "strategy", "dropout", "depth", "seed"]
FIELDS = [*KEYS, "train_acc", "train_ap", "early_acc", "early_ap", *LOGGED]

RUNS_QUERY = """
query Runs($entity: String!, $project: String!, $cursor: String, $filters: JSONString, $keys: [String!]) {
  project(name: $project, entityName: $entity) {
    runs(first: 100, after: $cursor, filters: $filters) {
      edges { node { name state createdAt historyLineCount config summaryMetrics(keys: $keys) } }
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


def has_bn(strategy: str) -> bool:
    return strategy.startswith("batchnorm")


def has_identity_path(strategy: str) -> bool:
    return strategy.split("_")[-1] in IDENTITY_PATH


def query(text: str, **variables) -> dict:
    for attempt in range(4):
        try:
            return _gql(text, {"entity": ENTITY, "project": PROJECT, **variables})["project"]
        except OSError:  # includes HTTP errors and timeouts
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def fetch_sweep(sweep: str) -> list[dict]:
    runs, cursor = [], None
    # Not filtered by state here: the server's filter misses finished runs whose summary got stuck.
    filters = json.dumps({"sweep": sweep})
    while True:
        page = query(RUNS_QUERY, cursor=cursor, filters=filters, keys=["epoch", "train_acc", "train_ap_eval", *LOGGED])[
            "runs"
        ]
        for node in (edge["node"] for edge in page["edges"] if edge["node"]["state"] == "finished"):
            config, summary = _dewrap_config(json.loads(node["config"])), json.loads(node["summaryMetrics"])
            network, strategy = config["model"]["network"], config["strategy@model.network.strategy"]
            if strategy.removeprefix("batchnorm_") not in (*STRATEGIES, "batchnorm"):
                continue
            run = {
                "run_id": node["name"], "sweep": sweep, "dataset": config["task_name"], "arch": network["conv_type"],
                "strategy": strategy, "dropout": float(network["dropout"]), "depth": network["num_layers"],
                "seed": config["seed"], "created": node["createdAt"], "steps": node["historyLineCount"],
                "epochs": config["trainer"]["max_epochs"], "summary_epoch": summary["epoch"],
                "train_acc": float(summary["train_acc"]), "train_ap": float(summary.get("train_ap_eval", math.nan)),
                "early_acc": math.nan, "early_ap": math.nan,
            }  # fmt: skip
            runs.append(run | {key: float(summary[key]) for key in LOGGED})
        if not page["pageInfo"]["hasNextPage"]:
            return runs
        cursor = page["pageInfo"]["endCursor"]


def history(run: dict, key: str, epoch: int, **window) -> float:
    """The value logged in an epoch, averaged over batches if there are several (Peptides-func `train_acc`)."""
    specs = [json.dumps({"keys": ["epoch", key], "samples": 10000, **window})]
    rows = query(HISTORY_QUERY, run=run["run_id"], specs=specs)["run"]["sampledHistory"][0]
    values = [float(row[key]) for row in rows if row["epoch"] == epoch]
    expected = PEPTIDES_BATCHES if run["dataset"] == "peptides_func" and key == "train_acc" else 1
    if len(values) != expected:
        logger.warning(
            "%s: %d instead of %d values of %s in epoch %d", run["run_id"], len(values), expected, key, epoch
        )
    return float(np.mean(values)) if values else math.nan


def complete(run: dict) -> dict:
    """Add what the summary does not have: epoch means, scores at 10% of training, and stuck summaries."""
    peptides, last = run["dataset"] == "peptides_func", run["epochs"] - 1
    if run["summary_epoch"] != run["epochs"]:
        # The summary of a few runs stopped updating during training.
        logger.info("%s: summary stuck at epoch %s, using history", run["run_id"], run["summary_epoch"])
        for key in LOGGED:
            window = {"minStep": run["steps"] - 400} if peptides else {}
            specs = [json.dumps({"keys": ["epoch", key], "samples": 10000, **window})]
            rows = query(HISTORY_QUERY, run=run["run_id"], specs=specs)["run"]["sampledHistory"][0]
            values = [float(row[key]) for row in rows if row["epoch"] == last]
            run[key] = values[-1] if values else math.nan
        run["train_acc"] = history(run, "train_acc", last)
        if peptides:
            run["train_ap"] = history(run, "train_ap_eval", last)
    elif peptides:
        run["train_acc"] = history(run, "train_acc", last, minStep=run["steps"] - 400)
    if run["dataset"] in MAIN and run["dropout"] == 0 and run["depth"] >= MIN_DEPTH:
        early, window = round(EARLY * run["epochs"]) - 1, {"maxStep": round(1.5 * EARLY * run["steps"])}
        run["early_acc"] = history(run, "train_acc", early, **window)
        if peptides:
            run["early_ap"] = history(run, "train_ap_eval", early, **window)
    return run


def fetch_runs() -> list[dict]:
    with ThreadPoolExecutor(16) as pool:
        fetched = [run for runs in pool.map(fetch_sweep, " ".join(SWEEPS.values()).split()) for run in runs]
        newest = {}
        for run in sorted(fetched, key=lambda r: r["created"]):
            newest[tuple(run[k] for k in KEYS[2:])] = run
        logger.info("%d runs, fetching histories", len(newest))
        runs = list(pool.map(complete, [newest[key] for key in sorted(newest)]))
    # A run marked as finished can still have stopped early.
    logger.info("left out as incomplete: %s", [run["run_id"] for run in runs if math.isnan(run["train_acc"])])
    return [run for run in runs if not math.isnan(run["train_acc"])]


def read_runs(path: Path) -> list[dict]:
    with open(G0_CSV, newline="") as f:
        g0 = {row["run_id"]: float(row["g0"]) for row in csv.DictReader(f)}
    with open(path, newline="") as f:
        runs = list(csv.DictReader(f))
    for run in runs:
        for key in FIELDS[len(KEYS) :] + ["dropout"]:
            run[key] = float(run[key])
        run["depth"], run["g0"] = int(run["depth"]), g0.get(run["run_id"], math.nan)
        run["de_normalized"] = run["dirichlet_energy"] / run["feature_norm"] ** 2 if run["feature_norm"] else math.nan
        run["family"] = has_bn(run["strategy"]) + has_identity_path(run["strategy"])
        run["balance"] = -abs(run["g0"])
        run["diverged"] = not all(math.isfinite(run[key]) for key in LOGGED)
    main = {run["run_id"] for run in runs if run["dataset"] in MAIN and run["dropout"] == 0}
    assert main == set(g0), f"{G0_CSV} has other runs than the main datasets at dropout 0"
    return runs


def score(run: dict, metric: str, when: str = "train") -> float:
    return run[f"{when}_ap" if metric == "ap" and run["dataset"] == "peptides_func" else f"{when}_acc"]


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    x, y = rankdata(x), rankdata(y)
    return float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else math.nan


def correlations(runs: list[dict], metric: str, key: str, subset: str) -> dict:
    """(dataset, arch, dropout) -> Spearman correlation, for groups where it is defined."""
    groups = defaultdict(list)
    for run in runs:
        pair = (run[key], score(run, metric))
        if not run["diverged"] and SUBSETS[subset](run["strategy"]) and all(map(math.isfinite, pair)):
            groups[run["dataset"], run["arch"], run["dropout"]].append(pair)
    rho = {group: spearman(*np.array(pairs).T) for group, pairs in groups.items() if len(pairs) >= MIN_RUNS}
    return {group: value for group, value in rho.items() if math.isfinite(value)}


def median_interval(rho: dict) -> tuple[float, float, float]:
    clusters = defaultdict(list)
    for (dataset, arch, _), value in rho.items():
        clusters[dataset, arch].append(value)
    clusters, rng = list(clusters.values()), np.random.default_rng(0)
    samples = [
        np.median(np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))]))
        for _ in range(BOOTSTRAP)
    ]
    return float(np.median(list(rho.values()))), *map(float, np.quantile(samples, [0.025, 0.975]))


def auc(x: np.ndarray, positive: np.ndarray) -> float:
    n1, n0 = positive.sum(), (~positive).sum()
    return float((rankdata(x)[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else math.nan


def stratified_auc(
    runs: list[dict], metric: str, predictor, subset: str = "all models", datasets: tuple = MAIN
) -> tuple[float, int, int]:
    strata = defaultdict(list)
    for run in runs:
        if run["dataset"] in datasets and run["dropout"] == 0 and run["depth"] >= MIN_DEPTH:
            pair = (predictor(run), score(run, metric))
            if SUBSETS[subset](run["strategy"]) and all(map(math.isfinite, pair)):
                strata[run["dataset"], run["arch"], run["depth"]].append(pair)
    values = []
    for pairs in strata.values():
        x, final = np.array(pairs).T
        values.append((auc(x, final >= INTERPOLATES), len(pairs)))
    values = [(a, n) for a, n in values if math.isfinite(a)]
    total = sum(n for _, n in values)
    return sum(a * n for a, n in values) / total, len(values), total


def signed(x: float) -> str:
    text = f"{x:+.2f}"
    return "+0.00" if text == "-0.00" else text


def table(runs: list[dict], metric: str, main_only: bool, dropout: bool, name: str) -> tuple[str, list[dict]]:
    used = [r for r in runs if (r["dataset"] in MAIN or not main_only) and (dropout or r["dropout"] == 0)]
    rows, lines, counts, fewer = [], [], set(), {}
    for key, label in METRICS.items():
        cells = []
        for subset in SUBSETS:
            if key == "zero_fraction" and subset in ("with BN", "BN + identity path"):
                cells.append("--")
                continue
            rho = correlations(used, metric, key, subset)
            median, low, high = median_interval(rho)
            if subset == "all models":
                counts.add(len(rho))
            fewer.setdefault(subset, set()).add(len(rho))
            rows.append(
                {"table": name, "part": "a", "row": key, "column": subset, "value": median, "low": low, "high": high,
                 "groups": len(rho), "runs": ""}
            )  # fmt: skip
            cells.append(f"${signed(median)}$ [${signed(low)},{signed(high)}$]")
        lines.append(f"    {label:<23} & " + " & ".join(cells) + r" \\")
    predictors = [
        (r"Family label: number of \{BN, identity path\} (0/1/2)", lambda r: r["family"], "all models"),
        ("Effective rank, final epoch", lambda r: r["effective_rank"], "all models"),
        (r"\quad within BN + identity path", lambda r: r["effective_rank"], "BN + identity path"),
        (r"$-|g_0|$ (gradient ratio at init.)", lambda r: r["balance"], "all models"),
        (r"\quad within BN + identity path", lambda r: r["balance"], "BN + identity path"),
        (r"\emph{Reference:} training accuracy at 10\% of the budget", lambda r: score(r, metric, "early"), "all models"),
    ]  # fmt: skip
    lines_b = []
    for i, (label, predictor, subset) in enumerate(predictors):
        value, strata, n = stratified_auc(runs, metric, predictor, subset)
        rows.append(
            {"table": name, "part": "b", "row": ["family", "effective_rank", "effective_rank", "g0", "g0", "early"][i],
             "column": subset, "value": value, "low": "", "high": "", "groups": strata, "runs": n}
        )  # fmt: skip
        lines_b += [r"    \midrule"] * (i == 5) + [f"    {label:<51} & {value:.2f} " + r"\\"]
    groups = len({(r["dataset"], r["arch"], r["dropout"]) for r in used if math.isfinite(score(r, metric))})
    assert max(counts) == groups
    assert all(len(sizes) == 1 for sizes in fewer.values())
    fewer = [f"{sizes.pop()} for {subset}" for subset, sizes in fewer.items() if sizes != {groups}]
    fewer = f" Groups in which the correlation is undefined are left out ({', '.join(fewer)})." if fewer else ""
    unit = r"(dataset $\times$ architecture $\times$ dropout)" if dropout else r"(dataset $\times$ architecture)"
    scope = "the three main datasets" if main_only else "all seven datasets"
    scope += r", $p\in\{0,0.5\}$" if dropout else ", $p=0$"
    if metric == "ap":
        measure = " On Peptides-func, training accuracy is average precision."
        if dropout:
            measure += " Its $p=0.5$ runs did not log it and are left out."
    else:
        measure = " On Peptides-func, training accuracy is per label."
    tex = rf"""\begin{{table}}[h]
  \centering\small
  \caption{{\textbf{{Diagnostics of interpolation.}} (a) Median Spearman $\rho$ between final-epoch metric and final training accuracy within {unit} groups ($n={groups}$; {scope}), pooled over interventions, depths and seeds, 95\% cluster-bootstrap CIs (clusters: dataset $\times$ architecture).{fewer} Diverged runs excluded. Identity path: Residual, Mirrored or GraphCON. Zero fraction is $\approx0$ by construction with BN. (b) AUC for predicting that a run interpolates (final training accuracy $\geq0.99$), main datasets, $p=0$, depth $\geq16$, averaged over dataset $\times$ architecture $\times$ depth strata (weighted by size). The $g_0$ rows exclude runs with non-finite gradients.{measure}}}
  \label{{tab:app-{name.replace("_", "-")}}}
  \begin{{tabular}}{{lcccc}}
    \multicolumn{{5}}{{l}}{{\emph{{(a) Correlation with training accuracy}}}}\\
    \toprule
    metric & all models & without BN & with BN & BN + identity path \\
    \midrule
{chr(10).join(lines)}
    \bottomrule
  \end{{tabular}}

  \vspace{{1.2em}}

  \begin{{tabular}}{{lc}}
    \multicolumn{{2}}{{l}}{{\emph{{(b) Predicting interpolation (AUC)}}}}\\
    \toprule
    predictor & AUC \\
    \midrule
{chr(10).join(lines_b)}
    \bottomrule
  \end{{tabular}}
\end{{table}}
"""  # noqa: E501
    return tex, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="download the runs from W&B again")
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    cache = FOLDER / "diagnostics_runs.csv"
    if args.refresh or not cache.exists():
        runs = fetch_runs()
        with open(cache, "w", newline="") as f:
            writer = csv.DictWriter(f, FIELDS, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(runs)
    runs = read_runs(cache)
    names, jobs = [], []
    with ProcessPoolExecutor(4) as pool:
        for dropout in (False, True):
            for main_only in (False, True):
                for metric in ("ap", "acc"):
                    names.append(f"diagnostics{'_dropout' * dropout}_{'main' if main_only else 'all'}_{metric}")
                    jobs.append(pool.submit(table, runs, metric, main_only, dropout, names[-1]))
    rows = []
    for name, job in zip(names, jobs):
        tex, table_rows = job.result()
        (FOLDER / f"{name}.tex").write_text(tex)
        rows += table_rows
    with open(FOLDER / "diagnostics_values.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
