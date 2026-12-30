"""
Variants of the main figures and tables in which the training accuracy of the DropEdge strategies is
measured in eval mode, i.e. on the full graph (`train_acc_eval`), instead of in train mode with half
of the edges dropped (`train_acc`). This concerns the DropEdge runs on Amazon-ratings and ogbn-arxiv
(sweeps `823xw7cj` and `jcd3g8pa`, dropout 0). On Peptides-func, the training AP is already an
eval-mode metric. All other strategies keep `train_acc`: most of their runs did not log the other.

Reads the caches of `plot_depth.py` and `plot_rank_recovery.py` and the CSVs of `init_collapse.py`,
and writes everything to `plots/dropedge/`. `dropedge_train_vs_eval.csv` lists both accuracies.

Usage:
    python scripts/plot_dropedge_eval.py [--refresh]
"""

import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import plot_depth
import plot_interpolation
import plot_rank_recovery
import table_gradient_regimes

from graph_overparam.plots.utils import _gql

FOLDER = Path("plots/dropedge")
DEPTH_CSV, FIG5 = Path("plots/depth/depth_focus_p0.csv"), Path("plots/fig5")
SWEEPS = {d: s["dropedge"][0] for d, s in plot_depth.SWEEPS.items() if d != "peptides_func"}


def read(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fetch_eval(sweep: str) -> dict[str, float]:
    """Final `train_acc_eval` per finished run of a sweep."""
    values, cursor = {}, None
    while True:
        filters = json.dumps({"sweep": sweep})
        variables = {"entity": plot_depth.ENTITY, "project": plot_depth.PROJECT, "cursor": cursor, "filters": filters}
        page = _gql(plot_depth.RUNS_QUERY, variables)["project"]["runs"]
        for node in (edge["node"] for edge in page["edges"]):
            if node["state"] == "finished":
                summary, config = json.loads(node["summaryMetrics"]), json.loads(node["config"])
                assert summary["epoch"] == config["trainer"]["value"]["max_epochs"], f"{node['name']}: old summary"
                values[node["name"]] = float(summary["train_acc_eval"])
        if not page["pageInfo"]["hasNextPage"]:
            return values
        cursor = page["pageInfo"]["endCursor"]


def compare(runs: list[dict], accuracy: dict[str, float]) -> list[dict]:
    cells = defaultdict(list)
    for run in runs:
        if run["run_id"] in accuracy:
            key = (run["dataset"], run["arch"], run["strategy"], int(run["depth"]))
            cells[key].append((float(run["train"]), accuracy[run["run_id"]]))
    rows = []
    for (dataset, arch, strategy, depth), pairs in sorted(cells.items()):
        train, evaluated = np.mean(pairs, axis=0)
        rows.append(
            {
                "dataset": dataset, "arch": arch, "strategy": strategy, "depth": depth, "seeds": len(pairs),
                "train_acc": f"{train:.4f}", "train_acc_eval": f"{evaluated:.4f}",
            }
        )  # fmt: skip
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="download the eval-mode accuracies again")
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)

    cache = FOLDER / "dropedge_runs.csv"
    if args.refresh or not cache.exists():
        with ThreadPoolExecutor(2) as pool:
            merged = {k: v for part in pool.map(fetch_eval, SWEEPS.values()) for k, v in part.items()}
        write(cache, [{"run_id": k, "train_acc_eval": v} for k, v in sorted(merged.items())])
    accuracy = {row["run_id"]: float(row["train_acc_eval"]) for row in read(cache)}

    runs = read(DEPTH_CSV)
    expected = {r["run_id"] for r in runs if r["strategy"].endswith("dropedge") and r["dataset"] in SWEEPS}
    assert expected == set(accuracy), "The DropEdge runs in the depth figures are not those of the rerun sweeps."
    write(FOLDER / "dropedge_train_vs_eval.csv", compare(runs, accuracy))

    for run in runs:
        run["train"] = accuracy.get(run["run_id"], run["train"])
    write(FOLDER / "depth_focus_p0.csv", runs)
    cells = plot_depth.read_cells(FOLDER / "depth_focus_p0.csv")
    plot_depth.plot(cells, "train", FOLDER / "depth_train_acc_focus_p0")
    plot_depth.plot(cells, "test", FOLDER / "depth_test_acc_final_focus_p0")

    plot_interpolation.FOLDER = FOLDER
    means = plot_interpolation.mean_scores(cells)
    plot_interpolation.plot_frontier(means)
    plot_interpolation.plot_thresholds(means)

    rank_runs, curves = plot_rank_recovery.load(FIG5 / "fig5_runs.csv", FIG5 / "fig5_rank_curves.npz")
    for run in rank_runs:
        run["train"] = accuracy.get(run["run_id"], run["train"])
    plot_rank_recovery.plot(rank_runs, curves, FOLDER / "fig5_all_runs_bn_identity_km")
    name = "gradient_regimes_interpolation"
    table = table_gradient_regimes.interpolation_tex(rank_runs)
    (FOLDER / f"{name}.tex").write_text(table_gradient_regimes.as_table(name, table))

    # Init collapse uses the training accuracy only to decide which runs interpolate. Its CSVs list the
    # original DropEdge runs, so the reruns are matched by configuration and seed, which fully determine
    # the untrained model.
    keys = ("dataset", "arch", "strategy", "depth", "seed")
    by_config = {tuple(run[k] for k in keys): accuracy[run["run_id"]] for run in runs if run["run_id"] in accuracy}
    inputs = []
    for dataset in plot_depth.DATASETS:
        rows, relabeled = read(Path(f"init_collapse_{dataset}.csv")), 0
        for row in rows:
            key = tuple(row[k] for k in ("dataset", "conv_type", "strategy", "num_layers", "seed"))
            if key in by_config:
                row["train_acc"] = by_config[key]
                row["interpolates"] = int(row["train_acc"] >= plot_depth.INTERPOLATES)
                relabeled += 1
        if dataset in SWEEPS:
            assert relabeled == sum(row["strategy"].endswith("dropedge") for row in rows), dataset
        inputs.append(FOLDER / f"init_collapse_{dataset}.csv")
        write(inputs[-1], rows)
    script = Path(__file__).with_name("plot_init_collapse.py")
    for mode in ("eval", "train"):
        command = [sys.executable, script, "--mode", mode, "--output-dir", FOLDER, "--inputs", *inputs]
        if mode == "eval":
            command += ["--center", "mean"]
        subprocess.run([str(part) for part in command], check=True, stdout=subprocess.DEVNULL)
    # Keep the file name of the figure, whose bottom row now shows means.
    (FOLDER / "init_collapse_eval_mean.pdf").replace(FOLDER / "init_collapse_eval.pdf")


if __name__ == "__main__":
    main()
