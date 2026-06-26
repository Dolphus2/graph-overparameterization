"""
Back up a W&B project's runs to a local JSON file, so the plots can be regenerated
without hitting W&B (e.g. offline, or to freeze the data behind a figure).

Usage:
    python -m graph_overparam.plots.backup --project graph_overparam --output plots/cache.json
    # then, offline:
    python -m graph_overparam.plots.main_results --cache plots/cache.json
    python -m graph_overparam.plots.interpolation --cache plots/cache.json --dataset pubmed
"""

import argparse
import logging

from graph_overparam.plots.utils import save_to_disk

logging.basicConfig(level=logging.INFO)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entity", default=None, help="wandb entity (defaults to WANDB_ENTITY)")
    parser.add_argument("--project", default="graph_overparam")
    parser.add_argument("--output", default="plots/cache.json")
    parser.add_argument("--sweeps", nargs="*", default=None, help="restrict to these wandb sweep ids")
    parser.add_argument("--tags", nargs="*", default=None, help="restrict to runs with any of these tags")
    parser.add_argument(
        "--no-history",
        action="store_true",
        help="skip per-run history (faster; main_results works, interpolation does not)",
    )
    parser.add_argument("--history-samples", type=int, default=2000)
    args = parser.parse_args()

    save_to_disk(
        args.output,
        args.entity,
        args.project,
        sweeps=args.sweeps,
        tags=args.tags,
        with_history=not args.no_history,
        history_samples=args.history_samples,
    )


if __name__ == "__main__":
    main()
