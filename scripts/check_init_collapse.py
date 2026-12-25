"""
Compare the models rebuilt by `init_collapse.py` with the logged runs. A supplementary report: the
collapse metrics do not depend on it. Exits with status 1 if a `rank` check fails (FAIL), since that
suggests that the weights differ from the logged run. Other deviations are only reported (WARN).

* rank:  without BN, the eval-mode rank must match the one logged after epoch 1 (the warm-up
         learning rate is 0 at the first step, so the weights are still the initial ones).
* grad:  the gradient norms of the first and last conv layer on the first training batch must
         match the ones logged at step 0. The only check on Peptides-func, where an epoch has
         many steps.
* bn:    in eval mode, untrained BN is close to the identity, so the rank must be close to that
         of the same model without BN.
* train: without BN and DropEdge, train and eval mode must agree.

Runs that were not trained with He init are skipped, since the models are always built with it.

Usage:
    python scripts/check_init_collapse.py --dataset amazon_ratings
"""

import argparse
import logging
import math
import sys
from pathlib import Path

import torch
from hydra.utils import instantiate
from init_collapse import (
    DATASETS,
    DEFAULT_RUNS,
    RewiringCache,
    autocast,
    build_model,
    compose_config,
    load_batches,
    measure,
    read_csv,
)

STRATEGIES = ("none", "residual", "batchnorm", "batchnorm_residual")


def relative_error(value: float, reference: float) -> float:
    return abs(value - reference) / abs(reference) if reference else math.inf


def layer_grad_norm(layer: torch.nn.Module) -> float:
    return math.sqrt(sum(p.grad.float().pow(2).sum().item() for p in layer.parameters() if p.grad is not None))


def step0_grad_norms(cfg, device: torch.device) -> tuple[float, float]:
    """
    Gradient norms of the first and last conv layer for the first training batch. The dataloader
    is iterated right after building the model, as in training, so that a shuffled loader draws
    the same first batch.
    """
    datamodule = instantiate(cfg.data)
    model = build_model(cfg, device)
    batch = next(iter(datamodule.train_dataloader())).to(device)
    model.train()
    with autocast(device):
        loss = model.training_step(batch, 0)["loss"]
    loss.backward()
    return layer_grad_norm(model.network.convs[0]), layer_grad_norm(model.network.convs[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--runs", default=DEFAULT_RUNS, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--convs", nargs="+", default=["gcn", "gat"])
    parser.add_argument("--depths", nargs="+", default=["8", "32"])
    parser.add_argument("--strategies", nargs="+", default=list(STRATEGIES))
    parser.add_argument("--seed", default="42")
    parser.add_argument("--rank-tol", type=float, default=0.01)
    parser.add_argument("--grad-tol", type=float, default=0.10)
    parser.add_argument("--bn-tol", type=float, default=0.05)
    parser.add_argument("--no-grad-check", action="store_true", help="skip the backward pass (memory)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    is_node_task = args.dataset != "peptides_func"

    rows = [
        row
        for row in read_csv(args.runs)[1]
        if row["dataset"] == args.dataset
        and row["seed"] == args.seed
        and row["conv_type"] in args.convs
        and row["num_layers"] in args.depths
        and row["strategy"] in args.strategies
    ]
    assert rows, "No matching runs."
    num_matching = len(rows)
    rows = [row for row in rows if row["he_init"] == "true"]
    if len(rows) < num_matching:
        print(f"Skipping {num_matching - len(rows)} of {num_matching} runs that were not trained with He init")
    if not rows:
        return
    rows.sort(key=lambda r: (r["conv_type"], int(r["num_layers"]), args.strategies.index(r["strategy"])))

    batches = load_batches(compose_config(rows[0]), device) if is_node_task else []
    rewiring = RewiringCache()
    eval_ranks: dict[tuple, float] = {}
    num_blocking = num_deviating = 0

    print(f"{args.dataset} on {device}, seed {args.seed}")
    for row in rows:
        cfg = compose_config(row)
        strategy = row["strategy"]
        has_bn = strategy.startswith("batchnorm")
        checks: dict[str, bool] = {}
        text = f"{row['conv_type']} L={row['num_layers']:>2} {strategy:<18}"

        if is_node_task:
            results = measure(build_model(cfg, device), batches, device, rewiring)
            rank_eval, rank_train = results["effective_rank_eval"], results["effective_rank_train"]
            logged = float(row["logged_erank_epoch0"])
            text += f" | rank eval {rank_eval:.2f} train {rank_train:.2f} logged {logged:.2f}"
            eval_ranks[row["conv_type"], row["num_layers"], strategy] = rank_eval
            if has_bn:
                plain = "none" if strategy == "batchnorm" else strategy.removeprefix("batchnorm_")
                reference = eval_ranks.get((row["conv_type"], row["num_layers"], plain))
                if reference is not None:
                    checks["bn"] = relative_error(rank_eval, reference) <= args.bn_tol
            else:
                checks["rank"] = relative_error(rank_eval, logged) <= args.rank_tol
                if strategy != "dropedge":
                    checks["train"] = relative_error(rank_train, rank_eval) <= 1e-3

        if not args.no_grad_check:
            for name, value in zip(("first", "last"), step0_grad_norms(cfg, device)):
                if row[f"logged_grad_{name}_step0"]:
                    target = float(row[f"logged_grad_{name}_step0"])
                    checks[f"grad_{name}"] = relative_error(value, target) <= args.grad_tol
                    text += f" | grad {name} {value:.4g} logged {target:.4g}"

        num_deviating += not all(checks.values())
        num_blocking += not checks.get("rank", True)
        print(
            text,
            "|",
            " ".join(f"{name}:{'ok' if ok else 'FAIL' if name == 'rank' else 'WARN'}" for name, ok in checks.items()),
            flush=True,
        )

    print(f"{len(rows) - num_deviating}/{len(rows)} configurations pass all checks, {num_blocking} blocking failures")
    sys.exit(1 if num_blocking else 0)


if __name__ == "__main__":
    main()
