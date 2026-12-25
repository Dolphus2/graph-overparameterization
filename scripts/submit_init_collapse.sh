#!/bin/bash
# Submit one init-collapse job per dataset: the checks, then the full run.
# Run from the repo root. Resubmitting skips the rows that are already in the output CSV.
# --rank-tol 0.02: ogbn-arxiv GCN at depth 8 was 1.4% off the logged rank on CPU.
set -e
for dataset in amazon_ratings ogbn_arxiv peptides_func; do
	gpu=gpuv100
	if [ "$dataset" = ogbn_arxiv ]; then gpu=gpua100; fi
	invoke submit --gpu=$gpu --jobname="init_$dataset" --command="python scripts/check_init_collapse.py --dataset $dataset --rank-tol 0.02 && python scripts/init_collapse.py --dataset $dataset --out init_collapse_$dataset.csv"
done
