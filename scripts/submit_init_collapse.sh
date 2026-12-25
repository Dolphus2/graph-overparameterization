#!/bin/bash
# Measure the collapse metrics at initialization and plot them, on the GPU of an interactive node.
# Then compare the rebuilt models with the logged runs (init_collapse_checks_<dataset>.txt). That
# comparison is supplementary: it never stops or changes the measurements.
#
# Usage, from anywhere:
#   scripts/submit_init_collapse.sh                  # all three datasets
#   scripts/submit_init_collapse.sh amazon_ratings   # only the given dataset(s)
#
# Rerun the same command after an interruption: finished rows are skipped.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi

python -c 'import sys, torch; sys.exit(not torch.cuda.is_available())' || {
	echo "No usable GPU (or no torch) in this shell." >&2
	exit 1
}

all=(amazon_ratings ogbn_arxiv peptides_func)
if [ $# -gt 0 ]; then datasets=("$@"); else datasets=("${all[@]}"); fi

failed=()
for dataset in "${datasets[@]}"; do
	echo "=== $dataset"
	python scripts/init_collapse.py --dataset "$dataset" --out "init_collapse_$dataset.csv" || failed+=("$dataset")
done

if [ ${#failed[@]} -eq 0 ]; then
	inputs=()
	for dataset in "${all[@]}"; do
		if [ -f "init_collapse_$dataset.csv" ]; then inputs+=("init_collapse_$dataset.csv"); fi
	done
	if [ ${#inputs[@]} -eq ${#all[@]} ]; then
		for mode in eval train; do
			python scripts/plot_init_collapse.py --mode $mode --inputs "${inputs[@]}" || failed+=("plot_$mode")
		done
	else
		echo "No plots yet: only have ${inputs[*]}"
	fi
fi

for dataset in "${datasets[@]}"; do
	echo "=== supplementary comparison with the logged runs: $dataset"
	# --rank-tol 0.02: ogbn-arxiv GCN at depth 8 was 1.4% off the logged rank on CPU.
	python scripts/check_init_collapse.py --dataset "$dataset" --rank-tol 0.02 2>&1 |
		tee "init_collapse_checks_$dataset.txt" || echo "NOTE: see init_collapse_checks_$dataset.txt"
done

if [ ${#failed[@]} -gt 0 ]; then
	echo "FAILED: ${failed[*]}. Rerun to continue where it stopped." >&2
	exit 1
fi
