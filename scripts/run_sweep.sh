#!/usr/bin/env bash
# Time-boxed W&B sweep runner for clusters with a hard wall-time limit.
#
# Runs a sweep one run at a time and stops *before* starting a run that would not finish
# within the wall-time budget, so no run is ever killed mid-training. Re-submitting the same
# command (same sweep id) resumes the sweep: a grid sweep only runs the configs not yet done.
#
# Usage:
#   scripts/run_sweep.sh <entity/project/sweep_id | sweep_id>
#
# Tunables (env vars):
#   WALL_LIMIT_SEC     total wall time for this job        (default 86400 = 24h)
#   SAFETY_MARGIN_SEC  stop this long before the limit     (default 1800  = 30 min)
#   RUN_SAFETY_FACTOR  over-estimate the next run by this   (default 2)
#   MIN_RUN_SEC        runs shorter than this mean the sweep is exhausted (default 15)
#
# On SLURM, chain jobs so the next one starts automatically when this one ends:
#   jid=$(sbatch --parsable job.sh <sweep_id>)
#   for _ in $(seq 1 9); do jid=$(sbatch --parsable --dependency=afterany:$jid job.sh <sweep_id>); done
# where job.sh sets WALL_LIMIT_SEC to match #SBATCH --time and calls this script.

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: $0 <sweep_id>" >&2
    exit 2
fi

SWEEP_ID="$1"
WALL_LIMIT_SEC="${WALL_LIMIT_SEC:-86400}"
SAFETY_MARGIN_SEC="${SAFETY_MARGIN_SEC:-1800}"
RUN_SAFETY_FACTOR="${RUN_SAFETY_FACTOR:-2}"
MIN_RUN_SEC="${MIN_RUN_SEC:-15}"

deadline=$((WALL_LIMIT_SEC - SAFETY_MARGIN_SEC))
start=$SECONDS
longest_run=0

echo "Sweep ${SWEEP_ID}: budget ${deadline}s (limit ${WALL_LIMIT_SEC}s - margin ${SAFETY_MARGIN_SEC}s)."

while true; do
    elapsed=$((SECONDS - start))
    # Estimate the next run from the longest one seen this job (over-estimated). Zero before
    # the first run, so the first run always proceeds (individual runs are << wall limit).
    estimate=$(awk "BEGIN{printf \"%d\", ${longest_run} * ${RUN_SAFETY_FACTOR}}")

    if ((elapsed + estimate > deadline)); then
        echo "Stop: elapsed ${elapsed}s + estimated next ${estimate}s exceeds budget ${deadline}s."
        echo "Re-submit the same command to resume sweep ${SWEEP_ID}."
        break
    fi

    echo "Starting one run (elapsed ${elapsed}s, est next ${estimate}s)..."
    run_start=$SECONDS
    wandb agent --count 1 "$SWEEP_ID"
    duration=$((SECONDS - run_start))

    if ((duration < MIN_RUN_SEC)); then
        echo "Agent returned in ${duration}s (< ${MIN_RUN_SEC}s): sweep is exhausted or stopped. Done."
        break
    fi
    ((duration > longest_run)) && longest_run=$duration
done
