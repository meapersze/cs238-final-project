#!/usr/bin/env bash
#
# run_experiment_3_10x10.sh
#
# Runs Experiment 3 on the 10x10 grid from start to finish, with the settings of 6x6 run A: 800 training
# episodes on 4 workers, then the policy, the baselines and the lookahead hand-off on the held-out start designs.
# Results go to results/exp3_dqn_10x10/, logs to results/logs/.
#
# Run from final/:  bash experiments/run_experiment_3_10x10.sh
#
# @selin (w/ Claude Opus 5.5)
# 12/13/2026

set -euo pipefail

PYTHON=${PYTHON:-/Users/susanzhang/anaconda3/envs/PHOS/bin/python}
export PYTHONPATH=../phos-simulation

# One math-library thread per process, since many processes run in parallel and one thread per core
# for each of them would oversubscribe the CPU
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

OUTPUT_DIR=results/exp3_dqn_10x10
LOG_DIR=results/logs
RUN="$PYTHON -m experiments.run_experiment_3"
SETTINGS="--environment grid_10x10 --output-dir $OUTPUT_DIR"
mkdir -p "$LOG_DIR" "$OUTPUT_DIR"

# Step 1. Train the policy
echo "[$(date +%T)] train start"
$RUN train $SETTINGS --minutes 300 --episodes 800 --workers 4 > "$LOG_DIR/exp3_10x10_train.log" 2>&1
echo "[$(date +%T)] train done: $(tail -1 $LOG_DIR/exp3_10x10_train.log)"

# Step 2. Evaluate the policy on the held-out start designs
$RUN evaluate_policy $SETTINGS --starts 10 --workers 4 > "$LOG_DIR/exp3_10x10_eval.log" 2>&1
echo "[$(date +%T)] evaluation done: $(tail -1 $LOG_DIR/exp3_10x10_eval.log)"

# Step 3. Baselines and the hand-off are independent of each other, so they run side by side
for method in lookahead cem random; do
  $RUN evaluate_baselines $SETTINGS --starts 10 --simulation-budget 250 --methods $method \
      > "$LOG_DIR/exp3_10x10_baseline_$method.log" 2>&1 &
done
$RUN evaluate_handoff $SETTINGS --starts 10 --simulation-budget 250 --handoff-to lookahead --run-tag 10x10 \
    > "$LOG_DIR/exp3_10x10_handoff.log" 2>&1 &
wait
echo "[$(date +%T)] baselines and hand-off done"
