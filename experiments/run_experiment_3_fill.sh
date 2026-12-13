#!/usr/bin/env bash
#
# run_experiment_3_fill.sh
#
# Runs the Experiment 3 evaluations that complete Tables 4 and 5 of the paper:
#   - the policy alone for the full 250 simulations (6x6 runs A and B, 10x10 run A)
#   - the cross-entropy hand-off on the 10x10 grid (run A policy)
#   - a run B policy on the 10x10 grid (2 workers, as 6x6 run B), with its evaluation, its 250-simulation
#     evaluation and its lookahead hand-off
# Results go to the results/exp3_dqn* folders, logs to results/logs/.
#
# Run from final/:  bash experiments/run_experiment_3_fill.sh
#
# @selin (w/ Claude Opus 5.5)
# 12/13/2026

set -uo pipefail

PYTHON=${PYTHON:-/Users/susanzhang/anaconda3/envs/PHOS/bin/python}
export PYTHONPATH=../phos-simulation
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

LOG_DIR=results/logs
RUN="$PYTHON -m experiments.run_experiment_3"
mkdir -p "$LOG_DIR" results/exp3_dqn_10x10_runB

# Step 1. Run B on the 10x10 grid is the long job, so it starts first and runs alongside the rest
(
  SETTINGS="--environment grid_10x10 --output-dir results/exp3_dqn_10x10_runB"
  echo "[$(date +%T)] 10x10 run B train start"
  $RUN train $SETTINGS --minutes 400 --episodes 800 --workers 2 > "$LOG_DIR/exp3_10x10B_train.log" 2>&1
  echo "[$(date +%T)] 10x10 run B train done: $(tail -1 $LOG_DIR/exp3_10x10B_train.log)"

  $RUN evaluate_policy $SETTINGS --starts 10 --workers 4 > "$LOG_DIR/exp3_10x10B_eval.log" 2>&1
  echo "[$(date +%T)] 10x10 run B evaluation: $(tail -1 $LOG_DIR/exp3_10x10B_eval.log)"

  $RUN evaluate_policy_full_budget $SETTINGS --starts 10 --workers 4 --simulation-budget 250 \
      > "$LOG_DIR/exp3_10x10B_chained.log" 2>&1 &
  $RUN evaluate_handoff $SETTINGS --starts 10 --simulation-budget 250 --handoff-to lookahead --run-tag runB \
      > "$LOG_DIR/exp3_10x10B_handoff.log" 2>&1 &
  wait
  echo "[$(date +%T)] 10x10 run B full budget: $(tail -1 $LOG_DIR/exp3_10x10B_chained.log)"
  echo "[$(date +%T)] 10x10 run B hand-off done: $(tail -1 $LOG_DIR/exp3_10x10B_handoff.log)"
) &

# Step 2. The short jobs, side by side
$RUN evaluate_policy_full_budget --environment grid_6x6 --output-dir results/exp3_dqn \
    --starts 10 --workers 2 --simulation-budget 250 > "$LOG_DIR/exp3_6x6A_chained.log" 2>&1 &
$RUN evaluate_policy_full_budget --environment grid_6x6 --output-dir results/exp3_dqn_runB \
    --starts 10 --workers 2 --simulation-budget 250 > "$LOG_DIR/exp3_6x6B_chained.log" 2>&1 &
$RUN evaluate_policy_full_budget --environment grid_10x10 --output-dir results/exp3_dqn_10x10 \
    --starts 10 --workers 2 --simulation-budget 250 > "$LOG_DIR/exp3_10x10A_chained.log" 2>&1 &
$RUN evaluate_handoff --environment grid_10x10 --output-dir results/exp3_dqn_10x10 \
    --starts 10 --simulation-budget 250 --handoff-to cem --run-tag 10x10 > "$LOG_DIR/exp3_10x10A_handoff_cem.log" 2>&1 &
wait
echo "[$(date +%T)] all done"
