# Learning to Shape Electromagnetic Fields under a Simulation Budget

Code, results and paper for the study of three ways to shape an electromagnetic field under a simulation budget:
direct design optimization, one-step online planning, and a learned DQN update policy. Self-contained: nothing
outside this folder is used except the `phos_simulation` package. The original plan and the decisions made along
the way are in `EXPERIMENT_PLAN.md`.

## Layout

| Folder / file | What it holds |
|---|---|
| `field_shaping/problem.py` | The shared problem: environments, target patterns, cosine match, one-simulation evaluation. |
| `field_shaping/direct_optimization.py` | Experiment 1 (ch. 10): random search, genetic algorithm, cross-entropy method, ES+Adam. |
| `field_shaping/online_planning.py` | Experiment 2 (ch. 9): greedy one-step lookahead. |
| `field_shaping/dqn_update_policy.py` | Experiment 3 (ch. 17): update MDP, numpy Q-network, replay buffer, DQN agent. |
| `field_shaping/history.py` | Turns a method's (simulations, best match) history into a curve at fixed simulation counts. |
| `field_shaping/vendored/es_adam.py` | Our ES+Adam optimizer, copied unchanged from `mnist/legacy/`. |
| `experiments/run_experiments_1_2.py` | Runs Experiments 1-2 (method x task x seed), one JSON per run, resumable. |
| `experiments/run_experiment_3.py` | Trains the DQN policy and evaluates it, the baselines and the hand-offs on held-out starts. |
| `experiments/run_experiment_3_*.sh` | The Experiment 3 runs on the 10x10 grid and the runs that complete Tables 4-5. |
| `experiments/validate_fidelity.py` | Compares the coarse and standard simulator resolutions on identical designs. |
| `analysis/` | What the trained policies do: their actions (`analyze_policy_actions.py`) and update statistics (`analyze_policy_updates.py`). |
| `paper_figures/` | Every figure and table of the paper: shared style, results figures and tables, setup figure, field figures. |
| `archive/` | Earlier code the paper does not use: the masked DQN, the AWS launchers, the first field figure. |
| `paper/` | The paper (`final.tex`, `refs.bib`, NeurIPS style). |
| `results/` | All outputs: per-run JSONs, checkpoints, logs, figures, tables. |

## Reproduce

Run everything from this folder, as modules, with `phos-simulation` on the Python path:

```
export PYTHONPATH=../phos-simulation

python -m experiments.validate_fidelity --num-designs 20                                   # results/fidelity.json
python -m experiments.run_experiments_1_2 --environment grid_10x10 --output-dir results/exp12_search
python -m experiments.run_experiments_1_2 --environment grid_6x6 --output-dir results/exp12_learn

python -m experiments.run_experiment_3 train --minutes 60 --episodes 800 --workers 4    # repeat until 800 episodes
python -m experiments.run_experiment_3 evaluate_policy --starts 10
python -m experiments.run_experiment_3 evaluate_baselines --starts 10 --simulation-budget 250
python -m experiments.run_experiment_3 evaluate_handoff --handoff-to lookahead --run-tag runA
bash experiments/run_experiment_3_10x10.sh                                              # Experiment 3 on 10x10
bash experiments/run_experiment_3_fill.sh                                               # rest of Tables 4-5

python -m analysis.analyze_policy_updates                                               # results/policy_update_stats.json
python -m paper_figures.render_setup_figure                                             # Figure 1
python -m paper_figures.make_figures_and_tables                                         # Figures 2-4, Tables 3-5
python -m paper_figures.render_field_figures                                            # Figures 5-6
```

Then build the paper from `paper/` with `tectonic -X compile final.tex`.

The results folders keep their original names (`exp12_search` is the 10x10 grid, `exp12_learn` the 6x6 grid), and
the results files record the environments by their earlier names (`"search"` for `grid_10x10`, `"learn"` for
`grid_6x6`).

## Where results came from

| Results | Machine |
|---|---|
| `results/fidelity.json`; DQN run A (`results/exp3_dqn/` train log, checkpoint, `eval_dqn_*.json`) | Mac Claude VM (4 cores) |
| All Experiments 1-2 runs on 10x10; Experiment 3 baselines (`results/exp3_dqn/eval_{cem,lookahead,random}.json`); DQN run B (`results/exp3_dqn_runB/`) | Claude cloud workspace (2 cores) |
| Experiments 1-2 on 6x6; Experiment 3 on 10x10 (`results/exp3_dqn_10x10*/`); policy-alone and remaining hand-off runs | Mac (local) |
