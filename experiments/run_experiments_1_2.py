"""
run_experiments_1_2.py

Runs Experiments 1 and 2: every direct design optimization method and greedy lookahead, on every task and seed,
at a fixed simulation budget. Writes one JSON file per run and skips the runs that already exist.

Run from final/, for example:
    python -m experiments.run_experiments_1_2 --environment grid_10x10 --output-dir results/exp12_search
    python -m experiments.run_experiments_1_2 --environment grid_6x6 --output-dir results/exp12_learn

@selin (w/ Claude Opus 5.5)
12/13/2026
"""


import argparse
import json
import time
from pathlib import Path

from field_shaping.direct_optimization import DIRECT_OPTIMIZATION_METHODS
from field_shaping.online_planning import ONLINE_PLANNING_METHODS
from field_shaping.problem import ENVIRONMENT_CONFIGS

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

# Experiment 1 (direct design optimization) and Experiment 2 (online planning) share one interface
ALL_METHODS = {**DIRECT_OPTIMIZATION_METHODS, **ONLINE_PLANNING_METHODS}


def run_all_methods(environment_name: str, tasks: list[str], method_names: list[str], simulation_budget: int,
                    num_seeds: int, output_dir: Path) -> None:
    """
    Runs every method on every task and seed at a fixed simulation budget, writing one JSON file per run.
    Runs whose file already exists are skipped, so an interrupted call can simply be started again.

    Inputs:
    --> environment_name [str]: a key of ENVIRONMENT_CONFIGS [unitless]
    --> tasks [list[str]]: "focus" and/or "pattern" [unitless]
    --> method_names [list[str]]: keys of ALL_METHODS, e.g. ["cem", "lookahead"] [unitless]
    --> simulation_budget [int]: simulations per run [simulations]
    --> num_seeds [int]: seeds 0 .. num_seeds - 1 are run [seeds]
    --> output_dir [Path]: folder for the {environment}_{task}_{method}_seed{k}.json files

    Returns:
    --> None: writes the results files
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for task in tasks:
        for method_name in method_names:
            for seed in range(num_seeds):
                run_name = f"{environment_name}_{task}_{method_name}_seed{seed}"
                results_path = output_dir / f"{run_name}.json"
                if results_path.exists():
                    continue

                start_time = time.time()
                history = ALL_METHODS[method_name](environment_name, task, simulation_budget, seed)
                record = {
                    "env": environment_name, "task": task, "method": method_name,
                    "seed": seed, "budget": simulation_budget,
                    "wall_seconds": round(time.time() - start_time, 1),
                    "history": history,
                    "final_best": history[-1][1],
                }
                results_path.write_text(json.dumps(record))
                print(f"[done] {run_name}: best={record['final_best']:.4f} ({record['wall_seconds']}s)", flush=True)


def main():
    """
    Reads the command-line arguments and runs the chosen methods, tasks and seeds:
    --> --environment: grid and resolution to run on, a key of ENVIRONMENT_CONFIGS
    --> --task: "focus", "pattern", or "both"
    --> --method: one key of ALL_METHODS, or "all"
    --> --simulation-budget and --seeds: simulations per run, and number of seeds per method and task

    Returns:
    --> None: writes one results file per run into --output-dir
    """
    # Step 1. Command-line arguments
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--environment", default="grid_10x10", choices=sorted(ENVIRONMENT_CONFIGS))
    parser.add_argument("--task", default="both", choices=["focus", "pattern", "both"])
    parser.add_argument("--method", default="all", choices=["all"] + sorted(ALL_METHODS))
    parser.add_argument("--simulation-budget", type=int, default=1000, help="simulations per run")
    parser.add_argument("--seeds", type=int, default=3, help="number of seeds per method and task")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    # Step 2. Expand "both" and "all" into lists, then run every combination
    tasks = ["focus", "pattern"] if args.task == "both" else [args.task]
    method_names = sorted(ALL_METHODS) if args.method == "all" else [args.method]
    run_all_methods(args.environment, tasks, method_names, args.simulation_budget, args.seeds, args.output_dir)


if __name__ == "__main__":
    main()
