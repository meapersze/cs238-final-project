"""
aws_run_experiments_1_2.py

ARCHIVED, not used in the paper. Runs Experiments 1-2 at the standard resolution (10x10 rods, 0.00084 m) on AWS.
push_script_to_aws sends no arguments, so the settings are fixed here. All results go to
easy_save.get_results_dir(), which push_script_to_aws pulls back automatically.

Launch from final/ on the Mac (needs AWS credentials):
    python -c "from remote_training import push_script_to_aws as p; p('archive/aws_run_experiments_1_2.py', machine='large', max_runtime=180)"

@selin (w/ Claude Opus 5.5)
12/13/2026
"""


from remote_training import easy_save

from experiments.run_experiments_1_2 import ALL_METHODS, run_all_methods

# ============================================================
# AWS Settings
# ============================================================
ENVIRONMENT_NAME = "grid_10x10_fine"     # standard resolution
SIMULATION_BUDGET = 1000                 # same budget as the local runs [simulations]
NUM_SEEDS = 3                            # same seeds as the local runs [seeds]


def main():
    """
    Runs every method on both tasks and all seeds at the standard resolution.

    Returns:
    --> None: writes one results file per run into the folder the AWS launcher pulls back
    """
    # Step 1. Results folder that the launcher pulls back
    output_dir = easy_save.get_results_dir()

    # Step 2. Every method, task and seed
    run_all_methods(environment_name=ENVIRONMENT_NAME, tasks=["focus", "pattern"],
                    method_names=sorted(ALL_METHODS), simulation_budget=SIMULATION_BUDGET,
                    num_seeds=NUM_SEEDS, output_dir=output_dir)


if __name__ == "__main__":
    main()
