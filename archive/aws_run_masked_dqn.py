"""
aws_run_masked_dqn.py

ARCHIVED, not used in the paper. Trains and evaluates the masked DQN update policy on a 32-vCPU AWS machine, where
32 episodes run in parallel, so 1500 episodes take minutes instead of hours. All results go to
easy_save.get_results_dir(), which push_script_to_aws pulls back automatically.

Launch from final/ on the Mac (needs AWS credentials):
    python -c "from remote_training import push_script_to_aws as p; p('archive/aws_run_masked_dqn.py', machine='large', max_runtime=90)"

@selin (w/ Claude Opus 5.5)
12/13/2026
"""


from pathlib import Path

from archive.run_masked_dqn import evaluate_policy, train_policy

# ============================================================
# AWS Settings
# ============================================================
TRAINING_MINUTES = 75
TRAINING_EPISODES = 1500
NUM_WORKERS = 32                 # parallel episodes, one per vCPU [episodes]
# More gradient steps per parallel step, so that the gradient steps per transition stay close to a local
# run with 2 workers and 2 steps
UPDATES_PER_STEP = 16
NUM_STARTS = 10                  # the same held-out start designs as every other method [designs]


def main(output_dir: Path | None = None):
    """
    Trains the masked policy, then evaluates it on the held-out start designs.

    Inputs:
    --> output_dir [Path | None]: results folder, defaults to the folder the AWS launcher pulls back

    Returns:
    --> None: writes the checkpoint, the training log and the evaluation into output_dir
    """
    # Step 1. Every output goes into the results folder the launcher pulls back
    if output_dir is None:
        from remote_training import easy_save
        output_dir = easy_save.get_results_dir()
    output_dir = Path(output_dir)
    checkpoint_path = output_dir / "checkpoint.npz"

    # Step 2. Train with 32 parallel episodes
    train_policy(output_dir, checkpoint_path, minutes=TRAINING_MINUTES, max_episodes=TRAINING_EPISODES,
                 num_workers=NUM_WORKERS, updates_per_step=UPDATES_PER_STEP)

    # Step 3. Evaluate on the held-out start designs
    evaluate_policy(output_dir, checkpoint_path, num_starts=NUM_STARTS, num_workers=NUM_STARTS)


if __name__ == "__main__":
    main()
