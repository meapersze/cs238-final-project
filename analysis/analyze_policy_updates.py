"""
analyze_policy_updates.py

Compares what the updates of the 6x6 and 10x10 DQN policies do. Replays every trained policy greedily on its
grid's 10 held-out start designs (25 updates each) and summarizes, per episode:
--> how many distinct rods the policy updates
--> how many updates have no effect, because the rod is already at a bound of the design range
--> how many updates lower the match
--> how much match the policy gains over the episode

Writes results/policy_update_stats.json. Run from final/:
    python -m analysis.analyze_policy_updates

@selin (w/ Claude Opus 5.5)
12/13/2026
"""


import json
from pathlib import Path

import numpy as np

from field_shaping.dqn_update_policy import DQNAgent, UpdateEnvironment, create_held_out_start_designs, decode_action

# ============================================================
# Settings
# ============================================================
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
TASK = "pattern"                 # the task every policy was trained on
HORIZON = 25                     # updates per episode [updates]
NUM_STARTS = 10                  # held-out start designs [designs]
MATCH_TOLERANCE = 1e-9           # a match must drop by more than this to count as lowered [unitless]

# ============================================================
# Trained Policies
# ============================================================
# (label, environment, folder holding checkpoint.npz)
TRAINED_POLICIES = [
    ("6x6 run A", "grid_6x6", RESULTS_DIR / "exp3_dqn"),
    ("6x6 run B", "grid_6x6", RESULTS_DIR / "exp3_dqn_runB"),
    ("10x10 run A", "grid_10x10", RESULTS_DIR / "exp3_dqn_10x10"),
    ("10x10 run B", "grid_10x10", RESULTS_DIR / "exp3_dqn_10x10_runB"),
]


def replay_episode(env: UpdateEnvironment, agent: DQNAgent, start_theta: np.ndarray) -> dict[str, float]:
    """
    Runs the greedy policy for one episode from a start design and counts what its updates do.

    Important Notes:
    --> An update has no effect when its rod is already at a bound of the design range, since the new
        permittivity is clipped back to the bound.
    --> The match gained is that of the final design of the episode, not of the best design along the way.

    Inputs:
    --> env [UpdateEnvironment]: update MDP the policy was trained on
    --> agent [DQNAgent]: trained policy
    --> start_theta [np.ndarray]: design to start the episode from [unitless]

    Returns:
    --> counts [dict[str, float]]: "distinct_rods" [rods], "noop" (updates with no effect) [updates],
        "worse" (updates that lowered the match) [updates] and "gain" (final match - start match) [unitless]
    """
    # Step 1. Start the episode
    state = env.reset(None, start_theta=start_theta)
    start_match = env.match
    updated_rods, num_without_effect, num_worse = set(), 0, 0

    # Step 2. Take the policy's updates one at a time, comparing the design and match before and after
    for _ in range(HORIZON):
        action = agent.choose_action(state, greedy=True)
        theta_before, match_before = env.theta.copy(), env.match
        state, _, _ = env.step(action)

        rod, _ = decode_action(action)
        updated_rods.add(rod)
        num_without_effect += int(np.allclose(env.theta, theta_before))
        num_worse += int(env.match < match_before - MATCH_TOLERANCE)

    return {"distinct_rods": len(updated_rods),
            "noop": num_without_effect,
            "worse": num_worse,
            "gain": env.match - start_match}


def summarize_policy_updates(environment_name: str, checkpoint_path: Path) -> dict:
    """
    Replays one trained policy from every held-out start design and summarizes its updates over episodes.

    Inputs:
    --> environment_name [str]: a key of ENVIRONMENT_CONFIGS [unitless]
    --> checkpoint_path [Path]: trained policy

    Returns:
    --> summary [dict]: "n_rods" (total rods of the grid), and the mean, min and max over episodes of
        "distinct_rods", "noop", "worse" and "gain" (see replay_episode)
    """
    # Step 1. Load the policy into its environment
    env = UpdateEnvironment(environment_name, TASK, HORIZON)
    agent = DQNAgent(env.state_size, env.num_actions, seed=0)
    agent.load_checkpoint(checkpoint_path)

    # Step 2. One episode per held-out start design
    start_designs = create_held_out_start_designs(environment_name, NUM_STARTS)
    episode_counts = [replay_episode(env, agent, start_theta) for start_theta in start_designs]

    # Step 3. Mean, min and max of every count over the episodes
    summary = {"n_rods": env.num_rods}
    for name in ("distinct_rods", "noop", "worse", "gain"):
        values = [counts[name] for counts in episode_counts]
        summary[name] = {"mean": float(np.mean(values)), "min": float(np.min(values)), "max": float(np.max(values))}
    return summary


def print_summary(label: str, summary: dict) -> None:
    """
    Prints the summary of one policy on a single line.

    Inputs:
    --> label [str]: name of the policy, e.g. "6x6 run A" [unitless]
    --> summary [dict]: output of summarize_policy_updates

    Returns:
    --> None: prints the line
    """
    rods = summary["distinct_rods"]
    print(f"{label}: rods {rods['mean']:.1f} ({rods['min']:.0f}-{rods['max']:.0f}) of {summary['n_rods']}, "
          f"no effect {summary['noop']['mean']:.1f}, worse {summary['worse']['mean']:.1f}, "
          f"gain {summary['gain']['mean']:.3f}", flush=True)


def main():
    """
    Summarizes the updates of every policy in TRAINED_POLICIES:
    --> policies whose checkpoint does not exist yet are skipped
    --> one summary line is printed per policy
    --> all summaries are saved together, keyed by the policy label

    Returns:
    --> None: writes results/policy_update_stats.json
    """
    all_summaries = {}

    # Step 1. Summarize every trained policy
    for label, environment_name, folder in TRAINED_POLICIES:
        checkpoint_path = folder / "checkpoint.npz"
        if not checkpoint_path.exists():
            continue
        all_summaries[label] = summarize_policy_updates(environment_name, checkpoint_path)
        print_summary(label, all_summaries[label])

    # Step 2. Save all summaries
    (RESULTS_DIR / "policy_update_stats.json").write_text(json.dumps(all_summaries, indent=1))


if __name__ == "__main__":
    main()
