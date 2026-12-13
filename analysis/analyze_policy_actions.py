"""
analyze_policy_actions.py

Examines what a trained DQN update policy has learned on the 6x6 grid. Replays the greedy policy on the 10
held-out start designs and reports the match after every update, which rods it updates and in which direction,
how similar its actions are across start designs, and whether replaying one fixed action sequence does as well
as the policy reacting to each design.

Run from final/:
    python -m analysis.analyze_policy_actions results/exp3_dqn/checkpoint.npz

@selin (w/ Claude Opus 5.5)
12/13/2026
"""


import argparse
from pathlib import Path

import numpy as np

from field_shaping.dqn_update_policy import DQNAgent, UpdateEnvironment, create_held_out_start_designs

ENVIRONMENT_NAME = "grid_6x6"
TASK = "pattern"
HORIZON = 25          # updates per episode [updates]
NUM_STARTS = 10       # held-out start designs [designs]


def replay_policy(env: UpdateEnvironment, agent: DQNAgent, start_designs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """
    Runs the greedy policy for one episode from every start design, recording every action.

    Inputs:
    --> env [UpdateEnvironment]: update MDP the policy was trained on
    --> agent [DQNAgent]: trained policy
    --> start_designs [list[np.ndarray]]: designs to start the episodes from

    Returns:
    --> tuple[np.ndarray, np.ndarray, list[np.ndarray]]: actions with shape (num_starts, HORIZON), matches
        with shape (num_starts, HORIZON + 1), and the final design of every episode
    """
    all_actions, all_matches, final_designs = [], [], []
    for start_theta in start_designs:
        state = env.reset(None, start_theta=start_theta)
        actions, matches = [], [env.match]
        for _ in range(HORIZON):
            action = agent.choose_action(state, greedy=True)
            state, _, _ = env.step(action)
            actions.append(action)
            matches.append(env.match)
        all_actions.append(actions)
        all_matches.append(matches)
        final_designs.append(env.theta.copy())
    return np.array(all_actions), np.array(all_matches), final_designs


def replay_fixed_action_sequence(env: UpdateEnvironment, actions: np.ndarray,
                                 start_designs: list[np.ndarray]) -> list[float]:
    """
    Replays one fixed action sequence from every start design, without looking at the resulting states,
    and returns the best match reached from each. Compared with the policy's own episodes, this shows
    whether the policy reacts to the design or has learned a fixed recipe.

    Inputs:
    --> env [UpdateEnvironment]: update MDP
    --> actions [np.ndarray]: action sequence to replay, length HORIZON [unitless]
    --> start_designs [list[np.ndarray]]: designs to start from

    Returns:
    --> best_matches [list[float]]: best match reached from every start design [unitless]
    """
    best_matches = []
    for start_theta in start_designs:
        env.reset(None, start_theta=start_theta)
        best_match = env.match
        for action in actions:
            env.step(int(action))
            best_match = max(best_match, env.match)
        best_matches.append(best_match)
    return best_matches


def print_rod_grid(values_per_rod: np.ndarray, num_rods_per_side: int, number_format: str) -> None:
    """
    Prints one value per rod, laid out like the grid: the top row of rods first, columns from left to right.

    Inputs:
    --> values_per_rod [np.ndarray]: one value per rod, in theta order (row by row from the bottom-left rod)
    --> num_rods_per_side [int]: rods per row of the grid [rods]
    --> number_format [str]: format of every value, e.g. "+5.2f" [unitless]

    Returns:
    --> None: prints the grid
    """
    rows_top_to_bottom = values_per_rod.reshape(num_rods_per_side, num_rods_per_side)[::-1]
    for row in rows_top_to_bottom:
        print("  ", " ".join(format(value, number_format) for value in row))


def main():
    """
    Loads the trained policy given on the command line, replays it on the held-out start designs and
    prints the analysis.

    Returns:
    --> None: prints the results
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="trained policy, e.g. results/exp3_dqn/checkpoint.npz")
    args = parser.parse_args()

    env = UpdateEnvironment(ENVIRONMENT_NAME, TASK, HORIZON)
    agent = DQNAgent(env.state_size, env.num_actions, seed=0)
    agent.load_checkpoint(args.checkpoint)
    start_designs = create_held_out_start_designs(ENVIRONMENT_NAME, NUM_STARTS)
    num_rods_per_side = env.env.grid.num_rods_x

    # Step 1. Replay the policy, recording every action
    actions, matches, final_designs = replay_policy(env, agent, start_designs)
    rods = actions // 2
    signs = np.where(actions % 2 == 0, +1, -1)

    print("mean match after 0, 5, 10, 15, 20 and 25 updates:", np.round(matches.mean(0)[[0, 5, 10, 15, 20, 25]], 3))
    print("fraction of updates that improved the match:", round(float((np.diff(matches, axis=1) > 0).mean()), 3))
    print("fraction of '+' updates (towards permittivity 1, transparent):", round(float((signs > 0).mean()), 3))
    print("distinct rods updated per episode:", [len(set(episode_rods)) for episode_rods in rods])

    # Step 2. How often the start designs agree on the action taken at the same step
    agreement = [np.bincount(actions[:, step]).max() / NUM_STARTS for step in range(HORIZON)]
    print("agreement across start designs at every step (1.0 = all identical):", np.round(agreement, 1))

    # Step 3. Which rods are updated, and in which direction, over all episodes
    net_updates_per_rod = np.zeros(env.num_rods)
    for rod, sign in zip(rods.ravel(), signs.ravel()):
        net_updates_per_rod[rod] += sign
    print("net updates per rod (rows top to bottom, columns left to right, source on the left at row 3):")
    print_rod_grid(net_updates_per_rod, num_rods_per_side, "+3.0f")

    mean_permittivity_change = np.mean([final - start for final, start in zip(final_designs, start_designs)], axis=0)
    print("mean permittivity change per rod:")
    print_rod_grid(mean_permittivity_change, num_rods_per_side, "+5.2f")

    # Step 4. Does the policy react to the design? Replay the first episode's actions on the other starts
    fixed_sequence_matches = replay_fixed_action_sequence(env, actions[0], start_designs[1:])
    policy_matches = matches[1:].max(1)
    print("best match of the policy (start designs 1-9):", round(float(policy_matches.mean()), 3),
          "| of start design 0's action sequence replayed:", round(float(np.mean(fixed_sequence_matches)), 3))


if __name__ == "__main__":
    main()
