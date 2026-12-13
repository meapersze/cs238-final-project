"""
run_masked_dqn.py

ARCHIVED, not used in the paper. Trains and evaluates the masked DQN update policy (masked_dqn_update_policy.py):
fine updates, a stop action, action masking and a small cost per update, with longer training. Uses the same
target, start distribution, horizon and held-out start designs as Experiment 3, so results compare directly.

Training is limited by wall-clock time and resumes from its checkpoint. Run from final/:
    python -m archive.run_masked_dqn train --minutes 4 --episodes 1500 --workers 2
    python -m archive.run_masked_dqn evaluate --starts 10
Results go to results/exp3_dqn_v2/.

@selin (w/ Claude Opus 5.5)
12/13/2026
"""


import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from archive.masked_dqn_update_policy import UPDATE_COST, MaskedDQNAgent, decode_action
from experiments.run_experiment_3 import HORIZON, TASK, _initialize_worker, _simulate_in_worker
from field_shaping.dqn_update_policy import REWARD_SCALE, build_state, create_held_out_start_designs
from field_shaping.problem import ENVIRONMENT_CONFIGS, PERMITTIVITY_MAX, PERMITTIVITY_MIN, create_start_design

# ============================================================
# Settings
# ============================================================
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
DEFAULT_OUTPUT_DIR = RESULTS_DIR / "exp3_dqn_v2"
ENVIRONMENT_NAME = "grid_6x6"
NUM_RECEIVERS = 18               # external receivers of the 6x6 grid [receivers]
TRAINING_SEED_OFFSET = 5000      # training starts are drawn with seed 5000 + episodes trained so far
START_NOISE_STD = 0.25           # noise of the random initialization [unitless]


class StoppableParallelEnvironments:
    """
    Several masked update-MDP episodes stepped together, with their simulations run in parallel on a worker
    pool. An episode can stop early, and a stopped episode runs no more simulations.
    """

    def __init__(self, pool: Pool, num_episodes: int, horizon: int = HORIZON):
        """
        Inputs:
        --> pool [Pool]: worker pool created with _initialize_worker
        --> num_episodes [int]: episodes stepped together [episodes]
        --> horizon [int]: maximum updates per episode [updates]
        """
        self.pool, self.num_episodes, self.horizon = pool, num_episodes, horizon
        self.num_rods = ENVIRONMENT_CONFIGS[ENVIRONMENT_NAME]["num_rods"] ** 2
        self.simulations_used = 0

    def build_states(self) -> np.ndarray:
        """
        Builds the MDP state of every episode, each with its own number of updates made.

        Returns:
        --> states [np.ndarray]: shape (num_episodes, state_size) [unitless]
        """
        return np.array([build_state(self.thetas[episode], self.receiver_patterns[episode],
                                     self.updates_made[episode], self.horizon)
                         for episode in range(self.num_episodes)])

    def reset(self, rng: np.random.Generator | None, start_thetas: list[np.ndarray] | None = None) -> np.ndarray:
        """
        Starts every episode from a randomly initialized start design, or from the given ones.

        Inputs:
        --> rng [np.random.Generator | None]: random generator for the random initialization
        --> start_thetas [list[np.ndarray] | None]: one start design per episode, e.g. the held-out ones

        Returns:
        --> states [np.ndarray]: shape (num_episodes, state_size) [unitless]
        """
        if start_thetas is None:
            start_thetas = [create_start_design(self.num_rods, rng, noise_std=START_NOISE_STD)
                            for _ in range(self.num_episodes)]
        self.thetas = np.array(start_thetas, dtype=float)

        results = self.pool.map(_simulate_in_worker, list(self.thetas))
        self.simulations_used += self.num_episodes
        self.receiver_patterns = np.array([result[0] for result in results])
        self.matches = np.array([result[1] for result in results])
        self.start_matches = self.matches.copy()
        self.updates_made = np.zeros(self.num_episodes)
        self.done = np.zeros(self.num_episodes, dtype=bool)
        return self.build_states()

    def step(self, actions: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Applies one action to every running episode and simulates the updated designs in parallel.

        Inputs:
        --> actions [list[int]]: one action per episode, ignored for the episodes that have ended [unitless]

        Returns:
        --> tuple[np.ndarray, np.ndarray, np.ndarray]: next states, rewards and dones of all episodes
        """
        rewards = np.zeros(self.num_episodes)
        updated_episodes = []

        # Step 1. A stop action ends its episode, an update changes the design
        for episode, action in enumerate(actions):
            if self.done[episode]:
                continue
            update = decode_action(action, self.num_rods)
            if update is None:
                self.done[episode] = True
                continue
            rod, update_size = update
            self.thetas[episode, rod] = np.clip(self.thetas[episode, rod] + update_size,
                                                PERMITTIVITY_MIN, PERMITTIVITY_MAX)
            updated_episodes.append(episode)

        # Step 2. Simulate only the updated designs, in parallel
        if updated_episodes:
            results = self.pool.map(_simulate_in_worker, [self.thetas[episode] for episode in updated_episodes])
            self.simulations_used += len(updated_episodes)
            for episode, (receiver_pattern, match) in zip(updated_episodes, results):
                rewards[episode] = REWARD_SCALE * (match - self.matches[episode]) - UPDATE_COST
                self.receiver_patterns[episode], self.matches[episode] = receiver_pattern, match
                self.updates_made[episode] += 1
                if self.updates_made[episode] >= self.horizon:
                    self.done[episode] = True
        return self.build_states(), rewards, self.done.copy()


def create_agent() -> tuple[MaskedDQNAgent, int]:
    """
    Creates the masked DQN agent with the longer exploration schedule and larger replay buffer of this version.

    Returns:
    --> tuple[MaskedDQNAgent, int]: the agent and the number of rods
    """
    num_rods = ENVIRONMENT_CONFIGS[ENVIRONMENT_NAME]["num_rods"] ** 2
    state_size = num_rods + NUM_RECEIVERS + 1
    agent = MaskedDQNAgent(state_size, num_rods, epsilon_decay_steps=25000, replay_capacity=40000, seed=1)
    return agent, num_rods


def train_policy(output_dir: Path, checkpoint_path: Path, minutes: float, max_episodes: int, num_workers: int,
                 updates_per_step: int = 2) -> None:
    """
    Trains the masked policy for up to the given wall-clock time, resuming from the checkpoint if there is
    one, and appends the statistics of every round of episodes to train_log.jsonl.

    Inputs:
    --> output_dir [Path]: folder for train_log.jsonl
    --> checkpoint_path [Path]: checkpoint to resume from and to write at the end
    --> minutes [float]: wall-clock limit of this call [minutes]
    --> max_episodes [int]: training stops once this many episodes have been trained [episodes]
    --> num_workers [int]: episodes, and simulations, run in parallel [episodes]
    --> updates_per_step [int]: gradient steps after every parallel step [steps]

    Returns:
    --> None: writes the checkpoint and the training log
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    end_time = time.time() + 60 * minutes

    # Step 1. Resume from the checkpoint if there is one
    agent, num_rods = create_agent()
    episodes_trained = 0
    if checkpoint_path.exists():
        episodes_trained = int(agent.load_checkpoint(checkpoint_path)["episodes"])
    rng = np.random.default_rng(TRAINING_SEED_OFFSET + episodes_trained)

    with Pool(num_workers, initializer=_initialize_worker, initargs=(ENVIRONMENT_NAME,)) as pool:
        environments = StoppableParallelEnvironments(pool, num_workers)
        while episodes_trained < max_episodes and time.time() < end_time:
            # Step 2. One round of parallel episodes
            states = environments.reset(rng)
            losses, num_stops = [], 0
            while not environments.done.all():
                running = ~environments.done
                actions = [agent.choose_action(state) for state in states]
                next_states, rewards, dones = environments.step(actions)

                # Store the transitions of the episodes that were still running
                for episode in np.flatnonzero(running):
                    agent.replay_buffer.add(states[episode], actions[episode], rewards[episode],
                                            next_states[episode], dones[episode])
                    num_stops += int(decode_action(actions[episode], num_rods) is None)
                agent.environment_steps += int(running.sum())
                for _ in range(updates_per_step):
                    loss = agent.train_on_minibatch()
                    if loss is not None:
                        losses.append(loss)
                states = next_states

            # Step 3. Log the round
            episodes_trained += num_workers
            with (output_dir / "train_log.jsonl").open("a") as log_file:
                log_file.write(json.dumps({
                    "episodes": episodes_trained, "env_steps": agent.environment_steps,
                    "epsilon": round(agent.compute_epsilon(), 4),
                    "start_match": float(environments.start_matches.mean()),
                    "final_match": float(environments.matches.mean()),
                    "improvement": float((environments.matches - environments.start_matches).mean()),
                    "mean_edits": float(environments.updates_made.mean()), "stops": num_stops,
                    "loss": float(np.mean(losses)) if losses else None,
                }) + "\n")

    # Step 4. Save the checkpoint
    agent.save_checkpoint(checkpoint_path, extra={"episodes": episodes_trained})
    print(f"[train] episodes={episodes_trained} env_steps={agent.environment_steps} "
          f"epsilon={agent.compute_epsilon():.3f}", flush=True)


def evaluate_policy(output_dir: Path, checkpoint_path: Path, num_starts: int, num_workers: int) -> None:
    """
    Runs the masked policy greedily from the held-out start designs. Every curve entry is the best match
    after one more simulation; when the policy stops early it spends no more simulations, and its curve is
    extended flat to HORIZON + 1 entries.

    Inputs:
    --> output_dir [Path]: folder for eval_dqn_v2_T25.json
    --> checkpoint_path [Path]: trained policy
    --> num_starts [int]: held-out start designs [designs]
    --> num_workers [int]: simulations run in parallel [workers]

    Returns:
    --> None: writes the results file
    """
    agent, _ = create_agent()
    agent.load_checkpoint(checkpoint_path)
    start_designs = create_held_out_start_designs(ENVIRONMENT_NAME, num_starts)

    with Pool(num_workers, initializer=_initialize_worker, initargs=(ENVIRONMENT_NAME,)) as pool:
        # Step 1. Greedy episodes, one curve entry per simulation actually spent
        environments = StoppableParallelEnvironments(pool, num_starts)
        states = environments.reset(None, start_thetas=start_designs)
        best_matches = environments.matches.copy()
        curves = [[float(match)] for match in best_matches]
        while not environments.done.all():
            updates_before = environments.updates_made.copy()
            states, _, _ = environments.step([agent.choose_action(state, greedy=True) for state in states])
            best_matches = np.maximum(best_matches, environments.matches)
            for episode in np.flatnonzero(environments.updates_made > updates_before):
                curves[episode].append(float(best_matches[episode]))

        # Step 2. Extend the curves of the episodes that stopped early
        for curve in curves:
            curve += [curve[-1]] * (HORIZON + 1 - len(curve))

    # Step 3. Save the results
    record = {"method": "dqn_v2", "task": TASK, "env": ENVIRONMENT_NAME, "horizon": HORIZON,
              "edits_used": environments.updates_made.tolist(), "final_match": environments.matches.tolist(),
              "curves": curves}
    (output_dir / "eval_dqn_v2_T25.json").write_text(json.dumps(record))
    print(f"[evaluate] start {np.mean([c[0] for c in curves]):.4f} -> best {np.mean([c[-1] for c in curves]):.4f}; "
          f"final design {environments.matches.mean():.4f}; updates used {environments.updates_made.mean():.1f}",
          flush=True)


def main():
    """
    Reads the command-line arguments and either trains or evaluates the masked policy.

    Returns:
    --> None: writes its results into --output-dir
    """
    # Step 1. Command-line arguments
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["train", "evaluate"])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--minutes", type=float, default=4, help="training wall-clock limit per call")
    parser.add_argument("--episodes", type=int, default=1500, help="training stops at this many episodes")
    parser.add_argument("--workers", type=int, default=2, help="parallel episodes / simulations")
    parser.add_argument("--starts", type=int, default=10, help="held-out start designs")
    args = parser.parse_args()
    checkpoint_path = args.output_dir / "checkpoint.npz"

    # Step 2. Run the chosen mode
    if args.mode == "train":
        train_policy(args.output_dir, checkpoint_path, args.minutes, args.episodes, args.workers)
    else:
        evaluate_policy(args.output_dir, checkpoint_path, args.starts, args.workers)


if __name__ == "__main__":
    main()
