"""
run_experiment_3.py

Runs Experiment 3: trains the DQN update policy, then evaluates it on held-out start designs against the baselines
(random search, the cross-entropy method, greedy lookahead) and against hand-offs from the policy to a baseline.

Training is limited by wall-clock time and resumes from its checkpoint, and episodes run in parallel (one
simulator per worker process, all stepped together). Run from final/, for example:
    python -m experiments.run_experiment_3 train --minutes 300 --episodes 800 --workers 4
    python -m experiments.run_experiment_3 evaluate_policy --starts 10
    python -m experiments.run_experiment_3 evaluate_policy_full_budget --starts 10 --simulation-budget 250
    python -m experiments.run_experiment_3 evaluate_baselines --starts 10 --methods lookahead,cem,random
    python -m experiments.run_experiment_3 evaluate_handoff --handoff-to lookahead --run-tag runA
Add --environment grid_10x10 --output-dir results/exp3_dqn_10x10 for the 10x10 grid.

@selin (w/ Claude Opus 5.5)
12/13/2026
"""


import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from field_shaping.direct_optimization import run_cross_entropy_method, run_random_search
from field_shaping.dqn_update_policy import (REWARD_SCALE, DQNAgent, UpdateEnvironment, build_state,
                                             create_held_out_start_designs, decode_action)
from field_shaping.history import convert_history_to_curve
from field_shaping.online_planning import run_greedy_lookahead
from field_shaping.problem import PERMITTIVITY_MAX, PERMITTIVITY_MIN, create_start_design, evaluate_design

# ============================================================
# Experiment 3 Settings
# ============================================================
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
TASK = "pattern"              # Experiment 3 uses the harder of the two tasks
HORIZON = 25                  # updates per episode, T [updates]
UPDATES_PER_STEP = 2          # gradient steps after every parallel environment step [steps]
TRAINING_SEED_OFFSET = 1000   # training starts are drawn with seed 1000 + episodes trained so far

BASELINE_METHODS = {
    "lookahead": run_greedy_lookahead,
    "cem": run_cross_entropy_method,
    "random": run_random_search,
}

# Each worker process holds one simulator environment, created once by _initialize_worker
_worker_environment = None


def _initialize_worker(environment_name: str) -> None:
    """
    Creates the simulator environment of one worker process.

    Inputs:
    --> environment_name [str]: a key of ENVIRONMENT_CONFIGS [unitless]

    Returns:
    --> None: sets the module-level _worker_environment
    """
    global _worker_environment
    _worker_environment = UpdateEnvironment(environment_name, TASK, HORIZON)


def _simulate_in_worker(theta: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Simulates one design inside a worker process.

    Inputs:
    --> theta [np.ndarray]: rod permittivities [unitless]

    Returns:
    --> tuple[np.ndarray, float]: receiver pattern and match of the design [unitless]
    """
    env = _worker_environment
    env.theta = np.array(theta, dtype=float)
    env._simulate_current_design()
    return env.receiver_pattern, env.match


class ParallelUpdateEnvironments:
    """
    Several update-MDP episodes stepped together, with their simulations run in parallel on a worker pool.
    Follows the same state and reward definitions as UpdateEnvironment.
    """

    def __init__(self, pool: Pool, num_episodes: int, environment_name: str, horizon: int = HORIZON,
                 step_size: float = 0.5, start_noise_std: float = 0.25):
        """
        Inputs:
        --> pool [Pool]: worker pool created with _initialize_worker
        --> num_episodes [int]: episodes stepped together [episodes]
        --> environment_name [str]: a key of ENVIRONMENT_CONFIGS [unitless]
        --> horizon [int]: updates per episode, T [updates]
        --> step_size [float]: amount added to or subtracted from a rod by one update, epsilon [unitless]
        --> start_noise_std [float]: noise of the random initialization of every episode [unitless]
        """
        self.pool, self.num_episodes = pool, num_episodes
        self.horizon, self.step_size, self.start_noise_std = horizon, step_size, start_noise_std

        sizes = UpdateEnvironment(environment_name, TASK, horizon)
        self.num_rods = sizes.num_rods
        self.state_size, self.num_actions = sizes.state_size, sizes.num_actions
        self.simulations_used = 0

    def _build_states(self) -> np.ndarray:
        """
        Builds the MDP state of every episode from its current design and receiver pattern.

        Returns:
        --> states [np.ndarray]: one state per row, shape (num_episodes, state_size) [unitless]
        """
        return np.array([build_state(self.thetas[episode], self.receiver_patterns[episode],
                                     self.updates_made, self.horizon) for episode in range(self.num_episodes)])

    def _simulate_all(self) -> None:
        """
        Simulates the current design of every episode in parallel, one simulation each, and stores the
        resulting receiver patterns and matches.

        Returns:
        --> None: updates self.receiver_patterns and self.matches in place
        """
        results = self.pool.map(_simulate_in_worker, list(self.thetas))
        self.simulations_used += self.num_episodes
        self.receiver_patterns = np.array([result[0] for result in results])
        self.matches = np.array([result[1] for result in results])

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
            start_thetas = [create_start_design(self.num_rods, rng, noise_std=self.start_noise_std)
                            for _ in range(self.num_episodes)]
        self.thetas = np.array(start_thetas, dtype=float)
        self.updates_made = 0
        self._simulate_all()
        self.start_matches = self.matches.copy()
        return self._build_states()

    def restart_episode_counter(self) -> np.ndarray:
        """
        Starts new episodes from the current designs without simulating them again, which the
        deterministic simulator makes unnecessary. Used to run the policy for more than one episode.

        Returns:
        --> states [np.ndarray]: shape (num_episodes, state_size) [unitless]
        """
        self.updates_made = 0
        return self._build_states()

    def step(self, actions: list[int]) -> tuple[np.ndarray, np.ndarray, bool]:
        """
        Applies one update to every episode and simulates all new designs in parallel.

        Inputs:
        --> actions [list[int]]: one action index per episode [unitless]

        Returns:
        --> tuple[np.ndarray, np.ndarray, bool]: next states, rewards, and whether the episodes have ended
        """
        matches_before = self.matches.copy()
        for episode, action in enumerate(actions):
            rod, sign = decode_action(action)
            self.thetas[episode, rod] = np.clip(self.thetas[episode, rod] + sign * self.step_size,
                                                PERMITTIVITY_MIN, PERMITTIVITY_MAX)
        self._simulate_all()
        self.updates_made += 1
        rewards = REWARD_SCALE * (self.matches - matches_before)
        return self._build_states(), rewards, self.updates_made >= self.horizon


def train_policy(environment_name: str, output_dir: Path, checkpoint_path: Path, minutes: float,
                 max_episodes: int, num_workers: int) -> None:
    """
    Trains the DQN update policy for up to the given wall-clock time, resuming from the checkpoint if there
    is one, and appends the statistics of every round of episodes to train_log.jsonl.

    Important Notes:
    --> Every round runs num_workers episodes together. After every parallel step, all transitions go
        into the replay buffer and the agent takes UPDATES_PER_STEP gradient steps.

    Inputs:
    --> environment_name [str]: a key of ENVIRONMENT_CONFIGS [unitless]
    --> output_dir [Path]: folder for train_log.jsonl
    --> checkpoint_path [Path]: checkpoint to resume from and to write at the end
    --> minutes [float]: wall-clock limit of this call [minutes]
    --> max_episodes [int]: training stops once this many episodes have been trained [episodes]
    --> num_workers [int]: episodes, and simulations, run in parallel [episodes]

    Returns:
    --> None: writes the checkpoint and the training log
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    end_time = time.time() + 60 * minutes

    with Pool(num_workers, initializer=_initialize_worker, initargs=(environment_name,)) as pool:
        environments = ParallelUpdateEnvironments(pool, num_workers, environment_name)
        agent = DQNAgent(environments.state_size, environments.num_actions, seed=0)

        # Step 1. Resume from the checkpoint if there is one
        episodes_trained = 0
        if checkpoint_path.exists():
            episodes_trained = int(agent.load_checkpoint(checkpoint_path)["episodes"])
        rng = np.random.default_rng(TRAINING_SEED_OFFSET + episodes_trained)

        # Step 2. Train in rounds of num_workers parallel episodes
        while episodes_trained < max_episodes and time.time() < end_time:
            states = environments.reset(rng)
            losses, done = [], False
            while not done:
                actions = [agent.choose_action(state) for state in states]
                next_states, rewards, done = environments.step(actions)
                for episode in range(num_workers):
                    agent.replay_buffer.add(states[episode], actions[episode], rewards[episode],
                                            next_states[episode], done)
                agent.environment_steps += num_workers
                for _ in range(UPDATES_PER_STEP):
                    loss = agent.train_on_minibatch()
                    if loss is not None:
                        losses.append(loss)
                states = next_states

            # Step 3. Log this round of episodes (key names are read by the figure scripts)
            episodes_trained += num_workers
            with (output_dir / "train_log.jsonl").open("a") as log_file:
                log_file.write(json.dumps({
                    "episodes": episodes_trained,
                    "env_steps": agent.environment_steps,
                    "epsilon": round(agent.compute_epsilon(), 4),
                    "start_match": float(environments.start_matches.mean()),
                    "final_match": float(environments.matches.mean()),
                    "improvement": float((environments.matches - environments.start_matches).mean()),
                    "loss": float(np.mean(losses)) if losses else None,
                }) + "\n")

        # Step 4. Save the checkpoint, so that the next call resumes here
        agent.save_checkpoint(checkpoint_path, extra={"episodes": episodes_trained})
    print(f"[train] episodes={episodes_trained} env_steps={agent.environment_steps} "
          f"epsilon={agent.compute_epsilon():.3f}", flush=True)


def evaluate_policy(environment_name: str, checkpoint_path: Path, num_starts: int, num_workers: int,
                    simulation_budget: int) -> list[list[float]]:
    """
    Runs the trained policy greedily from every held-out start design. When the budget exceeds one
    episode, the policy keeps going in back-to-back episodes of HORIZON updates, each continuing from the
    design the previous one ended on, so that every state stays in the range the policy was trained on.

    Important Notes:
    --> The cost is one simulation for the start design plus one per update, so simulation_budget = 26
        is exactly one episode of 25 updates.

    Inputs:
    --> environment_name [str]: a key of ENVIRONMENT_CONFIGS [unitless]
    --> checkpoint_path [Path]: trained policy
    --> num_starts [int]: held-out start designs [designs]
    --> num_workers [int]: simulations run in parallel [workers]
    --> simulation_budget [int]: simulations per start design, including the start design [simulations]

    Returns:
    --> curves [list[list[float]]]: best match after every simulation, one list per start design
    """
    start_designs = create_held_out_start_designs(environment_name, num_starts)
    with Pool(num_workers, initializer=_initialize_worker, initargs=(environment_name,)) as pool:
        environments = ParallelUpdateEnvironments(pool, num_starts, environment_name)
        agent = DQNAgent(environments.state_size, environments.num_actions, seed=0)
        agent.load_checkpoint(checkpoint_path)

        states = environments.reset(None, start_thetas=start_designs)
        best_matches = environments.matches.copy()
        curves = [[float(match)] for match in best_matches]
        for _ in range(simulation_budget - 1):
            if environments.updates_made >= HORIZON:
                states = environments.restart_episode_counter()
            actions = [agent.choose_action(state, greedy=True) for state in states]
            states, _, _ = environments.step(actions)
            best_matches = np.maximum(best_matches, environments.matches)
            for start in range(num_starts):
                curves[start].append(float(best_matches[start]))
    return curves


def evaluate_baselines(environment_name: str, output_dir: Path, num_starts: int, simulation_budget: int,
                       method_names: list[str]) -> None:
    """
    Runs the baselines from the same held-out start designs as the policy, writing one eval_{method}.json
    per method. Resumes per start design, so an interrupted call loses little.

    Important Notes:
    --> Random search ignores the start design, so before its first log point its curve is set to the
        match of the held-out start design.

    Inputs:
    --> environment_name [str]: a key of ENVIRONMENT_CONFIGS [unitless]
    --> output_dir [Path]: folder for the eval_{method}.json files
    --> num_starts [int]: held-out start designs [designs]
    --> simulation_budget [int]: simulations per start design [simulations]
    --> method_names [list[str]]: keys of BASELINE_METHODS, e.g. ["lookahead", "cem", "random"]

    Returns:
    --> None: writes the results files
    """
    start_designs = create_held_out_start_designs(environment_name, num_starts)
    simulation_counts = np.arange(1, simulation_budget + 1)

    for method_name in method_names:
        results_path = output_dir / f"eval_{method_name}.json"
        record = json.loads(results_path.read_text()) if results_path.exists() else {
            "method": method_name, "task": TASK, "env": environment_name,
            "budget": simulation_budget, "curves": []}

        # Step 1. One run per held-out start design, skipping the ones already done
        for start in range(len(record["curves"]), num_starts):
            start_argument = {} if method_name == "random" else {"start_theta": start_designs[start]}
            history = BASELINE_METHODS[method_name](environment_name, TASK, simulation_budget, seed=start,
                                                    **start_argument)
            curve = convert_history_to_curve(history, simulation_counts)
            if method_name == "random":
                start_match = evaluate_design(start_designs[start], environment_name, TASK)
                curve = np.where(np.isnan(curve), start_match, np.maximum(curve, start_match))
            record["curves"].append([float(match) for match in curve])

            # Step 2. Save after every start design
            results_path.write_text(json.dumps(record))
            print(f"[baseline] {method_name} start {start}: {curve[-1]:.4f}", flush=True)


def evaluate_handoff(environment_name: str, output_dir: Path, checkpoint_path: Path, num_starts: int,
                     simulation_budget: int, handoff_method: str, run_tag: str) -> None:
    """
    Evaluates the hand-off: the policy makes HORIZON updates from every held-out start design, then a
    baseline continues from the best design the policy found for the rest of the budget. Writes
    eval_handoff_{handoff_method}_{run_tag}.json and resumes per start design.

    Important Notes:
    --> The policy's curve fills the first HORIZON + 1 simulations and the baseline's curve is appended
        after it. The baseline evaluates its start design once more, and that simulation is counted.

    Inputs:
    --> environment_name [str]: a key of ENVIRONMENT_CONFIGS [unitless]
    --> output_dir [Path]: folder for the results file
    --> checkpoint_path [Path]: trained policy
    --> num_starts [int]: held-out start designs [designs]
    --> simulation_budget [int]: total simulations per start design, policy and baseline [simulations]
    --> handoff_method [str]: "lookahead" or "cem" [unitless]
    --> run_tag [str]: label in the file name, e.g. "runA" [unitless]

    Returns:
    --> None: writes the results file
    """
    start_designs = create_held_out_start_designs(environment_name, num_starts)
    results_path = output_dir / f"eval_handoff_{handoff_method}_{run_tag}.json"
    record = json.loads(results_path.read_text()) if results_path.exists() else {
        "method": f"dqn+{handoff_method}", "run": run_tag, "task": TASK, "env": environment_name,
        "budget": simulation_budget, "horizon": HORIZON, "curves": []}

    env = UpdateEnvironment(environment_name, TASK, HORIZON)
    agent = DQNAgent(env.state_size, env.num_actions, seed=0)
    agent.load_checkpoint(checkpoint_path)

    for start in range(len(record["curves"]), num_starts):
        # Step 1. The policy's episode, keeping track of the best design it reaches
        state = env.reset(None, start_theta=start_designs[start])
        best_match, best_theta = env.match, env.theta.copy()
        curve = [best_match]
        done = False
        while not done:
            state, _, done = env.step(agent.choose_action(state, greedy=True))
            if env.match > best_match:
                best_match, best_theta = env.match, env.theta.copy()
            curve.append(best_match)

        # Step 2. The baseline continues from the policy's best design
        remaining_budget = simulation_budget - len(curve)
        history = BASELINE_METHODS[handoff_method](environment_name, TASK, remaining_budget, seed=start,
                                                   start_theta=best_theta)
        baseline_curve = convert_history_to_curve(history, np.arange(1, remaining_budget + 1))
        baseline_curve = np.maximum(np.nan_to_num(baseline_curve, nan=best_match), best_match)
        curve += [float(match) for match in baseline_curve]

        record["curves"].append(curve)
        results_path.write_text(json.dumps(record))
        print(f"[handoff] {handoff_method} {run_tag} start {start}: "
              f"{curve[len(curve) - remaining_budget - 1]:.4f} -> {curve[-1]:.4f}", flush=True)


def main():
    """
    Reads the command-line arguments and runs the chosen mode:
    --> train: trains the policy and writes checkpoint.npz and train_log.jsonl
    --> evaluate_policy: one episode of 25 updates per held-out start design, writes eval_dqn_T25.json
    --> evaluate_policy_full_budget: the policy alone for the whole budget, writes eval_dqn_chained{budget}.json
    --> evaluate_baselines: the baselines from the same start designs, writes eval_{method}.json
    --> evaluate_handoff: the policy followed by a baseline, writes eval_handoff_{method}_{run_tag}.json

    Returns:
    --> None: every mode writes its results into --output-dir
    """
    # Step 1. Command-line arguments
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["train", "evaluate_policy", "evaluate_policy_full_budget",
                                         "evaluate_baselines", "evaluate_handoff"])
    parser.add_argument("--environment", default="grid_6x6", help="a key of ENVIRONMENT_CONFIGS")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "exp3_dqn")
    parser.add_argument("--checkpoint", type=Path, help="defaults to <output-dir>/checkpoint.npz")
    parser.add_argument("--minutes", type=float, default=2.5, help="training wall-clock limit per call")
    parser.add_argument("--episodes", type=int, default=800, help="training stops at this many episodes")
    parser.add_argument("--workers", type=int, default=4, help="parallel episodes / simulations")
    parser.add_argument("--starts", type=int, default=10, help="held-out start designs")
    parser.add_argument("--simulation-budget", type=int, default=250, help="simulations per start design")
    parser.add_argument("--methods", default="lookahead,cem,random", help="baselines to evaluate")
    parser.add_argument("--handoff-to", default="lookahead", choices=["lookahead", "cem"])
    parser.add_argument("--run-tag", default="runA", help="label of the hand-off results file")
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.checkpoint or output_dir / "checkpoint.npz"

    # Step 2. Run the chosen mode
    if args.mode == "train":
        train_policy(args.environment, output_dir, checkpoint_path, args.minutes, args.episodes, args.workers)

    elif args.mode == "evaluate_policy":
        curves = evaluate_policy(args.environment, checkpoint_path, args.starts, args.workers, HORIZON + 1)
        (output_dir / f"eval_dqn_T{HORIZON}.json").write_text(json.dumps(
            {"method": "dqn", "task": TASK, "env": args.environment, "horizon": HORIZON, "curves": curves}))
        print(f"[evaluate_policy] start {np.mean([c[0] for c in curves]):.4f} -> "
              f"best {np.mean([c[-1] for c in curves]):.4f} in {HORIZON} updates", flush=True)

    elif args.mode == "evaluate_policy_full_budget":
        curves = evaluate_policy(args.environment, checkpoint_path, args.starts, args.workers,
                                 args.simulation_budget)
        (output_dir / f"eval_dqn_chained{args.simulation_budget}.json").write_text(json.dumps(
            {"method": "dqn_chained", "task": TASK, "env": args.environment, "horizon": HORIZON,
             "budget": args.simulation_budget, "curves": curves}))
        print(f"[evaluate_policy_full_budget] start {np.mean([c[0] for c in curves]):.4f} -> "
              f"best {np.mean([c[-1] for c in curves]):.4f} in {args.simulation_budget} simulations", flush=True)

    elif args.mode == "evaluate_baselines":
        evaluate_baselines(args.environment, output_dir, args.starts, args.simulation_budget,
                           args.methods.split(","))

    else:
        evaluate_handoff(args.environment, output_dir, checkpoint_path, args.starts, args.simulation_budget,
                         args.handoff_to, args.run_tag)


if __name__ == "__main__":
    main()
