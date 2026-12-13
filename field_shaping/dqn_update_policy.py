"""
dqn_update_policy.py

Reinforcement learning (Algorithms for Decision Making, ch. 17): the update MDP and a deep Q-network (DQN) that
learns an update policy for it. The Q-network is a small numpy MLP with its own backpropagation and Adam, so it
runs anywhere phos_simulation runs, without torch.

The update MDP, around one fixed target pattern:
--> state: rod permittivities scaled to [0, 1], the current receiver pattern, and the fraction of the episode left
--> action: one of 2 * num_rods updates, (rod, +step_size) or (rod, -step_size)
--> reward: 10 * (match after the update - match before it), so an episode's rewards sum to 10 * its improvement
--> episode: horizon updates from a randomly initialized start design, one simulation per update

@selin (w/ Claude Opus 5.5)
12/13/2026
"""


import numpy as np

from field_shaping.problem import (ENVIRONMENT_CONFIGS, PERMITTIVITY_MAX, PERMITTIVITY_MIN,
                                   apply_design_to_environment, build_environment, compute_cosine_match,
                                   create_start_design, create_target_pattern, measure_receiver_pattern)

# ============================================================
# Update MDP Settings
# ============================================================
REWARD_SCALE = 10.0           # reward = REWARD_SCALE * change in match [unitless]
HELD_OUT_SEED = 99_999        # seed of the held-out start designs, never used in training [unitless]
START_NOISE_STD = 0.25        # noise of the random initialization around the uniform start design [unitless]


def decode_action(action: int) -> tuple[int, float]:
    """
    Converts an action index into the rod it updates and the direction of the update.

    Inputs:
    --> action [int]: action index in [0, 2 * num_rods) [unitless]

    Returns:
    --> tuple[int, float]: rod index in theta, and +1.0 for even actions or -1.0 for odd actions [unitless]
    """
    rod = action // 2
    sign = 1.0 if action % 2 == 0 else -1.0
    return rod, sign


def build_state(theta: np.ndarray, receiver_pattern: np.ndarray, updates_made: int, horizon: int) -> np.ndarray:
    """
    Builds the MDP state from the current design, its receiver pattern and the progress through the episode.

    Inputs:
    --> theta [np.ndarray]: rod permittivities [unitless]
    --> receiver_pattern [np.ndarray]: unit-length receiver pattern of theta [unitless]
    --> updates_made [int]: updates made so far in the episode [updates]
    --> horizon [int]: updates per episode, T [updates]

    Returns:
    --> state [np.ndarray]: length num_rods + num_receivers + 1 [unitless]
    """
    scaled_theta = (theta - PERMITTIVITY_MIN) / (PERMITTIVITY_MAX - PERMITTIVITY_MIN)
    fraction_remaining = 1.0 - updates_made / horizon
    return np.concatenate([scaled_theta, receiver_pattern, [fraction_remaining]])


def create_held_out_start_designs(environment_name: str, num_starts: int) -> list[np.ndarray]:
    """
    Creates the held-out start designs every trained policy and baseline is evaluated on. They are drawn
    from the training start distribution, but with a seed that is never used during training.

    Inputs:
    --> environment_name [str]: a key of ENVIRONMENT_CONFIGS [unitless]
    --> num_starts [int]: number of start designs [designs]

    Returns:
    --> start_designs [list[np.ndarray]]: num_starts designs, always the same for a given environment
    """
    rng = np.random.default_rng(HELD_OUT_SEED)
    num_rods = ENVIRONMENT_CONFIGS[environment_name]["num_rods"] ** 2
    return [create_start_design(num_rods, rng, noise_std=START_NOISE_STD) for _ in range(num_starts)]


class UpdateEnvironment:
    """
    The update MDP around one fixed target pattern, with one persistent simulator environment that is
    reused across episodes. Every step costs exactly one simulation.
    """

    def __init__(self, environment_name: str = "grid_6x6", task: str = "pattern", horizon: int = 25,
                 step_size: float = 0.5, start_noise_std: float = START_NOISE_STD):
        """
        Inputs:
        --> environment_name [str]: a key of ENVIRONMENT_CONFIGS [unitless]
        --> task [str]: "focus" or "pattern" [unitless]
        --> horizon [int]: updates per episode, T [updates]
        --> step_size [float]: amount added to or subtracted from a rod by one update, epsilon [unitless]
        --> start_noise_std [float]: noise of the random initialization of every episode [unitless]
        """
        self.environment_name = environment_name
        self.task = task
        self.horizon = horizon
        self.step_size = step_size
        self.start_noise_std = start_noise_std

        self.env = build_environment(environment_name)
        self.num_rods = self.env.grid.num_rods_x * self.env.grid.num_rods_y
        self.target_pattern = create_target_pattern(self.env, task)
        self.num_actions = 2 * self.num_rods
        self.state_size = self.num_rods + len(self.target_pattern) + 1
        self.simulations_used = 0

    def _simulate_current_design(self) -> None:
        """
        Simulates the current design once and stores its receiver pattern and match.

        Returns:
        --> None: updates self.receiver_pattern and self.match in place
        """
        apply_design_to_environment(self.env, self.theta)
        self.simulations_used += 1
        self.receiver_pattern = measure_receiver_pattern(self.env)
        self.match = compute_cosine_match(self.receiver_pattern, self.target_pattern)

    def reset(self, rng: np.random.Generator | None, start_theta: np.ndarray | None = None) -> np.ndarray:
        """
        Starts an episode from a randomly initialized start design, or from a given one.

        Inputs:
        --> rng [np.random.Generator | None]: random generator for the random initialization
        --> start_theta [np.ndarray | None]: start design to use instead, e.g. a held-out start design

        Returns:
        --> state [np.ndarray]: first state of the episode [unitless]
        """
        if start_theta is None:
            start_theta = create_start_design(self.num_rods, rng, noise_std=self.start_noise_std)
        self.theta = np.array(start_theta, dtype=float)
        self.updates_made = 0
        self._simulate_current_design()
        self.start_match = self.match
        return build_state(self.theta, self.receiver_pattern, self.updates_made, self.horizon)

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        """
        Applies one update, simulates the new design once and returns the transition.

        Inputs:
        --> action [int]: action index in [0, num_actions), see decode_action [unitless]

        Returns:
        --> tuple[np.ndarray, float, bool]: next state, reward, and whether the episode has ended
        """
        # Step 1. Apply the update, clipped to the design range
        rod, sign = decode_action(action)
        match_before = self.match
        self.theta[rod] = np.clip(self.theta[rod] + sign * self.step_size, PERMITTIVITY_MIN, PERMITTIVITY_MAX)

        # Step 2. One simulation to observe the effect of the update
        self._simulate_current_design()
        self.updates_made += 1
        reward = REWARD_SCALE * (self.match - match_before)
        done = self.updates_made >= self.horizon
        return build_state(self.theta, self.receiver_pattern, self.updates_made, self.horizon), reward, done


class QNetwork:
    """
    A two-hidden-layer MLP with ReLU activations that maps a state to one Q-value per action, trained with
    its own backpropagation and Adam.
    """

    def __init__(self, input_size: int, output_size: int, hidden_size: int = 128, seed: int = 0):
        """
        Inputs:
        --> input_size [int]: state size [unitless]
        --> output_size [int]: number of actions [unitless]
        --> hidden_size [int]: units per hidden layer [unitless]
        --> seed [int]: seed of the weight initialization [unitless]
        """
        rng = np.random.default_rng(seed)

        def initialize_weights(num_inputs, num_outputs):
            # He initialization, suited to ReLU layers
            return rng.normal(0, np.sqrt(2.0 / num_inputs), size=(num_inputs, num_outputs))

        # Parameter names are also the checkpoint keys, so they stay W1..b3
        self.params = {
            "W1": initialize_weights(input_size, hidden_size), "b1": np.zeros(hidden_size),
            "W2": initialize_weights(hidden_size, hidden_size), "b2": np.zeros(hidden_size),
            "W3": initialize_weights(hidden_size, output_size) * 0.1, "b3": np.zeros(output_size),
        }
        self.adam_first_moments = {name: np.zeros_like(value) for name, value in self.params.items()}
        self.adam_second_moments = {name: np.zeros_like(value) for name, value in self.params.items()}
        self.adam_step_count = 0

    def forward(self, states: np.ndarray) -> np.ndarray:
        """
        Computes the Q-values of a batch of states, caching the activations for backpropagation.

        Inputs:
        --> states [np.ndarray]: shape (batch_size, input_size) [unitless]

        Returns:
        --> q_values [np.ndarray]: shape (batch_size, output_size) [unitless]
        """
        params = self.params
        self.inputs = states
        self.pre_activations_1 = states @ params["W1"] + params["b1"]
        self.hidden_1 = np.maximum(self.pre_activations_1, 0)
        self.pre_activations_2 = self.hidden_1 @ params["W2"] + params["b2"]
        self.hidden_2 = np.maximum(self.pre_activations_2, 0)
        return self.hidden_2 @ params["W3"] + params["b3"]

    def backward_and_update(self, q_value_gradients: np.ndarray, learning_rate: float = 1e-3,
                            beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8,
                            max_gradient_norm: float = 10.0) -> None:
        """
        Backpropagates the gradient of the loss with respect to the Q-values through the network and takes
        one Adam step. Must follow a call to forward on the same batch.

        Inputs:
        --> q_value_gradients [np.ndarray]: d loss / d Q-values, shape (batch_size, output_size) [unitless]
        --> learning_rate [float]: Adam step size [unitless]
        --> beta1 [float]: Adam decay rate of the first moment [unitless]
        --> beta2 [float]: Adam decay rate of the second moment [unitless]
        --> eps [float]: Adam constant that avoids division by zero [unitless]
        --> max_gradient_norm [float]: the global gradient norm is clipped to this value [unitless]

        Returns:
        --> None: updates self.params in place
        """
        params = self.params

        # Step 1. Backpropagate through the three layers
        gradients = {}
        gradients["W3"] = self.hidden_2.T @ q_value_gradients
        gradients["b3"] = q_value_gradients.sum(0)
        hidden_2_gradients = q_value_gradients @ params["W3"].T * (self.pre_activations_2 > 0)
        gradients["W2"] = self.hidden_1.T @ hidden_2_gradients
        gradients["b2"] = hidden_2_gradients.sum(0)
        hidden_1_gradients = hidden_2_gradients @ params["W2"].T * (self.pre_activations_1 > 0)
        gradients["W1"] = self.inputs.T @ hidden_1_gradients
        gradients["b1"] = hidden_1_gradients.sum(0)

        # Step 2. Clip the global gradient norm
        gradient_norm = np.sqrt(sum(float((gradient ** 2).sum()) for gradient in gradients.values()))
        if gradient_norm > max_gradient_norm:
            gradients = {name: gradient * (max_gradient_norm / gradient_norm) for name, gradient in gradients.items()}

        # Step 3. Adam update
        self.adam_step_count += 1
        for name in params:
            self.adam_first_moments[name] = beta1 * self.adam_first_moments[name] + (1 - beta1) * gradients[name]
            self.adam_second_moments[name] = beta2 * self.adam_second_moments[name] + (1 - beta2) * gradients[name] ** 2
            first_moment = self.adam_first_moments[name] / (1 - beta1 ** self.adam_step_count)
            second_moment = self.adam_second_moments[name] / (1 - beta2 ** self.adam_step_count)
            params[name] -= learning_rate * first_moment / (np.sqrt(second_moment) + eps)

    def copy_parameters_from(self, other: "QNetwork") -> None:
        """
        Copies the parameters of another network into this one, e.g. to sync the target network.

        Inputs:
        --> other [QNetwork]: network with the same layer sizes

        Returns:
        --> None: replaces self.params in place
        """
        self.params = {name: value.copy() for name, value in other.params.items()}


class ReplayBuffer:
    """
    Fixed-size ring buffer of (state, action, reward, next_state, done) transitions. Once full, every new
    transition overwrites the oldest one.
    """

    def __init__(self, capacity: int, state_size: int):
        """
        Inputs:
        --> capacity [int]: maximum number of transitions kept [transitions]
        --> state_size [int]: state size [unitless]
        """
        self.states = np.zeros((capacity, state_size))
        self.actions = np.zeros(capacity, dtype=int)
        self.rewards = np.zeros(capacity)
        self.next_states = np.zeros((capacity, state_size))
        self.dones = np.zeros(capacity)
        self.capacity, self.size, self.next_index = capacity, 0, 0

    def add(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        """
        Stores one transition.

        Inputs:
        --> state [np.ndarray]: state before the action [unitless]
        --> action [int]: action taken [unitless]
        --> reward [float]: reward received [unitless]
        --> next_state [np.ndarray]: state after the action [unitless]
        --> done [bool]: whether the action ended the episode [unitless]

        Returns:
        --> None: alters the buffer in place
        """
        index = self.next_index
        self.states[index], self.actions[index], self.rewards[index] = state, action, reward
        self.next_states[index], self.dones[index] = next_state, float(done)
        self.next_index = (index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, rng: np.random.Generator, batch_size: int) -> tuple[np.ndarray, ...]:
        """
        Samples a minibatch of stored transitions uniformly, with replacement.

        Inputs:
        --> rng [np.random.Generator]: random generator
        --> batch_size [int]: transitions per minibatch [transitions]

        Returns:
        --> tuple[np.ndarray, ...]: states, actions, rewards, next_states and dones of the minibatch
        """
        indices = rng.integers(0, self.size, size=batch_size)
        return (self.states[indices], self.actions[indices], self.rewards[indices],
                self.next_states[indices], self.dones[indices])


class DQNAgent:
    """
    Q-learning with a neural network approximation of the action-value function, experience replay and a
    target network, using the Double-DQN target: the online network picks the next action and the target
    network scores it.
    """

    def __init__(self, state_size: int, num_actions: int, discount: float = 0.95, learning_rate: float = 1e-3,
                 batch_size: int = 64, replay_capacity: int = 20000, target_sync_interval: int = 250,
                 hidden_size: int = 128, epsilon_start: float = 1.0, epsilon_end: float = 0.05,
                 epsilon_decay_steps: int = 15000, seed: int = 0):
        """
        Inputs:
        --> state_size [int]: state size [unitless]
        --> num_actions [int]: number of actions [unitless]
        --> discount [float]: discount factor, gamma [unitless]
        --> learning_rate [float]: Adam step size of the Q-network [unitless]
        --> batch_size [int]: transitions per minibatch [transitions]
        --> replay_capacity [int]: transitions kept in the replay buffer [transitions]
        --> target_sync_interval [int]: gradient steps between target network syncs [steps]
        --> hidden_size [int]: units per hidden layer [unitless]
        --> epsilon_start [float]: exploration rate at the start of training [unitless]
        --> epsilon_end [float]: exploration rate after epsilon_decay_steps [unitless]
        --> epsilon_decay_steps [int]: environment steps over which epsilon decays linearly [steps]
        --> seed [int]: random seed [unitless]
        """
        self.rng = np.random.default_rng(seed)
        self.q_network = QNetwork(state_size, num_actions, hidden_size, seed)
        self.target_network = QNetwork(state_size, num_actions, hidden_size, seed)
        self.target_network.copy_parameters_from(self.q_network)
        self.replay_buffer = ReplayBuffer(replay_capacity, state_size)
        self.num_actions = num_actions
        self.discount, self.learning_rate, self.batch_size = discount, learning_rate, batch_size
        self.target_sync_interval = target_sync_interval
        self.epsilon_start, self.epsilon_end = epsilon_start, epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.environment_steps, self.gradient_steps = 0, 0

    def compute_epsilon(self) -> float:
        """
        Returns the current exploration rate, decayed linearly from epsilon_start to epsilon_end.

        Returns:
        --> epsilon [float]: probability of taking a random action [unitless]
        """
        decay_fraction = min(1.0, self.environment_steps / self.epsilon_decay_steps)
        return self.epsilon_start + decay_fraction * (self.epsilon_end - self.epsilon_start)

    def choose_action(self, state: np.ndarray, greedy: bool = False) -> int:
        """
        Chooses an action epsilon-greedily, or always greedily for evaluation.

        Inputs:
        --> state [np.ndarray]: current state [unitless]
        --> greedy [bool]: if True, always takes the action with the highest Q-value [unitless]

        Returns:
        --> action [int]: action index [unitless]
        """
        if not greedy and self.rng.random() < self.compute_epsilon():
            return int(self.rng.integers(self.num_actions))
        return int(self.q_network.forward(state[None, :])[0].argmax())

    def train_on_minibatch(self) -> float | None:
        """
        Takes one gradient step on a minibatch from the replay buffer, minimizing the Huber loss of the
        temporal-difference error.

        Important Notes:
        --> Training waits until the buffer holds at least 500 transitions.

        Returns:
        --> loss [float | None]: mean Huber loss of the minibatch, or None if the buffer is still too small
        """
        if self.replay_buffer.size < max(self.batch_size, 500):
            return None
        rows = np.arange(self.batch_size)

        # Step 1. Double-DQN targets: the online network picks the next action, the target network scores it
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.rng, self.batch_size)
        next_actions = self.q_network.forward(next_states).argmax(1)
        next_q_values = self.target_network.forward(next_states)[rows, next_actions]
        targets = rewards + self.discount * (1.0 - dones) * next_q_values

        # Step 2. Temporal-difference error on the actions that were taken
        q_values = self.q_network.forward(states)
        td_errors = q_values[rows, actions] - targets

        # Step 3. The Huber loss gradient is the TD error clipped to [-1, 1]
        q_value_gradients = np.zeros_like(q_values)
        q_value_gradients[rows, actions] = np.clip(td_errors, -1.0, 1.0) / self.batch_size
        self.q_network.backward_and_update(q_value_gradients, learning_rate=self.learning_rate)

        # Step 4. Periodically sync the target network
        self.gradient_steps += 1
        if self.gradient_steps % self.target_sync_interval == 0:
            self.target_network.copy_parameters_from(self.q_network)

        huber_losses = np.where(np.abs(td_errors) <= 1, 0.5 * td_errors ** 2, np.abs(td_errors) - 0.5)
        return float(huber_losses.mean())

    def save_checkpoint(self, path, extra: dict | None = None) -> None:
        """
        Saves the networks, the Adam state, the replay buffer and the counters, so that training can resume.

        Important Notes:
        --> The key names in the file are those of the original checkpoints, so all saved runs still load.

        Inputs:
        --> path [str | Path]: .npz file to write
        --> extra [dict | None]: additional values to store, e.g. {"episodes": 800}

        Returns:
        --> None: writes the file
        """
        replay = self.replay_buffer
        data = {f"q_{name}": value for name, value in self.q_network.params.items()}
        data.update({f"qt_{name}": value for name, value in self.target_network.params.items()})
        data.update({f"m_{name}": value for name, value in self.q_network.adam_first_moments.items()})
        data.update({f"v_{name}": value for name, value in self.q_network.adam_second_moments.items()})
        data.update({"rb_s": replay.states, "rb_a": replay.actions, "rb_r": replay.rewards,
                     "rb_s2": replay.next_states, "rb_d": replay.dones,
                     "counters": np.array([replay.size, replay.next_index, self.environment_steps,
                                           self.gradient_steps, self.q_network.adam_step_count])})
        for name, value in (extra or {}).items():
            data[f"extra_{name}"] = np.asarray(value)
        np.savez(path, **data)

    def load_checkpoint(self, path) -> dict:
        """
        Loads a checkpoint written by save_checkpoint.

        Inputs:
        --> path [str | Path]: .npz file to read

        Returns:
        --> extra [dict]: the additional values stored with the checkpoint, e.g. {"episodes": 800}
        """
        checkpoint = np.load(path, allow_pickle=False)
        replay = self.replay_buffer
        for name in self.q_network.params:
            self.q_network.params[name] = checkpoint[f"q_{name}"]
            self.target_network.params[name] = checkpoint[f"qt_{name}"]
            self.q_network.adam_first_moments[name] = checkpoint[f"m_{name}"]
            self.q_network.adam_second_moments[name] = checkpoint[f"v_{name}"]
        replay.states, replay.actions, replay.rewards = checkpoint["rb_s"], checkpoint["rb_a"], checkpoint["rb_r"]
        replay.next_states, replay.dones = checkpoint["rb_s2"], checkpoint["rb_d"]
        size, next_index, environment_steps, gradient_steps, adam_step_count = checkpoint["counters"]
        replay.size, replay.next_index = int(size), int(next_index)
        self.environment_steps, self.gradient_steps = int(environment_steps), int(gradient_steps)
        self.q_network.adam_step_count = int(adam_step_count)
        return {key[len("extra_"):]: checkpoint[key] for key in checkpoint.files if key.startswith("extra_")}
