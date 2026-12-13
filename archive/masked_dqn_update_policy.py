"""
masked_dqn_update_policy.py

ARCHIVED, not used in the paper. A second version of the DQN update policy, with the same update MDP and target
as field_shaping/dqn_update_policy.py and four changes made after analyzing what the first version learned:
--> fine updates: every rod can be changed by +/-0.5 (coarse) or +/-0.1 (fine), for small final corrections
--> a stop action: the policy can end the episode when more updates won't help, at no simulation cost
--> action masking: updates that would push a rod past its bound do nothing, and the first version got stuck
    repeating them, so they are masked out both when choosing actions and when computing targets
--> a small cost per update (-0.02 reward, i.e. 0.002 match), which discourages pointless updates and makes
    stopping learnable

@selin (w/ Claude Opus 5.5)
12/13/2026
"""


import numpy as np

from field_shaping.dqn_update_policy import DQNAgent

# ============================================================
# Action Space
# ============================================================
# The four update sizes per rod, in action order; one stop action follows all rods
UPDATE_SIZES = np.array([+0.5, -0.5, +0.1, -0.1])     # [unitless]
UPDATE_COST = 0.02                                    # reward subtracted per update [unitless]
BOUND_TOLERANCE = 1e-9                                # a scaled rod this close to 0 or 1 is at its bound [unitless]


def count_actions(num_rods: int) -> int:
    """
    Returns the number of actions: four update sizes for every rod, plus the stop action.

    Inputs:
    --> num_rods [int]: number of rods [rods]

    Returns:
    --> num_actions [int]: len(UPDATE_SIZES) * num_rods + 1 [unitless]
    """
    return len(UPDATE_SIZES) * num_rods + 1


def decode_action(action: int, num_rods: int) -> tuple[int, float] | None:
    """
    Converts an action index into the rod it updates and the size of the update, or None for the stop action.

    Inputs:
    --> action [int]: action index in [0, len(UPDATE_SIZES) * num_rods] [unitless]
    --> num_rods [int]: number of rods [rods]

    Returns:
    --> tuple[int, float] | None: rod index and update size [unitless], or None for the stop action
    """
    if action == len(UPDATE_SIZES) * num_rods:
        return None
    return action // len(UPDATE_SIZES), UPDATE_SIZES[action % len(UPDATE_SIZES)]


def compute_action_mask(states: np.ndarray, num_rods: int) -> np.ndarray:
    """
    Finds the actions that change the design, from the state alone: the first num_rods entries of a state
    are the rod permittivities scaled to [0, 1].

    Inputs:
    --> states [np.ndarray]: shape (batch_size, state_size) or (state_size,) [unitless]
    --> num_rods [int]: number of rods [rods]

    Returns:
    --> action_mask [np.ndarray]: boolean, shape (batch_size, num_actions), True where the action is allowed
    """
    states = np.atleast_2d(states)
    scaled_theta = states[:, :num_rods]

    # Step 1. An increase is allowed below the upper bound, a decrease above the lower bound
    can_increase = scaled_theta < 1.0 - BOUND_TOLERANCE
    can_decrease = scaled_theta > BOUND_TOLERANCE
    allowed_per_rod = np.stack([can_increase, can_decrease, can_increase, can_decrease], axis=2)

    # Step 2. Flatten into action order (all sizes of rod 0, then rod 1, ...); stopping is always allowed
    action_mask = allowed_per_rod.reshape(len(states), -1)
    return np.hstack([action_mask, np.ones((len(states), 1), dtype=bool)])


class MaskedDQNAgent(DQNAgent):
    """
    A DQN agent that never chooses, and never bootstraps from, an action masked out by compute_action_mask.
    """

    def __init__(self, state_size: int, num_rods: int, **agent_settings):
        """
        Inputs:
        --> state_size [int]: state size [unitless]
        --> num_rods [int]: number of rods, used to build the action masks [rods]
        --> agent_settings: passed on to DQNAgent
        """
        self.num_rods = num_rods
        super().__init__(state_size, count_actions(num_rods), **agent_settings)

    def choose_action(self, state: np.ndarray, greedy: bool = False) -> int:
        """
        Chooses an allowed action epsilon-greedily, or always greedily for evaluation.

        Inputs:
        --> state [np.ndarray]: current state [unitless]
        --> greedy [bool]: if True, always takes the allowed action with the highest Q-value [unitless]

        Returns:
        --> action [int]: action index [unitless]
        """
        action_mask = compute_action_mask(state, self.num_rods)[0]

        # Step 1. Explore uniformly over the allowed actions only
        if not greedy and self.rng.random() < self.compute_epsilon():
            return int(self.rng.choice(np.flatnonzero(action_mask)))

        # Step 2. Otherwise take the best allowed action
        q_values = self.q_network.forward(state[None, :])[0]
        q_values[~action_mask] = -np.inf
        return int(q_values.argmax())

    def train_on_minibatch(self) -> float | None:
        """
        Takes one gradient step on a minibatch from the replay buffer, like DQNAgent.train_on_minibatch, but
        with the next action of the Double-DQN target chosen among the allowed actions only.

        Returns:
        --> loss [float | None]: mean Huber loss of the minibatch, or None if the buffer is still too small
        """
        if self.replay_buffer.size < max(self.batch_size, 500):
            return None
        rows = np.arange(self.batch_size)

        # Step 1. Double-DQN targets, maximizing over the allowed next actions only
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.rng, self.batch_size)
        next_q_values_online = self.q_network.forward(next_states)
        next_q_values_online[~compute_action_mask(next_states, self.num_rods)] = -np.inf
        next_actions = next_q_values_online.argmax(1)
        next_q_values = self.target_network.forward(next_states)[rows, next_actions]
        targets = rewards + self.discount * (1.0 - dones) * next_q_values

        # Step 2. Huber gradient step on the actions that were taken
        q_values = self.q_network.forward(states)
        td_errors = q_values[rows, actions] - targets
        q_value_gradients = np.zeros_like(q_values)
        q_value_gradients[rows, actions] = np.clip(td_errors, -1.0, 1.0) / self.batch_size
        self.q_network.backward_and_update(q_value_gradients, learning_rate=self.learning_rate)

        # Step 3. Periodically sync the target network
        self.gradient_steps += 1
        if self.gradient_steps % self.target_sync_interval == 0:
            self.target_network.copy_parameters_from(self.q_network)

        huber_losses = np.where(np.abs(td_errors) <= 1, 0.5 * td_errors ** 2, np.abs(td_errors) - 0.5)
        return float(huber_losses.mean())
