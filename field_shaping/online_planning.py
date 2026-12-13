"""
online_planning.py

One-step online planning (Algorithms for Decision Making, ch. 9): greedy one-step lookahead, which uses the
simulator as a perfect one-step model to make locally informed single-rod updates.

Returns the same (simulations_used, best_match) history as the methods in direct_optimization.py, so that all
methods can be compared on the same budget.

@selin (w/ Claude Opus 5.5)
12/13/2026
"""


import numpy as np

from field_shaping.direct_optimization import _count_rods, _evaluate_designs_in_parallel
from field_shaping.problem import PERMITTIVITY_MAX, PERMITTIVITY_MIN, create_start_design, evaluate_design


def run_greedy_lookahead(environment_name: str, task: str, simulation_budget: int, seed: int,
                         num_candidates: int = 12, step_size: float = 0.5, start_theta: np.ndarray | None = None,
                         return_design: bool = False) -> list[tuple[int, float]] | tuple[list[tuple[int, float]], np.ndarray]:
    """
    Greedy one-step lookahead: at every step, samples num_candidates random single-rod updates of the
    current design, simulates each of them, and moves to the best one only if it improves the match.

    Important Notes:
    --> A step costs num_candidates simulations even when no candidate improves the match, which is the
        price of being myopic.
    --> The design only moves when the match improves, so the final design is also the best design found.

    Inputs:
    --> environment_name [str]: a key of ENVIRONMENT_CONFIGS [unitless]
    --> task [str]: "focus" or "pattern" [unitless]
    --> simulation_budget [int]: total simulations allowed, including the start design [simulations]
    --> seed [int]: random seed [unitless]
    --> num_candidates [int]: candidate updates simulated per step, k [updates]
    --> step_size [float]: amount added to or subtracted from one rod by an update, epsilon [unitless]
    --> start_theta [np.ndarray | None]: design to start from, defaults to the uniform start design
    --> return_design [bool]: if True, also returns the final design [unitless]

    Returns:
    --> history [list[tuple[int, float]]]: (simulations_used, best_match) after every step,
        or (history, theta) when return_design is True
    """
    rng = np.random.default_rng(seed)
    num_rods = _count_rods(environment_name)

    # Step 1. Evaluate the start design
    theta = create_start_design(num_rods) if start_theta is None else np.array(start_theta, float)
    current_match = evaluate_design(theta, environment_name, task)
    best_match, simulations_used = current_match, 1
    history = [(simulations_used, best_match)]

    while simulations_used < simulation_budget:
        # Step 2. Propose distinct single-rod updates, each adding or subtracting step_size
        num_updates = min(num_candidates, simulation_budget - simulations_used)
        candidate_rods = rng.choice(num_rods, size=num_updates, replace=False)
        candidate_signs = rng.choice([-1.0, 1.0], size=num_updates)
        candidate_designs = np.tile(theta, (num_updates, 1))
        for candidate in range(num_updates):
            rod = candidate_rods[candidate]
            candidate_designs[candidate, rod] = np.clip(candidate_designs[candidate, rod]
                                                        + candidate_signs[candidate] * step_size,
                                                        PERMITTIVITY_MIN, PERMITTIVITY_MAX)

        # Step 3. Simulate every candidate in parallel
        candidate_matches = _evaluate_designs_in_parallel(candidate_designs, environment_name, task)
        simulations_used += num_updates

        # Step 4. Move to the best candidate only if it improves the match
        best_candidate = int(candidate_matches.argmax())
        if candidate_matches[best_candidate] > current_match:
            theta = candidate_designs[best_candidate]
            current_match = float(candidate_matches[best_candidate])
        best_match = max(best_match, float(candidate_matches[best_candidate]))
        history.append((simulations_used, best_match))

    if return_design:
        return history, theta
    return history


# Method name used in the results files -> method
ONLINE_PLANNING_METHODS = {
    "lookahead": run_greedy_lookahead,
}
