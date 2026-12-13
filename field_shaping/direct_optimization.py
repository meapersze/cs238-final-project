"""
direct_optimization.py

Direct design optimization (Algorithms for Decision Making, ch. 10): random search, a genetic algorithm, the
cross-entropy method and evolution strategies with Adam, each searching directly over the design space.

Every method gets a simulation budget and returns its history as a list of (simulations_used, best_match)
pairs, logged after every generation. One call to evaluate_design costs exactly one simulation.

@selin (w/ Claude Opus 5.5)
12/13/2026
"""


import numpy as np
import joblib

from field_shaping.problem import (ENVIRONMENT_CONFIGS, PERMITTIVITY_MAX, PERMITTIVITY_MIN,
                                   apply_design_to_environment, build_environment, compute_cosine_match,
                                   create_start_design, create_target_pattern, evaluate_design,
                                   measure_receiver_pattern)


def _evaluate_designs_in_parallel(designs: np.ndarray, environment_name: str, task: str) -> np.ndarray:
    """
    Evaluates a batch of designs in parallel, one simulation each. Every worker builds its own environment.

    Inputs:
    --> designs [np.ndarray]: one design per row, shape (num_designs, num_rods) [unitless]
    --> environment_name [str]: a key of ENVIRONMENT_CONFIGS [unitless]
    --> task [str]: "focus" or "pattern" [unitless]

    Returns:
    --> matches [np.ndarray]: cosine match of every design, length num_designs [unitless]
    """
    matches = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(evaluate_design)(theta, environment_name, task) for theta in designs)
    return np.array(matches)


def _count_rods(environment_name: str) -> int:
    """
    Returns the total number of rods in an environment, i.e. the length of a design.

    Inputs:
    --> environment_name [str]: a key of ENVIRONMENT_CONFIGS [unitless]

    Returns:
    --> num_rods [int]: num_rods_per_side * num_rods_per_side [rods]
    """
    num_rods_per_side = ENVIRONMENT_CONFIGS[environment_name]["num_rods"]
    return num_rods_per_side * num_rods_per_side


def run_random_search(environment_name: str, task: str, simulation_budget: int, seed: int,
                      batch_size: int = 24) -> list[tuple[int, float]]:
    """
    Random search: samples designs uniformly from the design range and keeps the best one found. Serves as
    the baseline that the other methods must beat.

    Inputs:
    --> environment_name [str]: a key of ENVIRONMENT_CONFIGS [unitless]
    --> task [str]: "focus" or "pattern" [unitless]
    --> simulation_budget [int]: total simulations allowed [simulations]
    --> seed [int]: random seed [unitless]
    --> batch_size [int]: designs evaluated in parallel per round [designs]

    Returns:
    --> history [list[tuple[int, float]]]: (simulations_used, best_match) after every round
    """
    rng = np.random.default_rng(seed)
    num_rods = _count_rods(environment_name)
    best_match, simulations_used, history = -1.0, 0, []

    while simulations_used < simulation_budget:
        # Step 1. Sample and evaluate one batch
        num_designs = min(batch_size, simulation_budget - simulations_used)
        designs = rng.uniform(PERMITTIVITY_MIN, PERMITTIVITY_MAX, size=(num_designs, num_rods))
        matches = _evaluate_designs_in_parallel(designs, environment_name, task)

        # Step 2. Keep track of the best match so far
        simulations_used += num_designs
        best_match = max(best_match, float(matches.max()))
        history.append((simulations_used, best_match))
    return history


def run_genetic_algorithm(environment_name: str, task: str, simulation_budget: int, seed: int,
                          num_parents: int = 6, children_per_parent: int = 4, mutation_std: float = 1.0,
                          mutation_std_decay: float = 0.995) -> list[tuple[int, float]]:
    """
    Top-K genetic algorithm (ch. 10.3): every parent creates children by adding Gaussian noise to its
    design, and the best num_parents designs among parents and children survive to the next generation.

    Inputs:
    --> environment_name [str]: a key of ENVIRONMENT_CONFIGS [unitless]
    --> task [str]: "focus" or "pattern" [unitless]
    --> simulation_budget [int]: total simulations allowed [simulations]
    --> seed [int]: random seed [unitless]
    --> num_parents [int]: designs kept every generation, K [designs]
    --> children_per_parent [int]: children created by each parent [designs]
    --> mutation_std [float]: standard deviation of the noise added to every rod [unitless]
    --> mutation_std_decay [float]: factor applied to mutation_std after every generation [unitless]

    Returns:
    --> history [list[tuple[int, float]]]: (simulations_used, best_match) after every generation
    """
    rng = np.random.default_rng(seed)
    num_rods = _count_rods(environment_name)
    simulations_used, history = 0, []

    # Step 1. First parents: the uniform start design plus random noise
    parents = np.clip(create_start_design(num_rods) + rng.normal(0, mutation_std, size=(num_parents, num_rods)),
                      PERMITTIVITY_MIN, PERMITTIVITY_MAX)
    parent_matches = _evaluate_designs_in_parallel(parents, environment_name, task)
    simulations_used += num_parents
    history.append((simulations_used, float(parent_matches.max())))

    while simulations_used < simulation_budget:
        # Step 2. Every parent creates children around its own design
        num_children = min(num_parents * children_per_parent, simulation_budget - simulations_used)
        repeated_parents = np.repeat(parents, children_per_parent, axis=0)[:num_children]
        children = np.clip(repeated_parents + rng.normal(0, mutation_std, size=repeated_parents.shape),
                           PERMITTIVITY_MIN, PERMITTIVITY_MAX)
        child_matches = _evaluate_designs_in_parallel(children, environment_name, task)
        simulations_used += num_children

        # Step 3. The best num_parents designs among parents and children survive
        candidates = np.vstack([parents, children])
        candidate_matches = np.concatenate([parent_matches, child_matches])
        survivors = np.argsort(candidate_matches)[-num_parents:]
        parents, parent_matches = candidates[survivors], candidate_matches[survivors]

        mutation_std *= mutation_std_decay
        history.append((simulations_used, float(parent_matches.max())))
    return history


def run_cross_entropy_method(environment_name: str, task: str, simulation_budget: int, seed: int,
                             population_size: int = 24, elite_fraction: float = 0.25, initial_std: float = 1.5,
                             min_std: float = 0.05,
                             start_theta: np.ndarray | None = None) -> list[tuple[int, float]]:
    """
    Cross-entropy method (ch. 10.4): samples every population from a Gaussian distribution with one mean
    and one standard deviation per rod, then refits the distribution to the elite designs of the population.

    Inputs:
    --> environment_name [str]: a key of ENVIRONMENT_CONFIGS [unitless]
    --> task [str]: "focus" or "pattern" [unitless]
    --> simulation_budget [int]: total simulations allowed [simulations]
    --> seed [int]: random seed [unitless]
    --> population_size [int]: designs sampled every generation [designs]
    --> elite_fraction [float]: fraction of the population used to refit the distribution [unitless]
    --> initial_std [float]: starting standard deviation of the distribution [unitless]
    --> min_std [float]: lower bound on the standard deviation, so the search never collapses [unitless]
    --> start_theta [np.ndarray | None]: starting mean of the distribution, defaults to the uniform start design

    Returns:
    --> history [list[tuple[int, float]]]: (simulations_used, best_match) after every generation
    """
    rng = np.random.default_rng(seed)
    num_rods = _count_rods(environment_name)
    num_elite = max(2, int(population_size * elite_fraction))

    # Step 1. The distribution starts centered on the start design
    mean = create_start_design(num_rods) if start_theta is None else np.array(start_theta, float)
    std = np.full(num_rods, initial_std)
    best_match, simulations_used, history = -1.0, 0, []

    while simulations_used < simulation_budget:
        # Step 2. Sample a population, clip it to the design range and evaluate it
        num_designs = min(population_size, simulation_budget - simulations_used)
        designs = np.clip(mean + rng.normal(0, 1, size=(num_designs, num_rods)) * std,
                          PERMITTIVITY_MIN, PERMITTIVITY_MAX)
        matches = _evaluate_designs_in_parallel(designs, environment_name, task)
        simulations_used += num_designs
        best_match = max(best_match, float(matches.max()))

        # Step 3. Refit the mean and standard deviation to the elite designs
        elite_designs = designs[np.argsort(matches)[-num_elite:]]
        mean = elite_designs.mean(axis=0)
        std = np.maximum(elite_designs.std(axis=0), min_std)
        history.append((simulations_used, best_match))
    return history


def run_es_adam(environment_name: str, task: str, simulation_budget: int, seed: int,
                num_perturbations: int = 20, perturbation_std: float = 1.0, perturbation_std_decay: float = 0.999,
                learning_rate: float = 0.2) -> list[tuple[int, float]]:
    """
    Evolution strategies with Adam (ch. 10.5-10.6), the optimizer used in our earlier work. Runs the
    original ESAgentAdam, copied unchanged into field_shaping/vendored/es_adam.py, through its own interface.

    Important Notes:
    --> Every Adam step costs num_perturbations + 1 simulations: one per perturbation, plus one to
        evaluate the updated design.

    Inputs:
    --> environment_name [str]: a key of ENVIRONMENT_CONFIGS [unitless]
    --> task [str]: "focus" or "pattern" [unitless]
    --> simulation_budget [int]: total simulations allowed [simulations]
    --> seed [int]: random seed [unitless]
    --> num_perturbations [int]: perturbed designs per gradient estimate (ESAgentAdam batch_size) [designs]
    --> perturbation_std [float]: standard deviation of the perturbations (ESAgentAdam sigma) [unitless]
    --> perturbation_std_decay [float]: factor applied to perturbation_std after every step [unitless]
    --> learning_rate [float]: Adam step size (ESAgentAdam eta) [unitless]

    Returns:
    --> history [list[tuple[int, float]]]: (simulations_used, best_match) after every Adam step
    """
    from field_shaping.vendored.es_adam import ESAgentAdam

    # Step 1. Adapt the shared problem definition to the agent's interface
    def setup_environment():
        return build_environment(environment_name)

    def compute_reward(env):
        target_pattern = create_target_pattern(env, task)
        return compute_cosine_match(measure_receiver_pattern(env), target_pattern)

    agent = ESAgentAdam(setup_fn=setup_environment, reward_fn=compute_reward,
                        batch_size=num_perturbations, sigma=perturbation_std,
                        sigma_decay=perturbation_std_decay, eta=learning_rate, seed=seed,
                        logfile="/dev/null")
    simulations_used = 1   # the agent evaluates its start design when it is created
    history = [(simulations_used, float(agent.best_reward))]

    # Step 2. Take Adam steps until the budget is spent
    simulations_per_step = num_perturbations + 1
    while simulations_used + simulations_per_step <= simulation_budget:
        agent.adam_step()
        simulations_used += simulations_per_step
        history.append((simulations_used, float(agent.best_reward)))
    return history


# Method name used in the results files -> method
DIRECT_OPTIMIZATION_METHODS = {
    "random": run_random_search,
    "genetic": run_genetic_algorithm,
    "cem": run_cross_entropy_method,
    "es_adam": run_es_adam,
}
