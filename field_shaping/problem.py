"""
problem.py

Defines the field-shaping problem shared by every method in this study: the simulation environments, the target
receiver patterns, the cosine match, and the evaluation of a single design, which costs exactly one simulation.

@selin (w/ Claude Opus 5.5)
12/13/2026
"""


import numpy as np
import phos_simulation as phos

# ============================================================
# Design Range
# ============================================================
PERMITTIVITY_MIN = -5.25    # lowest rod permittivity, metallic [unitless]
PERMITTIVITY_MAX = 1.0      # highest rod permittivity [unitless]
START_PERMITTIVITY = 0.5    # every rod of the uniform start design [unitless]

# ============================================================
# Simulation Environments
# ============================================================
# The coarse resolution (0.0017 m) is used in every experiment; the fine resolution (0.00084 m)
# is the standard environment, used only to check the coarse one (validate_fidelity.py)
ENVIRONMENT_CONFIGS = {
    "grid_10x10":      {"num_rods": 10, "resolution": 0.0017},    # Experiments 1-2, ~0.4 s per simulation
    "grid_6x6":        {"num_rods": 6,  "resolution": 0.0017},    # Experiment 3, ~0.15 s per simulation
    "grid_10x10_fine": {"num_rods": 10, "resolution": 0.00084},   # ~2.5 s per simulation
    "grid_6x6_fine":   {"num_rods": 6,  "resolution": 0.00084},   # ~0.8 s per simulation
}

SOURCE_FREQUENCY = 6e9      # frequency of the single left-edge source [1/seconds]
ROD_RADIUS = 0.01           # [meters]
ROD_GAP = 0.001             # distance between neighboring rods [meters]
MARGIN_CELLS = 20           # empty cells between the rod grid and the canvas edge [cells]


def build_environment(environment_name: str) -> phos.Environment:
    """
    Builds a fresh, initialized environment for one of the configurations in ENVIRONMENT_CONFIGS.
    Every environment has one external source on the left edge, aligned with the middle rod row, and
    external receivers along all four edges of the grid.

    Inputs:
    --> environment_name [str]: a key of ENVIRONMENT_CONFIGS, e.g. "grid_6x6" [unitless]

    Returns:
    --> env [phos.Environment]: initialized environment, with every rod at START_PERMITTIVITY
    """
    config = ENVIRONMENT_CONFIGS[environment_name]
    num_rods = config["num_rods"]
    middle_row = num_rods // 2

    # Step 1. Design region and rod grid
    design_region = phos.create_design_region(resolution=config["resolution"],
                                              bg_permittivity=1.0,
                                              margin_cells=MARGIN_CELLS)
    grid = phos.create_grid(num_rods_x=num_rods, num_rods_y=num_rods,
                            radius=ROD_RADIUS, distance=ROD_GAP,
                            rod_permittivity=START_PERMITTIVITY)

    # Step 2. One source feeding from the left, receivers on every edge
    sources = {('left', middle_row): phos.create_external_source(side='left',
                                                                 rod_index=middle_row,
                                                                 frequency=SOURCE_FREQUENCY)}
    receivers = phos.create_receivers_for_grid(grid)

    # Step 3. Assemble and convert into simulation cells
    env = phos.create_environment(design_region=design_region, grid=grid,
                                  sources=sources, receivers=receivers)
    phos.initialize_environment(env)
    return env


def get_sorted_receiver_keys(env: phos.Environment) -> list[tuple[str, int]]:
    """
    Returns the external receiver keys in the fixed order used for every receiver pattern and target, so
    that the entries of two patterns always refer to the same receivers.

    Inputs:
    --> env [phos.Environment]: initialized environment

    Returns:
    --> receiver_keys [list[tuple[str, int]]]: (side, rod_index) keys, sorted by side and then by rod index
    """
    return sorted(env.external_receivers.keys(), key=lambda key: (str(key[0]), int(key[1])))


def apply_design_to_environment(env: phos.Environment, theta: np.ndarray) -> phos.Environment:
    """
    Writes a design into the environment by setting the permittivity of every rod, then restamps the grid
    onto the design region.

    Important Notes:
    --> theta is ordered row by row, starting from the bottom-left rod (1, 1) and moving right first.

    Inputs:
    --> env [phos.Environment]: initialized environment
    --> theta [np.ndarray]: rod permittivities, length num_rods * num_rods [unitless]

    Returns:
    --> env [phos.Environment]: the same environment, altered in place
    """
    num_rods_x, num_rods_y = env.grid.num_rods_x, env.grid.num_rods_y

    rod_number = 0
    for y in range(1, num_rods_y + 1):
        for x in range(1, num_rods_x + 1):
            env.grid.rods[(x, y)].permittivity = float(theta[rod_number])
            rod_number += 1

    phos.update_grid_in_environment(env)
    return env


def measure_receiver_pattern(env: phos.Environment) -> np.ndarray:
    """
    Simulates the environment once and returns the receiver pattern p(theta), the intensities at the
    external receivers normalized to unit length.

    Inputs:
    --> env [phos.Environment]: environment with the design already applied

    Returns:
    --> receiver_pattern [np.ndarray]: one entry per receiver, in get_sorted_receiver_keys order [unitless]
    """
    # Step 1. One simulation, intensity at every receiver
    intensities = phos.measure_total_intensity_per_receiver(env)

    # Step 2. Fixed receiver order, then unit length so that only the shape of the pattern matters
    receiver_pattern = np.array([intensities[key] for key in get_sorted_receiver_keys(env)], dtype=float)
    pattern_length = np.linalg.norm(receiver_pattern)
    if pattern_length > 0:
        receiver_pattern = receiver_pattern / pattern_length
    return receiver_pattern


def get_bright_receiver_keys(num_rods_per_side: int, task: str) -> list[tuple[str, int]]:
    """
    Returns the receivers that should be bright for a task. They are placed by fractions of the grid, so the
    same task works on any grid size.

    Inputs:
    --> num_rods_per_side [int]: rods per row of the grid [rods]
    --> task [str]: "focus" (the receiver in the middle of the right edge) or
                    "pattern" (right-low, right-high and the middle of the top edge) [unitless]

    Returns:
    --> bright_receivers [list[tuple[str, int]]]: (side, rod_index) keys of the bright receivers
    """
    if task == "focus":
        return [('right', num_rods_per_side // 2)]
    if task == "pattern":
        return [('right', max(1, num_rods_per_side // 4)),
                ('right', num_rods_per_side - num_rods_per_side // 4),
                ('top', num_rods_per_side // 2)]
    raise ValueError(f"Unknown task '{task}', expected 'focus' or 'pattern'.")


def create_target_pattern(env: phos.Environment, task: str) -> np.ndarray:
    """
    Builds the target pattern t for a task: 1 for every receiver that should be bright, 0 for every other
    receiver, normalized to unit length. The bright receivers are placed by fractions of the grid, so the
    same task works on any grid size.

    Inputs:
    --> env [phos.Environment]: initialized environment, used for the grid size and receiver order
    --> task [str]: "focus" (the receiver in the middle of the right edge) or
                    "pattern" (right-low, right-high and the middle of the top edge) [unitless]

    Returns:
    --> target_pattern [np.ndarray]: one entry per receiver, in get_sorted_receiver_keys order [unitless]
    """
    receiver_keys = get_sorted_receiver_keys(env)

    # Step 1. Pick the bright receivers by grid fraction
    bright_receivers = get_bright_receiver_keys(env.grid.num_rods_x, task)

    # Step 2. Indicator vector, normalized to unit length
    target_pattern = np.zeros(len(receiver_keys))
    for receiver_key in bright_receivers:
        target_pattern[receiver_keys.index(receiver_key)] = 1.0
    return target_pattern / np.linalg.norm(target_pattern)


def compute_cosine_match(receiver_pattern: np.ndarray, target_pattern: np.ndarray) -> float:
    """
    Computes the cosine match m(theta) between a receiver pattern and a target pattern. Both are already
    unit length, so the match is their dot product, and since intensities are nonnegative it lies in [0, 1].

    Inputs:
    --> receiver_pattern [np.ndarray]: unit-length measured pattern [unitless]
    --> target_pattern [np.ndarray]: unit-length target pattern [unitless]

    Returns:
    --> match [float]: 1 when the receiver pattern is exactly the target pattern [unitless]
    """
    return float(np.dot(receiver_pattern, target_pattern))


def evaluate_design(theta: np.ndarray, environment_name: str, task: str) -> float:
    """
    Evaluates one design: builds the environment, applies the design, simulates once and scores the
    receiver pattern against the target. Every method in this study is charged one simulation per call.

    Important Notes:
    --> A fresh environment is built on every call, so the function is safe to run in parallel workers.

    Inputs:
    --> theta [np.ndarray]: rod permittivities, length num_rods * num_rods [unitless]
    --> environment_name [str]: a key of ENVIRONMENT_CONFIGS [unitless]
    --> task [str]: "focus" or "pattern" [unitless]

    Returns:
    --> match [float]: cosine match of the design, in [0, 1] [unitless]
    """
    env = build_environment(environment_name)
    apply_design_to_environment(env, theta)
    target_pattern = create_target_pattern(env, task)
    return compute_cosine_match(measure_receiver_pattern(env), target_pattern)


def create_start_design(num_rods: int, rng: np.random.Generator | None = None,
                        noise_std: float = 0.0) -> np.ndarray:
    """
    Creates a start design: every rod at START_PERMITTIVITY (the uniform start design), plus optional
    Gaussian noise for a random initialization, clipped to the design range.

    Inputs:
    --> num_rods [int]: total number of rods, i.e. the length of theta [rods]
    --> rng [np.random.Generator | None]: random generator, required when noise_std > 0
    --> noise_std [float]: standard deviation of the noise added to every rod, e.g. 0.25 [unitless]

    Returns:
    --> theta [np.ndarray]: rod permittivities, length num_rods [unitless]
    """
    theta = np.full(num_rods, START_PERMITTIVITY)
    if noise_std > 0:
        theta = theta + rng.normal(0.0, noise_std, size=num_rods)
    return np.clip(theta, PERMITTIVITY_MIN, PERMITTIVITY_MAX)
