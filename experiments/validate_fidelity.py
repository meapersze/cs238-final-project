"""
validate_fidelity.py

Checks that the coarse simulation resolution (0.0017 m) used in the experiments reproduces the receiver patterns
of the standard resolution (0.00084 m) on identical designs, for both grid sizes. Every method only ever sees the
receiver pattern, so agreement on that pattern is what matters.

Writes results/fidelity.json. Run from final/:
    python -m experiments.validate_fidelity --num-designs 20

@selin (w/ Claude Opus 5.5)
12/13/2026
"""


import argparse
import json
import time
from pathlib import Path

import numpy as np

from field_shaping.problem import (ENVIRONMENT_CONFIGS, PERMITTIVITY_MAX, PERMITTIVITY_MIN,
                                   apply_design_to_environment, build_environment, create_start_design,
                                   measure_receiver_pattern)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
DESIGN_SEED = 1234                       # seed of the compared designs [unitless]
NEAR_START_NOISE_STD = 1.0               # noise of the designs sampled near the start design [unitless]

# (coarse environment, fine environment) pairs with the same grid
ENVIRONMENT_PAIRS = [("grid_6x6", "grid_6x6_fine"), ("grid_10x10", "grid_10x10_fine")]


def measure_pattern_and_time(environment_name: str, theta: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Simulates one design and times the simulation.

    Inputs:
    --> environment_name [str]: a key of ENVIRONMENT_CONFIGS [unitless]
    --> theta [np.ndarray]: rod permittivities [unitless]

    Returns:
    --> tuple[np.ndarray, float]: unit-length receiver pattern [unitless] and simulation time [seconds]
    """
    env = build_environment(environment_name)
    apply_design_to_environment(env, theta)
    start_time = time.time()
    receiver_pattern = measure_receiver_pattern(env)
    return receiver_pattern, time.time() - start_time


def main():
    """
    Compares the coarse and fine resolutions on the same designs, for both grid sizes:
    --> half of the designs are sampled near the uniform start design, half uniformly from the design range
    --> every design is simulated at both resolutions, and the two receiver patterns are compared by their
        cosine similarity (1 = identical patterns)
    --> the time of one simulation at each resolution is recorded as well

    Returns:
    --> None: prints one summary line per grid size and writes fidelity.json into --output-dir
    """
    # Step 1. Command-line arguments
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-designs", type=int, default=20, help="designs compared per grid size")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    rng = np.random.default_rng(DESIGN_SEED)
    report = {}

    for coarse_name, fine_name in ENVIRONMENT_PAIRS:
        num_rods = ENVIRONMENT_CONFIGS[coarse_name]["num_rods"] ** 2
        similarities, coarse_seconds, fine_seconds = [], [], []

        for design in range(args.num_designs):
            # Step 2. Half of the designs near the start design, half uniformly random
            if design % 2 == 0:
                theta = create_start_design(num_rods, rng, noise_std=NEAR_START_NOISE_STD)
            else:
                theta = rng.uniform(PERMITTIVITY_MIN, PERMITTIVITY_MAX, size=num_rods)

            # Step 3. The same design at both resolutions, compared by the cosine of the two patterns
            coarse_pattern, coarse_time = measure_pattern_and_time(coarse_name, theta)
            fine_pattern, fine_time = measure_pattern_and_time(fine_name, theta)
            similarities.append(float(np.dot(coarse_pattern, fine_pattern)))
            coarse_seconds.append(coarse_time)
            fine_seconds.append(fine_time)

        # Step 4. Summary of this grid size
        report[coarse_name] = {
            "cosine_mean": float(np.mean(similarities)),
            "cosine_std": float(np.std(similarities)),
            "cosine_min": float(np.min(similarities)),
            "sec_per_sim_coarse": float(np.mean(coarse_seconds)),
            "sec_per_sim_fine": float(np.mean(fine_seconds)),
            "cosines": similarities,
        }
        print(f"{coarse_name} vs {fine_name}: cosine {np.mean(similarities):.4f} +/- {np.std(similarities):.4f} "
              f"(min {np.min(similarities):.4f}); {np.mean(coarse_seconds):.2f}s vs {np.mean(fine_seconds):.2f}s "
              f"per simulation", flush=True)

    # Step 5. Save the report
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "fidelity.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
