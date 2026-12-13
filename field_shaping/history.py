"""
history.py

Converts the (simulations_used, best_match) histories returned by every method into best-match curves sampled at
a fixed set of simulation counts, so that runs logged at different points can be averaged and compared.

@selin (w/ Claude Opus 5.5)
12/13/2026
"""


import numpy as np


def convert_history_to_curve(history: list[tuple[int, float]], simulation_counts: np.ndarray) -> np.ndarray:
    """
    Samples a history at the given simulation counts. Between two log points the best match stays at its
    last logged value, so the curve is a step function.

    Inputs:
    --> history [list[tuple[int, float]]]: (simulations_used, best_match) pairs, in increasing order
    --> simulation_counts [np.ndarray]: simulation counts to sample at, e.g. np.arange(1, 251) [simulations]

    Returns:
    --> curve [np.ndarray]: best match at every simulation count, NaN before the first log point [unitless]
    """
    logged_simulations = np.array([entry[0] for entry in history])
    logged_matches = np.array([entry[1] for entry in history])

    # Index of the last log point at or before each simulation count (-1 before the first one)
    last_log = np.searchsorted(logged_simulations, simulation_counts, side="right") - 1
    return np.where(last_log >= 0, logged_matches[np.clip(last_log, 0, None)], np.nan)
