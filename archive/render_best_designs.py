"""
render_best_designs.py

ARCHIVED, replaced by paper_figures/render_field_figures.py. The first version of the field figure: recovers the
best designs found in the experiments and draws their fields. The simulator is deterministic, so running a method
again with the same seed reproduces its design, and every recovered match is checked against the logged result
before drawing.

The designs it recovers are still used by render_field_figures.py, through the cache results/best_designs.npz:
--> focus_lookahead and pattern_lookahead: greedy lookahead on the 10x10 grid, best seed, 1,000 simulations
--> pattern_dqn: DQN run A on the 6x6 grid, 25 updates, on the held-out start design where it did best
plus the start design of each, for before/after panels.

Writes results/figures/fig_designs.{pdf,png}. Run from final/:
    python -m archive.render_best_designs

@selin (w/ Claude Opus 5.5)
12/13/2026
"""


import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import phos_simulation as phos

from field_shaping.dqn_update_policy import DQNAgent, UpdateEnvironment, create_held_out_start_designs
from field_shaping.online_planning import run_greedy_lookahead
from field_shaping.problem import (apply_design_to_environment, build_environment, create_start_design,
                                   evaluate_design, get_bright_receiver_keys)

# ============================================================
# Settings
# ============================================================
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
DESIGN_CACHE = RESULTS_DIR / "best_designs.npz"
LOOKAHEAD_BUDGET = 1000       # simulations of the Experiments 1-2 runs [simulations]
NUM_SEEDS = 3                 # seeds of the Experiments 1-2 runs [seeds]
HORIZON = 25                  # updates of the policy's episode [updates]
NUM_STARTS = 10               # held-out start designs [designs]
MATCH_TOLERANCE = 1e-6        # a recovered design must reproduce its logged match this closely [unitless]

# The cache records environments by their earlier names
SAVED_ENVIRONMENT_NAMES = {"learn": "grid_6x6", "search": "grid_10x10"}


def find_best_lookahead_seed(task: str) -> tuple[int, float]:
    """
    Finds the greedy lookahead seed with the highest logged final match on the 10x10 grid.

    Inputs:
    --> task [str]: "focus" or "pattern" [unitless]

    Returns:
    --> tuple[int, float]: best seed and its logged final match [unitless]
    """
    final_match_per_seed = {}
    for seed in range(NUM_SEEDS):
        results_path = RESULTS_DIR / "exp12_search" / f"search_{task}_lookahead_seed{seed}.json"
        final_match_per_seed[seed] = json.loads(results_path.read_text())["final_best"]
    best_seed = max(final_match_per_seed, key=final_match_per_seed.get)
    return best_seed, final_match_per_seed[best_seed]


def recover_designs() -> dict[str, dict]:
    """
    Runs the methods that found the best designs again and returns every design to draw.

    Returns:
    --> designs [dict[str, dict]]: design name -> {"theta", "env", "task", "match"} (and "start_index" for
        the DQN designs)
    """
    designs = {}

    # Step 1. Experiments 1-2: greedy lookahead from the uniform start design
    for task in ("focus", "pattern"):
        seed, logged_match = find_best_lookahead_seed(task)
        _, best_theta = run_greedy_lookahead("grid_10x10", task, LOOKAHEAD_BUDGET, seed, return_design=True)
        best_match = evaluate_design(best_theta, "grid_10x10", task)
        print(f"[{task}] seed {seed}: logged {logged_match:.4f}, recovered {best_match:.4f}")
        assert abs(best_match - logged_match) < MATCH_TOLERANCE, "recovered design does not match the log"

        start_theta = create_start_design(len(best_theta))
        designs[f"{task}_start"] = dict(theta=start_theta, env="grid_10x10", task=task,
                                        match=evaluate_design(start_theta, "grid_10x10", task))
        designs[f"{task}_lookahead"] = dict(theta=best_theta, env="grid_10x10", task=task, match=best_match)

    # Step 2. Experiment 3: DQN run A, greedily from every held-out start design, keeping the best episode
    env = UpdateEnvironment("grid_6x6", "pattern", HORIZON)
    agent = DQNAgent(env.state_size, env.num_actions, seed=0)
    agent.load_checkpoint(RESULTS_DIR / "exp3_dqn" / "checkpoint.npz")
    best_episode = None
    for start_index, start_theta in enumerate(create_held_out_start_designs("grid_6x6", NUM_STARTS)):
        state = env.reset(None, start_theta=start_theta)
        episode_best_match, episode_best_theta = env.match, env.theta.copy()
        for _ in range(HORIZON):
            state, _, _ = env.step(agent.choose_action(state, greedy=True))
            if env.match > episode_best_match:
                episode_best_match, episode_best_theta = env.match, env.theta.copy()
        print(f"[DQN run A] start {start_index}: {env.start_match:.4f} -> {episode_best_match:.4f}")
        if best_episode is None or episode_best_match > best_episode[0]:
            best_episode = (episode_best_match, episode_best_theta, start_theta.copy(), env.start_match, start_index)

    best_match, best_theta, start_theta, start_match, start_index = best_episode
    designs["dqn_start"] = dict(theta=start_theta, env="grid_6x6", task="pattern", match=start_match,
                                start_index=start_index)
    designs["pattern_dqn"] = dict(theta=best_theta, env="grid_6x6", task="pattern", match=best_match,
                                  start_index=start_index)
    return designs


def draw_design(ax: plt.Axes, design: dict, title: str) -> None:
    """
    Draws one design: the field intensity |Ez|^2, the rod outlines, every receiver in grey, the target
    receivers in lime and the source. The match is shown under the title.

    Inputs:
    --> ax [plt.Axes]: panel to draw on
    --> design [dict]: {"theta", "env", "task", "match"}
    --> title [str]: panel title [unitless]

    Returns:
    --> None: draws onto ax
    """
    # Step 1. Simulate the design
    env = build_environment(design["env"])
    apply_design_to_environment(env, design["theta"])
    ez_field = phos.simulate_total_ez_field(env)
    canvas = env.design_region._canvas
    extent, x, y, _ = phos.visualization._axis_geometry(canvas.shape, env.design_region.resolution)

    # Step 2. Field intensity, capped at the 98th percentile
    intensity = np.flipud(np.abs(ez_field) ** 2)
    ax.imshow(intensity, cmap="hot", origin="lower", extent=extent, vmin=0, vmax=np.percentile(intensity, 98))

    # Step 3. Rod and wall outlines
    display_canvas = np.flipud(phos.visualization._scale_canvas_for_display(canvas))
    ax.contour(x, y, (display_canvas > 1.0) & (display_canvas < 5e5), [0.5], colors="cyan", alpha=0.6, linewidths=0.4)
    ax.contour(x, y, display_canvas, [5e5], colors="cyan", alpha=0.6, linewidths=0.4)

    # Step 4. Receivers (targets highlighted) and the source
    target_keys = get_bright_receiver_keys(env.grid.num_rods_x, design["task"])
    other_receivers = [receiver for key, receiver in env.external_receivers.items() if key not in target_keys]
    target_receivers = [env.external_receivers[key] for key in target_keys]
    for receivers, color, line_width in ((other_receivers, "0.6", 0.6), (target_receivers, "lime", 1.8)):
        receiver_cells = np.zeros(canvas.shape)
        for receiver in receivers:
            receiver_cells += receiver._mask
        ax.contour(x, y, np.flipud(receiver_cells), [0.5], colors=color, linewidths=line_width)
    phos.visualization._draw_sources(ax, env.external_sources, canvas.shape, x, y)

    ax.set_title(f"{title}\nmatch = {design['match']:.3f}", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    """
    Loads (or recovers) the designs and draws them: start designs on top, best designs below.

    Returns:
    --> None: writes results/figures/fig_designs.{pdf,png}
    """
    # Step 1. Designs, cached so that drawing again is free
    if DESIGN_CACHE.exists():
        designs = np.load(DESIGN_CACHE, allow_pickle=True)["designs"].item()
        for design in designs.values():
            design["env"] = SAVED_ENVIRONMENT_NAMES.get(design["env"], design["env"])
        print("loaded cached designs from", DESIGN_CACHE)
    else:
        designs = recover_designs()
        np.savez(DESIGN_CACHE, designs=np.array(designs, dtype=object))

    # Step 2. A 2 x 3 grid: start designs on top, best designs below
    columns = [("focus_start", "focus_lookahead", "Focus task (10x10)", "greedy lookahead, 1000 sims"),
               ("pattern_start", "pattern_lookahead", "Pattern task (10x10)", "greedy lookahead, 1000 sims"),
               ("dqn_start", "pattern_dqn", "Pattern task (6x6)", "DQN run A, 25 updates")]
    fig, axes = plt.subplots(2, 3, figsize=(10, 7), constrained_layout=True)
    for column, (start_name, best_name, heading, method_description) in enumerate(columns):
        draw_design(axes[0, column], designs[start_name], f"{heading}, start design")
        draw_design(axes[1, column], designs[best_name], f"best design ({method_description})")

    output_path = RESULTS_DIR / "figures" / "fig_designs"
    fig.savefig(f"{output_path}.pdf")
    fig.savefig(f"{output_path}.png", dpi=200)
    print("wrote", output_path)


if __name__ == "__main__":
    main()
