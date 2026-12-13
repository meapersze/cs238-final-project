"""
render_field_figures.py

Draws the qualitative results of the paper: the field intensity of the best designs found, next to the designs
they started from.

The results files store match histories, not designs. The simulator and every method are deterministic for a
given seed, so every design is recovered by running the method that found it again, and its match is checked
against the logged result before anything is drawn. The designs are then cached, so drawing again is free.

Figures (results/figures/, as PDF and PNG):
--> fig_qual_search: greedy lookahead after 1,000 simulations (best seed), start and best design for both tasks
    on both grids (Figure 5)
--> fig_qual_dqn: one held-out start design, the design after the policy's 25 updates (DQN run A), and the
    design after the hand-off to greedy lookahead (Figure 6)

Run from final/:
    python -m paper_figures.render_field_figures

@selin (w/ Claude Opus 5.5)
12/13/2026
"""


import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import phos_simulation as phos

from field_shaping.online_planning import run_greedy_lookahead
from field_shaping.problem import (apply_design_to_environment, build_environment, create_start_design,
                                   evaluate_design, get_bright_receiver_keys)
from paper_figures.style import FIGURES_DIR, METHOD_STYLES, RESULTS_DIR, TEXT_COLOR_MUTED, setup_matplotlib

# ============================================================
# Files
# ============================================================
DESIGN_CACHE = RESULTS_DIR / "qualitative_designs.npz"
# Earlier cache with the 10x10 lookahead designs and the DQN designs (written by archive/render_designs.py)
EARLIER_DESIGN_CACHE = RESULTS_DIR / "best_designs.npz"

EXPERIMENTS_1_2_DIRS = {"6x6": RESULTS_DIR / "exp12_learn", "10x10": RESULTS_DIR / "exp12_search"}
ENVIRONMENT_OF_GRID = {"6x6": "grid_6x6", "10x10": "grid_10x10"}

# The caches and results files record environments by their earlier names
SAVED_ENVIRONMENT_NAMES = {"learn": "grid_6x6", "search": "grid_10x10"}

# ============================================================
# Experiment Settings
# ============================================================
LOOKAHEAD_BUDGET = 1000       # simulations of the Experiments 1-2 runs [simulations]
DEPLOYMENT_BUDGET = 250       # simulations per held-out start design in Experiment 3 [simulations]
POLICY_SIMULATIONS = 26       # the policy's episode: 1 start design + 25 updates [simulations]
MATCH_TOLERANCE = 1e-6        # a recovered design must reproduce its logged match this closely [unitless]

# ============================================================
# Colors
# ============================================================
SOURCE_COLOR = METHOD_STYLES["lookahead"][0]     # blue
TARGET_COLOR = METHOD_STYLES["genetic"][0]       # aqua
RECEIVER_COLOR = "#b0b0b0"
METALLIC_ROD_COLOR = "#7fd3ff"                   # rods the design made metallic (permittivity < 0)

# Canvas cells above this permittivity are the metal walls around the source [unitless]
METAL_PERMITTIVITY_THRESHOLD = 5e5


def find_best_lookahead_seed(grid: str, task: str) -> tuple[int, float]:
    """
    Finds the greedy lookahead seed with the highest logged final match in Experiments 1-2.

    Inputs:
    --> grid [str]: "6x6" or "10x10" [unitless]
    --> task [str]: "focus" or "pattern" [unitless]

    Returns:
    --> tuple[int, float]: best seed and its logged final match [unitless]
    """
    final_match_per_seed = {}
    for results_path in EXPERIMENTS_1_2_DIRS[grid].glob(f"*_{task}_lookahead_seed*.json"):
        record = json.loads(results_path.read_text())
        final_match_per_seed[record["seed"]] = record["final_best"]
    best_seed = max(final_match_per_seed, key=final_match_per_seed.get)
    return best_seed, final_match_per_seed[best_seed]


def check_recovered_match(label: str, recovered_match: float, logged_match: float) -> None:
    """
    Stops with an error if a recovered design does not reproduce the match in the results files.

    Inputs:
    --> label [str]: name of the design, for the printout [unitless]
    --> recovered_match [float]: match of the recovered design [unitless]
    --> logged_match [float]: match recorded in the results file [unitless]

    Returns:
    --> None: prints both values, raises AssertionError if they differ
    """
    print(f"[{label}] logged {logged_match:.4f}, recovered {recovered_match:.4f}")
    assert abs(recovered_match - logged_match) < MATCH_TOLERANCE, f"{label}: recovered design does not match the log"


def recover_designs() -> dict[str, dict]:
    """
    Recovers every design to draw, running greedy lookahead again where needed and checking every match
    against the results files.

    Returns:
    --> designs [dict[str, dict]]: design name -> {"theta", "env", "task", "match"}, where "env" is a key of
        ENVIRONMENT_CONFIGS
    """
    earlier_designs = (np.load(EARLIER_DESIGN_CACHE, allow_pickle=True)["designs"].item()
                       if EARLIER_DESIGN_CACHE.exists() else {})
    designs = {}

    # Step 1. Experiments 1-2: greedy lookahead from the uniform start design, both grids and tasks
    for grid, environment_name in ENVIRONMENT_OF_GRID.items():
        for task in ("focus", "pattern"):
            seed, logged_match = find_best_lookahead_seed(grid, task)
            cache_key = f"{task}_lookahead"
            if grid == "10x10" and cache_key in earlier_designs:
                best_theta = earlier_designs[cache_key]["theta"]
            else:
                _, best_theta = run_greedy_lookahead(environment_name, task, LOOKAHEAD_BUDGET, seed,
                                                     return_design=True)
            best_match = evaluate_design(best_theta, environment_name, task)
            check_recovered_match(f"{grid} {task}, seed {seed}", best_match, logged_match)

            start_theta = create_start_design(len(best_theta))
            designs[f"{grid}_{task}_start"] = dict(theta=start_theta, env=environment_name, task=task,
                                                   match=evaluate_design(start_theta, environment_name, task))
            designs[f"{grid}_{task}_best"] = dict(theta=best_theta, env=environment_name, task=task, match=best_match)

    # Step 2. Experiment 3: DQN run A on the held-out start design where it did best, then the hand-off
    start_index = earlier_designs["pattern_dqn"]["start_index"]
    policy_theta = earlier_designs["pattern_dqn"]["theta"]
    designs["dqn_start"] = dict(earlier_designs["dqn_start"], env="grid_6x6")
    designs["dqn_policy"] = dict(earlier_designs["pattern_dqn"], env="grid_6x6")

    _, handoff_theta = run_greedy_lookahead("grid_6x6", "pattern", DEPLOYMENT_BUDGET - POLICY_SIMULATIONS,
                                            seed=start_index, start_theta=policy_theta, return_design=True)
    handoff_match = evaluate_design(handoff_theta, "grid_6x6", "pattern")
    handoff_results = json.loads((RESULTS_DIR / "exp3_dqn" / "eval_handoff_lookahead_runA.json").read_text())
    check_recovered_match(f"DQN hand-off, start {start_index}", handoff_match,
                          handoff_results["curves"][start_index][-1])
    designs["dqn_handoff"] = dict(theta=handoff_theta, env="grid_6x6", task="pattern", match=handoff_match)
    return designs


def load_designs() -> dict[str, dict]:
    """
    Loads the designs from the cache, or recovers and caches them if there is no cache yet.

    Returns:
    --> designs [dict[str, dict]]: design name -> {"theta", "env", "task", "match"}, where "env" is a key of
        ENVIRONMENT_CONFIGS
    """
    if not DESIGN_CACHE.exists():
        designs = recover_designs()
        np.savez(DESIGN_CACHE, designs=np.array(designs, dtype=object))
        return designs

    designs = np.load(DESIGN_CACHE, allow_pickle=True)["designs"].item()
    for design in designs.values():
        design["env"] = SAVED_ENVIRONMENT_NAMES.get(design["env"], design["env"])
    print("loaded cached designs from", DESIGN_CACHE)
    return designs


def draw_design(ax: plt.Axes, design: dict, title: str) -> None:
    """
    Draws one design: the field intensity |Ez|^2, the rod outlines with metallic rods filled, every receiver
    in grey, the target receivers in aqua and the source in blue. The match is shown under the title.

    Important Notes:
    --> The design is simulated once more here, since the cache stores designs, not fields.
    --> The color scale is capped at the 98th percentile, so the bright spot at the source does not wash
        out the rest of the field.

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

    # Step 2. Field intensity
    intensity = np.flipud(np.abs(ez_field) ** 2)
    ax.imshow(intensity, cmap="magma", origin="lower", extent=extent, vmin=0, vmax=np.percentile(intensity, 98))

    # Step 3. Rods: a thin outline for every rod, and a light fill for the rods made metallic
    rod_cells = (canvas != 1.0) & (canvas < METAL_PERMITTIVITY_THRESHOLD)
    metallic_cells = rod_cells & (canvas < 0)
    ax.imshow(np.flipud(np.where(metallic_cells, 1.0, np.nan)), cmap=ListedColormap([METALLIC_ROD_COLOR]),
              alpha=0.55, origin="lower", extent=extent, interpolation="nearest")
    ax.contour(x, y, np.flipud(rod_cells.astype(float)), [0.5], colors="white", linewidths=0.4, alpha=0.35)

    # Step 4. Receivers (targets highlighted) and the source
    target_keys = get_bright_receiver_keys(env.grid.num_rods_x, design["task"])
    other_keys = [key for key in env.external_receivers if key not in target_keys]
    for keys, color, line_width in ((other_keys, RECEIVER_COLOR, 0.8), (target_keys, TARGET_COLOR, 2.6)):
        receiver_cells = np.zeros(canvas.shape)
        for key in keys:
            receiver_cells += env.external_receivers[key]._mask
        ax.contour(x, y, np.flipud(receiver_cells), [0.5], colors=color, linewidths=line_width)
    for source in env.external_sources.values():
        ax.contour(x, y, np.flipud(source._mask.astype(float)), [0.5], colors=SOURCE_COLOR, linewidths=2.2)

    # Step 5. Title, match and frame
    ax.set_title(title, fontsize=8, loc="left", pad=14)
    ax.text(0.0, 1.015, f"match {design['match']:.3f}", transform=ax.transAxes,
            fontsize=7.5, color=TEXT_COLOR_MUTED, va="bottom", ha="left")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def add_legend(fig: plt.Figure) -> None:
    """
    Adds the shared legend below the panels of a field figure.

    Inputs:
    --> fig [plt.Figure]: figure to add the legend to

    Returns:
    --> None: alters fig in place
    """
    legend_entries = [Line2D([], [], color=SOURCE_COLOR, lw=2.2, label="Source"),
                      Line2D([], [], color=TARGET_COLOR, lw=2.6, label="Target receivers"),
                      Line2D([], [], color=RECEIVER_COLOR, lw=1, label="Other receivers"),
                      Patch(facecolor=METALLIC_ROD_COLOR, alpha=0.55, label="Metallic rod ($\\theta_i < 0$)")]
    fig.legend(handles=legend_entries, loc="outside lower center", ncol=4, frameon=False, fontsize=7.5)


def plot_lookahead_designs(designs: dict[str, dict]) -> None:
    """
    Draws the Experiments 1-2 field figure: one row per task, and the columns 6x6 start, 6x6 best,
    10x10 start and 10x10 best design.

    Inputs:
    --> designs [dict[str, dict]]: output of load_designs

    Returns:
    --> None: writes results/figures/fig_qual_search.{pdf,png}
    """
    columns = (("6x6", "start"), ("6x6", "best"), ("10x10", "start"), ("10x10", "best"))
    fig, axes = plt.subplots(2, len(columns), figsize=(10.5, 5.6), constrained_layout=True)
    for row, task in enumerate(("focus", "pattern")):
        for column, (grid, which_design) in enumerate(columns):
            num_rods = grid.split("x")[0]
            description = "start design" if which_design == "start" else "best design (lookahead)"
            draw_design(axes[row][column], designs[f"{grid}_{task}_{which_design}"],
                        f"{task.capitalize()}, {num_rods}×{num_rods}, {description}")
    add_legend(fig)
    fig.savefig(FIGURES_DIR / "fig_qual_search.pdf")
    fig.savefig(FIGURES_DIR / "fig_qual_search.png", dpi=220)
    plt.close(fig)


def plot_dqn_designs(designs: dict[str, dict]) -> None:
    """
    Draws the Experiment 3 field figure: the held-out start design, the design after the policy's 25
    updates, and the design after the hand-off to greedy lookahead.

    Inputs:
    --> designs [dict[str, dict]]: output of load_designs

    Returns:
    --> None: writes results/figures/fig_qual_dqn.{pdf,png}
    """
    panels = (("dqn_start", "Held-out start design"),
              ("dqn_policy", "DQN, 25 updates (25 sims)"),
              ("dqn_handoff", "DQN + lookahead (250 sims)"))
    fig, axes = plt.subplots(1, len(panels), figsize=(8.0, 3.2), constrained_layout=True)
    for ax, (design_name, title) in zip(axes, panels):
        draw_design(ax, designs[design_name], title)
    add_legend(fig)
    fig.savefig(FIGURES_DIR / "fig_qual_dqn.pdf")
    fig.savefig(FIGURES_DIR / "fig_qual_dqn.png", dpi=220)
    plt.close(fig)


def main():
    """
    Loads (or recovers) the designs and draws both field figures.

    Returns:
    --> None: writes fig_qual_search and fig_qual_dqn into results/figures/
    """
    # Step 1. Shared settings, without grid lines on the field panels
    setup_matplotlib()
    plt.rcParams.update({"axes.grid": False})

    # Step 2. Designs, then the two figures
    designs = load_designs()
    plot_lookahead_designs(designs)
    plot_dqn_designs(designs)
    print("wrote fig_qual_search and fig_qual_dqn")


if __name__ == "__main__":
    main()
