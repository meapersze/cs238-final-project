"""
make_figures_and_tables.py

Builds the results figures and tables of the paper from the files in results/. Missing results are skipped, so
the script can be run again as results arrive.

Figures (results/figures/, as PDF and PNG):
--> fig_exp12: best match against simulations for Experiments 1-2, both grids and both tasks (Figure 2)
--> fig_exp3_training: DQN training curves on both grids (Figure 3)
--> fig_exp3_heldout: held-out start designs, policy against baselines, on both grids (Figure 4)
Tables (results/, as LaTeX):
--> table_grid.tex: Experiments 1-2 after the full budget, on both grids (Table 3)
--> table_exp3_25.tex and table_exp3_250.tex: Experiment 3 after 25 and 250 simulations (Tables 4 and 5)

Run from final/:
    python -m paper_figures.make_figures_and_tables

@selin (w/ Claude Opus 5.5)
12/13/2026
"""


import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from field_shaping.history import convert_history_to_curve
from paper_figures.style import (DQN_COLOR, DQN_COLOR_LIGHT, METHOD_STYLES, REFERENCE_COLOR, RESULTS_DIR,
                                 TEXT_COLOR_MUTED, label_line_ends, save_figure, set_log_simulation_axis,
                                 setup_matplotlib)

# ============================================================
# Results Folders
# ============================================================
EXPERIMENTS_1_2_DIRS = {"6x6": RESULTS_DIR / "exp12_learn", "10x10": RESULTS_DIR / "exp12_search"}
DQN_RUN_A_DIRS = {"6x6": RESULTS_DIR / "exp3_dqn", "10x10": RESULTS_DIR / "exp3_dqn_10x10"}
DQN_RUN_B_DIRS = {"6x6": RESULTS_DIR / "exp3_dqn_runB", "10x10": RESULTS_DIR / "exp3_dqn_10x10_runB"}

# ============================================================
# Experiment 3 Settings
# ============================================================
POLICY_UPDATES = 25           # updates of one policy episode, also where the hand-off happens [updates]
DEPLOYMENT_BUDGET = 250       # simulations per held-out start design [simulations]
TRAINING_EPISODES = 800       # episodes of a finished training run [episodes]
SMOOTHING_WINDOW = 40         # trailing window of the training curves [episodes]
NUM_HELD_OUT_STARTS = 10      # a results file with fewer curves is still running [designs]

EXPERIMENTS_1_2_METHODS = ("lookahead", "cem", "genetic", "es_adam", "random")   # table row order


def format_grid_label(grid: str) -> str:
    """
    Formats a grid name for a figure title.

    Inputs:
    --> grid [str]: "6x6" or "10x10" [unitless]

    Returns:
    --> label [str]: e.g. "6×6" [unitless]
    """
    num_rods = grid.split("x")[0]
    return f"{num_rods}×{num_rods}"


def load_runs_by_task_and_method(folder: Path) -> dict[tuple[str, str], list[dict]]:
    """
    Loads every Experiments 1-2 results file in a folder, grouped by task and method.

    Inputs:
    --> folder [Path]: folder of {environment}_{task}_{method}_seed{k}.json files

    Returns:
    --> runs [dict[tuple[str, str], list[dict]]]: (task, method) -> the records of all seeds
    """
    runs = defaultdict(list)
    for results_path in sorted(Path(folder).glob("*.json")):
        record = json.loads(results_path.read_text())
        runs[(record["task"], record["method"])].append(record)
    return runs


def plot_experiments_1_2(name: str = "fig_exp12") -> None:
    """
    Draws the Experiments 1-2 figure: one row of panels per grid, one column per task, with the mean and
    one standard deviation over seeds for every method, and a shared legend above the panels.

    Inputs:
    --> name [str]: file name of the figure, without extension [unitless]

    Returns:
    --> None: writes the figure
    """
    runs_per_grid = [(grid, load_runs_by_task_and_method(folder)) for grid, folder in EXPERIMENTS_1_2_DIRS.items()]
    runs_per_grid = [(grid, runs) for grid, runs in runs_per_grid if runs]
    if not runs_per_grid:
        return
    tasks = sorted({task for _, runs in runs_per_grid for task, _ in runs})

    fig, axes = plt.subplots(len(runs_per_grid), len(tasks),
                             figsize=(3.3 * len(tasks), 2.35 * len(runs_per_grid) + 0.3),
                             squeeze=False, sharey=True)
    for row, (grid, runs) in enumerate(runs_per_grid):
        for column, task in enumerate(tasks):
            ax = axes[row][column]
            simulation_budget = 1
            for method, (color, label) in METHOD_STYLES.items():
                seed_runs = runs.get((task, method))
                if not seed_runs:
                    continue

                # Mean and standard deviation over seeds at every simulation count
                simulation_budget = seed_runs[0]["budget"]
                simulation_counts = np.arange(1, simulation_budget + 1)
                curves = np.array([convert_history_to_curve(run["history"], simulation_counts) for run in seed_runs])
                mean, std = np.nanmean(curves, 0), np.nanstd(curves, 0)
                ax.fill_between(simulation_counts, mean - std, mean + std, color=color, alpha=0.13, lw=0)
                ax.plot(simulation_counts, mean, color=color, label=label, lw=1.6, zorder=3)

            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
            set_log_simulation_axis(ax, simulation_budget)
            ax.set_title(f"{task.capitalize()} task ({format_grid_label(grid)})")
            if row == len(runs_per_grid) - 1:
                ax.set_xlabel("Simulations used")
            if column == 0:
                ax.set_ylabel("Best match (cosine)")

    # Shared legend above the panels, strongest method first
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], ncol=len(labels), loc="lower center",
               bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.4)
    fig.tight_layout(w_pad=2.0, h_pad=1.6)
    save_figure(fig, name)


def load_training_log(log_path: Path) -> dict[str, np.ndarray]:
    """
    Loads a DQN training log, which has one line per round of parallel episodes.

    Inputs:
    --> log_path [Path]: train_log.jsonl of a training run

    Returns:
    --> log [dict[str, np.ndarray]]: "episodes", "start_match", "final_match" and "epsilon", one entry per round
    """
    rounds = [json.loads(line) for line in Path(log_path).read_text().splitlines() if line.strip()]
    return {key: np.array([entry[key] for entry in rounds])
            for key in ("episodes", "start_match", "final_match", "epsilon")}


def smooth_over_episodes(episodes: np.ndarray, values: np.ndarray, window: int = SMOOTHING_WINDOW) -> np.ndarray:
    """
    Smooths a training curve with a trailing mean over a fixed number of episodes, so that runs logged
    with different numbers of parallel episodes per round are smoothed in the same way.

    Inputs:
    --> episodes [np.ndarray]: episodes trained at every log point [episodes]
    --> values [np.ndarray]: value logged at every log point [unitless]
    --> window [int]: length of the trailing window [episodes]

    Returns:
    --> smoothed [np.ndarray]: trailing mean at every log point [unitless]
    """
    smoothed = np.empty_like(values)
    for i, episode in enumerate(episodes):
        smoothed[i] = values[(episodes > episode - window) & (episodes <= episode)].mean()
    return smoothed


def plot_dqn_training(name: str = "fig_exp3_training") -> None:
    """
    Draws the DQN training figure, one column per grid. The top panels show the match at the end of every
    training episode (faint dots for single rounds, a line for the trailing mean, one shade per run)
    against the match the episodes start from (dashed), so the gap between them is what the policy adds.
    The bottom panels show the exploration rate, with a dotted line where it reaches its floor.

    Important Notes:
    --> A run that has not finished training (fewer than TRAINING_EPISODES logged) is left out.
    --> The exploration rate has its own panel, never a second y axis on the match panel.

    Inputs:
    --> name [str]: file name of the figure, without extension [unitless]

    Returns:
    --> None: writes the figure
    """
    # Step 1. Collect the finished runs of every grid
    panels = []
    for grid in DQN_RUN_A_DIRS:
        runs = []
        for label, folder, color in (("Run A", DQN_RUN_A_DIRS[grid], DQN_COLOR),
                                     ("Run B", DQN_RUN_B_DIRS[grid], DQN_COLOR_LIGHT)):
            log_path = folder / "train_log.jsonl"
            if log_path.exists():
                log = load_training_log(log_path)
                if log["episodes"].max() >= TRAINING_EPISODES:
                    runs.append((label, log, color))
        if runs:
            panels.append((grid, runs))
    if not panels:
        return

    fig, axes = plt.subplots(2, len(panels), figsize=(3.4 * len(panels), 3.0), sharex="col", squeeze=False,
                             gridspec_kw={"height_ratios": [3.4, 1], "hspace": 0.12, "wspace": 0.42})
    for column, (grid, runs) in enumerate(panels):
        match_ax, epsilon_ax = axes[0, column], axes[1, column]

        # Step 2. Match at the end of every episode, one line per run
        line_ends = []
        for label, log, color in runs:
            episodes = log["episodes"]
            match_ax.scatter(episodes, log["final_match"], s=4, color=color, alpha=0.25, lw=0, zorder=2)
            smoothed_match = smooth_over_episodes(episodes, log["final_match"])
            match_ax.plot(episodes, smoothed_match, color=color, lw=1.8, zorder=3)
            line_ends.append((smoothed_match[-1], label, color))

        # Step 3. Start match as a reference (every run draws its start designs from the same distribution)
        _, first_log, _ = runs[0]
        episodes = first_log["episodes"]
        smoothed_start = smooth_over_episodes(episodes, first_log["start_match"])
        match_ax.plot(episodes, smoothed_start, color=REFERENCE_COLOR, lw=1.2, ls="--", zorder=2)
        line_ends.append((smoothed_start[-1], "Start of episode", REFERENCE_COLOR))

        match_ax.set_ylim(0.15, 0.8)
        match_ax.set_yticks([0.2, 0.4, 0.6, 0.8])
        match_ax.set_ylabel("Match at end of episode" if column == 0 else "")
        match_ax.set_title(f"DQN training, {format_grid_label(grid)} grid")
        label_line_ends(match_ax, line_ends, min_gap=0.05)

        # Step 4. Exploration rate, with a dotted line where it reaches its floor
        epsilon = first_log["epsilon"]
        floor_episode = episodes[np.argmax(epsilon <= epsilon.min() + 1e-3)]
        for ax in (match_ax, epsilon_ax):
            ax.axvline(floor_episode, color=REFERENCE_COLOR, lw=0.8, ls=":", zorder=1)
        epsilon_ax.fill_between(episodes, 0, epsilon, color=REFERENCE_COLOR, alpha=0.15, lw=0)
        epsilon_ax.plot(episodes, epsilon, color=TEXT_COLOR_MUTED, lw=1.2)
        epsilon_ax.set_ylim(0, 1.05)
        epsilon_ax.set_yticks([0, 1])
        epsilon_ax.set_ylabel("Exploration\nrate $\\epsilon$" if column == 0 else "")
        epsilon_ax.set_xlabel("Training episodes")
        epsilon_ax.set_xlim(0, episodes.max())
        epsilon_ax.grid(False)

    fig.align_ylabels(axes[:, 0])
    save_figure(fig, name)


def load_mean_curve(results_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Loads the best-match curves of an Experiment 3 results file and averages them over start designs.

    Important Notes:
    --> Index 0 of every curve is the start design itself, whose measurement is not counted, so the
        returned simulation counts start at 0.

    Inputs:
    --> results_path [Path]: an eval_*.json file with one curve per held-out start design

    Returns:
    --> tuple[np.ndarray, np.ndarray, np.ndarray]: simulation counts, mean and standard deviation of the match
    """
    curves = json.loads(Path(results_path).read_text())["curves"]
    num_points = min(len(curve) for curve in curves)
    curves = np.array([curve[:num_points] for curve in curves])
    return np.arange(num_points), curves.mean(0), curves.std(0)


def plot_held_out_results(name: str = "fig_exp3_heldout") -> None:
    """
    Draws the held-out start designs figure, one panel per grid: best match against simulations for the
    baselines, the DQN policy alone, and the policy handing over to greedy lookahead after its 25 updates.
    Only run A of the DQN is drawn, run B is reported in the tables.

    Important Notes:
    --> The x axis is linear, so that the 25-250 range where the curves converge gets most of the width.
    --> The policy alone has no shaded region, since it overlaps the hand-off curve for its first 25 updates.

    Inputs:
    --> name [str]: file name of the figure, without extension [unitless]

    Returns:
    --> None: writes the figure
    """
    handoff_files = {"6x6": "eval_handoff_lookahead_runA.json", "10x10": "eval_handoff_lookahead_10x10.json"}

    fig, axes = plt.subplots(1, len(DQN_RUN_A_DIRS), figsize=(3.4 * len(DQN_RUN_A_DIRS), 2.9), squeeze=False,
                             gridspec_kw={"wspace": 0.55})
    for ax, (grid, folder) in zip(axes[0], DQN_RUN_A_DIRS.items()):
        # (results file, color, label, line style, opacity of the shaded region)
        lines = [(folder / "eval_random.json", METHOD_STYLES["random"][0], "Random", "-", 0.09),
                 (folder / "eval_cem.json", METHOD_STYLES["cem"][0], "CEM", "-", 0.09),
                 (folder / "eval_lookahead.json", METHOD_STYLES["lookahead"][0], "Lookahead", "-", 0.09),
                 (folder / f"eval_dqn_chained{DEPLOYMENT_BUDGET}.json", DQN_COLOR, "DQN alone", (0, (2, 1.5)), 0.0),
                 (folder / handoff_files[grid], DQN_COLOR, "DQN + lookahead", "-", 0.09)]

        line_ends = []
        for results_path, color, label, line_style, band_opacity in lines:
            if not results_path.exists():
                continue
            simulations, mean, std = load_mean_curve(results_path)
            # Skip index 0, the start design itself
            if band_opacity:
                ax.fill_between(simulations[1:], (mean - std)[1:], (mean + std)[1:], color=color,
                                alpha=band_opacity, lw=0)
            ax.plot(simulations[1:], mean[1:], color=color, lw=1.6, ls=line_style, zorder=3)
            line_ends.append((mean[-1], label, color))

        ax.axvline(POLICY_UPDATES, color=REFERENCE_COLOR, lw=0.8, ls=":", zorder=1)
        ax.text(POLICY_UPDATES + 4, 0.935, "policy hands over to lookahead", ha="left", va="top",
                fontsize=6.5, color=TEXT_COLOR_MUTED)
        ax.set_ylim(0.2, 0.95)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8])
        ax.set_xlim(0, DEPLOYMENT_BUDGET)
        ax.set_xticks([0, 50, 100, 150, 200, 250])
        ax.set_xlabel("Simulations used at deployment")
        ax.set_ylabel("Best match (cosine)" if ax is axes[0, 0] else "")
        ax.set_title(f"Held-out start designs, {format_grid_label(grid)} grid")
        label_line_ends(ax, line_ends, min_gap=0.06)
    save_figure(fig, name)


def format_mean_and_std(mean: float, std: float, bold: bool = False) -> str:
    """
    Formats a mean and standard deviation as a LaTeX table cell, e.g. "$0.864 \\pm 0.030$".

    Inputs:
    --> mean [float]: mean value [unitless]
    --> std [float]: standard deviation [unitless]
    --> bold [bool]: if True, the mean is set in bold [unitless]

    Returns:
    --> cell [str]: LaTeX math for one table cell
    """
    mean_text = f"\\mathbf{{{mean:.3f}}}" if bold else f"{mean:.3f}"
    return f"${mean_text} \\pm {std:.3f}$"


def write_grid_comparison_table() -> None:
    """
    Writes the Experiments 1-2 table: best match after the full budget for every method, on both tasks
    and both grids, as mean and standard deviation over seeds, with the best value of every column in bold.

    Returns:
    --> None: writes results/table_grid.tex
    """
    runs_per_grid = {grid: load_runs_by_task_and_method(folder)
                     for grid, folder in EXPERIMENTS_1_2_DIRS.items() if folder.exists()}
    if len(runs_per_grid) < 2:
        return
    columns = [(task, grid) for task in ("focus", "pattern") for grid in runs_per_grid]

    # Step 1. Mean and standard deviation of the final best match, and the best mean of every column
    cells, best_per_column = {}, {}
    for task, grid in columns:
        for method in EXPERIMENTS_1_2_METHODS:
            seed_runs = runs_per_grid[grid].get((task, method))
            if seed_runs:
                final_matches = [run["final_best"] for run in seed_runs]
                cells[(method, task, grid)] = (np.mean(final_matches), np.std(final_matches))
        best_per_column[(task, grid)] = max(cells[(method, task, grid)][0]
                                            for method in METHOD_STYLES if (method, task, grid) in cells)

    # Step 2. Write the LaTeX table
    grid_headers = " & ".join(f"${grid.split('x')[0]} \\times {grid.split('x')[0]}$" for _, grid in columns)
    lines = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
             " & \\multicolumn{2}{c}{Focus task} & \\multicolumn{2}{c}{Pattern task} \\\\",
             "\\cmidrule(lr){2-3} \\cmidrule(l){4-5}",
             "Method & " + grid_headers + " \\\\", "\\midrule"]
    for method in EXPERIMENTS_1_2_METHODS:
        row = [METHOD_STYLES[method][1]]
        for task, grid in columns:
            if (method, task, grid) not in cells:
                row.append("--")
                continue
            mean, std = cells[(method, task, grid)]
            row.append(format_mean_and_std(mean, std, bold=np.isclose(mean, best_per_column[(task, grid)])))
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (RESULTS_DIR / "table_grid.tex").write_text("\n".join(lines))


def read_match_after(results_path: Path, num_simulations: int) -> tuple[float, float] | None:
    """
    Reads the mean and standard deviation, over held-out start designs, of the best match after a given
    number of simulations.

    Inputs:
    --> results_path [Path]: an eval_*.json file with one curve per held-out start design
    --> num_simulations [int]: index into the curves, where 0 is the start design itself and -1 the end of
        the budget [simulations]

    Returns:
    --> tuple[float, float] | None: mean and standard deviation, or None if the file is missing or the run
        has not finished all start designs
    """
    if not Path(results_path).exists():
        return None
    curves = json.loads(Path(results_path).read_text())["curves"]
    if len(curves) < NUM_HELD_OUT_STARTS:
        return None
    matches = np.array([curve[num_simulations] for curve in curves])
    return matches.mean(), matches.std()


def write_experiment_3_table(file_name: str, row_groups: list[list[tuple]], num_reference_groups: int = 0) -> None:
    """
    Writes one Experiment 3 table with a 6x6 and a 10x10 column. Groups of rows are separated by a rule,
    missing results show as a dash, and the best value of every column is set in bold.

    Inputs:
    --> file_name [str]: name of the .tex file written into results/ [unitless]
    --> row_groups [list[list[tuple]]]: groups of rows, where every row is
        (label, 6x6 results file, 10x10 results file, number of simulations to read the curves at)
    --> num_reference_groups [int]: the first groups are reference rows, never set in bold [groups]

    Returns:
    --> None: writes the table
    """
    # Step 1. Read every cell
    rows = [(group, label, [read_match_after(path_6x6, num_simulations), read_match_after(path_10x10, num_simulations)])
            for group, group_rows in enumerate(row_groups)
            for label, path_6x6, path_10x10, num_simulations in group_rows]

    # Step 2. Best mean of every column, among the rows that are compared
    best_per_column = [max((cells[column][0] for group, _, cells in rows
                            if group >= num_reference_groups and cells[column] is not None), default=None)
                       for column in range(2)]

    # Step 3. Write the LaTeX table
    lines = ["\\begin{tabular}{@{}lcc@{}}", "\\toprule",
             "Method & $6 \\times 6$ grid & $10 \\times 10$ grid \\\\", "\\midrule"]
    previous_group = 0
    for group, label, cells in rows:
        if group != previous_group:
            lines.append("\\midrule")
            previous_group = group
        row = [label]
        for column, cell in enumerate(cells):
            if cell is None:
                row.append("--")
                continue
            is_best = group >= num_reference_groups and np.isclose(cell[0], best_per_column[column])
            row.append(format_mean_and_std(cell[0], cell[1], bold=is_best))
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (RESULTS_DIR / file_name).write_text("\n".join(lines))


def write_experiment_3_tables() -> None:
    """
    Writes the two Experiment 3 tables, with the best match on the held-out start designs on both grids.

    Important Notes:
    --> table_exp3_25.tex compares every method after 25 simulations, the budget of the policy's 25 updates.
    --> table_exp3_250.tex compares every way of spending the full budget: the baselines alone, the policy
        alone, and the policy's 25 updates followed by a hand-off.
    --> Simulations are counted after the start design, whose own measurement is not counted.

    Returns:
    --> None: writes results/table_exp3_25.tex and results/table_exp3_250.tex
    """
    run_a_6x6, run_b_6x6 = DQN_RUN_A_DIRS["6x6"], DQN_RUN_B_DIRS["6x6"]
    run_a_10x10, run_b_10x10 = DQN_RUN_A_DIRS["10x10"], DQN_RUN_B_DIRS["10x10"]
    chained_file = f"eval_dqn_chained{DEPLOYMENT_BUDGET}.json"

    def baseline_rows(num_simulations):
        return [("Random search", run_a_6x6 / "eval_random.json", run_a_10x10 / "eval_random.json", num_simulations),
                ("Cross-entropy method", run_a_6x6 / "eval_cem.json", run_a_10x10 / "eval_cem.json", num_simulations),
                ("Greedy lookahead", run_a_6x6 / "eval_lookahead.json", run_a_10x10 / "eval_lookahead.json", num_simulations)]

    # After the policy's 25 updates
    write_experiment_3_table("table_exp3_25.tex", [
        [("Start design (no updates)", run_a_6x6 / "eval_lookahead.json", run_a_10x10 / "eval_lookahead.json", 0)],
        baseline_rows(POLICY_UPDATES),
        [("DQN policy, run A", run_a_6x6 / "eval_dqn_T25.json", run_a_10x10 / "eval_dqn_T25.json", POLICY_UPDATES),
         ("DQN policy, run B", run_b_6x6 / "eval_dqn_T25.json", run_b_10x10 / "eval_dqn_T25.json", POLICY_UPDATES)],
    ], num_reference_groups=1)

    # After the full deployment budget (index -1 is the end of every curve)
    write_experiment_3_table("table_exp3_250.tex", [
        baseline_rows(-1),
        [("DQN policy alone, run A", run_a_6x6 / chained_file, run_a_10x10 / chained_file, -1),
         ("DQN policy alone, run B", run_b_6x6 / chained_file, run_b_10x10 / chained_file, -1)],
        [("DQN + lookahead, run A", run_a_6x6 / "eval_handoff_lookahead_runA.json",
          run_a_10x10 / "eval_handoff_lookahead_10x10.json", -1),
         ("DQN + lookahead, run B", run_a_6x6 / "eval_handoff_lookahead_runB.json",
          run_b_10x10 / "eval_handoff_lookahead_runB.json", -1),
         ("DQN + cross-entropy, run A", run_a_6x6 / "eval_handoff_cem_runA.json",
          run_a_10x10 / "eval_handoff_cem_10x10.json", -1)],
    ])


def main():
    """
    Builds every results figure and table of the paper.

    Returns:
    --> None: writes the figures into results/figures/ and the tables into results/
    """
    setup_matplotlib()
    plot_experiments_1_2()
    plot_dqn_training()
    plot_held_out_results()
    write_grid_comparison_table()
    write_experiment_3_tables()
    print(f"figures and tables written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
