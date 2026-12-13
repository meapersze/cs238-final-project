"""
style.py

Shared look of every figure in the paper: one fixed color and label per method, the text colors, the matplotlib
settings, and the helpers that save a figure, label lines at their right ends and set up the simulation axis.

@selin (w/ Claude Opus 5.5)
12/13/2026
"""


from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================
# Folders
# ============================================================
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# ============================================================
# Method Colors and Labels
# ============================================================
# One fixed (color, label) per method, used in every figure. The colors are slots of a categorical palette
# validated for color blindness (blue, orange, aqua, yellow, violet), with random search as a neutral grey.
# The order is also the row order of the results tables.
METHOD_STYLES = {
    "random":    ("#9c9c9c", "Random search"),
    "genetic":   ("#00b894", "Genetic (top-K)"),
    "es_adam":   ("#f2a600", "ES + Adam"),
    "cem":       ("#f47230", "Cross-entropy method"),
    "lookahead": ("#257de0", "Greedy lookahead"),
    "dqn":       ("#6a4ce2", "DQN policy"),
}
DQN_COLOR = METHOD_STYLES["dqn"][0]     # DQN run A
DQN_COLOR_LIGHT = "#a99bf0"             # DQN run B
REFERENCE_COLOR = "#9c9c9c"             # reference lines, e.g. the start match or the hand-off marker

# ============================================================
# Text and Axis Colors
# ============================================================
# Text never takes the color of a method, a colored mark next to it carries the identity
TEXT_COLOR = "#191919"
TEXT_COLOR_MUTED = "#666666"
GRID_COLOR = "#e6e6e6"
AXIS_COLOR = "#bdbdbd"


def setup_matplotlib() -> None:
    """
    Applies the shared matplotlib settings (fonts, muted axes, horizontal grid lines only) and creates the
    figures folder. Call once before drawing any figure.

    Returns:
    --> None: updates matplotlib's global settings
    """
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlecolor": TEXT_COLOR,
        "axes.titlepad": 8, "axes.titlelocation": "left",
        "axes.labelsize": 8, "axes.labelcolor": TEXT_COLOR_MUTED,
        "axes.edgecolor": AXIS_COLOR, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID_COLOR, "grid.linewidth": 0.6,
        "xtick.color": TEXT_COLOR_MUTED, "ytick.color": TEXT_COLOR_MUTED,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "xtick.major.size": 3, "ytick.major.size": 0,
        "legend.fontsize": 7, "legend.frameon": False,
        "lines.solid_capstyle": "round",
        "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    })
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(fig: plt.Figure, name: str) -> None:
    """
    Saves a figure into the figures folder as both PDF (for the paper) and PNG (for a quick look).

    Inputs:
    --> fig [plt.Figure]: figure to save
    --> name [str]: file name without extension, e.g. "fig_exp12" [unitless]

    Returns:
    --> None: writes {name}.pdf and {name}.png, then closes the figure
    """
    fig.savefig(FIGURES_DIR / f"{name}.pdf")
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=250)
    plt.close(fig)


def label_line_ends(ax: plt.Axes, lines: list[tuple[float, str, str]], min_gap: float = 0.075,
                    label_x: float = 1.03) -> None:
    """
    Names every line at its right end, in the text color, with a short colored tick connecting the label to
    its line. Labels that would overlap are pushed apart vertically.

    Inputs:
    --> ax [plt.Axes]: axes with a linear y scale
    --> lines [list[tuple[float, str, str]]]: (y value at the right end, label, color) of every line
    --> min_gap [float]: smallest vertical distance allowed between two labels [data units]
    --> label_x [float]: horizontal position of the labels, as a fraction of the axes width [unitless]

    Returns:
    --> None: draws the labels onto ax
    """
    lines = sorted(lines, key=lambda line: line[0])
    label_ys = [line[0] for line in lines]

    # Step 1. Push overlapping labels apart, upwards
    for i in range(1, len(label_ys)):
        label_ys[i] = max(label_ys[i], label_ys[i - 1] + min_gap)

    # Step 2. Re-center every crowded group of labels on the lines it belongs to
    first = 0
    while first < len(label_ys):
        last = first
        while last + 1 < len(label_ys) and label_ys[last + 1] - label_ys[last] <= min_gap + 1e-9:
            last += 1
        shift = (np.mean([line[0] for line in lines[first:last + 1]])
                 - np.mean(label_ys[first:last + 1]))
        for i in range(first, last + 1):
            label_ys[i] += shift
        first = last + 1
    for i in range(1, len(label_ys)):
        label_ys[i] = max(label_ys[i], label_ys[i - 1] + min_gap)

    # Step 3. Keep the top label inside the axes
    _, y_max = ax.get_ylim()
    overflow = label_ys[-1] - (y_max - 0.01) if label_ys else 0
    if overflow > 0:
        label_ys = [y - overflow for y in label_ys]

    # Step 4. Draw the ticks and the labels (x in axes fractions, y in data units)
    transform = ax.get_yaxis_transform()
    for (line_y, label, color), label_y in zip(lines, label_ys):
        ax.plot([1.0, label_x - 0.005], [line_y, label_y], transform=transform, color=color, lw=1.0,
                clip_on=False, solid_capstyle="butt")
        ax.text(label_x, label_y, label, transform=transform, va="center", ha="left",
                fontsize=7, color=TEXT_COLOR, clip_on=False)


def set_log_simulation_axis(ax: plt.Axes, simulation_budget: int) -> None:
    """
    Sets up a logarithmic x axis for simulation counts, from 1 to the budget, with ticks at powers of ten
    and at the budget itself.

    Inputs:
    --> ax [plt.Axes]: axes to set up
    --> simulation_budget [int]: right end of the axis [simulations]

    Returns:
    --> None: alters ax in place
    """
    ax.set_xscale("log")
    ax.set_xlim(1, simulation_budget)
    ticks = [tick for tick in (1, 10, 100, 1000) if tick <= simulation_budget]
    if simulation_budget not in ticks:
        ticks.append(simulation_budget)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{tick:,}" for tick in ticks])
    ax.minorticks_off()
