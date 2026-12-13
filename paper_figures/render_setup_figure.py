"""
render_setup_figure.py

Draws the simulation setup figure of the paper (Figure 1): the design region with no input signal, the field once
the source is switched on, and the target receivers of both tasks on both grid sizes. Every panel shows the
uniform start design, with every rod at START_PERMITTIVITY.

Panels:
--> (a) the 10x10 design region with no input signal: rods, source and receivers
--> (b) the same region with the 6 GHz input signal switched on, showing |Ez|^2
--> (c) the target receivers of the focus and pattern tasks on the 10x10 grid
--> (d) the same on the 6x6 grid

Writes results/figures/fig_setup.{pdf,png}. Run from final/:
    python -m paper_figures.render_setup_figure

@selin (w/ Claude Opus 5.5)
12/13/2026
"""


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import phos_simulation as phos

from field_shaping.problem import (apply_design_to_environment, build_environment, create_start_design,
                                   get_bright_receiver_keys)
from paper_figures.style import FIGURES_DIR, METHOD_STYLES, setup_matplotlib

# ============================================================
# Colors
# ============================================================
FOCUS_COLOR = METHOD_STYLES["cem"][0]           # orange
PATTERN_COLOR = METHOD_STYLES["genetic"][0]     # aqua
SOURCE_COLOR = METHOD_STYLES["lookahead"][0]    # blue
RECEIVER_COLOR = "#b0b0b0"
ROD_FILL_COLOR = "#e3e3e3"
ROD_EDGE_COLOR = "#9c9c9c"
FRAME_COLOR = "#d0d0d0"

# Canvas cells above this permittivity are the metal walls around the source [unitless]
METAL_PERMITTIVITY_THRESHOLD = 5e5


def build_start_design_environment(environment_name: str) -> tuple:
    """
    Builds an environment with the uniform start design applied, along with its plotting geometry.

    Inputs:
    --> environment_name [str]: a key of ENVIRONMENT_CONFIGS [unitless]

    Returns:
    --> tuple: (env, canvas, extent, x, y), where canvas is the permittivity of every cell and extent, x and
        y place the canvas on the plot [meters]
    """
    env = build_environment(environment_name)
    num_rods_per_side = env.grid.num_rods_x
    apply_design_to_environment(env, create_start_design(num_rods_per_side * num_rods_per_side))
    canvas = env.design_region._canvas
    extent, x, y, _ = phos.visualization._axis_geometry(canvas.shape, env.design_region.resolution)
    return env, canvas, extent, x, y


def draw_receivers(ax: plt.Axes, env: phos.Environment, x: np.ndarray, y: np.ndarray, canvas_shape: tuple,
                   highlighted: dict[str, list] | None = None) -> None:
    """
    Draws every receiver as a thin grey line, and the highlighted receivers as thicker lines in their color.

    Inputs:
    --> ax [plt.Axes]: panel to draw on
    --> env [phos.Environment]: initialized environment
    --> x, y [np.ndarray]: cell coordinates of the canvas [meters]
    --> canvas_shape [tuple]: shape of the canvas [cells]
    --> highlighted [dict[str, list] | None]: color -> receiver keys drawn in that color

    Returns:
    --> None: draws onto ax
    """
    highlighted = highlighted or {}
    highlighted_keys = {key for keys in highlighted.values() for key in keys}
    groups = [(RECEIVER_COLOR, 0.9, [key for key in env.external_receivers if key not in highlighted_keys])]
    groups += [(color, 2.6, keys) for color, keys in highlighted.items()]

    for color, line_width, keys in groups:
        receiver_cells = np.zeros(canvas_shape)
        for key in keys:
            receiver_cells += env.external_receivers[key]._mask
        if receiver_cells.any():
            ax.contour(x, y, np.flipud(receiver_cells), [0.5], colors=color, linewidths=line_width)


def draw_rods(ax: plt.Axes, canvas: np.ndarray, x: np.ndarray, y: np.ndarray, color: str = ROD_EDGE_COLOR,
              fill: bool = False, extent: list | None = None, opacity: float = 1.0) -> None:
    """
    Draws the rod outlines, optionally filled. Rods are the canvas cells that are neither background
    (permittivity 1) nor metal wall.

    Inputs:
    --> ax [plt.Axes]: panel to draw on
    --> canvas [np.ndarray]: permittivity of every cell [unitless]
    --> x, y [np.ndarray]: cell coordinates of the canvas [meters]
    --> color [str]: outline color [unitless]
    --> fill [bool]: if True, the rods are filled in light grey [unitless]
    --> extent [list | None]: plot extent of the canvas, required when fill is True [meters]
    --> opacity [float]: opacity of the outlines [unitless]

    Returns:
    --> None: draws onto ax
    """
    rod_cells = (canvas != 1.0) & (canvas < METAL_PERMITTIVITY_THRESHOLD)
    if fill:
        ax.imshow(np.flipud(np.where(rod_cells, 1.0, np.nan)), cmap=ListedColormap([ROD_FILL_COLOR]),
                  origin="lower", extent=extent, interpolation="nearest")
    ax.contour(x, y, np.flipud(rod_cells.astype(float)), [0.5], colors=color, linewidths=0.5, alpha=opacity)


def draw_source(ax: plt.Axes, env: phos.Environment, x: np.ndarray, y: np.ndarray) -> None:
    """
    Draws every external source as a thick blue line.

    Inputs:
    --> ax [plt.Axes]: panel to draw on
    --> env [phos.Environment]: initialized environment
    --> x, y [np.ndarray]: cell coordinates of the canvas [meters]

    Returns:
    --> None: draws onto ax
    """
    for source in env.external_sources.values():
        ax.contour(x, y, np.flipud(source._mask.astype(float)), [0.5], colors=SOURCE_COLOR, linewidths=2.2)


def draw_metal_walls(ax: plt.Axes, canvas: np.ndarray, x: np.ndarray, y: np.ndarray) -> None:
    """
    Draws the outline of the metal walls around the source.

    Inputs:
    --> ax [plt.Axes]: panel to draw on
    --> canvas [np.ndarray]: permittivity of every cell [unitless]
    --> x, y [np.ndarray]: cell coordinates of the canvas [meters]

    Returns:
    --> None: draws onto ax
    """
    wall_cells = (canvas >= METAL_PERMITTIVITY_THRESHOLD).astype(float)
    ax.contour(x, y, np.flipud(wall_cells), [0.5], colors="0.2", linewidths=0.8)


def draw_empty_region_panel(ax: plt.Axes, env, canvas, extent, x, y) -> None:
    """
    Panel (a): the design region with no input signal, showing the rods, the source and the receivers.

    Inputs:
    --> ax [plt.Axes]: panel to draw on
    --> env, canvas, extent, x, y: output of build_start_design_environment

    Returns:
    --> None: draws onto ax
    """
    ax.imshow(np.zeros_like(canvas), cmap="Greys", vmin=0, vmax=1, origin="lower", extent=extent)
    draw_rods(ax, canvas, x, y, fill=True, extent=extent)
    draw_metal_walls(ax, canvas, x, y)
    draw_receivers(ax, env, x, y, canvas.shape)
    draw_source(ax, env, x, y)
    ax.set_title("(a) No input signal")


def draw_field_panel(ax: plt.Axes, env, canvas, extent, x, y) -> None:
    """
    Panel (b): the same region with the source switched on, showing the field intensity |Ez|^2.

    Important Notes:
    --> The color scale is capped at the 98th percentile, so the bright spot at the source does not wash
        out the rest of the field.

    Inputs:
    --> ax [plt.Axes]: panel to draw on
    --> env, canvas, extent, x, y: output of build_start_design_environment

    Returns:
    --> None: draws onto ax
    """
    ez_field = phos.simulate_total_ez_field(env)
    intensity = np.flipud(np.abs(ez_field) ** 2)
    ax.imshow(intensity, cmap="magma", origin="lower", extent=extent, vmin=0, vmax=np.percentile(intensity, 98))
    draw_rods(ax, canvas, x, y, color="white", opacity=0.35)
    draw_receivers(ax, env, x, y, canvas.shape)
    draw_source(ax, env, x, y)
    ax.set_title("(b) With input signal, $|E_z|^2$")


def draw_targets_panel(ax: plt.Axes, env, canvas, extent, x, y, title: str) -> None:
    """
    Panels (c) and (d): which receivers each task asks to be bright.

    Inputs:
    --> ax [plt.Axes]: panel to draw on
    --> env, canvas, extent, x, y: output of build_start_design_environment
    --> title [str]: panel title [unitless]

    Returns:
    --> None: draws onto ax
    """
    num_rods_per_side = env.grid.num_rods_x
    ax.imshow(np.zeros_like(canvas), cmap="Greys", vmin=0, vmax=1, origin="lower", extent=extent)
    draw_rods(ax, canvas, x, y, color="#c8c8c8")
    draw_metal_walls(ax, canvas, x, y)
    draw_receivers(ax, env, x, y, canvas.shape,
                   highlighted={FOCUS_COLOR: get_bright_receiver_keys(num_rods_per_side, "focus"),
                                PATTERN_COLOR: get_bright_receiver_keys(num_rods_per_side, "pattern")})
    draw_source(ax, env, x, y)
    ax.set_title(title)


def main():
    """
    Draws the four panels side by side with a shared legend below them.

    Returns:
    --> None: writes results/figures/fig_setup.{pdf,png}
    """
    # Step 1. Shared settings, without grid lines on the field panels
    setup_matplotlib()
    plt.rcParams.update({"axes.grid": False})
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.3), constrained_layout=True)

    # Step 2. The two grids, at the uniform start design
    grid_10x10 = build_start_design_environment("grid_10x10")    # Experiments 1-2
    grid_6x6 = build_start_design_environment("grid_6x6")        # Experiment 3

    # Step 3. The four panels
    draw_empty_region_panel(axes[0], *grid_10x10)
    draw_field_panel(axes[1], *grid_10x10)
    draw_targets_panel(axes[2], *grid_10x10, "(c) Target receivers, $10\\times10$")
    draw_targets_panel(axes[3], *grid_6x6, "(d) Target receivers, $6\\times6$")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color(FRAME_COLOR)

    # Step 4. Shared legend and output
    legend_entries = [Line2D([], [], color=SOURCE_COLOR, lw=2.2, label="Source (6 GHz)"),
                      Line2D([], [], color=RECEIVER_COLOR, lw=1, label="Receiver"),
                      Line2D([], [], color=FOCUS_COLOR, lw=2.6, label="Focus target"),
                      Line2D([], [], color=PATTERN_COLOR, lw=2.6, label="Pattern targets")]
    fig.legend(handles=legend_entries, loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    fig.savefig(FIGURES_DIR / "fig_setup.pdf")
    fig.savefig(FIGURES_DIR / "fig_setup.png", dpi=200)
    print("wrote", FIGURES_DIR / "fig_setup")


if __name__ == "__main__":
    main()
