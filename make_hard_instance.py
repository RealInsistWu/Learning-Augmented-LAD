"""Generate the hard-instance schematic for the randomized lower bound."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(HERE / ".cache"))

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patheffects as path_effects
from matplotlib.text import Text


BLACK = "#171717"
GREY = "#707070"
MID_GREY = "#686868"
LIGHT_GREY = "#BDBDBD"
BLUE = "#184EA1"
BLUE_LIGHT = "#DCE8F6"
RED = "#B51B27"
RED_DARK = "#A9161A"
GREEN_WASH = "#DFEFDA"
VIOLET_WASH = "#EEE7F2"
PHASE_ALT = "#E7EEF7"
LABEL_SIZE = 10


mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIX Two Text", "Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "font.size": LABEL_SIZE,
        "axes.linewidth": 0.8,
        "svg.fonttype": "path",
        "pdf.fonttype": 42,
        "mathtext.fontset": "stix",
    }
)


def deadline_arrow(ax: plt.Axes, x: float, y: float, reached: bool) -> None:
    """Draw an implicit deadline as a vertical arrow to the time axis."""
    color = BLUE
    linestyle = "-"
    ax.plot([x, x], [0.14, y], color=color, lw=0.8, ls=linestyle, zorder=3)
    ax.plot([x - 0.008, x + 0.008], [y, y], color=color, lw=0.8, zorder=3)
    ax.scatter(
        [x],
        [0.14],
        marker="v",
        s=37,
        facecolor="white",
        edgecolor=color,
        linewidth=0.8,
        zorder=6,
    )


def draw_representative_phase(ax: plt.Axes) -> None:
    """Draw the request batch and reached deadlines in one type-K_p phase."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    axis_x = 0.077
    axis_y = 0.115
    release_x = 0.142
    phase_end_x = 0.670
    plot_top = 0.905

    levels = [0.235, 0.350, 0.465, 0.615, 0.725, 0.855]
    level_labels = [r"$x^p_0$", r"$x^p_1$", r"$x^p_2$", r"$x^p_{K_p}$", r"$x^p_{K_p+1}$", r"$x^p_N$"]
    request_labels = [r"$r^p_0$", r"$r^p_1$", r"$r^p_2$", r"$r^p_{K_p}$", r"$r^p_{K_p+1}$", r"$r^p_N$"]
    request_sizes = [82, 66, 52, 33, 25, 15]
    deadline_x = [0.235, 0.325, 0.415, 0.565, 0.770, 0.915]
    deadline_labels = [r"$d^p_0$", r"$d^p_1$", r"$d^p_2$", r"$d^p_{K_p}$", r"$d^p_{K_p+1}$", r"$d^p_N$"]
    reached = [True, True, True, True, False, False]

    # Phase-active region and the part of the deadline schedule beyond the phase end.
    ax.add_patch(
        Rectangle(
            (release_x, axis_y),
            phase_end_x - release_x,
            plot_top - axis_y,
            facecolor=GREEN_WASH,
            edgecolor="none",
            alpha=0.62,
            zorder=0,
        )
    )
    ax.add_patch(
        Rectangle(
            (phase_end_x, axis_y),
            0.955 - phase_end_x,
            plot_top - axis_y,
            facecolor=VIOLET_WASH,
            edgecolor="none",
            alpha=0.70,
            zorder=0,
        )
    )

    for y, label in zip(levels, level_labels):
        ax.plot(
            [axis_x, 0.955],
            [y, y],
            color=MID_GREY,
            lw=0.55,
            ls=(0, (4.0, 4.0)),
            zorder=1,
        )
        ax.text(axis_x - 0.01, y, label, ha="right", va="center", fontsize=LABEL_SIZE, color=BLACK)

    ax.text(axis_x - 0.017, 0.545, r"$\vdots$", ha="right", va="center", fontsize=LABEL_SIZE, color=BLACK)
    ax.text(axis_x - 0.017, 0.790, r"$\vdots$", ha="right", va="center", fontsize=LABEL_SIZE, color=BLACK)

    # Axes use elapsed time, so the deadline labels remain d_i rather than T_p+d_i.
    ax.annotate(
        "",
        xy=(0.975, axis_y),
        xytext=(0.064, axis_y),
        arrowprops={"arrowstyle": "-|>", "lw": 1.0, "color": BLACK, "mutation_scale": 9},
        zorder=7,
    )
    ax.annotate(
        "",
        xy=(axis_x, 0.965),
        xytext=(axis_x, 0.085),
        arrowprops={"arrowstyle": "-|>", "lw": 1.0, "color": BLACK, "mutation_scale": 9},
        zorder=7,
    )
    ax.text(
        0.98,
        axis_y - 0.08,
        "Time",
        ha="right",
        va="bottom",
        fontsize=LABEL_SIZE,
        color=BLACK,
    )
    ax.text(
        axis_x - 0.044,
        0.964,
        "Location",
        ha="center",
        va="top",
        fontsize=LABEL_SIZE,
        color=BLACK,
    )

    # The same batch is released at the beginning of every phase.
    ax.plot([release_x, release_x], [axis_y, plot_top], color=RED, lw=1.15, ls=(0,(4,2.5)), zorder=5)
    for y, req, size in zip(levels, request_labels, request_sizes):
        ax.scatter(
            [release_x],
            [y],
            s=size,
            facecolor=RED,
            edgecolor=RED_DARK,
            linewidth=0.52,
            zorder=8,
        )
        ax.text(release_x + 0.018, y, req, ha="left", va="center", fontsize=LABEL_SIZE, color=RED_DARK)

    ax.text(release_x, axis_y - 0.02, r"$0$", ha="center", va="top", fontsize=LABEL_SIZE, color=BLACK)
    ax.text(
        0.105,
        0.92,
        r"interval start",
        ha="left",
        va="bottom",
        fontsize=LABEL_SIZE,
        fontweight="bold",
        color=RED_DARK,
    )

    for x, y, label, is_reached in zip(deadline_x, levels, deadline_labels, reached):
        deadline_arrow(ax, x, y, is_reached)
        ax.text(
            x,
            axis_y - 0.02,
            label,
            ha="center",
            va="top",
            fontsize=LABEL_SIZE,
            color=BLACK,
        )

    # The random type K_p fixes the phase duration.
    ax.plot(
        [phase_end_x, phase_end_x],
        [axis_y, plot_top],
        color=RED,
        lw=1.15,
        ls=(0, (4.0, 2.5)),
        zorder=5,
    )

    ax.text(
        phase_end_x,
        axis_y - 0.02,
        r"$R^{2K_p}$",
        ha="center",
        va="top",
        fontsize=LABEL_SIZE,
        color=BLACK,
    )
    ax.text(
        phase_end_x,
        0.92,
        "interval end",
        ha="center",
        va="bottom",
        fontsize=LABEL_SIZE,
        fontweight="bold",
        color=RED_DARK,
    )

    ax.text(
        0.407,
        0.845,
        "Deadlines within interval\n"+r"($i\leq K_p$)",
        ha="center",
        va="center",
        fontsize=LABEL_SIZE,
        color=BLUE,
        zorder=9,
    )
    ax.text(
        0.812,
        0.845,
        "Deadlines outside interval\n"+r"($i>K_p$)",
        ha="center",
        va="center",
        fontsize=LABEL_SIZE,
        color=BLUE,
        zorder=9,
    )


def draw_phase_strip(ax: plt.Axes) -> None:
    """Draw the unscaled concatenation of independently sampled phases."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    baseline = 0.39
    boundaries = [0.090, 0.258, 0.438, 0.714, 0.915]
    boundary_labels = [r"$T_1$", r"$T_2$", r"$T_3$", r"$T_M$", r"$T_{M+1}$"]
    phase_labels = [r"$L_1$", r"$L_2$", r"$\cdots$", r"$L_M$"]
    fills = [GREEN_WASH, PHASE_ALT, "#F4F4F4", GREEN_WASH]

    for left, right, label, fill in zip(boundaries[:-1], boundaries[1:], phase_labels, fills):
        ax.add_patch(
            Rectangle(
                (left, baseline),
                right - left,
                0.35,
                facecolor=fill,
                edgecolor=MID_GREY,
                linewidth=0.55,
                zorder=0,
            )
        )
        ax.text((left + right) / 2, 0.565, label, ha="center", va="center", fontsize=LABEL_SIZE, color=BLACK)

    ax.annotate(
        "",
        xy=(0.965, baseline),
        xytext=(0.062, baseline),
        arrowprops={"arrowstyle": "-|>", "lw": 0.95, "color": BLACK, "mutation_scale": 8},
        zorder=4,
    )

    # A miniature vertical stack marks the identical batch at every phase boundary.
    for idx, (x, label) in enumerate(zip(boundaries, boundary_labels)):
        ax.plot([x, x], [baseline, 0.78], color=RED, lw=0.65, alpha=1.0, zorder=3)
        ax.scatter(
            [x, x, x],
            [0.49, 0.61, 0.73],
            s=[17, 12, 8],
            facecolor=RED,
            edgecolor=RED_DARK,
            linewidth=0.35,
            zorder=5,
        )
        ax.text(x, 0.255, label, ha="center", va="top", fontsize=LABEL_SIZE, color=BLACK)

def save_outputs(fig: plt.Figure, stem: Path) -> None:
    """Export a fixed seven-inch canvas with 10-point main labels."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in fig.findobj(match=Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        if text.get_fontsize() < LABEL_SIZE:
            raise ValueError(f"Figure label is smaller than {LABEL_SIZE} pt")
        box = text.get_window_extent(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width + 1 or box.y1 > fig.bbox.height + 1:
            raise ValueError(f"Figure label extends outside the canvas: {text.get_text()!r}")
    metadata = {"Creator": "Matplotlib", "Title": "Hard instance"}
    with mpl.rc_context({"savefig.bbox": None, "svg.fonttype": "path"}):
        fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
        fig.savefig(stem.with_suffix(".svg"), facecolor="white")
        outlined = []
        for text in fig.findobj(match=Text):
            if not text.get_usetex() and not text.get_path_effects():
                outlined.append(text)
                text.set_path_effects([path_effects.Normal()])
        try:
            fig.savefig(stem.with_suffix(".pdf"), facecolor="white", metadata=metadata)
        finally:
            for text in outlined:
                text.set_path_effects([])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # The manuscript includes this native-size canvas at its full text width.
    fig = plt.figure(figsize=(7.0, 2.65), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[4.2, 1.15], hspace=0.02)
    fig.subplots_adjust(left=0.02, right=0.99, bottom=0.05, top=0.97)
    ax_phase = fig.add_subplot(gs[0])
    ax_strip = fig.add_subplot(gs[1])
    draw_representative_phase(ax_phase)
    draw_phase_strip(ax_strip)
    stem = args.out_dir / "hard_instance"
    save_outputs(fig, stem)
    plt.close(fig)
    print(f"Figures: {stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
