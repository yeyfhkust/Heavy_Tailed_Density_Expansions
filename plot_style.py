"""Shared line style for the manuscript figures."""

import matplotlib.pyplot as plt

NAVY = "#1f4e79"
RUST = "#b85c38"
GREEN = "#2a6f4e"
PURPLE = "#6b4c9a"
INK = "#1c1c1c"

BASE_COLOR = {
    "Logistic": NAVY,
    "Hyperbolic secant": RUST,
    "EGB2(2,2)": GREEN,
    "Skewed EGB2(1,2)": PURPLE,
}
BASE_DASH = {
    "Logistic": "-",
    "Hyperbolic secant": (0, (5, 1.6)),
    "EGB2(2,2)": (0, (1.4, 1.3)),
    "Skewed EGB2(1,2)": (0, (6, 1.5, 1.3, 1.5)),
}

# Lines first, then open markers, so a series that agrees with the base
# stays visible instead of being painted over.
PANEL_TITLE = {
    "base": "Base",
    "moderate skew": "Moderate skew",
    "fat tail": "Fat tail",
    "skew + fat tail": "Skew and fat tail",
}

CASE_DRAW = (
    ("base", "line", NAVY, None, None),
    ("fat tail", "line", RUST, None, None),
    ("moderate skew", "mark", NAVY, "o", (0, 6)),
    ("skew + fat tail", "mark", GREEN, "D", (3, 6)),
)


def apply_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "axes.grid": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def bare(ax, xlabel, ylabel, title=None):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, pad=6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def polish(ax, xlabel, ylabel, title=None, loc="best"):
    bare(ax, xlabel, ylabel, title)
    return ax.legend(frameon=False, handlelength=2.6, borderaxespad=0.3, loc=loc)


def outside_legend(fig, ax, ncol=4):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=ncol, frameon=False,
        bbox_to_anchor=(0.5, -0.02), handlelength=2.6, fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.055, 1, 1))


def draw_line(ax, x, y, color, label, ls="-", lw=1.8, zorder=2):
    return ax.plot(
        x, y, color=color, ls=ls, lw=lw, label=label,
        solid_capstyle="round", zorder=zorder,
    )[0]


def draw_markers(ax, x, y, color, label, marker="o", markevery=1,
                 ms=5.6, zorder=4):
    return ax.plot(
        x, y, ls="none", marker=marker, ms=ms,
        markerfacecolor="white", markeredgecolor=color,
        markeredgewidth=1.25, markevery=markevery,
        label=label, zorder=zorder,
    )[0]


def draw_case(ax, x, y, case_name):
    for name, kind, color, marker, every in CASE_DRAW:
        if name != case_name:
            continue
        if kind == "line":
            draw_line(ax, x, y, color, case_name)
        else:
            draw_markers(ax, x, y, color, case_name, marker=marker,
                         markevery=every)
        return
