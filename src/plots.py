from __future__ import annotations

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter


INK = "#193340"
MUTED = "#475E68"
INDIVIDUAL = "#183C53"
LOW_RISK = "#2D766D"
HIGH_RISK = "#A4523C"


def plot_survival(
    curve: pd.DataFrame,
    km: pd.DataFrame,
    risk_group: str,
    calibrated_survival: dict[str, float],
) -> Figure:
    fig = Figure(figsize=(6.4, 4.8), dpi=300, facecolor="white")
    fig.text(
        0.058, 0.946, "Overall survival after surgery",
        va="top", fontsize=17.5, fontweight="bold", color=INK,
    )
    ax = fig.add_axes((0.135, 0.303, 0.807, 0.468))

    (individual,) = ax.plot(
        curve["Years"], curve["Survival"], color=INDIVIDUAL, linewidth=2.75,
        label="Individual prediction", solid_capstyle="round", zorder=4,
    )
    legend_handles = [individual]
    for group, label, color, dash in (
        ("Low risk", "Low-risk KM", LOW_RISK, (5, 2)),
        ("High risk", "High-risk KM", HIGH_RISK, (2, 2)),
    ):
        subset = km[km["Risk_group"] == group].sort_values("Time")
        years = subset["Time"].to_numpy(float) / 365.0
        ax.fill_between(
            years, subset["CI_lower"], subset["CI_upper"], step="post",
            color=color, alpha=0.11, linewidth=0, zorder=1,
        )
        (line,) = ax.step(
            years, subset["Survival"], where="post", color=color,
            linewidth=2.1 if group == risk_group else 1.7,
            dashes=dash, label=label, zorder=3,
        )
        legend_handles.append(line)

    fig.legend(
        handles=legend_handles, loc="center left", bbox_to_anchor=(0.058, 0.837),
        ncols=3, frameon=False, borderaxespad=0, handlelength=2.3,
        handletextpad=0.6, columnspacing=1.4, fontsize=10.7, labelcolor=MUTED,
    )

    ax.set_xticks(range(6))
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set(xlim=(0, 5.04), ylim=(0, 1.035))
    ax.set_xlabel("Years after surgery", fontsize=11, color=INK, labelpad=7)
    ax.set_ylabel("Survival probability", fontsize=11, color=INK, labelpad=9)
    ax.tick_params(axis="both", labelsize=10.4, colors=MUTED, length=0, pad=7)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#E1E9EC", linewidth=0.85)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set(color="#A8BBC2", linewidth=0.85)

    summary = FancyBboxPatch(
        (0.058, 0.045), 0.884, 0.137,
        boxstyle="round,pad=0,rounding_size=0.018",
        transform=fig.transFigure, facecolor="#F0F5F6", edgecolor="none", zorder=0,
    )
    fig.add_artist(summary)
    fig.text(
        0.09, 0.1135, "Calibrated\nsurvival", va="center", linespacing=1.25,
        fontsize=10.7, color=MUTED,
    )
    for x, label, key in (
        (0.43, "1 year", "1-year"),
        (0.62, "3 years", "3-year"),
        (0.81, "5 years", "5-year"),
    ):
        fig.text(x, 0.142, label, ha="center", va="center", fontsize=10.4, color=MUTED)
        fig.text(
            x, 0.088, f"{calibrated_survival[key]:.1%}", ha="center", va="center",
            fontsize=15.5, color=INK, fontweight="bold",
        )
    return fig
