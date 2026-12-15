"""Shared publication bSQI rainclouds; sampling affects only rasterized scatter."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_FOLDER = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_FOLDER))
from constants import subjs

OUTPUT_FOLDER = PROJECT_FOLDER / "results" / "signal_quality"
SCATTER_LIMIT = 300
SEED = 42
STYLE = {"font.family": "DejaVu Sans", "font.size": 8,
         "svg.fonttype": "none",
         "savefig.dpi": 600}


def valid_scores(frame):
    """Retain all nonmissing scores; reject invalid values, never subsample stats."""
    valid = frame.dropna(subset=["bsqi"])
    if valid.empty or not np.isfinite(valid.bsqi).all() or not valid.bsqi.between(0, 1).all():
        raise ValueError("Missing or invalid bSQI scores")
    if not set(frame.participant).issubset(subjs):
        raise ValueError("Unexpected participant labels")
    return valid


def load_scores(path):
    return valid_scores(pd.read_csv(path, usecols=["participant", "bsqi"],
                                    float_precision="round_trip"))


def draw_panel(ax, scores, participants, seed=42, scatter_limit=300):
    """Match the existing raincloud style with a shared participant ordering."""
    for i, participant in enumerate(participants, start=1):
        values = scores.loc[scores.participant.eq(participant), "bsqi"].to_numpy()
        if len(values) >= 3 and np.ptp(values) > 0:
            violin = ax.violinplot(
                values, positions=[i - 0.18], widths=0.55, vert=False,
                showmeans=False, showmedians=False, showextrema=False,
            )
            body = violin["bodies"][0]
            vertices = body.get_paths()[0].vertices
            vertices[:, 0] = np.clip(vertices[:, 0], 0, 1)
            vertices[:, 1] = np.minimum(vertices[:, 1], i - 0.18)
            body.set_facecolor("#79A5C0")
            body.set_edgecolor("none")
            body.set_alpha(0.55)
        if len(values) >= 3:
            ax.boxplot(
                values, positions=[i], widths=0.12, patch_artist=True,
                vert=False, showfliers=False, manage_ticks=False,
                boxprops={"facecolor": "#3B6E8F", "edgecolor": "#2A536C", "alpha": 0.85},
                medianprops={"color": "white", "linewidth": 1.1},
                whiskerprops={"color": "#2A536C"}, capprops={"color": "#2A536C"},
            )
        # Separate per-participant streams keep selection and jitter identical
        # between standalone/combined exports and independent of cohort order.
        identity = int(participant[4:])
        selection_rng = np.random.default_rng(np.random.SeedSequence([seed, identity, 0]))
        jitter_rng = np.random.default_rng(np.random.SeedSequence([seed, identity, 1]))
        indices = np.arange(len(values))
        if scatter_limit is not None and len(values) > scatter_limit:
            indices = selection_rng.choice(len(values), scatter_limit, replace=False)
        jitter = jitter_rng.uniform(-0.065, 0.065, len(values))
        points = values[indices]
        ax.scatter(points, i + 0.2 + jitter[indices],
                   s=4, color="#356888", alpha=0.35, edgecolors="none",
                   rasterized=True)
    ax.axvline(0.8, color="0.5", linestyle="--", linewidth=0.8)
    ax.set_xlim(-0.025, 1.025)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xlabel("bSQI", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.xaxis.grid(alpha=0.15)


def make_figure(panels, seed=SEED, scatter_limit=SCATTER_LIMIT):
    """Identical physical panel sizes and typography in every figure."""
    frames = [valid_scores(frame) for _, frame in panels]
    present = set().union(*(set(frame.participant) for frame in frames))
    participants = [p for p in subjs if p in present]
    # Inches: same plotting rectangle in standalone and combined outputs.
    panel_width, gap, left, right = 3.22, 0.32, 0.44, 0.30
    bottom, top = 0.48, 0.48
    height = max(5.52, 0.32 * len(participants))
    width = left + len(panels) * panel_width + (len(panels) - 1) * gap + right
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(width, bottom + height + top))
        axes = []
        for index, ((title, _), frame) in enumerate(zip(panels, frames)):
            ax = fig.add_axes([(left + index * (panel_width + gap)) / width,
                               bottom / (bottom + height + top), panel_width / width,
                               height / (bottom + height + top)])
            draw_panel(ax, frame, participants, seed, scatter_limit)
            ax.set_yticks(range(1, len(participants) + 1))
            ax.set_ylim(len(participants) + 0.55, 0.4)
            ax.set_title(title, fontsize=10, pad=12)
            if index == 0:
                ax.set_yticklabels([str(int(p[4:])) for p in participants])
                ax.set_ylabel("Participant", fontsize=9)
            else:
                ax.tick_params(axis="y", left=False, labelleft=False)
            if len(panels) > 1:
                ax.text(0, 1.025, chr(65 + index), transform=ax.transAxes,
                        fontsize=12, fontweight="bold", va="bottom")
            axes.append(ax)
    return fig, axes


def export_figure(fig, output_path):
    """Export only SVG, preserving text and rasterizing scatter at 600 dpi."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        fig.savefig(output_path.with_suffix(".svg"), format="svg", dpi=600)
    plt.close(fig)


def plot_raincloud(results, output_path, seed=SEED, scatter_limit=SCATTER_LIMIT,
                   title=""):
    fig, _ = make_figure([(title, results)], seed, scatter_limit)
    export_figure(fig, output_path)
