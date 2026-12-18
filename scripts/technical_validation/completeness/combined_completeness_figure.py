"""Plot VivaLNK and Empatica BVP from saved coverage CSVs only."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_FOLDER = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_FOLDER))
from constants import subjs, study_duration_days
from helpers_completeness import draw_daily_coverage

OUTPUT_FOLDER = PROJECT_FOLDER / "results" / "completeness"


def load_coverage_matrices(source_folder=OUTPUT_FOLDER / "tables"):
    """Read full-precision saved coverage; preserve zeroes and out-of-period NaNs."""
    source_folder = Path(source_folder)
    viva = pd.read_csv(source_folder / "vivalink_daily_coverage.csv",
                       index_col="participant", float_precision="round_trip")
    viva.columns = viva.columns.astype(int)
    empatica = pd.read_csv(source_folder / "empatica_daily_coverage.csv",
                           float_precision="round_trip")
    bvp = empatica.loc[empatica.signal == "bvp"].pivot(
        index="participant", columns="recording_day", values="coverage")
    days = list(range(1, max(study_duration_days[p] - 1 for p in subjs) + 1))
    matrices = []
    for name, frame in (("VivaLNK", viva), ("Empatica BVP", bvp)):
        if (not frame.index.is_unique or not frame.columns.is_unique
                or set(frame.index) != set(subjs) or set(frame.columns) != set(days)):
            raise ValueError(f"Unexpected participant/day labels in {name} coverage")
        frame = frame.reindex(index=subjs, columns=days)
        expected = np.array([[day <= study_duration_days[p] - 1 for day in days] for p in subjs])
        if not np.array_equal(frame.notna().to_numpy(), expected):
            raise ValueError(f"Unexpected missing cells in {name} coverage")
        if not np.isfinite(frame.to_numpy()[expected]).all():
            raise ValueError(f"Non-finite expected coverage in {name}")
        matrices.append(frame)
    return tuple(matrices)


def plot_combined_coverage(vivalink, empatica_bvp, output_path):
    """Draw equal-sized horizontal panels for a full-width manuscript figure."""
    output_path = Path(output_path)
    # Size the canvas around square cells, rather than stretching the heatmaps
    # to fill arbitrary subplot rectangles. Dimensions are inches at full width.
    figure_width = 7.5
    left_margin, right_margin = 0.44, 0.52
    panel_gap, colorbar_gap, colorbar_width = 0.10, 0.10, 0.07
    bottom_margin, top_margin = 0.42, 0.45
    panel_width = (figure_width - left_margin - right_margin - panel_gap
                   - colorbar_gap - colorbar_width) / 2
    panel_height = panel_width * len(vivalink.index) / len(vivalink.columns)
    figure_height = bottom_margin + panel_height + top_margin
    fig = plt.figure(figsize=(figure_width, figure_height))

    def panel_bounds(x, width):
        return (x / figure_width, bottom_margin / figure_height,
                width / figure_width, panel_height / figure_height)

    left = fig.add_axes(panel_bounds(left_margin, panel_width))
    right_x = left_margin + panel_width + panel_gap
    right = fig.add_axes(panel_bounds(right_x, panel_width), sharey=left)
    colorbar_ax = fig.add_axes(panel_bounds(
        right_x + panel_width + colorbar_gap, colorbar_width))
    for ax, coverage, label, title in zip(
            (left, right), (vivalink, empatica_bvp), ("A", "B"),
            ("VivaLNK", "Empatica")):
        im = draw_daily_coverage(ax, coverage, title)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=10, pad=13)
        ax.set_xlabel("Recording day (24-hour windows)", fontsize=8)
        ax.set_ylabel("Participant", fontsize=8)
        ax.tick_params(axis="both", labelsize=7, length=3, pad=2)
        ax.text(0, 1.035, label, transform=ax.transAxes,
                fontsize=14, fontweight="bold", va="bottom", ha="left")
    right.set_ylabel("")
    right.tick_params(axis="y", labelleft=False, left=False)
    cbar = fig.colorbar(im, cax=colorbar_ax)
    cbar.set_label("Recording coverage (%)", fontsize=8)
    cbar.ax.tick_params(labelsize=7, length=3, pad=2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(output_path, format="svg", bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    vivalink, empatica_bvp = load_coverage_matrices()
    output = OUTPUT_FOLDER / "combined_24h_completeness.svg"
    plot_combined_coverage(vivalink, empatica_bvp, output)
    print(f"Saved {output} and {output.with_suffix('.png')}")


if __name__ == "__main__":
    main()
