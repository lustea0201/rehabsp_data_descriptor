import matplotlib
matplotlib.use("Agg")

from bsqi_plotting import (
    OUTPUT_FOLDER, export_figure, load_scores, make_figure,
)


def main():
    panels = [
        ("ECG (VivaLNK)", load_scores(OUTPUT_FOLDER / "vivalink_bsqi.csv")),
        ("PPG (Empatica)", load_scores(OUTPUT_FOLDER / "empatica_bvp_bsqi.csv")),
    ]
    for panel, name in zip(panels, ("vivalink_bsqi", "empatica_bvp_bsqi")):
        fig, _ = make_figure([panel])
        export_figure(fig, OUTPUT_FOLDER / name)
    fig, _ = make_figure(panels)
    export_figure(fig, OUTPUT_FOLDER / "figure_3_bsqi")
    print("Saved VivaLNK, Empatica and Figure 3 as SVG (300 dpi scatter).")


if __name__ == "__main__":
    main()
