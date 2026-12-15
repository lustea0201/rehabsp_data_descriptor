import argparse
from time import perf_counter

from vivalink_bsqi_sampled import (
    PROJECT_FOLDER, assess_recordings, print_summary,
)

from bsqi_plotting import plot_raincloud


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, help="Participant workers (default: 4)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    started = perf_counter()
    results, no_windows, failed = assess_recordings(n=None, seed=None, workers=args.workers)
    print_summary(results, no_windows, failed)
    output_folder = PROJECT_FOLDER / "results" / "signal_quality"
    output_folder.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_folder / "vivalink_bsqi.csv", index=False)
    plot_raincloud(results, output_folder / "vivalink_bsqi.svg", seed=42, title="ECG (VivaLNK)")
    print(f"Duration: {perf_counter() - started:.1f} seconds")


if __name__ == "__main__":
    main()
