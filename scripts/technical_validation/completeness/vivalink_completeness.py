from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_FOLDER = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_FOLDER))

from constants import (
    PHYSIOLOGICAL_RECORDINGS_FOLDER,
    TIMEZONE,
    VIVALINK_SAMPLING_RATES_HZ,
    study_duration_days,
    subjs,
)
from data_loader import load_participant_data

from helpers_completeness import (
    empty_coverage, sample_counts, participant_summary,
    print_summaries as shared_print_summaries,
)

# Count 1-second device records to avoid loading the raw signals.


def calculate_completeness():
    """Count 1s records in 24h periods starting at each participant's first timestamp."""
    sampling_rate = VIVALINK_SAMPLING_RATES_HZ["1s"]
    coverage = empty_coverage(subjs, study_duration_days)
    summaries = []

    for participant_id in subjs:
        data = load_participant_data(
            participant_id,
            device="vivalink",
            signal="1s",
            source_folder=PHYSIOLOGICAL_RECORDINGS_FOLDER,
        )
        expected_days = study_duration_days[participant_id] - 1
        counts = np.zeros(expected_days, dtype=int)
        if not data.empty:
            timestamps = data.index.tz_convert(TIMEZONE)
            start = timestamps.min()
            # Preserve all rows, including duplicates, for VivaLNK availability.
            counts = sample_counts(timestamps, start, expected_days)

        coverage.loc[participant_id, range(1, expected_days + 1)] = (
            100 * counts / (sampling_rate * 86400)
        )
        recorded_hours = counts.sum() / sampling_rate / 3600
        summaries.append(participant_summary(participant_id, expected_days, recorded_hours))

    return pd.DataFrame(summaries), coverage


def print_summaries(summary):
    shared_print_summaries(summary, "VivaLNK", "1s", VIVALINK_SAMPLING_RATES_HZ["1s"])


def main():
    summary, coverage = calculate_completeness()
    print_summaries(summary)
    output_folder = PROJECT_FOLDER / "results" / "completeness"
    tables_folder = output_folder / "tables"
    tables_folder.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(tables_folder / "vivalink_daily_coverage.csv", index_label="participant")
    summary.to_csv(tables_folder / "vivalink_participant_summary.csv", index=False)


if __name__ == "__main__":
    main()
