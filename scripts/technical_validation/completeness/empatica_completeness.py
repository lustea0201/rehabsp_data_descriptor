from pathlib import Path
import sys

import pandas as pd

PROJECT_FOLDER = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_FOLDER))

from constants import study_duration_days, subjs
from data_loader import EMPATICA_COMPLETENESS_SIGNALS, load_empatica_recording_intervals
from helpers_completeness import (
    aggregate_statistics, empty_coverage, interval_coverage_seconds, participant_summary,
)

SIGNALS = EMPATICA_COMPLETENESS_SIGNALS
OUTPUT_FOLDER = PROJECT_FOLDER / "results" / "completeness"


def calculate_completeness():
    summaries = []
    coverage = {signal: empty_coverage(subjs, study_duration_days) for signal in SIGNALS}
    for participant in subjs:
        loaded = {signal: load_empatica_recording_intervals(participant, signal)
                  for signal in SIGNALS}
        starts = [start for _, start, _ in loaded.values() if start is not None]
        if not starts:
            raise ValueError(f"No Empatica anchor available for {participant}")
        anchor = min(starts)
        days = study_duration_days[participant] - 1
        for signal, (intervals, _, _) in loaded.items():
            seconds = interval_coverage_seconds(intervals, anchor, days)
            coverage[signal].loc[participant, range(1, days + 1)] = 100 * seconds / 86400
            summaries.append(dict(signal=signal, **participant_summary(
                participant, days, seconds.sum() / 3600)))
    return pd.DataFrame(summaries), coverage


def print_results(aggregate):
    bvp = aggregate.set_index("signal").loc["bvp"]
    table = pd.DataFrame([
        ("Participants", f"{int(bvp.participants)}"),
        ("Available hours", f"{bvp.recorded_hours:,.1f}"),
        ("Expected hours", f"{bvp.expected_hours:,.1f}"),
        ("Pooled coverage (%)", f"{bvp.pooled_coverage:.1f}"),
        ("Median coverage (%)", f"{bvp['median']:.1f}"),
        ("Q1 coverage (%)", f"{bvp.q1:.1f}"),
        ("Q3 coverage (%)", f"{bvp.q3:.1f}"),
        ("Minimum coverage (%)", f"{bvp.minimum:.1f}"),
        ("Maximum coverage (%)", f"{bvp.maximum:.1f}"),
    ], columns=["Metric", "Empatica BVP"])
    print(table.to_string(index=False))


def main():
    summary, coverage = calculate_completeness()
    aggregate = pd.DataFrame([
        dict(signal=signal, **aggregate_statistics(summary.loc[summary.signal == signal]))
        for signal in SIGNALS
    ])
    tables_folder = OUTPUT_FOLDER / "tables"
    tables_folder.mkdir(parents=True, exist_ok=True)
    summary.to_csv(tables_folder / "empatica_participant_summary.csv", index=False)
    aggregate.to_csv(tables_folder / "empatica_aggregate_statistics.csv", index=False)
    daily = pd.concat([
        frame.rename_axis("participant").reset_index().melt(
            id_vars="participant", var_name="recording_day", value_name="coverage"
        ).assign(signal=signal)
        for signal, frame in coverage.items()
    ], ignore_index=True)
    daily.to_csv(tables_folder / "empatica_daily_coverage.csv", index=False)
    print_results(aggregate)


if __name__ == "__main__":
    main()
