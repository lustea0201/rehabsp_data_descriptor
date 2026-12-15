import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys
from time import perf_counter

import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import pandas as pd
from pecg.Preprocessing import Preprocessing
from pecg.ecg.FiducialPoints import FiducialPoints
from scipy.signal import butter, sosfiltfilt
from tqdm import tqdm

PROJECT_FOLDER = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_FOLDER))
from constants import (
    PHYSIOLOGICAL_RECORDINGS_FOLDER, TIMEZONE,
    VIVALINK_SAMPLING_RATES_HZ, study_duration_days, subjs,
)
from data_loader import load_participant_data

sf = VIVALINK_SAMPLING_RATES_HZ["ecg"]
window_seconds = 60


def iter_ecg_windows(ecg, start, end, n=None, rng=None):
    """Yield complete clock minutes; n=None visits every candidate chronologically."""
    starts = pd.date_range(start.ceil("min"), end - pd.Timedelta(seconds=window_seconds),
                           freq="min")
    sample_period = pd.Timedelta(seconds=1) / sf
    candidates = range(len(starts)) if n is None else rng.permutation(len(starts))
    count = 0
    for candidate in candidates:
        left = ecg.index.searchsorted(starts[candidate])
        right = ecg.index.searchsorted(starts[candidate] + pd.Timedelta(seconds=window_seconds))
        segment = ecg.iloc[left:right]
        if (len(segment) == window_seconds * sf
            and np.isfinite(segment["ecg"]).all()
            and (np.diff(segment.index.asi8) == sample_period.value).all()):
            yield segment.copy()
            count += 1
            if n is not None and count == n:
                break


def sample_ecg(ecg, start, end, n, rng):
    """Return the sampled windows for interactive notebook inspection."""
    return list(iter_ecg_windows(ecg, start, end, n, rng))


def compute_bsqi(segment):
    """Use the notebook's unchanged filter, jqrs, NeuroKit2 and pecg bSQI."""
    sos = butter(4, [0.67, 40], btype="bandpass", fs=sf, output="sos")
    clean_ecg = sosfiltfilt(sos, segment["ecg"].to_numpy(dtype=float))
    jqrs_peaks = np.asarray(FiducialPoints(clean_ecg, sf).jqrs(), dtype=int)
    _, info = nk.ecg_peaks(clean_ecg, sampling_rate=sf, method="neurokit",
                           correct_artifacts=False)
    nk_peaks = np.asarray(info["ECG_R_Peaks"], dtype=int)
    score = float(Preprocessing(clean_ecg, sf).bsqi(
        peaks=jqrs_peaks, test_peaks=nk_peaks,
    ))
    return score, clean_ecg, jqrs_peaks, nk_peaks


def assess_participant(participant, n, seed):
    """Load and assess one participant; keep workers free of progress bars."""
    ecg = load_participant_data(participant, device="vivalink", signal="ecg",
                                source_folder=PHYSIOLOGICAL_RECORDINGS_FOLDER)
    ecg.index = ecg.index.tz_convert(TIMEZONE)
    first = ecg.index.min()
    rows, errors = [], []
    no_windows = failed = 0
    for day in range(1, study_duration_days[participant]):
        # Stable identifiers make sampling independent of worker count and order.
        rng = None if n is None else np.random.default_rng(np.random.SeedSequence(
            [seed, int(participant.removeprefix("sub-")), day],
        ))
        start = first + pd.Timedelta(days=day - 1)
        windows = () if ecg.empty else iter_ecg_windows(
            ecg, start, start + pd.Timedelta(days=1), n, rng,
        )
        has_windows = False
        for segment in windows:
            has_windows = True
            try:
                score, _, _, _ = compute_bsqi(segment)
                if not np.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError(f"Invalid bSQI value: {score}")
            except Exception as error:
                failed += 1
                score = np.nan
                errors.append(
                    f"bSQI failed: {participant}, day {day}, {segment.index[0]}: "
                    f"{type(error).__name__}: {error}"
                )
            rows.append({"participant": participant, "day": day,
                         "window_start": segment.index[0], "bsqi": score})
        if not has_windows:
            no_windows += 1
    return participant, rows, no_windows, failed, errors


def assess_recordings(n, seed, workers=4):
    participants = [p for p in subjs
                    if (PHYSIOLOGICAL_RECORDINGS_FOLDER / "vivalink" / "ecg" / p).is_dir()]
    rows = []
    no_windows = failed = completed_days = 0
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        if executor is None:
            completed = (assess_participant(p, n, seed) for p in participants)
        else:
            futures = [executor.submit(assess_participant, p, n, seed) for p in participants]
            completed = (future.result() for future in as_completed(futures))
        with tqdm(total=len(participants), desc="Participants") as progress:
            for participant, measurements, missing, failures, errors in completed:
                rows.extend(measurements)
                no_windows += missing
                failed += failures
                completed_days += study_duration_days[participant] - 1
                for error in errors:
                    tqdm.write(error, file=sys.stderr)
                progress.set_postfix(days=completed_days, refresh=False)
                progress.update()
    finally:
        if executor is not None:
            executor.shutdown()
    results = pd.DataFrame(rows, columns=["participant", "day", "window_start", "bsqi"])
    results = results.sort_values(["participant", "day", "window_start"], kind="stable")
    return results.reset_index(drop=True), no_windows, failed


def print_summary(results, no_windows, failed):
    valid = results.dropna(subset=["bsqi"])
    q1, median, q3 = valid["bsqi"].quantile([0.25, 0.5, 0.75])
    participant_medians = valid.groupby("participant")["bsqi"].median()
    print(f"Participants assessed: {valid['participant'].nunique()}")
    print(f"Participant-days assessed: {len(valid[['participant', 'day']].drop_duplicates())}")
    print(f"Successfully assessed 60-second windows: {len(valid)}")
    print(f"Pooled median bSQI: {median:.3f} (Q1-Q3: {q1:.3f}-{q3:.3f})")
    print(f"Valid bSQI values >= 0.8: {100 * valid['bsqi'].ge(0.8).mean():.1f}%")
    print(f"Participant-level median bSQI range: {participant_medians.min():.3f}-{participant_medians.max():.3f}")
    print(f"Participant-days without eligible windows: {no_windows}")
    print(f"Failed bSQI calculations: {failed}")


from bsqi_plotting import plot_raincloud


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1, help="Windows per participant-day (default: 1)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--workers", type=int, default=4, help="Participant workers (default: 4)")
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be at least 1")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    started = perf_counter()
    results, no_windows, failed = assess_recordings(args.n, args.seed, args.workers)
    print_summary(results, no_windows, failed)
    output_folder = PROJECT_FOLDER / "results" / "signal_quality"
    output_folder.mkdir(parents=True, exist_ok=True)
    name = f"vivalink_bsqi_sampled_n{args.n}"
    results.to_csv(output_folder / f"{name}.csv", index=False)
    plot_raincloud(results, output_folder / f"{name}.svg", args.seed, title="ECG (VivaLNK)")
    print(f"Duration (N={args.n}): {perf_counter() - started:.1f} seconds")


if __name__ == "__main__":
    main()
