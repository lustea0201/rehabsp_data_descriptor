import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
from time import perf_counter
import warnings

import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from tqdm import tqdm

PROJECT_FOLDER = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_FOLDER))
from constants import PHYSIOLOGICAL_RECORDINGS_FOLDER, TIMEZONE, study_duration_days, subjs
from data_loader import parquet_timestamp_min

SF = 64
WINDOW_SECONDS = 60
SAMPLES = SF * WINDOW_SECONDS
PERIOD_NS = 1_000_000_000 // SF
OUTPUT_FOLDER = PROJECT_FOLDER / "results" / "signal_quality" / "empatica_bvp_pilot"


def peak_agreement(reference, test, sampling_rate=SF):
    """Calculate bSQI with a 50 ms tolerance."""
    reference = np.asarray(reference)
    test = np.asarray(test)
    if not len(reference) or not len(test):
        return 0.0

    reference_tree = cKDTree(reference.reshape(-1, 1))
    distances, indices = reference_tree.query(test.reshape(-1, 1))
    tolerance_samples = 0.05 * sampling_rate
    matched_references = np.unique(indices[distances < tolerance_samples])
    return 2.0 * len(matched_references) / (len(reference) + len(test))


def compute_bsqi(values):
    """Filter BVP at 0.5-8 Hz and compare Elgendi and Charlton peak detections."""
    clean = nk.ppg_clean(values, sampling_rate=SF, method="elgendi")

    # Call the detectors directly to avoid artifact correction and the extra
    # Charlton peak/onset tidying applied by nk.ppg_peaks().
    elgendi = np.asarray(
        nk.ppg_findpeaks(clean, sampling_rate=SF, method="elgendi")["PPG_Peaks"],
        dtype=int,
    )
    charlton = np.asarray(
        nk.ppg_findpeaks(clean, sampling_rate=SF, method="charlton")["PPG_Peaks"],
        dtype=int,
    )
    return peak_agreement(elgendi, charlton), clean, elgendi, charlton


def load_day(participant, start, end):
    """Load BVP samples in from the relevant local-date files."""
    folder = PHYSIOLOGICAL_RECORDINGS_FOLDER / "empatica" / "bvp" / participant
    first_date = start.tz_convert(TIMEZONE).normalize()
    last_date = (end - pd.Timedelta(nanoseconds=1)).tz_convert(TIMEZONE).normalize()
    dates = pd.date_range(first_date, last_date, freq="D")
    files = [folder / f"{date:%Y-%m-%d}.parquet" for date in dates]
    frames = [
        pd.read_parquet(path, columns=["bvp"])
        for path in files
        if path.is_file()
    ]
    if not frames:
        return pd.DataFrame(
            {"bvp": []},
            index=pd.DatetimeIndex([], tz="UTC", name="timestamp"),
        )

    frame = pd.concat(frames).sort_index(kind="stable")
    if (
        not isinstance(frame.index, pd.DatetimeIndex)
        or frame.index.tz is None
        or frame.index.hasnans
        or not frame.index.is_unique
    ):
        raise ValueError("BVP requires unique, timezone-aware, nonmissing timestamps")
    return frame.loc[(frame.index >= start) & (frame.index < end)]


def eligible_windows(frame, start, end):
    """Find complete clock minutes containing all 3,840 samples at 64 Hz."""
    starts = pd.date_range(
        start.ceil("min"), end - pd.Timedelta(seconds=WINDOW_SECONDS), freq="min"
    )
    if frame.empty:
        return starts[:0], np.array([], dtype=int), np.array([], dtype=int)

    timestamps_ns = frame.index.as_unit("ns").asi8
    values = frame.bvp.to_numpy()
    left = np.searchsorted(timestamps_ns, starts.asi8)
    right = np.searchsorted(
        timestamps_ns, starts.asi8 + WINDOW_SECONDS * 1_000_000_000
    )
    candidates = np.flatnonzero(right - left == SAMPLES)

    # Cumulative counts check each window without scanning its samples again.
    nonfinite_counts = np.r_[0, np.cumsum(~np.isfinite(values))]
    gap_counts = np.r_[0, np.cumsum(np.diff(timestamps_ns) != PERIOD_NS)]
    has_finite_values = (
        nonfinite_counts[right[candidates]] == nonfinite_counts[left[candidates]]
    )
    has_regular_timestamps = (
        gap_counts[right[candidates] - 1] == gap_counts[left[candidates]]
    )
    valid = candidates[has_finite_values & has_regular_timestamps]
    return starts[valid], left[valid], right[valid]


def assess_window(raw, participant, day, window_start, *, collect_preview=True):
    """Calculate bSQI for one minute and record any detector warnings or errors."""
    row = dict(
        participant=participant,
        day=day,
        window_start=window_start.isoformat(),
        bsqi=np.nan,
        elgendi_peaks=0,
        charlton_peaks=0,
        sparse_detections=False,
        warnings="",
        error="",
        status="failed",
    )
    preview = None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            score, clean, elgendi, charlton = compute_bsqi(raw)
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid bSQI {score}")

        row.update(
            bsqi=score,
            status="success",
            elgendi_peaks=len(elgendi),
            charlton_peaks=len(charlton),
            sparse_detections=min(len(elgendi), len(charlton)) < 2,
            warnings="; ".join(str(warning.message) for warning in caught),
        )
        if collect_preview:
            preview = dict(
                row=row.copy(), raw=raw, clean=clean,
                elgendi=elgendi, charlton=charlton,
            )
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"
    return row, preview


def assess_participant(
    participant, n, seed, *, collect_previews=True, max_days=None, progress=False
):
    """Randomly select and assess n 1min segments per 24-hour period. n=None: exhaustive."""
    folder = PHYSIOLOGICAL_RECORDINGS_FOLDER / "empatica" / "bvp" / participant
    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No published BVP files for {participant}")

    # BVP was verified to be the earliest Empatica signal in this cohort.
    anchor = min(parquet_timestamp_min(path) for path in files).tz_convert(TIMEZONE)
    expected_days = study_duration_days[participant] - 1
    if max_days is not None:
        expected_days = min(expected_days, max_days)

    rows = []
    days = []
    previews = []
    for day in range(1, expected_days + 1):
        start = anchor + pd.Timedelta(days=day - 1)
        end = start + pd.Timedelta(days=1)
        frame = load_day(participant, start, end)
        starts, start_indices, end_indices = eligible_windows(frame, start, end)

        if n is None:
            selected = range(len(starts))
        else:
            # Use the same sample for this participant and day on every run.
            day_seed = np.random.SeedSequence([seed, int(participant[4:]), day])
            rng = np.random.default_rng(day_seed)
            selected = rng.permutation(len(starts))[:n]

        days.append(dict(
            participant=participant,
            day=day,
            eligible_windows=len(starts),
            selected_windows=len(selected),
            status="ok",
        ))
        for index in selected:
            raw = frame.bvp.iloc[start_indices[index]:end_indices[index]].to_numpy(dtype=float)
            row, preview = assess_window(
                raw, participant, day, starts[index], collect_preview=collect_previews,
            )
            rows.append(row)
            if preview is not None:
                previews.append(preview)
                previews = retain_previews(previews)

        if progress:
            print(
                f"{participant}: day {day}/{expected_days}, {len(selected)} windows assessed",
                file=sys.stderr,
                flush=True,
            )
    return rows, days, previews


def retain_previews(previews):
    """Keep up to two examples near each of the scores 0, 0.5 and 1."""
    retained = {}
    for target in (0.0, 0.5, 1.0):
        closest = sorted(
            previews, key=lambda preview: abs(preview["row"]["bsqi"] - target)
        )[:2]
        for preview in closest:
            row = preview["row"]
            retained[(row["participant"], row["window_start"])] = preview
    return list(retained.values())


def assess_recordings(n=10, seed=42, workers=4, *, collect_previews=True):
    """Assess participants in parallel and collect their scores and daily counts."""
    rows = []
    days = []
    previews = []
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                assess_participant, participant, n, seed,
                collect_previews=collect_previews,
            ): participant
            for participant in subjs
        }
        for future in tqdm(
            as_completed(futures), total=len(futures), desc="BVP pilot participants"
        ):
            participant = futures[future]
            try:
                measurements, eligibility, candidates = future.result()
                rows.extend(measurements)
                days.extend(eligibility)
                previews.extend(candidates)
            except Exception as error:
                failures.append(dict(
                    participant=participant,
                    error=f"{type(error).__name__}: {error}",
                ))

    columns = [
        "participant", "day", "window_start", "bsqi", "elgendi_peaks",
        "charlton_peaks", "sparse_detections", "warnings", "error", "status",
    ]
    results = (
        pd.DataFrame(rows, columns=columns)
        .sort_values(["participant", "day", "window_start"])
        .reset_index(drop=True)
    )
    daily_counts = pd.DataFrame(
        days,
        columns=["participant", "day", "eligible_windows", "selected_windows", "status"],
    ).sort_values(["participant", "day"])
    return results, daily_counts, previews, failures


def plot_examples(previews, output_folder):
    """Plot high, intermediate and low agreement examples with ten-second zooms."""
    chosen = []
    used = set()
    for label, target in (("High", 1.0), ("Intermediate", 0.5), ("Low", 0.0)):
        available = [
            preview for preview in previews
            if (preview["row"]["participant"], preview["row"]["window_start"]) not in used
        ]
        if not available:
            continue
        preview = min(available, key=lambda preview: (
            abs(preview["row"]["bsqi"] - target),
            preview["row"]["participant"],
            preview["row"]["window_start"],
        ))
        used.add((preview["row"]["participant"], preview["row"]["window_start"]))
        chosen.append((label, preview))
    if not chosen:
        return []

    fig, axes = plt.subplots(len(chosen), 2, figsize=(15, 3 * len(chosen)), squeeze=False)
    selections = []
    for (label, preview), (full, zoom) in zip(chosen, axes):
        row = preview["row"]
        elgendi = preview["elgendi"]
        charlton = preview["charlton"]

        # Show the ten-second section with the lowest agreement, requiring
        # at least two peaks from each detector.
        zoom_scores = {}
        for second in range(0, 51, 10):
            first_sample = second * SF
            last_sample = (second + 10) * SF
            elgendi_section = elgendi[
                (elgendi >= first_sample) & (elgendi < last_sample)
            ]
            charlton_section = charlton[
                (charlton >= first_sample) & (charlton < last_sample)
            ]
            if min(len(elgendi_section), len(charlton_section)) >= 2:
                zoom_scores[second] = peak_agreement(elgendi_section, charlton_section)
        zoom_start = min(zoom_scores, key=zoom_scores.get) if zoom_scores else 0

        time_seconds = np.arange(SAMPLES) / SF
        for ax in (full, zoom):
            ax.plot(time_seconds, preview["raw"], color="0.8", lw=0.6, label="Raw BVP")
            ax.plot(
                time_seconds, preview["clean"], color="#22577a", lw=0.8,
                label="Clean BVP",
            )
            ax.plot(
                elgendi / SF, preview["clean"][elgendi], "o", ms=4, mfc="none",
                color="#e76f00", label="Elgendi",
            )
            ax.plot(
                charlton / SF, preview["clean"][charlton], "x", ms=4,
                color="#1b9e77", label="Charlton",
            )
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("BVP (nW)")
        full.set_xlim(0, 60)
        full.axvspan(zoom_start, zoom_start + 10, color="0.5", alpha=0.1)
        zoom.set_xlim(zoom_start, zoom_start + 10)
        full.set_title(
            f"{label}: {row['participant']}, day {row['day']}, bSQI={row['bsqi']:.3f}"
        )
        zoom.set_title(
            f"10-s detail; peaks {len(elgendi)} / {len(charlton)} in full window"
        )
        selections.append(dict(category=label, **row, zoom_start_seconds=zoom_start))

    axes[0, 0].legend(loc="upper right", fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(output_folder / "waveform_review.png", dpi=160)
    plt.close(fig)
    return selections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n", type=int, default=10,
        help="Maximum windows per participant-day (positive integer; default: 10)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--workers", type=int, default=4, help="Participant workers (default: 4)"
    )
    args = parser.parse_args()
    if args.n < 1 or args.seed < 0 or args.workers < 1:
        parser.error("n and workers must be positive; seed must be nonnegative")

    started = perf_counter()
    results, days, previews, failures = assess_recordings(args.n, args.seed, args.workers)
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    valid = results.dropna(subset=["bsqi"])

    participant_rows = []
    for participant in subjs:
        scores = valid.loc[valid.participant == participant, "bsqi"]
        q1, median, q3 = scores.quantile([0.25, 0.5, 0.75])
        participant_rows.append(dict(
            participant=participant, windows=len(scores), median=median, q1=q1, q3=q3,
        ))
    participants = pd.DataFrame(participant_rows)

    q1, median, q3 = valid.bsqi.quantile([0.25, 0.5, 0.75])
    summary = dict(
        participants_planned=len(subjs),
        participants_assessed=valid.participant.nunique(),
        eligible_windows=int(days.eligible_windows.sum()) if len(days) else 0,
        selected_windows=len(results),
        valid_windows=len(valid),
        no_eligible_days=int((days.eligible_windows == 0).sum()) if len(days) else 0,
        failed_windows=int(results.bsqi.isna().sum()),
        participant_failures=failures,
        median=float(median),
        q1=float(q1),
        q3=float(q3),
        percent_ge_08=float(100 * valid.bsqi.ge(0.8).mean()),
        sparse_windows=int(valid.sparse_detections.sum()),
        seed=args.seed,
        windows_per_day=args.n,
        sampling_rate_hz=SF,
        neurokit2_version=nk.__version__,
        duration_seconds=perf_counter() - started,
    )
    results.to_csv(OUTPUT_FOLDER / "sampled_windows.csv", index=False)
    days.to_csv(OUTPUT_FOLDER / "daily_eligibility.csv", index=False)
    participants.to_csv(OUTPUT_FOLDER / "participant_summary.csv", index=False)
    selections = plot_examples(previews, OUTPUT_FOLDER)
    pd.DataFrame(selections).to_csv(OUTPUT_FOLDER / "waveform_examples.csv", index=False)
    summary["duration_seconds"] = perf_counter() - started
    (OUTPUT_FOLDER / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))
    print(participants.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Total wall-clock execution time: {summary['duration_seconds']:.1f} seconds")


if __name__ == "__main__":
    main()
