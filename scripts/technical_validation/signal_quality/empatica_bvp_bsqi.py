import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import inspect
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import scipy

import empatica_bvp_bsqi_sampled as shared
from bsqi_plotting import plot_raincloud

OUTPUT_FOLDER = shared.PROJECT_FOLDER / "results" / "signal_quality"
WINDOW_COLUMNS = ["participant", "day", "window_start", "bsqi", "elgendi_peaks",
                  "charlton_peaks", "sparse_detections", "warnings", "error", "status"]
DAY_COLUMNS = ["participant", "day", "eligible_windows", "selected_windows", "status"]


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assessment_signature(participant, max_days=None):
    """Describe the inputs and scoring method so old checkpoints can be detected."""
    folder = shared.PHYSIOLOGICAL_RECORDINGS_FOLDER / "empatica" / "bvp" / participant
    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No published BVP files for {participant}")

    expected_days = shared.study_duration_days[participant] - 1
    if max_days is not None:
        expected_days = min(expected_days, max_days)

    scoring_functions = (
        shared.peak_agreement,
        shared.compute_bsqi,
        shared.load_day,
        shared.eligible_windows,
        shared.assess_window,
        shared.assess_participant,
    )
    processing = "".join(inspect.getsource(function) for function in scoring_functions)
    input_files = [
        dict(name=path.name, size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
        for path in files
    ]
    return dict(
        participant=participant,
        expected_days=expected_days,
        sampling_rate=shared.SF,
        window_seconds=shared.WINDOW_SECONDS,
        n=None,
        processing_sha256=hashlib.sha256(processing.encode()).hexdigest(),
        neurokit2=shared.nk.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
        input_files=input_files,
    )


def validate_results(results, days, participant, expected_days):
    """Check that each eligible minute has exactly one valid result or recorded error."""
    if days.participant.ne(participant).any() or results.participant.ne(participant).any():
        raise ValueError("Participant mismatch")
    if days.day.tolist() != list(range(1, expected_days + 1)):
        raise ValueError("Missing or duplicate participant-days")
    if (days.eligible_windows != days.selected_windows).any():
        raise ValueError("Exhaustive assessment selected fewer than all eligible windows")
    if not results.day.isin(days.day).all():
        raise ValueError("Window assigned to an unexpected recording day")
    if len(results) != int(days.eligible_windows.sum()):
        raise ValueError("Eligible and assessed window counts do not reconcile")

    daily_counts = results.groupby("day").size().reindex(days.day, fill_value=0).to_numpy()
    if not np.array_equal(daily_counts, days.eligible_windows.to_numpy()):
        raise ValueError("Eligible and assessed window counts do not reconcile")
    if results.duplicated(["participant", "window_start"]).any():
        raise ValueError("Duplicate assessed windows")
    if not results.status.isin(["success", "failed"]).all():
        raise ValueError("Unknown calculation status")

    successful = results.status == "success"
    scores = results.loc[successful, "bsqi"]
    if not scores.between(0, 1).all() or not np.isfinite(scores).all():
        raise ValueError("Invalid successful bSQI")
    failed_scores = results.loc[~successful, "bsqi"]
    failed_errors = results.loc[~successful, "error"].fillna("")
    if failed_scores.notna().any() or failed_errors.eq("").any():
        raise ValueError("A failed calculation requires NaN bSQI and an error")

    if len(results) > 1:
        times = pd.to_datetime(results.window_start, utc=True)
        if not (times.diff().dropna() >= pd.Timedelta(seconds=60)).all():
            raise ValueError("Nonchronological or overlapping windows")


def atomic_csv(frame, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_json(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def checkpointed_participant(participant, checkpoint_folder, max_days=None, force=False):
    """Reuse a complete checkpoint or assess and save one participant."""
    checkpoint_folder = Path(checkpoint_folder)
    checkpoint_folder.mkdir(parents=True, exist_ok=True)
    result_path = checkpoint_folder / f"{participant}.csv"
    day_path = checkpoint_folder / f"{participant}_days.csv"
    metadata_path = checkpoint_folder / f"{participant}.json"
    signature = assessment_signature(participant, max_days)

    if metadata_path.is_file() and not force:
        try:
            metadata = json.loads(metadata_path.read_text())
        except (ValueError, OSError):
            metadata = {}

        saved_signature = metadata.get("signature")
        if saved_signature is not None and saved_signature != signature:
            raise RuntimeError(f"Stale checkpoint for {participant}; use --force to recompute")

        checkpoint_complete = (
            saved_signature == signature
            and result_path.is_file()
            and day_path.is_file()
            and metadata.get("results_sha256") == file_digest(result_path)
            and metadata.get("days_sha256") == file_digest(day_path)
        )
        if checkpoint_complete:
            results = pd.read_csv(result_path, float_precision="round_trip")
            days = pd.read_csv(day_path)
            validate_results(results, days, participant, signature["expected_days"])
            return participant, True
        print(f"{participant}: incomplete checkpoint; recomputing", file=sys.stderr, flush=True)

    rows, day_rows, previews = shared.assess_participant(
        participant,
        n=None,
        seed=None,
        collect_previews=False,
        max_days=max_days,
        progress=True,
    )
    assert not previews
    results = pd.DataFrame(rows, columns=WINDOW_COLUMNS)
    days = pd.DataFrame(day_rows, columns=DAY_COLUMNS)
    validate_results(results, days, participant, signature["expected_days"])

    # Do not save results if their source files changed during processing.
    if assessment_signature(participant, max_days) != signature:
        raise RuntimeError(f"Input BVP files changed while assessing {participant}")
    atomic_csv(results, result_path)
    atomic_csv(days, day_path)

    # Save metadata last so an interrupted write cannot look complete.
    metadata = dict(
        signature=signature,
        results_sha256=file_digest(result_path),
        days_sha256=file_digest(day_path),
    )
    atomic_json(metadata, metadata_path)
    return participant, False


def assess_recordings(participants, output_folder, workers=4, max_days=None, force=False):
    """Process participants in parallel, then combine their completed checkpoints."""
    checkpoint_folder = Path(output_folder) / "empatica_bvp_bsqi_checkpoints"
    completed = []
    failures = []
    resumed = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                checkpointed_participant, participant, checkpoint_folder, max_days, force
            ): participant
            for participant in participants
        }
        for future in as_completed(futures):
            participant = futures[future]
            try:
                _, reused = future.result()
                completed.append(participant)
                if reused:
                    resumed.append(participant)
                status = "resumed" if reused else "checkpoint saved"
                print(
                    f"{participant}: {status} ({len(completed)}/{len(participants)})",
                    flush=True,
                )
            except Exception as error:
                failures.append(dict(
                    participant=participant, error=f"{type(error).__name__}: {error}"
                ))
                print(f"{participant} FAILED: {error}", file=sys.stderr, flush=True)

    # Keep the requested participant order, regardless of which worker finished first.
    completed = [participant for participant in participants if participant in completed]
    if not completed:
        results = pd.DataFrame(columns=WINDOW_COLUMNS)
        days = pd.DataFrame(columns=DAY_COLUMNS)
        return results, days, failures, resumed

    results = pd.concat([
        pd.read_csv(checkpoint_folder / f"{participant}.csv", float_precision="round_trip")
        for participant in completed
    ], ignore_index=True)
    days = pd.concat([
        pd.read_csv(checkpoint_folder / f"{participant}_days.csv")
        for participant in completed
    ], ignore_index=True)
    return results, days, failures, resumed


def summarize_results(results, days, cohort, failures):
    """Summarize successful scores while retaining failed-window and participant counts."""
    valid = results.loc[results.status == "success"]
    failed_participants = {row["participant"] for row in failures}
    rows = []
    for participant in cohort:
        scores = valid.loc[valid.participant == participant, "bsqi"].astype(float)
        attempted = results.loc[results.participant == participant]
        eligibility = days.loc[days.participant == participant]
        participant_failed = participant in failed_participants
        q1, median, q3 = scores.quantile([0.25, 0.5, 0.75])
        rows.append(dict(
            participant=participant,
            status="failed" if participant_failed else "complete",
            eligible_windows=np.nan if participant_failed else int(eligibility.eligible_windows.sum()),
            successful_windows=len(scores),
            failed_windows=int(attempted.status.eq("failed").sum()),
            median=median,
            q1=q1,
            q3=q3,
            percent_ge_08=100 * scores.ge(0.8).mean(),
            sparse_windows=int(
                attempted.loc[attempted.status == "success", "sparse_detections"].sum()
            ),
        ))
    participants = pd.DataFrame(rows)

    q1, median, q3 = valid.bsqi.astype(float).quantile([0.25, 0.5, 0.75])
    summary = dict(
        cohort=list(cohort),
        participants_requested=len(cohort),
        participants_completed=int(participants.status.eq("complete").sum()),
        participants_assessed=int(valid.participant.nunique()),
        participant_failures=failures,
        eligible_windows=int(days.eligible_windows.sum()),
        assessed_windows=len(results),
        successful_windows=len(valid),
        failed_windows=int(results.status.eq("failed").sum()),
        participant_days_completed=len(days),
        participant_days_assessed=len(results[["participant", "day"]].drop_duplicates()),
        days_without_eligible_windows=int(days.eligible_windows.eq(0).sum()),
        median=float(median),
        q1=float(q1),
        q3=float(q3),
        percent_ge_08=float(100 * valid.bsqi.ge(0.8).mean()),
        participant_median_min=float(participants["median"].min()),
        participant_median_max=float(participants["median"].max()),
        sparse_windows=int(valid.sparse_detections.sum()),
    )
    assert (
        summary["eligible_windows"]
        == summary["assessed_windows"]
        == summary["successful_windows"] + summary["failed_windows"]
    )
    return participants, summary


def read_window_results(path):
    """Preserve scores exactly and normalize nullable error/warning text."""
    return pd.read_csv(path, float_precision="round_trip", low_memory=False,
                       dtype={"warnings": "string", "error": "string", "status": "string"})


def validate_saved_outputs(output_folder, *, check_sources=False):
    """Audit saved results/checkpoints/statistics without detecting any peaks."""
    output_folder = Path(output_folder)
    run = json.loads((output_folder / "empatica_bvp_bsqi_run.json").read_text())
    cohort = run["cohort"]
    if len(cohort) != len(set(cohort)) or not set(cohort).issubset(shared.study_duration_days):
        raise ValueError("Invalid saved cohort")
    failed_participants = {row["participant"] for row in run["participant_failures"]}
    if not failed_participants.issubset(cohort):
        raise ValueError("Unexpected failed participant")
    completed = [p for p in cohort if p not in failed_participants]
    results = read_window_results(output_folder / "empatica_bvp_bsqi.csv")
    days = pd.read_csv(output_folder / "empatica_bvp_bsqi_days.csv")
    if set(days.participant) != set(completed) or not set(results.participant).issubset(completed):
        raise ValueError("Saved CSV cohort does not match the requested/completed cohort")
    checkpoint_folder = output_folder / "empatica_bvp_bsqi_checkpoints"
    checkpoint_results = []
    checkpoint_days = []
    for participant in completed:
        metadata = json.loads((checkpoint_folder / f"{participant}.json").read_text())
        signature = metadata["signature"]
        expected_days = shared.study_duration_days[participant] - 1
        if run.get("max_days") is not None:
            expected_days = min(expected_days, run["max_days"])
        if signature["participant"] != participant or signature["expected_days"] != expected_days:
            raise ValueError(f"Checkpoint observation-period mismatch: {participant}")
        if check_sources and assessment_signature(participant, run.get("max_days")) != signature:
            raise ValueError(f"Checkpoint input/method signature changed: {participant}")
        result_path = checkpoint_folder / f"{participant}.csv"
        day_path = checkpoint_folder / f"{participant}_days.csv"
        results_match = file_digest(result_path) == metadata["results_sha256"]
        days_match = file_digest(day_path) == metadata["days_sha256"]
        if not results_match or not days_match:
            raise ValueError(f"Checkpoint checksum mismatch: {participant}")
        participant_results = read_window_results(result_path)
        participant_days = pd.read_csv(day_path)
        validate_results(participant_results, participant_days, participant, expected_days)
        checkpoint_results.append(participant_results)
        checkpoint_days.append(participant_days)
    if checkpoint_results:
        pd.testing.assert_frame_equal(
            results, pd.concat(checkpoint_results, ignore_index=True), check_exact=True
        )
        pd.testing.assert_frame_equal(
            days, pd.concat(checkpoint_days, ignore_index=True), check_exact=True
        )
    participants, summary = summarize_results(results, days, cohort, run["participant_failures"])
    saved_participants = pd.read_csv(output_folder / "empatica_bvp_bsqi_summary.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(participants, saved_participants, check_exact=True)
    for name, value in summary.items():
        saved_value = run[name]
        if isinstance(value, float) and np.isnan(value):
            if saved_value is not None and not np.isnan(saved_value):
                raise ValueError(f"Saved summary mismatch: {name}")
        elif value != saved_value:
            raise ValueError(f"Saved summary mismatch: {name}")
    return results, days, run, summary


def print_summary(summary):
    print("Cohort: " + ", ".join(summary["cohort"]))
    print(f"Participants assessed: {summary['participants_assessed']}/{summary['participants_requested']}; "
          f"completed: {summary['participants_completed']}")
    print(f"Eligible / assessed / successful 60-second windows: {summary['eligible_windows']:,} / "
          f"{summary['assessed_windows']:,} / {summary['successful_windows']:,}")
    print(f"Participant-days assessed: {summary['participant_days_assessed']}; "
          f"days without eligible windows: {summary['days_without_eligible_windows']}")
    print(f"Pooled median bSQI: {summary['median']:.3f} (IQR: {summary['q1']:.3f}-{summary['q3']:.3f})")
    print(f"bSQI >=0.8: {summary['percent_ge_08']:.1f}% (descriptive; not a validated BVP physiological-usability threshold)")
    print(f"Participant median range: {summary['participant_median_min']:.3f}-{summary['participant_median_max']:.3f}")
    print(f"Calculation failures: {summary['failed_windows']}; participant failures: {len(summary['participant_failures'])}; "
          f"sparse-detection windows: {summary['sparse_windows']}")
    if summary["participant_failures"]:
        print("INCOMPLETE COHORT: counts/statistics above cover completed participants only.")


def parse_arguments():
    """Read command-line options and keep subset runs out of full-cohort outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, help="Participant workers (default: 4)")
    parser.add_argument("--participants", nargs="+", choices=shared.subjs, default=shared.subjs)
    parser.add_argument("--max-days", type=int, help="Smoke-test limit; requires a separate output folder")
    parser.add_argument("--output-folder", type=Path, default=OUTPUT_FOLDER)
    parser.add_argument("--force", action="store_true", help="Recompute instead of resuming participant checkpoints")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figure from saved CSV; no recordings loaded")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--verify-only", action="store_true", help="Validate saved checkpoints/counts/statistics without assessing windows")
    parser.add_argument("--scatter-limit", type=int, default=300, help="Maximum scatter points per participant; statistics and distributions use all windows")
    args = parser.parse_args()
    invalid_max_days = args.max_days is not None and args.max_days < 1
    if args.workers < 1 or args.scatter_limit < 1 or invalid_max_days:
        parser.error("workers, scatter-limit and max-days must be positive")
    if len(set(args.participants)) != len(args.participants):
        parser.error("duplicate participants are not allowed")
    reading_saved_results = args.plot_only or args.verify_only
    subset_run = args.max_days is not None or args.participants != shared.subjs
    if not reading_saved_results and subset_run and args.output_folder == OUTPUT_FOLDER:
        parser.error("a subset/smoke test requires --output-folder to protect full-cohort outputs")
    return args


def main():
    wall_started = perf_counter()
    args = parse_arguments()
    args.output_folder.mkdir(parents=True, exist_ok=True)
    result_path = args.output_folder / "empatica_bvp_bsqi.csv"
    day_path = args.output_folder / "empatica_bvp_bsqi_days.csv"
    run_path = args.output_folder / "empatica_bvp_bsqi_run.json"
    if args.plot_only or args.verify_only:
        results, days, run, summary = validate_saved_outputs(
            args.output_folder, check_sources=args.verify_only)
        print_summary(summary)
        if args.verify_only:
            print("Saved CSVs, participant checkpoints, eligibility counts and statistics verified.")
    else:
        started = perf_counter()
        print("Requested cohort: " + ", ".join(args.participants), flush=True)
        results, days, failures, resumed = assess_recordings(
            args.participants, args.output_folder, args.workers, args.max_days, args.force)
        participants, summary = summarize_results(results, days, args.participants, failures)
        atomic_csv(results, result_path)
        atomic_csv(days, day_path)
        atomic_csv(participants, args.output_folder / "empatica_bvp_bsqi_summary.csv")
        summary.update(
            resumed_participants=resumed,
            max_days=args.max_days,
            duration_seconds=perf_counter() - started,
            neurokit2_version=shared.nk.__version__,
            scatter_limit=args.scatter_limit,
            scatter_seed=42,
        )
        atomic_json(summary, run_path)
        print_summary(summary)
    successful_results = results.loc[results.status == "success"]
    if not args.verify_only and not args.no_plot and len(successful_results):
        plot_raincloud(
            successful_results,
            args.output_folder / "empatica_bvp_bsqi.svg",
            seed=42,
            scatter_limit=args.scatter_limit,
            title="PPG (Empatica)",
        )
    elapsed = perf_counter() - wall_started
    if not (args.plot_only or args.verify_only):
        summary["duration_seconds"] = elapsed
        atomic_json(summary, run_path)
    print(f"Total wall-clock execution time: {elapsed:.1f} seconds")
    if summary["participant_failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
