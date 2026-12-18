"""Shared elapsed-day windows, summaries and plotting for recording availability."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DAY = pd.Timedelta(days=1)


def observation_windows(anchor, expected_days):
    """Return 24-hour boundaries from the first timepoint."""
    start = pd.Timestamp(anchor)
    if pd.isna(start) or start.tzinfo is None or expected_days < 1:
        raise ValueError("A timezone-aware start and at least one day are required")

    boundaries_utc = pd.date_range(
        start=start.tz_convert("UTC"),
        periods=expected_days + 1,
        freq=DAY,
    )
    return boundaries_utc.tz_convert(start.tz)


def empty_coverage(participants, durations):
    return pd.DataFrame(np.nan, index=participants,
                        columns=range(1, max(durations[p] - 1 for p in participants) + 1))


def sample_counts(timestamps, anchor, expected_days):
    edges = observation_windows(anchor, expected_days)
    day_idx = ((timestamps - edges[0]) // DAY).astype(int)
    day_idx = day_idx[(day_idx >= 0) & (day_idx < expected_days)]
    return np.bincount(day_idx, minlength=expected_days)


def participant_summary(participant, expected_days, recorded_hours):
    expected_hours = expected_days * 24
    return dict(participant=participant, expected_days=expected_days,
                expected_hours=expected_hours, recorded_hours=recorded_hours,
                coverage=100 * recorded_hours / expected_hours)


def aggregate_statistics(summary):
    coverage = summary["coverage"]
    q1, median, q3 = coverage.quantile([0.25, 0.5, 0.75])
    available, expected = summary["recorded_hours"].sum(), summary["expected_hours"].sum()
    return dict(participants=len(summary), recorded_hours=available, expected_hours=expected,
                pooled_coverage=100 * available / expected, mean=coverage.mean(),
                median=median, q1=q1, q3=q3, minimum=coverage.min(),
                maximum=coverage.max(), below_90=int((coverage < 90).sum()))


def interval_coverage_seconds(intervals, anchor, expected_days):
    """Return recorded seconds per 24-hour window."""
    edges = observation_windows(anchor, expected_days).asi8
    merged = []
    for left, right in sorted(intervals):
        left, right = max(int(left), int(edges[0])), min(int(right), int(edges[-1]))
        if right <= left:
            continue
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    totals = np.zeros(expected_days, dtype=np.int64)
    for left, right in merged:
        totals += np.maximum(0, np.minimum(right, edges[1:]) - np.maximum(left, edges[:-1]))
    return np.clip(totals / 1e9, 0, 86400)


def print_summaries(summary, device, signal, sampling_rate=None):
    """Print participant statistics, aggregate statistics and a Results paragraph."""
    print(f"{device} recording completeness: signal={signal!r} "
          + (f"({sampling_rate} Hz)" if sampling_rate is not None else "(native interval union)") + "\n")
    table = summary.rename(columns={
        "participant": "Participant ID",
        "expected_days": "Expected days",
        "expected_hours": "Expected hours",
        "recorded_hours": "Available hours",
        "coverage": "Coverage (%)",
    })
    print(table.to_string(index=False, float_format=lambda value: f"{value:,.2f}"))

    stats = aggregate_statistics(summary)
    n = stats["participants"]
    available, expected = stats["recorded_hours"], stats["expected_hours"]
    q1, median, q3 = stats["q1"], stats["median"], stats["q3"]
    minimum, maximum = stats["minimum"], stats["maximum"]
    below_90 = stats["below_90"]
    print(f"\nParticipants: {n}")
    print(f"Total available recording hours: {available:,.2f}")
    print(f"Total expected recording hours: {expected:,.2f}")
    print(f"Mean participant-level coverage: {stats['mean']:.2f}%")
    print(f"Median participant-level coverage: {median:.2f}%")
    print(f"IQR (Q1–Q3): {q1:.2f}–{q3:.2f}%")
    print(f"Minimum–maximum participant-level coverage: {minimum:.2f}–{maximum:.2f}%")
    print(f"Participants below 90% coverage: {below_90}")
    print(f"Pooled coverage: {stats['pooled_coverage']:.2f}%")
    print(
        f"\nResults (signal={signal!r}):\n"
        f"Across {n} participants, {available:,.1f} hours of {device} recordings "
        f"were available, corresponding to a median participant-level recording "
        f"coverage of {median:.1f}% (IQR: {q1:.1f}–{q3:.1f}%). "
        f"Participant-level coverage ranged from {minimum:.1f}% to {maximum:.1f}%, "
        f"with {below_90} participants having less than 90% coverage."
    )


def draw_daily_coverage(ax, coverage, title):
    """Draw one participant-by-day panel; used by the combined manuscript figure."""
    cmap = plt.colormaps["RdYlGn"].copy()
    cmap.set_bad("white")
    im = ax.imshow(coverage.to_numpy(dtype=float), cmap=cmap, vmin=0, vmax=100)
    ax.set_xticks(range(len(coverage.columns)))
    ax.set_xticklabels(coverage.columns)
    ax.set_yticks(range(len(coverage.index)))
    ax.set_yticklabels([str(int(p.removeprefix("sub-"))) for p in coverage.index])
    ax.set_xlabel("Recording day (24-hour windows)")
    ax.set_ylabel("Participant")
    ax.set_title(title)
    return im
