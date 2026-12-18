from pathlib import Path
import sys

import pandas as pd

PROJECT_FOLDER = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_FOLDER))
from constants import PHYSIOLOGICAL_RECORDINGS_FOLDER, study_duration_days
from data_loader import EMPATICA_COMPLETENESS_SIGNALS, load_empatica_recording_intervals

# Vendor product names do not consistently match their measurement columns.
PRODUCTS = {
    'accelerometers-std': ('accelerometers_std_g',),
    'acticounts': ('acticounts_x_axis', 'acticounts_y_axis', 'acticounts_z_axis'),
    'actigraphy-counts': ('counts_x_axis', 'counts_y_axis', 'counts_z_axis', 'vector_magnitude'),
    'activity-classification': ('activity_class',),
    'activity-counts': ('activity_counts',),
    'activity-intensity': ('activity_intensity',),
    'body-position': ('body_position_left', 'body_position_right'),
    'eda': ('eda_scl_usiemens',),
    'met': ('met',),
    'prv': ('prv_rmssd_ms',),
    'pulse-rate': ('pulse_rate_bpm',),
    'respiratory-rate': ('respiratory_rate_brpm',),
    'sleep-detection': ('sleep_detection_stage',),
    'step-counts': ('step_counts',),
    'temperature': ('temperature_celsius',),
    'wearing-detection': ('wearing_detection_percentage',),
}
REASON_COLUMNS = ['participant', 'product', 'reason', 'count']
PARTICIPANTS = tuple(f'sub-{i:03}' for i in range(1, 22))
# Keep vendor missingness categories separate until building the display table.
REASON_LABELS = {
    'device_not_recording': 'Device not recording (%)',
    'device_not_worn_correctly': 'Not worn correctly (%)',
    'worn_during_motion': 'Motion (%)',
    'worn_with_low_signal_quality': 'Low signal quality (%)',
}
FOCAL = ('pulse-rate', 'prv', 'respiratory-rate')
GROUPED_PRODUCTS = tuple(
    product for product in PRODUCTS
    if product not in (*FOCAL, 'sleep-detection', 'wearing-detection')
)
GROUP_LABEL = 'Activity, EDA, and temperature biomarkers'
TABLE_COLUMNS = ['Available (%)', 'Monitoring unavailable (%)', 'Motion (%)', 'Low signal quality (%)']


def source_presence(reason):
    """A null reason means no source row; an empty string or named reason means a row exists."""
    return reason.notna()


def select_monitoring_window(frame, participant, anchor, duration_days):
    """Validate the biomarker table and select the expected recording period."""
    if (
        not isinstance(duration_days, int)
        or isinstance(duration_days, bool)
        or duration_days < 2
    ):
        raise ValueError(f'Invalid study duration for {participant}: {duration_days}')
    anchor = pd.Timestamp(anchor)
    if pd.isna(anchor) or anchor.tzinfo is None:
        raise ValueError(f'Missing timezone-aware Empatica anchor for {participant}')

    timestamps = frame.index
    if (
        not isinstance(timestamps, pd.DatetimeIndex)
        or timestamps.tz is None
        or timestamps.hasnans
        or timestamps.has_duplicates
        or not timestamps.is_monotonic_increasing
    ):
        raise ValueError(f'Invalid biomarker timestamp index for {participant}')

    required_columns = {column for columns in PRODUCTS.values() for column in columns}
    required_columns.update(
        product.replace('-', '_') + '__missing_value_reason' for product in PRODUCTS
    )
    missing_columns = required_columns - set(frame.columns)
    if missing_columns or frame.columns.has_duplicates:
        raise ValueError(
            f'Missing/duplicate biomarker columns for {participant}: {sorted(missing_columns)}'
        )

    # All timestamps must lie on the same one-minute grid; gaps are allowed.
    if len(timestamps) > 1:
        timestamps_ns = timestamps.as_unit('ns').asi8
        offsets_ns = timestamps_ns[1:] - timestamps_ns[0]
        if (offsets_ns % pd.Timedelta(minutes=1).value != 0).any():
            raise ValueError(f'Expected minute-grid biomarker timestamps for {participant}')

    start = anchor.tz_convert('UTC')
    end = start + pd.Timedelta(days=duration_days - 1)
    expected_minutes = (duration_days - 1) * 1440
    window = frame.loc[(timestamps >= start) & (timestamps < end)]
    if len(window) > expected_minutes:
        raise ValueError(f'More rows than expected minutes for {participant}')
    return window, start, end, expected_minutes


def summarize_product(window, participant, product, expected_minutes):
    """Count available minutes and missingness categories for one biomarker product."""
    columns = PRODUCTS[product]
    reason_column = product.replace('-', '_') + '__missing_value_reason'
    reason = window[reason_column]
    if not reason.dropna().map(lambda value: isinstance(value, str)).all():
        raise ValueError(f'Non-string missingness reason for {participant}/{product}')

    source_present = source_presence(reason)
    measurement_available = window[list(columns)].notna()
    if (measurement_available.any(axis=1) & ~source_present).any():
        raise ValueError(f'Measurement on absent source row for {participant}/{product}')

    # A product is available only when all of its measurement columns are present.
    product_available = measurement_available.all(axis=1)
    missing_measurements = source_present & ~product_available
    has_reason = reason.notna() & reason.ne('').fillna(False)
    unknown_reasons = set(reason[has_reason]) - set(REASON_LABELS)
    if unknown_reasons:
        raise ValueError(
            f'Unknown manufacturer reasons for {participant}/{product}: {sorted(unknown_reasons)}'
        )
    if (missing_measurements & ~has_reason).any():
        raise ValueError(f'Unexplained missing measurements for {participant}/{product}')

    if (has_reason & product_available).any():
        raise ValueError(
            f'Overlapping available and missingness categories for {participant}/{product}'
        )

    available_minutes = int(product_available.sum())
    source_minutes = int(source_present.sum())
    missing_source_minutes = expected_minutes - source_minutes
    present_missing_minutes = int(missing_measurements.sum())
    counts = dict(
        source_row_minutes=source_minutes,
        valid_minutes=available_minutes,
        missing_minutes=expected_minutes - available_minutes,
        absent_source_minutes=missing_source_minutes,
        present_missing_minutes=present_missing_minutes,
        unexplained_missing_minutes=int((missing_measurements & ~has_reason).sum()),
        named_reason_with_valid_minutes=int((has_reason & product_available).sum()),
        availability_pct=100 * available_minutes / expected_minutes,
    )
    if available_minutes + present_missing_minutes + missing_source_minutes != expected_minutes:
        raise ValueError(f'Missingness counts do not reconcile for {participant}/{product}')

    reasons = []
    reason_counts = reason[missing_measurements & has_reason].value_counts()
    for reason_name, count in reason_counts.items():
        reasons.append(dict(
            participant=participant, product=product, reason=reason_name, count=int(count)
        ))
    return counts, reasons


def summarize_participant(frame, participant, anchor, duration_days):
    """Count available and missing minutes for each product in the elapsed window."""
    window, start, end, expected_minutes = select_monitoring_window(
        frame, participant, anchor, duration_days
    )
    products = []
    reasons = []
    for product in PRODUCTS:
        counts, product_reasons = summarize_product(
            window, participant, product, expected_minutes
        )
        products.append(dict(
            participant=participant,
            product=product,
            expected_minutes=expected_minutes,
            window_start_utc=start,
            window_end_utc=end,
            **counts,
        ))
        reasons.extend(product_reasons)
    return products, reasons


def calculate_availability(source_folder=PHYSIOLOGICAL_RECORDINGS_FOLDER):
    """Return participant/product counts and vendor missing-reason counts for the cohort."""
    source_folder = Path(source_folder)
    biomarker_folder = source_folder / 'empatica' / 'biomarkers'
    paths = sorted(biomarker_folder.glob('sub-*.parquet'))
    if not paths:
        raise ValueError('No published Empatica biomarker files found')

    actual_participants = {path.stem for path in paths}
    expected_participants = set(PARTICIPANTS)
    if actual_participants != expected_participants:
        missing = sorted(expected_participants - actual_participants)
        unexpected = sorted(actual_participants - expected_participants)
        raise ValueError(
            f'Participant inventory mismatch: missing={missing}, unexpected={unexpected}'
        )

    products = []
    reasons = []
    for path in paths:
        participant = path.stem
        if participant not in study_duration_days:
            raise ValueError(f'Missing monitoring duration for {participant}')

        # Use the earliest sample across all four Empatica signals, as in completeness.
        starts = []
        for signal in EMPATICA_COMPLETENESS_SIGNALS:
            _, start, _ = load_empatica_recording_intervals(participant, signal, source_folder)
            if start is not None:
                starts.append(start)
        if not starts:
            raise ValueError(f'No Empatica anchor available for {participant}')

        participant_products, participant_reasons = summarize_participant(
            pd.read_parquet(path), participant, min(starts), study_duration_days[participant]
        )
        products.extend(participant_products)
        reasons.extend(participant_reasons)

    return (
        pd.DataFrame(products),
        pd.DataFrame(reasons, columns=REASON_COLUMNS),
    )


def aggregate_availability(frame, key):
    """Calculate pooled availability from minute counts and quartiles across participants."""
    rows = []
    for label, group in frame.groupby(key, sort=False):
        q1, median, q3 = group.availability_pct.quantile([0.25, 0.5, 0.75])
        expected_minutes = int(group.expected_minutes.sum())
        available_minutes = int(group.valid_minutes.sum())
        rows.append({
            key: label,
            'participants': group.participant.nunique(),
            'expected_minutes': expected_minutes,
            'valid_minutes': available_minutes,
            'pooled_pct': 100 * available_minutes / expected_minutes,
            'median_pct': median,
            'q1_pct': q1,
            'q3_pct': q3,
            'minimum_pct': group.availability_pct.min(),
            'maximum_pct': group.availability_pct.max(),
        })
    return pd.DataFrame(rows)


def validate_results(products, reasons, participants=PARTICIPANTS):
    """Fail before printing if any participant, category, or minute is unaccounted for."""
    keys = ['participant', 'product']
    expected_keys = {(participant, product) for participant in participants for product in PRODUCTS}
    actual_keys = set(products[keys].itertuples(index=False, name=None))
    if products.duplicated(keys).any() or actual_keys != expected_keys:
        raise ValueError('Incomplete or duplicate participant/product summaries')
    if (products.groupby('participant').expected_minutes.nunique() != 1).any():
        raise ValueError('Inconsistent expected minutes between participant products')
    if (products.expected_minutes <= 0).any():
        raise ValueError('Expected minutes must be positive')
    count_columns = ['expected_minutes', 'valid_minutes', 'absent_source_minutes',
                     'source_row_minutes', 'present_missing_minutes',
                     'unexplained_missing_minutes', 'named_reason_with_valid_minutes']
    counts = products[count_columns]
    if (
        counts.isna().any().any()
        or (counts < 0).any().any()
        or (counts % 1 != 0).any().any()
    ):
        raise ValueError('Invalid minute counts')
    if (products.unexplained_missing_minutes != 0).any():
        raise ValueError('Unexplained missing measurements')
    if (products.named_reason_with_valid_minutes != 0).any():
        raise ValueError('Overlapping available and manufacturer-missing categories')
    if not set(reasons.reason).issubset(REASON_LABELS):
        raise ValueError('Unknown manufacturer reasons')
    if reasons.duplicated(keys + ['reason']).any():
        raise ValueError('Duplicate manufacturer-reason categories')
    if (
        reasons['count'].isna().any()
        or (reasons['count'] <= 0).any()
        or (reasons['count'] % 1 != 0).any()
    ):
        raise ValueError('Invalid manufacturer-reason counts')
    if not set(reasons[keys].itertuples(index=False, name=None)).issubset(expected_keys):
        raise ValueError('Reason counts for an unknown participant/product')
    reason_totals = reasons.groupby(keys)['count'].sum()
    product_index = pd.MultiIndex.from_frame(products[keys])
    reported = reason_totals.reindex(product_index, fill_value=0).to_numpy()
    if not (reported == products.present_missing_minutes.to_numpy()).all():
        raise ValueError('Manufacturer reasons do not reconcile with missing measurements')
    accounted_minutes = products.valid_minutes + products.absent_source_minutes + reported
    if not accounted_minutes.eq(products.expected_minutes).all():
        raise ValueError('Available, absent-source and manufacturer-missing minutes do not reconcile')
    source_minutes = products.source_row_minutes + products.absent_source_minutes
    if not source_minutes.eq(products.expected_minutes).all():
        raise ValueError('Source-row minutes do not reconcile')


def product_percentages(products, reasons):
    """Combine display categories from counts, then divide by expected minutes."""
    totals = products.groupby('product', sort=False)[
        ['expected_minutes', 'valid_minutes', 'absent_source_minutes']].sum()
    counts = pd.DataFrame(index=pd.Index(PRODUCTS, name='product'))
    counts['Available (%)'] = totals.valid_minutes
    counts['Monitoring unavailable (%)'] = totals.absent_source_minutes
    for reason, label in REASON_LABELS.items():
        reason_counts = reasons.loc[reasons.reason == reason].groupby('product')['count'].sum()
        reason_counts = reason_counts.reindex(counts.index, fill_value=0)
        if reason in ('device_not_recording', 'device_not_worn_correctly'):
            counts['Monitoring unavailable (%)'] += reason_counts
        else:
            counts[label] = reason_counts

    if not counts.sum(axis=1).eq(totals.expected_minutes).all():
        raise ValueError('Biomarker display categories do not sum to expected minutes')
    return counts[TABLE_COLUMNS].div(totals.expected_minutes, axis=0) * 100


DISPLAY_COLUMNS = dict(zip(TABLE_COLUMNS, [
    'Available', 'Monitoring unavailable', 'Motion', 'Low quality']))


def format_percentage(low, high=None, missingness=False):
    """Format a percentage or range; show zero missingness as an em dash."""
    high = low if high is None else high
    if missingness and high == 0:
        return '\u2014'
    left, right = f'{low:.1f}', f'{high:.1f}'
    return left if left == right else left + '\u2013' + right


def manuscript_table(percentages):
    """Build six display rows; the grouped row shows the range across its 11 products."""
    if len(GROUPED_PRODUCTS) != 11 or set(percentages.index) != set(PRODUCTS):
        raise ValueError('Expected all 16 products and exactly 11 grouped products')
    grouped = percentages.loc[list(GROUPED_PRODUCTS), TABLE_COLUMNS]
    grouped_row = {'Biomarker': GROUP_LABEL}
    for column in TABLE_COLUMNS:
        grouped_row[DISPLAY_COLUMNS[column]] = format_percentage(
            grouped[column].min(),
            grouped[column].max(),
            missingness=column != 'Available (%)',
        )
    rows = [grouped_row]

    individual_products = [
        ('sleep-detection', 'Sleep detection'),
        ('wearing-detection', 'Wearing detection'),
        ('pulse-rate', 'Pulse rate'),
        ('prv', 'PRV'),
        ('respiratory-rate', 'Respiratory rate'),
    ]
    for product, label in individual_products:
        row = {'Biomarker': label}
        for column in TABLE_COLUMNS:
            row[DISPLAY_COLUMNS[column]] = format_percentage(
                percentages.loc[product, column], missingness=column != 'Available (%)'
            )
        rows.append(row)
    return pd.DataFrame(rows)


def participant_availability_table(products):
    """Show pooled availability and participant quartiles for pulse rate, PRV and breathing rate."""
    aggregate = aggregate_availability(products, 'product').set_index('product')
    summary = aggregate.loc[list(FOCAL), ['pooled_pct', 'median_pct', 'q1_pct', 'q3_pct']].rename(
        index={'pulse-rate': 'Pulse rate', 'prv': 'PRV', 'respiratory-rate': 'Respiratory rate'},
        columns={'pooled_pct': 'Pooled availability (%)',
                 'median_pct': 'Median participant availability (%)',
                 'q1_pct': 'Q1 (%)', 'q3_pct': 'Q3 (%)'})
    summary.index.name = 'Biomarker'
    return summary.reset_index()


def print_results(products, reasons):
    """Print only the six-row missingness table and three-row participant summary."""
    validate_results(products, reasons)
    percentages = product_percentages(products, reasons)
    print('Table 1 - Biomarker availability and missingness')
    print(manuscript_table(percentages).to_string(index=False))
    print(f'\nTable 2 - Participant-level availability (N = {products.participant.nunique()})')
    print(participant_availability_table(products).to_string(
        index=False, float_format=lambda value: f'{value:.1f}'))


def main():
    print_results(*calculate_availability())


if __name__ == '__main__':
    main()
