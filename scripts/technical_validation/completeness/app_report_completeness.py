import argparse
import ast
import csv
import hashlib
import json
from collections import Counter
from datetime import date, datetime, time, timedelta
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
STUDY = PROJECT.parents[1]
REHABSP = STUDY / 'code/rehabsp'
PRIVATE = REHABSP / 'anonymization/app_completeness'
TYPES = ('stress', 'sleep', 'nap')
ANCHOR = date(2000, 1, 1)


def read_constant(path, name):
    """Read a named constant without importing or running its Python module."""
    module = ast.parse(Path(path).read_text(encoding='utf-8-sig'))
    for node in module.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError('Missing literal metadata: ' + name)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, columns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = columns or (list(rows[0]) if rows else [])
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def parse_visit(value):
    """Read visit dates from dotted day-first or ISO-formatted exports."""
    if not value or not value.strip():
        return None
    value = value.strip()
    for date_format in ('%d.%m.%Y', '%Y-%m-%d'):
        try:
            return datetime.strptime(value, date_format).date()
        except ValueError:
            continue
    raise ValueError(f'Invalid visit date {value!r}; expected DD.MM.YYYY or YYYY-MM-DD')


def load_visit_dates(path):
    """Collect first and second visit dates from the questionnaire export."""
    visits = {}
    for row in read_csv(path):
        if not row.get('participant_id', '').isdigit():
            continue
        original_id = f"p{int(row['participant_id']):02}"
        entry = visits.setdefault(original_id, {})
        for field, key in [('t1_datum', 'first_visit'), ('t2_datum', 'second_visit')]:
            visit_date = parse_visit(row.get(field, ''))
            if visit_date:
                if key in entry and entry[key] != visit_date:
                    raise ValueError('Conflicting visit metadata')
                entry[key] = visit_date
    return visits


def load_schedules(review_path=None):
    """Build reporting schedules from study metadata and reviewed confirmations."""
    constants_path = REHABSP / 'anonymization/_constants.py'
    mapping = read_constant(constants_path, 'PARTICIPANT_MAP')
    starts = read_constant(constants_path, 'FIRST_INTERVENTION_DAY')
    cohort = read_constant(PROJECT / 'constants.py', 'subjs')
    durations = read_constant(PROJECT / 'constants.py', 'study_duration_days')
    questionnaire_exports = sorted(
        (STUDY / 'Data/study_raw/questionnaires').glob('ReHABSP_DATA_*.csv')
    )
    if not questionnaire_exports:
        raise FileNotFoundError('No REDCap questionnaire export found')
    visits_path = questionnaire_exports[-1]
    visits = load_visit_dates(visits_path)
    review = {}
    if review_path:
        review = json.loads(Path(review_path).read_text(encoding='utf-8'))

    confirmations_path = PRIVATE / 'endpoint_confirmations_private.json'
    confirmations = {}
    if confirmations_path.exists():
        confirmations = json.loads(
            confirmations_path.read_text(encoding='utf-8')
        )['participants']

    original_ids = {public_id: original_id for original_id, public_id in mapping.items()}
    schedules = {}
    for participant in cohort:
        original_id = original_ids[participant]
        start = date.fromisoformat(starts[original_id])
        participant_visits = visits.get(original_id, {})
        planned_end = start + timedelta(days=durations[participant] - 1)
        schedule = dict(
            participant=participant,
            original_participant=original_id,
            start_date=start,
            duration=durations.get(participant),
            first_visit=participant_visits.get('first_visit'),
            second_visit=participant_visits.get('second_visit'),
            visit_end_at=None,
            stress_window_opens=None,
            confirmed_eligible={},
            confirmed_ineligible={},
            calendar_end_confirmed=participant_visits.get('second_visit') == planned_end,
            final_sleep_available=True,
            evidence='Shared anchor + participant-specific duration metadata + REDCap visit dates; full app source confirms LAST-day manual sleep',
            app_end_date=planned_end,
        )
        if participant in confirmations:
            confirmed_end = date.fromisoformat(confirmations[participant]['app_end_date'])
            if confirmed_end != planned_end:
                raise ValueError(
                    'Reviewed app endpoint conflicts with duration metadata; review schedule explicitly'
                )
            schedule['calendar_end_confirmed'] = True
            schedule['evidence'] += '; user-confirmed app end ' + confirmed_end.isoformat()

        for key, value in review.get(participant, {}).items():
            if key in {'start_date', 'first_visit', 'second_visit', 'app_end_date'}:
                value = date.fromisoformat(value) if value else None
            elif key == 'visit_end_at':
                value = datetime.fromisoformat(value) if value else None
            schedule[key] = value
        schedules[participant] = schedule

    evidence_paths = [
        PRIVATE / 'protocol_expectations_private.json',
        REHABSP / 'anonymization/app_simplified_release/validation_private.json',
        STUDY / 'main.zip',
        STUDY / 'temp_codex_app.zip',
        confirmations_path,
        STUDY / 'MetaData/Ethics/2025_02_28 Study plan version 2 signed.pdf',
    ]
    sources = [constants_path, PROJECT / 'constants.py', visits_path]
    sources.extend(path for path in evidence_paths if path.exists())
    if review_path:
        sources.append(Path(review_path))
    return schedules, sources


def observations(folder):
    """Count reports using their published reporting dates, not submission timestamps."""
    records = []
    for row in read_csv(folder / 'app_stress_reports.csv'):
        rating = row['stress']
        if not rating.isdigit() or not 1 <= int(rating) <= 10:
            raise ValueError('Invalid stress rating')
        report_day = (date.fromisoformat(row['reporting_date']) - ANCHOR).days + 1
        records.append((row['participant'], 'stress', report_day))

    for row in read_csv(folder / 'app_sleep_reports.csv'):
        target_day = (date.fromisoformat(row['target_date']) - ANCHOR).days + 1
        report_day = target_day + 1
        if row['sleep_quality']:
            rating = row['sleep_quality']
            if not rating.isdigit() or not 1 <= int(rating) <= 10:
                raise ValueError('Invalid sleep rating')
            records.append((row['participant'], 'sleep', report_day))
        if row['nap_occurrence']:
            if row['nap_occurrence'] not in {'0', '1'}:
                raise ValueError('Invalid nap response')
            records.append((row['participant'], 'nap', report_day))
    return Counter(records)


def source_reconciliation(schedules, obs):
    """Compare published report counts with the original app logs."""
    source_counts = Counter()
    missing_sources = []
    report_names = {'Stress Level': 'stress', 'Sleep Quality': 'sleep', 'Sleep Hygiene': 'nap'}
    for participant, schedule in schedules.items():
        path = (
            STUDY / 'Data/study_raw/REHABSP_Data'
            / schedule['original_participant'] / 'questionnaire_logs.txt'
        )
        if not path.exists():
            missing_sources.append(participant)
            continue
        with path.open(encoding='utf-8-sig', newline='') as handle:
            for fields in csv.reader(handle):
                if not fields or not any(fields):
                    continue
                if len(fields) < 2 or fields[1].strip() not in report_names:
                    raise ValueError('Unrecognized source questionnaire category')
                source_counts[report_names[fields[1].strip()]] += 1

    # One final-day stress report was deliberately excluded from the public export.
    # Check it against the original log before subtracting it from the raw count.
    provenance_path = REHABSP / 'anonymization/app_simplified_release/validation_private.json'
    export_provenance = json.loads(provenance_path.read_text(encoding='utf-8'))
    exclusions = export_provenance.get('protocol_exclusions_private', [])
    excluded_counts = Counter()
    if len(exclusions) > 1:
        raise ValueError('More export exclusions than reviewed')
    for exclusion in exclusions:
        participant = exclusion['participant']
        schedule = schedules[participant]
        day = int(exclusion['reporting_day'])
        reviewed_final_stress = (
            participant == 'sub-020'
            and exclusion['report_type'] == 'stress'
            and schedule['calendar_end_confirmed']
            and day == schedule['duration'] == 19
        )
        if not reviewed_final_stress:
            raise ValueError('Unreviewed export exclusion in completeness reconciliation')

        path = (
            STUDY / 'Data/study_raw/REHABSP_Data'
            / schedule['original_participant'] / 'questionnaire_logs.txt'
        )
        with path.open(encoding='utf-8-sig', newline='') as handle:
            fields = list(csv.reader(handle))[int(exclusion['source_line']) - 1]
        stored_date = datetime.strptime(fields[0].strip(), '%d.%m.%Y').date()
        source_day = (stored_date - schedule['start_date']).days + 1
        if (
            fields[1].strip() != 'Stress Level'
            or source_day != day
            or exclusion['original_participant'] != schedule['original_participant']
        ):
            raise ValueError('Reviewed exclusion does not match the original app log')
        excluded_counts['stress'] += 1

    public_counts = Counter()
    for (_, report_type, _), count in obs.items():
        public_counts[report_type] += count
    if not missing_sources:
        for report_type in TYPES:
            accounted_for = public_counts[report_type] + excluded_counts[report_type]
            if source_counts[report_type] != accounted_for:
                raise ValueError(f'Unexplained raw/export count difference: {report_type}')
    return {
        'protocol_excluded_counts': {k: excluded_counts[k] for k in TYPES},
        'protocol_exclusions_private': exclusions,
        'original_source_counts': dict(source_counts),
        'public_valid_report_counts': dict(public_counts),
        'public_minus_available_source': {
            report_type: public_counts[report_type] - source_counts[report_type]
            for report_type in TYPES
        },
        'source_files_unavailable': missing_sources,
    }


def eligibility(schedule, kind, report_day):
    """Determine whether a report is expected on this participant's reporting day.

    For a confirmed duration D, stress is expected on days 1 through D-1;
    sleep and nap reports are expected on days 2 through D.
    """
    if report_day in schedule.get('confirmed_eligible', {}).get(kind, []):
        return 'eligible', 'reviewed_confirmation'
    if report_day in schedule.get('confirmed_ineligible', {}).get(kind, []):
        return 'not_eligible', 'reviewed_confirmation'
    if report_day < 1:
        return 'not_eligible', 'before_study_start'
    if kind != 'stress' and report_day == 1:
        return 'not_eligible', 'first_reporting_day_has_no_study_night; target_day_0'

    start = schedule.get('start_date')
    duration = schedule.get('duration')
    visit = schedule.get('second_visit')
    if not start or not duration:
        return 'uncertain', 'insufficient_schedule_metadata'
    if schedule.get('first_visit') and schedule['first_visit'] != start:
        return 'uncertain', 'first_visit_anchor_conflict'

    visit_day = (visit - start).days + 1 if visit else None
    confirmed_end = schedule.get('calendar_end_confirmed', False)
    if confirmed_end:
        if report_day > duration:
            return 'not_eligible', 'after_confirmed_app_end; later_clinical_visit_does_not_extend_period'
        if kind == 'stress' and report_day == duration:
            return 'not_eligible', 'protocol_final_day_stress_not_expected; technical_notification_access_does_not_define_expectation'
        return 'eligible', 'confirmed_protocol_schedule; stress_days_1_to_Dminus1; sleep_nap_days_2_to_D'

    if visit_day is not None and report_day > visit_day:
        return 'not_eligible', 'after_documented_second_visit'
    terminal_day = min(duration, visit_day) if visit_day is not None else duration
    if report_day < terminal_day:
        return 'eligible', 'before_configured_endpoint_and_second_visit'
    if report_day == terminal_day:
        end_time = schedule.get('visit_end_at')
        if end_time and visit_day == terminal_day:
            cutoff = datetime.combine(visit, time(6), tzinfo=end_time.tzinfo)
            if end_time <= cutoff:
                return 'not_eligible', 'study_completed_before_reporting_date_cutoff'
            if kind != 'stress':
                return 'eligible', 'manual_sleep_available_after06_before_documented_completion'
            stress_opens = schedule.get('stress_window_opens')
            if stress_opens and end_time.time() < time.fromisoformat(stress_opens):
                return 'not_eligible', 'completion_before_stress_window'
        if kind == 'stress':
            return 'not_eligible', 'protocol_terminal_day_stress_not_expected'
        return 'uncertain', 'app_endpoint_or_terminal_sleep_availability_unconfirmed'
    if visit_day is not None and report_day <= visit_day:
        return 'uncertain', 'visit_later_than_configured_app_endpoint'
    if visit is None:
        return 'uncertain', 'second_visit_missing; post_endpoint_expectation_unverified'
    return 'not_eligible', 'outside_documented_study'


def eligibility_table(schedules, obs):
    """List expected opportunities, missing reports, duplicates and outside-period reports."""
    unknown_participants = {key[0] for key in obs} - set(schedules)
    if unknown_participants:
        raise ValueError(
            'Observed participant not in configured cohort: ' + str(sorted(unknown_participants))
        )
    table = []
    for participant, schedule in schedules.items():
        observed_days = [key[2] for key in obs if key[0] == participant]
        start = schedule.get('start_date')
        visit = schedule.get('second_visit')
        visit_day = (visit - start).days + 1 if start and visit else 0
        last_day = max([schedule.get('duration') or 0, visit_day, 1] + observed_days)

        # Include a guard day on each side and every observed outside-period report.
        for day in range(0, last_day + 2):
            for report_type in TYPES:
                status, reason = eligibility(schedule, report_type, day)
                count = obs[(participant, report_type, day)]
                if status == 'eligible':
                    classification = 'eligible_observed' if count else 'eligible_missing'
                elif status == 'uncertain':
                    classification = 'uncertain_observed' if count else 'uncertain_unobserved'
                else:
                    classification = 'not_eligible_observed' if count else 'not_eligible'
                app_end = schedule.get('app_end_date')
                table.append(dict(
                    participant=participant,
                    original_participant=schedule.get('original_participant', ''),
                    report_type=report_type,
                    reporting_day=day,
                    target_day=day if report_type == 'stress' else day - 1,
                    reporting_date_original=(start + timedelta(days=day - 1)).isoformat() if start else '',
                    configured_duration=schedule.get('duration') or '',
                    app_end_date_original=app_end.isoformat() if app_end else '',
                    app_endpoint_confirmed=int(schedule.get('calendar_end_confirmed', False)),
                    second_visit_original=visit.isoformat() if visit else '',
                    eligibility=status,
                    reason=reason,
                    valid_report_exists=int(count > 0),
                    report_count=count,
                    classification=classification,
                    duplicate_excess=max(0, count - 1),
                ))
    return table


def quantile(values, q):
    """Calculate a linearly interpolated quantile, or an empty value for no observations."""
    if not values:
        return ''
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(ordered) - 1)
    fraction = position - lower_index
    return ordered[lower_index] + (ordered[upper_index] - ordered[lower_index]) * fraction


def summarize_opportunities(rows):
    """Count expected, observed and missing reports in a set of reporting opportunities."""
    eligible = [row for row in rows if row['eligibility'] == 'eligible']
    uncertain = [row for row in rows if row['eligibility'] == 'uncertain']
    outside = [row for row in rows if row['eligibility'] == 'not_eligible']
    expected = len(eligible)
    observed = sum(row['valid_report_exists'] for row in eligible)
    return {
        'denominator_scope': 'verified_opportunities_only' if uncertain else 'confirmed_app_period',
        'expected': expected,
        'observed': observed,
        'missing': expected - observed,
        'completeness_pct': 100 * observed / expected if expected else '',
        'uncertain_opportunities': len(uncertain),
        'observed_uncertain': sum(row['valid_report_exists'] for row in uncertain),
        'reports_not_eligible': sum(row['report_count'] for row in outside),
        'duplicate_excess': sum(row['duplicate_excess'] for row in rows),
    }


def summarize_report_type(report_type, rows, participants):
    """Pool report counts and describe the distribution of participant percentages."""
    counts = summarize_opportunities(rows)
    percentages = [
        row[report_type + '_completeness_pct'] for row in participants
        if row[report_type + '_completeness_pct'] != ''
    ]
    q1 = quantile(percentages, 0.25)
    q3 = quantile(percentages, 0.75)
    pooled_pct = counts['completeness_pct']
    summary = dict(
        report_type=report_type,
        denominator_scope=counts['denominator_scope'],
        participants_eligible=sum(row[report_type + '_expected'] > 0 for row in participants),
        participants_with_at_least_one_report=len({
            row['participant'] for row in rows if row['report_count']
        }),
        participants_with_report_within_eligible=len({
            row['participant'] for row in rows
            if row['report_count'] and row['eligibility'] == 'eligible'
        }),
        total_expected=counts['expected'],
        total_observed=counts['observed'],
        total_missing=counts['missing'],
        pooled_completeness_pct=pooled_pct,
        median_participant_pct=quantile(percentages, 0.5),
        q1_participant_pct=q1,
        q3_participant_pct=q3,
        iqr_width_pct=q3 - q1 if percentages else '',
        range_min_pct=min(percentages) if percentages else '',
        range_max_pct=max(percentages) if percentages else '',
        uncertain_opportunities=counts['uncertain_opportunities'],
        observed_uncertain=counts['observed_uncertain'],
        reports_not_eligible=counts['reports_not_eligible'],
        exported_reports=sum(row['report_count'] for row in rows),
        duplicate_excess=counts['duplicate_excess'],
        full_period_completeness_pct='' if counts['uncertain_opportunities'] else pooled_pct,
    )
    outside_observations = sum(
        row['valid_report_exists'] for row in rows if row['eligibility'] == 'not_eligible'
    )
    assert summary['exported_reports'] == (
        counts['observed'] + counts['observed_uncertain']
        + outside_observations + counts['duplicate_excess']
    )
    return summary


def summaries(schedules, table):
    """Build participant summaries and pooled statistics for each report type."""
    participants = []
    for participant in schedules:
        row = {'participant': participant, 'denominator_scope': 'see_type_specific_scope_columns'}
        for report_type in TYPES:
            report_rows = [
                entry for entry in table
                if entry['participant'] == participant and entry['report_type'] == report_type
            ]
            values = summarize_opportunities(report_rows)
            row.update({report_type + '_' + key: value for key, value in values.items()})
        participants.append(row)

    summary = []
    for report_type in TYPES:
        report_rows = [row for row in table if row['report_type'] == report_type]
        summary.append(summarize_report_type(report_type, report_rows, participants))
    return participants, summary


def display_rows(summary):
    """Format percentages for display without rounding the saved statistics."""
    def percentage(value):
        return 'NA' if value == '' else f'{value:.1f}'

    rows = []
    for row in summary:
        median = percentage(row['median_participant_pct'])
        q1 = percentage(row['q1_participant_pct'])
        q3 = percentage(row['q3_participant_pct'])
        rows.append([
            row['report_type'].capitalize(),
            f"{row['total_observed']} / {row['total_expected']}",
            percentage(row['pooled_completeness_pct']),
            f'{median} ({q1}-{q3})',
        ])
    return rows


def console_table(summary):
    """Return an aligned terminal table with no surrounding text."""
    headers = [
        'Report', 'Participants reporting', 'Observed / expected',
        'Pooled %', 'Participant median (Q1-Q3) %',
    ]
    rows = display_rows(summary)
    for row, statistics in zip(rows, summary):
        row.insert(1, str(statistics['participants_with_report_within_eligible']))
    widths = [max(len(row[index]) for row in [headers, *rows]) for index in range(len(headers))]

    def format_row(row):
        cells = [row[0].ljust(widths[0])]
        cells.extend(value.rjust(width) for value, width in zip(row[1:], widths[1:]))
        return '  '.join(cells)

    lines = [format_row(headers), '  '.join('-' * width for width in widths)]
    lines.extend(format_row(row) for row in rows)
    return '\n'.join(lines)


def markdown(summary):
    """Format the private Markdown report."""
    lines = [
        'App report completeness (protocol-expected reporting opportunities)',
        '| Report | Observed / expected | Pooled % | Participant median (Q1-Q3) % |',
        '|---|---:|---:|---:|',
    ]
    lines.extend('| ' + ' | '.join(row) + ' |' for row in display_rows(summary))
    return '\n'.join(lines)


def file_hashes(paths):
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def save_results(args, schedules, sources, table, participants, summary, protected_hashes, reconciliation):
    """Save numerical tables and keep original dates and audit details in the private folder."""
    write_csv(args.output / 'app_report_completeness_by_participant.csv', participants)
    write_csv(args.output / 'app_report_completeness_summary.csv', summary)
    write_csv(args.private_output / 'eligibility_private.csv', table)
    outside_reports = [
        row for row in table if row['report_count'] and row['eligibility'] != 'eligible'
    ]
    write_csv(
        args.private_output / 'observations_outside_verified_private.csv',
        outside_reports,
        list(table[0]),
    )
    schedule_json = {
        participant: {
            key: value.isoformat() if isinstance(value, (date, datetime)) else value
            for key, value in schedule.items()
        }
        for participant, schedule in schedules.items()
    }
    provenance = {
        'schedules': schedule_json,
        'source_sha256': file_hashes(sources),
        'protected_sha256': protected_hashes,
        'observation_reconciliation': reconciliation,
    }
    (args.private_output / 'schedule_provenance_private.json').write_text(
        json.dumps(provenance, indent=2), encoding='utf-8'
    )


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=PROJECT / 'dataset/app')
    parser.add_argument('--output', type=Path, default=PROJECT / 'results/completeness/tables')
    parser.add_argument('--private-output', type=Path, default=PRIVATE)
    parser.add_argument(
        '--reviewed-schedule', type=Path,
        help='Optional private JSON with independently verified per-day eligibility/visit times and evidence',
    )
    return parser.parse_args()


def main():
    args = parse_arguments()
    protected = list(args.dataset.glob('*.csv')) + [
        STUDY / 'Data/features/rehabsp_app/app_daily_reports_private.csv'
    ]
    before = file_hashes(protected)
    schedules, sources = load_schedules(args.reviewed_schedule)
    observed_reports = observations(args.dataset)
    table = eligibility_table(schedules, observed_reports)
    participants, summary = summaries(schedules, table)
    reconciliation = source_reconciliation(schedules, observed_reports)
    for row in summary:
        kind = row['report_type']
        row['raw_source_reports'] = reconciliation['original_source_counts'].get(kind, 0)
        row['protocol_excluded_reports'] = reconciliation['protocol_excluded_counts'][kind]
    save_results(
        args, schedules, sources, table, participants, summary, before, reconciliation
    )
    assert before == file_hashes(protected)
    print(console_table(summary))
    (args.private_output / 'completeness_summary_private.md').write_text(
        markdown(summary) + '\n', encoding='utf-8'
    )


if __name__ == '__main__':
    main()
