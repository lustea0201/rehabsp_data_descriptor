import argparse
import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
import sys

PROJECT_FOLDER = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_FOLDER))
from constants import DATASET_FOLDER

PHASES = ('retrospective_pre_injury', 'pre_intervention', 'post_intervention')
PRE_POST = PHASES[1:]
# Each score has an upper bound and a set of applicable assessment phases.
SCORES = {
    'RPQ-3': (12, PRE_POST), 'RPQ-13': (52, PRE_POST), 'RPQ-16': (64, PRE_POST),
    'PSQI': (21, PHASES), **{f'PSQI_k{i}': (3, PHASES) for i in range(1, 8)},
    'ISI': (28, PHASES), 'HADS-A': (21, PRE_POST), 'HADS-D': (21, PRE_POST),
}
MISSING = {'', 'nan', 'na', 'n/a'}


def read_csv(path):
    """Read a nonempty CSV and reject duplicate headers or incomplete rows."""
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        if not columns or len(columns) != len(set(columns)):
            raise ValueError('Missing or duplicate CSV headers')
        rows = list(reader)
        malformed = any(
            None in row or any(value is None for value in row.values())
            for row in rows
        )
        if not rows or malformed:
            raise ValueError('Empty or malformed CSV')
        return columns, rows


def validate_dictionary(definitions):
    """Check that the dictionary defines every score with the expected type and range."""
    required_fields = {'column', 'range', 'type'}
    if any(not required_fields <= set(definition) for definition in definitions):
        raise ValueError('Required dictionary fields missing')
    names = [definition['column'] for definition in definitions]
    required_columns = {'subject_id', 'assessment', *SCORES}
    if len(names) != len(set(names)) or not required_columns <= set(names):
        raise ValueError('Dictionary has duplicate or missing required definitions')

    by_name = {definition['column']: definition for definition in definitions}
    for score, (upper_bound, _) in SCORES.items():
        definition = by_name[score]
        if definition['type'] != 'integer' or definition['range'] != f'0-{upper_bound}':
            raise ValueError(f'Dictionary range/type inconsistent for {score}')


def score_available(value, score, phase):
    """Return whether a score is present, checking its range and assessment phase."""
    value = value.strip()
    if value.lower() in MISSING:
        return False

    try:
        numeric = Decimal(value)
    except InvalidOperation as error:
        raise ValueError(f'Nonnumeric score: {score}') from error
    upper_bound, applicable_phases = SCORES[score]
    if (
        not numeric.is_finite()
        or not 0 <= numeric <= upper_bound
        or numeric != numeric.to_integral_value()
    ):
        raise ValueError(f'Invalid numeric score/range: {score}')
    if phase not in applicable_phases:
        raise ValueError(f'Unexpected score at structurally inapplicable phase: {score}')
    return True


def assessment_availability(rows):
    """Validate assessment keys and replace score values with availability flags."""
    assessment_keys = set()
    availability = []
    for row in rows:
        participant = row['subject_id']
        phase = row['assessment']
        if not re.fullmatch(r'sub-\d{3}', participant) or phase not in PHASES:
            raise ValueError('Unrecognized participant ID or assessment label')
        key = (participant, phase)
        if key in assessment_keys:
            raise ValueError('Duplicate participant-assessment combination')
        assessment_keys.add(key)

        record = row.copy()
        for score in SCORES:
            record[score] = score_available(row[score], score, phase)
        availability.append(record)
    return availability, assessment_keys


def summarize_score(score, rows, coverage):
    """Count one score in each applicable phase, then pool those phases."""
    _, applicable_phases = SCORES[score]
    absent_rows = coverage['absent_rows_by_phase']
    records = []
    for phase in (*applicable_phases, 'all'):
        selected = [
            row for row in rows
            if row['assessment'] in applicable_phases
            and (phase == 'all' or row['assessment'] == phase)
        ]
        expected = len(selected)
        available = sum(row[score] for row in selected)
        missing_assessments = (
            sum(absent_rows[name] for name in applicable_phases)
            if phase == 'all' else absent_rows[phase]
        )
        record = {
            'score': score,
            'assessment': phase,
            'n_participants': coverage['participants'],
            'n_expected': expected,
            'n_available': available,
            'n_missing': expected - available,
            'completeness_pct': round(100 * available / expected, 4) if expected else 'NaN',
            'n_absent_assessment_rows': missing_assessments,
        }
        if phase == 'all':
            count_fields = ('n_expected', 'n_available', 'n_missing', 'n_absent_assessment_rows')
            for field in count_fields:
                if record[field] != sum(phase_record[field] for phase_record in records):
                    raise ValueError('Aggregated counts do not equal phase-specific counts')
        records.append(record)
    return records


def summarize(path, dictionary_path=None):
    """Return score completeness and assessment-row counts for the observed cohort."""
    path = Path(path)
    dictionary_path = (
        Path(dictionary_path) if dictionary_path
        else path.with_name('questionnaire_dictionary.csv')
    )
    columns, rows = read_csv(path)
    if not {'subject_id', 'assessment', *SCORES} <= set(columns):
        raise ValueError('Required public questionnaire columns missing')
    _, definitions = read_csv(dictionary_path)
    validate_dictionary(definitions)
    availability, assessment_keys = assessment_availability(rows)

    participants = {row['subject_id'] for row in availability}
    coverage = {
        'participants': len(participants),
        'assessment_rows': len(availability),
        'rows_by_phase': {
            phase: sum(row['assessment'] == phase for row in availability)
            for phase in PHASES
        },
        'absent_rows_by_phase': {
            phase: sum((participant, phase) not in assessment_keys for participant in participants)
            for phase in PHASES
        },
    }
    results = []
    for score in SCORES:
        results.extend(summarize_score(score, availability, coverage))
    return results, coverage


def print_summary(results, coverage):
    """Print cohort counts and pooled score availability without changing saved precision."""
    overall = {record['score']: record for record in results if record['assessment'] == 'all'}
    print(f"Participants: {coverage['participants']}; assessment rows: {coverage['assessment_rows']}")
    phase_counts = '; '.join(
        f'{phase}={count}' for phase, count in coverage['rows_by_phase'].items()
    )
    absent_counts = '; '.join(
        f'{phase}={count}' for phase, count in coverage['absent_rows_by_phase'].items()
    )
    print('Rows by phase: ' + phase_counts)
    print('Absent phase rows (excluded from score denominators): ' + absent_counts)

    # Combine the seven PSQI components only when their completeness is identical.
    count_fields = ('n_available', 'n_expected', 'n_missing', 'completeness_pct')
    component_counts = {
        tuple(overall[f'PSQI_k{number}'][field] for field in count_fields)
        for number in range(1, 8)
    }
    group_components = len(component_counts) == 1
    print(f"\n{'Score':<24} {'Available/expected':>18} {'Missing':>8} {'Completeness':>14}")
    for score, record in overall.items():
        label = score
        if score.startswith('PSQI_k') and group_components:
            if score != 'PSQI_k1':
                continue
            label = 'PSQI components 1-7 each'
        ratio = f"{record['n_available']}/{record['n_expected']}"
        percentage = f"{record['completeness_pct']:.1f}%" if record['n_expected'] else 'NaN'
        print(f"{label:<24} {ratio:>18} {record['n_missing']:>8} {percentage:>14}")

    missing_scores = [
        f"{record['score']} {record['assessment']}: {record['n_missing']}/{record['n_expected']}"
        for record in results if record['assessment'] != 'all' and record['n_missing']
    ]
    print('\nMissing scores: ' + ('; '.join(missing_scores) if missing_scores else 'none'))


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--input', type=Path,
        default=DATASET_FOLDER / 'questionnaires/questionnaire_scores.csv',
    )
    parser.add_argument(
        '--dictionary', type=Path,
        help='Defaults to questionnaire_dictionary.csv beside input',
    )
    parser.add_argument(
        '--output', type=Path,
        default=PROJECT_FOLDER / 'results/completeness/tables/questionnaire_completeness.csv',
    )
    return parser.parse_args()


def main():
    args = parse_arguments()
    output = args.output.resolve()
    dictionary = (args.dictionary or args.input.with_name('questionnaire_dictionary.csv')).resolve()
    if output.is_relative_to(DATASET_FOLDER.resolve()) or output in (args.input.resolve(), dictionary):
        raise ValueError('Results must stay outside dataset and must not overwrite inputs')

    results, coverage = summarize(args.input, dictionary)
    print_summary(results, coverage)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print('\nSaved:', output)


if __name__ == '__main__':
    main()
