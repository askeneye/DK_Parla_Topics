"""Assemble four release tables from local prepared snapshots; no training/downloads."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import pandas as pd

ROOT = Path(__file__).resolve().parent
PREPARED = ROOT / 'data/prepared'
RELEASE = ROOT / 'data/release'
RESULTS = ROOT / 'results'
TERM_FILES = {'FV11': 'P11_15_DK.csv', 'FV15': 'P15_19_DK.csv',
              'FV19': 'P19_22_DK.csv', 'FV22': 'P22_26_DK.csv'}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def export_term_votes(votes):
    """Keep the six legacy columns first, then add names and join/source fields."""
    assert set(votes.election.unique()) == set(TERM_FILES)
    counts = {}
    for election, filename in TERM_FILES.items():
        part = votes.loc[votes.election.eq(election)].copy()
        indices = part.source_index.astype('Int64').copy()
        missing = indices.isna()
        start = int(indices.max()) + 1 if indices.notna().any() else 0
        indices.loc[missing] = range(start, start + int(missing.sum()))
        result = pd.DataFrame({
            'Unnamed: 0': indices,
            'typeid_x': part.vote_code,
            'afstemningid': part.afstemningid,
            'aktørid': part['aktørid'],
            'party': part.party_supplied,
            'dato': pd.to_datetime(part.date_supplied).dt.strftime('%Y-%m-%d %H:%M:%S'),
            'mp_name': part.mp_name,
            'sagid': part.sagid,
            'case_number': part.case_number,
            'vote_label': part.vote_label,
            'party_label_source': part.party_label_provenance,
            'source_file': part.source_file,
            'source_row': part.source_row,
        }).reset_index(drop=True)
        assert result.mp_name.notna().all() and result.party.notna().all()
        assert result.mp_name.str.strip().ne('').all() and result.party.str.strip().ne('').all()
        assert not result.duplicated(['afstemningid', 'aktørid']).any()
        path = RELEASE / filename
        result.to_csv(path, index=False, encoding='utf-8-sig')
        reread = pd.read_csv(path)
        assert len(reread) == len(part)
        assert reread.typeid_x.tolist() == part.vote_code.tolist()
        assert reread.afstemningid.tolist() == part.afstemningid.tolist()
        assert reread['aktørid'].tolist() == part['aktørid'].tolist()
        assert reread.mp_name.tolist() == part.mp_name.tolist()
        counts[filename] = len(result)
    assert sum(counts.values()) == len(votes)
    return counts


def assemble():
    paths = {name: PREPARED / f'{name}.parquet' for name in
             ['bills', 'votes', 'candidate_questions', 'candidate_answers']}
    paths['label_mapping'] = PREPARED / 'label_mapping.json'
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f'Missing local input: {path}. See data/README.md.')
    mapping = json.loads(paths['label_mapping'].read_text(encoding='utf-8'))
    valid_codes = set(map(int, mapping['topic_names']))
    frames = {name: pd.read_parquet(paths[name]) for name in paths if name != 'label_mapping'}
    bills, votes, questions, answers = (frames[name] for name in
                                        ['bills', 'votes', 'candidate_questions', 'candidate_answers'])
    # Fill only missing extension party labels from the saved ODA biography
    # lookup. Original source party strings are never replaced.
    lookup_path = PREPARED / 'party_lookup.csv'
    if lookup_path.exists():
        paths['party_lookup'] = lookup_path
        lookup = pd.read_csv(lookup_path)
        assert lookup.actor_id.is_unique
        missing_party = votes.party_supplied.isna() | votes.party_supplied.astype('string').str.strip().eq('').fillna(True)
        votes.loc[missing_party, 'party_supplied'] = votes.loc[missing_party, 'aktørid'].map(lookup.set_index('actor_id').party)
        votes.loc[missing_party, 'party_label_provenance'] = 'oda_actor_biography'
    votes['party_label_provenance'] = votes.party_label_provenance.fillna('original_csv').replace({
        'existing_static_source_label_not_vote_date': 'existing_source_label'})
    assert bills.sagid.is_unique and bills.is_passed_bill.all()
    assert bills.predicted_cap_major_code.isin(valid_codes).all()
    assert not questions.duplicated(['election', 'question_id']).any()

    labels = {}
    for filename in ['completed_reviews.csv', 'additional_reviews.csv']:
        path = ROOT / 'data/annotations' / filename
        if not path.is_file():
            raise FileNotFoundError(f'Missing annotation snapshot: {path}. See data/README.md.')
        paths[filename] = path
        sheet = pd.read_csv(path, dtype=str, keep_default_na=False)
        assert sheet.sagid.is_unique
        for _, row in sheet.loc[sheet.human_cap_code.str.strip().ne('')].iterrows():
            numeric = float(row.human_cap_code)
            if not numeric.is_integer() or int(numeric) not in valid_codes:
                raise ValueError(f'Invalid human CAP code for bill {row.sagid}')
            bill_id, code = int(row.sagid), int(numeric)
            if bill_id in labels and labels[bill_id]['human_cap_code'] != code:
                raise ValueError(f'Conflicting human annotations for bill {bill_id}')
            labels[bill_id] = {'human_cap_code': code, 'human_review_note': row.human_review_note,
                               'source_verified': row.source_verified.strip().casefold() == 'true',
                               'human_annotation_source': filename}
    assert set(labels) <= set(bills.sagid), 'Annotation refers to a bill outside this corpus'
    human = pd.DataFrame.from_dict(labels, orient='index').rename_axis('sagid').reset_index()
    if human.empty:
        human = pd.DataFrame(columns=['sagid', 'human_cap_code', 'human_review_note',
                                      'source_verified', 'human_annotation_source'])
    keep = ['sagid', 'case_number', 'case_session_code', 'elections', 'case_title', 'case_summary',
            'case_status', 'official_vote_url', 'has_eligible_final_law_vote',
            'predicted_cap_major_code', 'xlmr_softmax_score', 'oda_sagsomraader',
            'parlamint_domains', 'oda_cap_topic', 'parlamint_cap_topics',
            'xlmr_oda_compatible', 'xlmr_parlamint_compatible', 'review_score_auxiliary']
    keep += [c for c in ['n_for_against_records', 'has_individual_for_against_records',
                        'review_recommended', 'models_disagree', 'title_summary_changes_topic'] if c in bills]
    release_bills = bills[keep].merge(human, on='sagid', how='left', validate='one_to_one')
    release_bills['human_cap_code'] = release_bills.human_cap_code.astype('Int64')
    release_bills['human_review_note'] = release_bills.human_review_note.fillna('')
    release_bills['human_annotation_source'] = release_bills.human_annotation_source.fillna('')
    release_bills['source_verified'] = release_bills.source_verified.astype('boolean')
    # Label priority: completed manual review, matched historical CAP, model.
    historical_path = PREPARED / 'historical_cap_links.csv'
    if not historical_path.is_file():
        raise FileNotFoundError('Restore data/prepared/historical_cap_links.csv from the prepared snapshot.')
    paths['historical_cap_links'] = historical_path
    historical = pd.read_csv(historical_path)
    assert historical.sagid.is_unique and historical.historical_cap_code.isin(valid_codes).all()
    columns = ['sagid', 'historical_cap_code', 'historical_cap_record_ids',
               'historical_source_rows', 'historical_match_method', 'matching_year']
    release_bills = release_bills.merge(historical[columns].rename(
        columns={'matching_year': 'historical_matching_year'}), on='sagid', how='left', validate='one_to_one')
    release_bills['historical_cap_code'] = release_bills.historical_cap_code.astype('Int64')
    release_bills['cap_topic'] = release_bills.human_cap_code.fillna(
        release_bills.historical_cap_code).fillna(release_bills.predicted_cap_major_code).astype('Int64')
    release_bills['cap_label_source'] = 'model_prediction'
    release_bills.loc[release_bills.historical_cap_code.notna(), 'cap_label_source'] = 'historical_cap'
    release_bills.loc[release_bills.human_cap_code.notna(), 'cap_label_source'] = 'human_review'
    release_bills['cap_topic_name'] = release_bills.cap_topic.map(
        {int(k): v for k, v in mapping['topic_names'].items()})
    release_bills = release_bills.rename(columns={
        'xlmr_oda_compatible': 'prediction_oda_compatible',
        'xlmr_parlamint_compatible': 'prediction_parlamint_compatible'})
    release_votes = votes[['election', 'afstemningid', 'aktørid', 'mp_name', 'party_supplied',
                           'vote_code', 'vote_label', 'date_supplied', 'sagid', 'source_file', 'source_row'] +
                          [c for c in ['party_label_provenance', 'acquisition_source'] if c in votes]].rename(
        columns={'afstemningid': 'roll_call_id', 'aktørid': 'actor_id', 'date_supplied': 'vote_datetime'})
    release_answers = answers[['election', 'candidate_id', 'candidate_full_name', 'candidate_party',
                               'Question', 'Answer', 'workbook_row', 'aktørid', 'match_accepted',
                               'identity_review_required']].rename(
        columns={'aktørid': 'actor_id', 'Question': 'question_text', 'Answer': 'answer_original'})
    release_questions = questions[['election', 'question_id', 'question_text_id', 'Question',
                                   'cap_topic', 'cap_topic_name', 'reviewed', 'notes', 'cap_label_source']].rename(
        columns={'Question': 'question_text'})
    assert not release_questions.duplicated(['election', 'question_text']).any()
    assert release_answers.loc[~release_answers.match_accepted, 'actor_id'].isna().all()
    assert len(release_votes) == len(votes) and len(release_answers) == len(answers)
    pd.testing.assert_series_equal(release_votes.vote_code, votes.vote_code)
    tables = {'bills': release_bills, 'votes': release_votes,
              'candidate_questions': release_questions, 'candidate_answers': release_answers}
    RELEASE.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    for name, table in tables.items():
        path = RELEASE / f'{name}.parquet'
        table.to_parquet(path, index=False)
        pd.testing.assert_frame_equal(table.reset_index(drop=True), pd.read_parquet(path))
        if name in ['bills', 'candidate_questions']:
            table.to_csv(RELEASE / f'{name}.csv', index=False, encoding='utf-8-sig')

    term_counts = export_term_votes(votes)

    labelled = int(release_bills.human_cap_code.notna().sum())
    coverage = votes.groupby('election').agg(vote_records=('afstemningid', 'size'),
                 roll_calls=('afstemningid', 'nunique'), actors=('aktørid', 'nunique')).reset_index()
    metrics = pd.read_csv(ROOT / 'sources_and_settings/test_metrics.csv')
    summary = {'status': 'working_snapshot' if labelled < 300 else 'review_complete_release_20261210',
        'rows': {name: len(table) for name, table in tables.items()},
        'term_csv_rows': term_counts,
        'all_parliamentary_cases': int(votes.sagid.nunique()),
        'last_vote': str(pd.to_datetime(votes.date_supplied).max()),
        'human_labelled_bills': labelled, 'machine_labelled_bills': int(release_bills.cap_label_source.eq('model_prediction').sum()),
        'historical_cap_labelled_bills': int(release_bills.cap_label_source.eq('historical_cap').sum()),
        'bill_label_sources': release_bills.cap_label_source.value_counts().to_dict(),
        'planned_human_total': 300, 'remaining_to_target': max(0, 300 - labelled),
        'human_labels_differing_from_model': int((release_bills.human_cap_code.notna() &
            release_bills.human_cap_code.ne(release_bills.predicted_cap_major_code)).sum()),
        'unique_question_texts': int(questions.question_text_id.nunique()),
        'accepted_candidate_election_links': int(answers.loc[answers.match_accepted, ['election', 'candidate_id']].drop_duplicates().shape[0]),
        'votes_with_passed_bill_topic': int(release_votes.sagid.isin(release_bills.sagid).sum()),
        'bills_without_for_against_records': int((~release_bills.sagid.isin(release_votes.sagid)).sum()),
        'vote_coverage': coverage.to_dict(orient='records'),
        'test_metrics': metrics.loc[metrics.population.eq('primary_unseen_unique')].to_dict(orient='records')}
    (RESULTS / 'overview.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    manifest = {'assembled_at_utc': datetime.now(timezone.utc).isoformat(),
        'script_sha256': digest(Path(__file__)),
        'inputs': {str(p.relative_to(ROOT)): digest(p) for p in paths.values()},
        'outputs': {str(p.relative_to(ROOT)): digest(p) for p in sorted(RELEASE.iterdir())},
        'scope': 'Assembly from prepared snapshots, not full raw-to-model reconstruction.'}
    (RESULTS / 'release_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(summary['rows'], indent=2))
    print(f'Human-labelled bills: {labelled}; remaining to planned 300: {summary["remaining_to_target"]}')
    return summary


if __name__ == '__main__':
    assemble()
