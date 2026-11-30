"""Route the pinned 79-row inventory without expanding the historical execution totals."""
import argparse
from collections import Counter
import csv
import io
from pathlib import Path

import batch_onboarding as batch
import onboarding as b2
from reconcile_inventory import blob_sha, CURRENT_FILE, current_inventory

ROOT = Path(__file__).resolve().parent
REVISION = 'a09850cadffaba0e7c07b7e8b079da2e4a90d0fb'
BLOB = '7bd6e9a6504cc3a723f3c7e9990328d1a17672bd'
SNAPSHOT = ROOT / 'inventory/new_sources_a09850ca.csv'
URL = f'https://github.com/TEJASKUMAR-REDDY-J/era-v5-lab/blob/{REVISION}/teams/01-data-a/supply/new_sources_preliminary.csv'


def inventory(raw):
    normalized = raw.replace(b'\r\n', b'\n')
    if blob_sha(normalized.replace(b'\n', b'\r\n')) != BLOB:
        raise ValueError('inventory differs from pinned 79-row blob')
    rows = list(csv.DictReader(io.StringIO(normalized.decode('utf-8'))))
    keys = [(r['hub_id'], r['subset'], r['dataset']) for r in rows]
    if len(rows) != 79 or len(set(keys)) != 79 or any(r['in_38_or_new'] != 'new' for r in rows):
        raise ValueError('unexpected inventory rows or duplicate identity')
    if sum(r['part'] == 'Indic' for r in rows) != 32:
        raise ValueError('unexpected Indic ownership count')
    return rows


def handoff(output, privacy_evidence=None):
    if output.exists():
        raise ValueError('use a fresh handoff directory')
    rows = inventory(SNAPSHOT.read_bytes())
    historical = {(r['hub_id'], r['subset'], r['dataset']) for r in current_inventory(CURRENT_FILE.read_bytes())}
    with (ROOT / 'results/current/source_coverage.csv').open() as stream:
        coverage = list(csv.DictReader(stream))
    privacy = {}
    if privacy_evidence:
        for path in privacy_evidence.glob('b2-*.json'):
            report = b2.read_json(path)
            privacy.setdefault(report['source_key'], []).append(report)
    queue, eligible = [], []
    for row in rows:
        indic = row['part'] == 'Indic'
        old = (row['hub_id'], row['subset'], row['dataset']) in historical
        stage = ('Data B task 4 classification' if indic else
                 'pretraining candidate; acceptance pending' if old or row['dataset'] == 'PG-19' else
                 'Team 10 SFT/RL candidate; pretraining requires explicit stage decision')
        observed = [r for r in coverage if r['hub_id'] == row['hub_id'] and r['dataset'] == row['dataset']]
        evidence = privacy.get(observed[0]['source_key'], []) if len(observed) == 1 else []
        record = {'dataset': row['dataset'], 'hub_id': row['hub_id'], 'subset': row['subset'],
                  'part': row['part'], 'revision': row['revision'],
                  'inventory_revision': REVISION, 'inventory_blob': BLOB, 'inventory_url': URL,
                  'owner': 'Data B task 4 (#1037)' if indic else 'Data A B2 (#974)',
                  'historical_35': old, 'new_non_indic': not indic and not old,
                  'stage_eligibility': stage,
                  'classification_priority': 'Data B queue' if indic else
                     'existing candidate' if old else 'queued; Tejaskumar prioritized list pending',
                  'licence_claim': row['licence'], 'licence_source_claim': row['licence_source'],
                  'licence_verification': 'inventory claim; pinned terms, attribution and licence-table review pending',
                  'generator': row['generator'],
                  'model_terms': 'generator/model terms require source-specific review',
                  'access': row['access'], 'format': row['format'],
                  'adds_new_supply': row['adds_new_supply'], 'overlaps_with': row['overlaps_with'],
                  'execution_status': observed[0].get('status', 'see historical coverage') if observed else 'not executed by Data A B2',
                  'privacy_replayed_packs': len(evidence),
                  'cleaning_status': 'preserve-f1-v2 cached candidate replay; transfer approval pending' if evidence else
                                     'historical candidate evidence; see coverage' if old else 'not evaluated',
                  'provenance_gate': 'immutable asset identity, original ordinals, stable IDs, attribution, url/source and manifest/part hashes',
                  'downstream_gates': 'stage/source acceptance; licence/model terms; cleaning transfer and two-reader gold/harm; canonical IDs; text_hash=true; exact/MinHash dedup; adopted F2 and leak checks; pack-table/shards; consumer acceptance',
                  'f2_status': 'HOLD; v2 stays pinned while #909/#1017 remain under review',
                  'accepted': False, 'production_ready': False}
        queue.append(record)
        if not indic:
            eligible.append(record)
    if len(eligible) != 47 or sum(r['new_non_indic'] for r in queue) != 12:
        raise ValueError('ownership/addition reconciliation failed')
    output.mkdir(parents=True)
    batch.save_csv(output / 'ownership_queue.csv', queue, list(queue[0]))
    batch.save_csv(output / 'eligible_source_v2_candidates.csv', eligible, list(queue[0]))
    batch.save_json(output / 'summary.json', {
        'inventory_revision': REVISION, 'inventory_blob': BLOB, 'inventory_sha256': b2.sha256(SNAPSHOT),
        'tracked_rows': len(queue), 'data_b_indic_rows': 32, 'data_a_non_indic_rows': len(eligible),
        'historical_rows': 35, 'new_non_indic_rows': 12, 'accepted_sources': 0,
        'stage_eligibility': dict(Counter(r['stage_eligibility'] for r in queue)),
        'indic_per_language_gap_B': 196.3,
        'gap_reference': 'https://github.com/theschoolofai/era-v5-lab/pull/959#issuecomment-7283052472',
        'gap_note': '#1094 replaces interim allocation; supersedes earlier 173.6B finding',
        'privacy_evidence': str(privacy_evidence) if privacy_evidence else None,
        'f2_status': 'HOLD', 'production_ready': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--privacy-evidence', type=Path)
    args = p.parse_args()
    handoff(args.out, args.privacy_evidence)
