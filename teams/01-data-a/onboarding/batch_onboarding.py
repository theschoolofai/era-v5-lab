"""Prepare all-source candidate metadata and execute bounded conversion/cleaning pilots."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError

import onboarding as b2
from adapters import AdapterError, TransferBudget, remote_rows, render_record
from cleaning_trial import PIN, flags, load_cleaner
from source_catalog import build_catalog
from source_profiles import PROFILE_NOTES, Profile

ROOT = Path(__file__).resolve().parent


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False)
        stream.write('\n')


def save_csv(path, rows, fields):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def prepare(discovery, output):
    if output.exists():
        raise ValueError('prepare output exists; use a fresh directory')
    catalog = build_catalog(discovery)
    output.mkdir(parents=True)
    save_json(output / 'source_catalog.json', catalog)
    complete, metadata, blocked = {}, [], []
    for source in catalog['sources']:
        for pack in source['packs']:
            missing = [k for k in b2.FIELDS if not b2.nonblank(pack['metadata'][k])]
            if not missing:
                complete[pack['pack_id']] = pack['metadata']
            else:
                blocked.append({'source_key': source['source_key'], 'pack_id': pack['pack_id'],
                                'missing_fields': '; '.join(missing)})
            metadata.append({'source_key': source['source_key'], 'dataset': source['dataset'],
                             'pack_id': pack['pack_id'], **pack['metadata'],
                             'profile': pack['profile'], 'metadata_status': pack['metadata_status'],
                             'blockers': '; '.join(pack['blockers'])})
    # Candidate-only overlay; unresolved rows never enter a consumable table.
    table = output / 'pack_table.candidates.json'
    save_json(table, {'_note': 'Complete candidate rows only; not accepted or production approved.', 'packs': complete})
    sys.path.insert(0, str(ROOT.parent / 'shards'))
    import pack_table
    loaded = pack_table.load(table)
    for pack in loaded:
        pack_table.row(pack, loaded)
    cleaner = load_cleaner(ROOT.parent / 'spec_v1_1/clean.py')
    save_json(output / 'cleaning_profiles.json', {
        'cleaner_sha256': PIN, 'production_approved': False,
        'profiles': {name: {'rule_ids': Profile(name, cleaner).rule_ids, 'notes': notes}
                     for name, notes in PROFILE_NOTES.items()}})
    save_csv(output / 'pack_metadata.csv', metadata,
             ['source_key', 'dataset', 'pack_id', *b2.FIELDS, 'profile', 'metadata_status', 'blockers'])
    save_csv(output / 'metadata_blockers.csv', blocked, ['source_key', 'pack_id', 'missing_fields'])
    summary = {'source_rows': len(catalog['sources']), 'candidate_packs': len(metadata),
               'complete_candidate_metadata_rows': len(complete), 'incomplete_metadata_rows': len(blocked),
               'production_ready': False, 'accepted_sources': 0,
               'inventory_revision': catalog['inventory_revision']}
    save_json(output / 'preparation.json', summary)
    return summary


def verify_parts(root, manifest):
    """Verify physical schemas/IDs as well as the existing manifest contract."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    sys.path.insert(0, str(ROOT.parent / 'pipeline'))
    import clean_manifest
    path = root / 'manifest.json'
    expected = dict(Counter(x['split'] for x in manifest['shards']))
    clean_manifest.validate(path, b2.sha256(path), expected)
    ids, docs = set(), []
    for part in manifest['shards']:
        file = root / part['path']
        if not file.resolve().is_relative_to(root.resolve()):
            raise ValueError('part escapes output root')
        if file.stat().st_size != part['bytes'] or b2.sha256(file) != part['sha256']:
            raise ValueError('part hash/size mismatch')
        with pq.ParquetFile(file) as reader:
            if reader.schema_arrow.names != ['doc_id', 'pack_id', 'text', 'lang_label']:
                raise ValueError('unexpected converted schema')
            if any(field.type != pa.string() for field in reader.schema_arrow):
                raise ValueError('converted columns must all have string type')
            rows = reader.read().to_pylist()
        if len(rows) != part['rows']:
            raise ValueError('part row count mismatch')
        for row in rows:
            if (not isinstance(row['doc_id'], str) or not b2.SHA.fullmatch(row['doc_id'])
                    or row['doc_id'] in ids or row['pack_id'] != part['pack_id']
                    or not isinstance(row['text'], str) or not b2.nonblank(row['lang_label'])):
                raise ValueError('duplicate/missing ID or wrong pack')
            ids.add(row['doc_id'])
        docs.extend(rows)
    if len(docs) != manifest['total_docs']:
        raise ValueError('manifest total row mismatch')
    return docs


def execute_pack(source, pack, output, cleaner, limit, asset_budget, shared_budget, reuse_data=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    started = time.perf_counter()
    cached = reuse_data / pack['pack_id'] if reuse_data else None
    if cached and (cached / 'acquisition.json').is_file():
        acquisition = b2.read_json(cached / 'acquisition.json')
        expected = {'hub_id': source['hub_id'], 'revision': source['revision'],
                    'asset_path': pack['asset_path'], 'original_text_mapping': pack['text_mapping']}
        if any(acquisition.get(k) != v for k, v in expected.items()):
            raise AdapterError('cached sample identity/mapping mismatch')
        if b2.sha256(cached / 'sample.parquet') != acquisition['sample_sha256'] or b2.sha256(
                cached / 'upstream_rows.jsonl') != acquisition['upstream_metadata_sha256']:
            raise AdapterError('cached sample hash mismatch')
        with (cached / 'upstream_rows.jsonl').open(encoding='utf-8') as stream:
            rows = [json.loads(line)['record'] for line in stream]
        if len(rows) != acquisition['rows'] or len(rows) != limit:
            raise AdapterError('cached sample row limit differs; use a matching sample or fresh fetch')
        acquisition = dict(acquisition, cache_reused=True,
                           original_remote_bytes_read=acquisition['remote_bytes_read'], remote_bytes_read=0)
    else:
        rows, acquisition = remote_rows(source['hub_id'], source['revision'], pack['asset_path'],
                                        pack['text_mapping']['fields'], limit,
                                        budget=asset_budget, shared_budget=shared_budget)
    if not rows:
        raise AdapterError('upstream sample is empty')
    texts = [render_record(row, pack['text_mapping']) for row in rows]
    output.mkdir(parents=True)
    # Retain original metadata/attribution locally, outside Git. Conversion is
    # projected from this sample; do not call its hash the whole upstream hash.
    provenance = output / 'upstream_rows.jsonl'
    with provenance.open('x', encoding='utf-8') as stream:
        for ordinal, row in enumerate(rows):
            stream.write(json.dumps({'upstream_row_ordinal': ordinal, 'record': row},
                                    ensure_ascii=False, default=str, sort_keys=True) + '\n')
    staged = output / 'sample.parquet'
    pq.write_table(pa.table({'text': texts}), staged, compression='zstd')
    acquisition.update({'hub_id': source['hub_id'], 'revision': source['revision'],
                        'upstream_split': pack['upstream_split'], 'rows': len(rows),
                        'sample_sha256': b2.sha256(staged),
                        'upstream_metadata_sha256': b2.sha256(provenance),
                        'original_text_mapping': pack['text_mapping'],
                        'full_upstream_asset_sha256': None,
                        'identity_note': 'Sample hash is not a whole-asset checksum; IDs remain provisional.'})
    save_json(output / 'acquisition.json', acquisition)
    source_config = {'pack_id': pack['pack_id'], 'source_id': source['hub_id'],
                     'revision': source['revision'], 'upstream_split': 'train',
                     'access': source['access'], 'review_reference': source['inventory_record_url'],
                     'status': 'candidate', 'stage': 'pretraining', 'metadata': pack['metadata'],
                     'text_mapping': {'fields': ['text']},
                     'cleaning': {'status': 'proposed', 'reference_pack': {
                         'math': 'math-megamath', 'english': 'en-dclm', 'code': 'code-python',
                         'science': 'sci-finepdfs', 'code-adjacent': 'cadj-commits'}[pack['metadata']['lane']],
                                  'notes': pack['cleaning_notes']},
                     'acquisition': acquisition,
                     'pilot_asset': {'path': 'sample.parquet', 'sha256': b2.sha256(staged),
                                     'evidence_url': f"https://huggingface.co/datasets/{source['hub_id']}/blob/{source['revision']}/{pack['asset_path']}"}}
    converted = output / 'converted'
    conversion = b2.convert(source_config, staged, b2.sha256(staged), converted,
                            fmt='parquet', split='train', limit=len(rows), part_rows=min(250, len(rows)),
                            pipeline_schema=True, allow_candidate_sample=True)
    docs = verify_parts(converted, b2.read_json(converted / 'manifest.json'))
    profile = Profile(pack['profile'], cleaner)
    retained, diagnostic = profile.run(docs)
    cleaned = output / 'cleaned'
    cleaned.mkdir()
    shards = []
    # Retain the exact first-pass candidate output. Never clean repeatedly to
    # hide non-idempotence. A later production approval is a separate gate.
    for offset in range(0, len(retained), 250):
        batch = retained[offset:offset + 250]
        relative = f"train/{pack['pack_id']}/part-{offset // 250:06d}.parquet"
        path = cleaned / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        schema = pa.schema([(key, pa.string()) for key in ('doc_id', 'pack_id', 'text', 'lang_label')])
        pq.write_table(pa.Table.from_pylist(batch, schema=schema), path, compression='zstd')
        shards.append({'path': relative, 'pack_id': pack['pack_id'], 'split': 'train', 'rows': len(batch),
                       'bytes': path.stat().st_size, 'sha256': b2.sha256(path)})
    manifest = {'shards': shards, 'total_docs': len(retained)}
    save_json(cleaned / 'manifest.json', manifest)
    if retained:
        verify_parts(cleaned, manifest)
    # Validate physical preservation properties already applied during staging.
    staging_alerts = Counter()
    for before, after in zip(texts, docs):
        staging_alerts.update(k for k, hit in flags(before, after['text']).items() if hit)
    elapsed = time.perf_counter() - started
    return {'status': 'executed_candidate', 'input_rows': len(rows), 'retained_rows': len(retained),
            'acquisition': acquisition, 'conversion': conversion,
            'converted_manifest_sha256': b2.sha256(converted / 'manifest.json'),
            'cleaned_manifest_sha256': b2.sha256(cleaned / 'manifest.json'),
            'part_hash_schema_id_validation': 'PASS', 'staging_alerts': dict(staging_alerts),
            'cleaning': diagnostic, 'cleaner_sha256': PIN,
            'elapsed_seconds': elapsed, 'input_rows_per_second': len(rows) / elapsed,
            'timing_scope': 'remote prefix read, staging, conversion, profile, diagnostic second pass and verification',
            'candidate_only': True, 'production_ready': False, 'sample_only': True}


def run(catalog_path, output, evidence, *, limit=64, asset_mib=16, total_mib=256, packs=(), reuse_data=None):
    if output.exists() or evidence.exists():
        raise ValueError('run output/evidence exists; use fresh directories')
    if not (1 <= limit <= 1000 and 1 <= asset_mib <= 64 and 1 <= total_mib <= 1024):
        raise ValueError('sample/transfer limits outside supported bounds')
    catalog = b2.read_json(catalog_path)
    available = {p['pack_id'] for s in catalog['sources'] for p in s['packs']}
    if set(packs) - available:
        raise ValueError('requested pack absent from catalog')
    cleaner = load_cleaner(ROOT.parent / 'spec_v1_1/clean.py')
    shared = TransferBudget(total_mib * 1024 * 1024)
    output.mkdir(parents=True)
    evidence.mkdir(parents=True)
    reports, source_rows = [], []
    for source in catalog['sources']:
        per_source = []
        for pack in source['packs']:
            report = {'source_key': source['source_key'], 'dataset': source['dataset'],
                      'hub_id': source['hub_id'], 'revision': source['revision'],
                      'pack_id': pack['pack_id'], 'subset': pack['subset'],
                      'metadata': pack['metadata'], 'metadata_status': pack['metadata_status'],
                      'profile': pack['profile'], 'production_ready': False}
            if packs and pack['pack_id'] not in packs:
                report.update(status='not_run', blockers=['not selected in this run'])
            elif pack['blockers']:
                report.update(status='blocked', blockers=pack['blockers'])
            else:
                try:
                    report.update(execute_pack(source, pack, output / pack['pack_id'], cleaner,
                                               limit, asset_mib * 1024 * 1024, shared, reuse_data))
                except (HTTPError, AdapterError, b2.OnboardingError) as exc:
                    reason = (f'HTTP {exc.code}; data access failed' if isinstance(exc, HTTPError) else str(exc))
                    report.update(status='blocked', blockers=[reason])
                except Exception as exc:
                    # Arrow/network exceptions can contain signed URLs or text.
                    report.update(status='error', blockers=[f'{type(exc).__name__}; details suppressed'])
            save_json(evidence / f"{pack['pack_id']}.json", report)
            reports.append(report)
            per_source.append(report)
            print(json.dumps({'pack_id': pack['pack_id'], 'status': report['status'],
                              'input_rows': report.get('input_rows', 0),
                              'blockers': report.get('blockers', [])}), flush=True)
        counts = Counter(p['status'] for p in per_source)
        source_rows.append({'source_key': source['source_key'], 'dataset': source['dataset'],
                            'hub_id': source['hub_id'], 'revision': source['revision'],
                            'packs': len(per_source), 'executed_packs': counts['executed_candidate'],
                            'blocked_packs': counts['blocked'], 'error_packs': counts['error'],
                            'not_run_packs': counts['not_run'],
                            'input_rows': sum(p.get('input_rows', 0) for p in per_source),
                            'blockers': '; '.join(sorted({b for p in per_source for b in p.get('blockers', [])})),
                            'status': 'all_packs_executed_candidate' if counts['executed_candidate'] == len(per_source)
                                      else 'partial_or_blocked'})
    save_csv(evidence / 'source_coverage.csv', source_rows, list(source_rows[0]))
    statuses = Counter(p['status'] for p in reports)
    summary = {'inventory_revision': catalog['inventory_revision'], 'catalog_sha256': b2.sha256(catalog_path),
               'source_rows': len(source_rows), 'candidate_packs': len(reports), 'pack_statuses': dict(statuses),
               'fully_executed_source_rows': sum(s['status'] == 'all_packs_executed_candidate' for s in source_rows),
               'sample_rows_per_pack_limit': limit, 'remote_byte_reservations': shared.reserved,
               'remote_total_byte_limit': shared.limit, 'per_asset_byte_limit': asset_mib * 1024 * 1024,
               'input_rows': sum(p.get('input_rows', 0) for p in reports),
               'cleaner_sha256': PIN, 'production_ready': False,
               'completion_note': 'Executed candidate prefixes are not full-source conversion, gold approval or B2 closure.'}
    save_json(evidence / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--discovery', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('run')
    p.add_argument('--catalog', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--evidence', type=Path, required=True)
    p.add_argument('--limit', type=int, default=64)
    p.add_argument('--asset-mib', type=int, default=16)
    p.add_argument('--total-mib', type=int, default=256)
    p.add_argument('--pack', action='append', default=[])
    p.add_argument('--reuse-data', type=Path, help='Reuse matching hash-verified local acquisition samples')
    args = parser.parse_args()
    try:
        result = (prepare(args.discovery, args.out) if args.command == 'prepare' else
                  run(args.catalog, args.out, args.evidence, limit=args.limit,
                      asset_mib=args.asset_mib, total_mib=args.total_mib, packs=args.pack,
                      reuse_data=args.reuse_data))
    except Exception as exc:
        parser.exit(2, f'B2 batch failed: {type(exc).__name__}; details suppressed\n')
    print(json.dumps(result, indent=2))
    if args.command == 'run' and result['pack_statuses'].get('error'):
        parser.exit(1, 'B2 batch wrote evidence with execution errors; inspect source_coverage.csv\n')


if __name__ == '__main__':
    main()
