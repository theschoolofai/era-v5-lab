"""Map the pinned preliminary #959 inventory to B2 review gates, without approving sources."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

REV = 'e31e5d60e032ac18ba879d1354f37b27837c9c51'
BLOB = '5442f4bf7d602c8c4a0988c82d70d29ce614b954'
SOURCE = f'https://github.com/TEJASKUMAR-REDDY-J/era-v5-lab/blob/{REV}/teams/01-data-a/supply/new_sources_preliminary.csv'
PILOT_HUB = 'open-web-math/open-web-math'
PILOT_REV = '2467608a559a4cf3e23b69c8d4e99fb94eb44e09'


def blob_sha(raw):
    return hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()


def reconcile(raw, expected_blob=BLOB, expected_rows=35):
    if blob_sha(raw) != expected_blob:
        raise ValueError('inventory does not match pinned #959 git blob')
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline=''))
    required = {'part','dataset','hub_id','hub_paths','revision','in_38','licence','licence_source','access','overlaps_with','generator','counted','count_reason','text_source','notes','blocked'}
    if not required <= set(reader.fieldnames or []):
        raise ValueError('inventory missing required fields')
    rows, keys = [], set()
    for r in reader:
        if None in r or any(r[k] is None for k in required) or r['in_38'] != 'new':
            raise ValueError('malformed or non-new inventory row')
        key = (r['hub_id'], r['hub_paths'], r['dataset'])
        if key in keys or not r['hub_id'] or not r['dataset']:
            raise ValueError('duplicate or missing source identity')
        keys.add(key)
        gates = ['source acceptance', 'pinned licence/attribution and schema', 'cleaner/harm and dedup/F2/shards']
        if not r['revision']:
            gates.append('resolve immutable revision')
        if 'gated' in r['access'] or r['blocked']:
            gates.append('access/blocker review')
        if r['overlaps_with'] or r['counted'] == 'no':
            gates.append('incremental supply / overlap review')
        if r['generator'] or 'synthetic' in r['part'].lower():
            gates.append('generator and terms review')
        if 'no parquet' in r['text_source'] or 'ids only' in r['notes'] or 'URL lists only' in r['notes']:
            gates.append('asset format / retrieval adapter')
        status = 'candidate_pending'
        if r['hub_id'] == PILOT_HUB:
            status = 'pilot_converted_revision_reconciliation_pending' if r['revision'] != PILOT_REV else 'pilot_converted_review_pending'
            gates.append('reconcile inventory revision with actual pilot; do not relabel evidence')
        rows.append({'part':r['part'], 'dataset':r['dataset'], 'hub_id':r['hub_id'], 'hub_paths':r['hub_paths'],
                     'inventory_revision':r['revision'], 'inventory_license':r['licence'],
                     'inventory_license_source':r['licence_source'], 'inventory_record_url':SOURCE,
                     'upstream_card_to_verify':f"https://huggingface.co/datasets/{r['hub_id']}/blob/{r['revision'] or 'main'}/README.md",
                     'access':r['access'], 'overlaps_with':r['overlaps_with'], 'generator':r['generator'],
                     'inventory_counted':r['counted'], 'inventory_count_reason':r['count_reason'],
                     'coordination':'G2 + G1' if r['part']=='code-adjacent' else 'G1',
                     'b2_status':status, 'actual_pilot_revision':PILOT_REV if r['hub_id']==PILOT_HUB else '',
                     'gates':'; '.join(gates)})
    if len(rows) != expected_rows:
        raise ValueError('unexpected inventory row count')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    rows = reconcile(args.input.read_bytes())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
    print(json.dumps({'inventory_revision':REV,'git_blob':BLOB,'rows':len(rows),'accepted':0,'pilot_rows':sum(x['b2_status'].startswith('pilot_') for x in rows)}))

if __name__ == '__main__':
    main()
