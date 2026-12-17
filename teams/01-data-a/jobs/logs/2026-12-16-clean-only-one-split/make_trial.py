"""Set up the trial runs of this folder's README: run_pipeline.py on sample v0 parts with stages.clean.only, to dedup, as the
local trial's scenario 3a (pipeline/local_trial/configs/3a-steps-to-dedup.json) but with the parts of one split only.

    python3 -I teams/01-data-a/jobs/logs/2026-12-16-clean-only-one-split/make_trial.py --parts DIR      (from the repository root)

DIR is any folder that holds the sample's parts, in any layout: each needed part is found by its size and sha256 in the pinned
manifest (jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json) and linked into
inputs/gap14/<split>/<pack>/<part>, with the manifest as inputs/gap14/sample_manifest.json. Writes four run configs to
out/gap14/: train-only.json, heldout-only.json, both.json (the local trial's six parts) and plan-typo.json (the five held-out
parts and one part the manifest does not hold, for --plan). Downloads nothing.
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

DATA_A = Path(__file__).resolve().parents[3]
REPO = DATA_A.parents[1]
PINNED = DATA_A / 'jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json'
TRIAL = DATA_A / 'pipeline/local_trial/configs/3a-steps-to-dedup.json'
TRAIN = ['train/code-rust/part-00001.parquet', 'train/ind-ta-fw2/part-00000.parquet']
HELDOUT = ['heldout/code-go/part-00000.parquet', 'heldout/code-rust/part-00000.parquet', 'heldout/en-dclm/part-00000.parquet',
           'heldout/ind-hi-sangraha-v/part-00000.parquet', 'heldout/ind-ta-fw2/part-00000.parquet']
RUNS = {'train-only': TRAIN, 'heldout-only': HELDOUT, 'both': json.loads(TRIAL.read_text(encoding='utf-8'))['stages']['clean']['only'],
        'plan-typo': HELDOUT + ['train/code-rust/part-00009.parquet']}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--parts', type=Path, required=True, help='a folder holding the sample parts, any layout')
    args = parser.parse_args()
    pinned = json.loads(PINNED.read_text(encoding='utf-8'))
    want = {s['path']: s for s in pinned['shards'] if s['path'] in set(TRAIN + HELDOUT + RUNS['both'])}
    by_size = {}
    for p in args.parts.rglob('*.parquet'):
        if p.is_file():
            by_size.setdefault(p.stat().st_size, []).append(p)
    inputs = REPO / 'inputs/gap14'
    for path, s in sorted(want.items()):
        found = [p for p in by_size.get(s['bytes'], []) if sha256(p) == s['sha256']]
        if not found:
            raise SystemExit(f'no file in {args.parts} has the size and sha256 of {path}')
        dest = inputs / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        os.symlink(found[0].resolve(), dest)
    shutil.copyfile(PINNED, inputs / 'sample_manifest.json')
    trial = json.loads(TRIAL.read_text(encoding='utf-8'))
    (REPO / 'out/gap14').mkdir(parents=True, exist_ok=True)
    for name, only in RUNS.items():
        cfg = {'_comment': f'gap 14 trial: {name}', 'run_id': f'gap14-{name}', 'out': 'out/pipeline', 'to': 'dedup',
               'stages': {'clean': {**trial['stages']['clean'], 'input': 'inputs/gap14', 'only': only},
                          'overlap': trial['stages']['overlap'], 'dedup': trial['stages']['dedup']}}
        (REPO / f'out/gap14/{name}.json').write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf-8')
    print(f'{len(want)} parts linked into inputs/gap14; configs: ' + ', '.join(f'out/gap14/{n}.json' for n in RUNS))


if __name__ == '__main__':
    main()
