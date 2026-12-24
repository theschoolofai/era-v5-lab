"""Set up the timed clean job run of this folder's README: 8 parts of tokenizer sample v0, the parts of the 3 packs with
switched-off rules (code-python, math-finemath, ind-bn-fw2) and the heldout part of en-dclm, which has none.

    python -I teams/01-data-a/jobs/logs/2026-12-16-clean-job-disabled-rules/make_run.py --parts DIR      (from the repository root)

DIR is any folder that holds the sample's parts, in any layout: each part is found by its size and sha256 in the pinned
manifest (jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json) and linked into
out/gap4-timing/input/<split>/<pack>/<part>. Writes out/gap4-timing/inputs.json (the 8 parts' entries of the pinned
manifest; sha256 6529f6de8f2ba106...) and out/gap4-timing/clean.json (the run of record's clean.json, with this input set
and output out/gap4-timing/clean). Downloads nothing.
"""
import argparse
import hashlib
import json
from pathlib import Path

LOGS = Path(__file__).resolve().parent
DATA_A = LOGS.parents[2]
PINNED = DATA_A / 'jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json'
RECORD = DATA_A / 'jobs/2026-12-07-corpus-v1-stream-v14/run_of_record/cfg/clean.json'
PACKS = ('code-python', 'math-finemath', 'ind-bn-fw2')
CONTROL = 'heldout/en-dclm/part-00000.parquet'
NAME = 'gap 4 timing: 3 packs with switched-off rules + one en-dclm control part'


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
    want = [s for s in pinned['shards'] if s['pack_id'] in PACKS or s['path'] == CONTROL]
    files = [p for p in args.parts.rglob('*.parquet') if p.is_file()]
    run = Path('out/gap4-timing')
    for shard in want:
        hits = [p for p in files if p.stat().st_size == shard['bytes'] and sha256(p) == shard['sha256']]
        if not hits:
            raise SystemExit(f'not found under --parts: {shard["path"]} (sha256 {shard["sha256"]})')
        link = run / 'input' / shard['path']
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(hits[0].resolve())
    inputs = {k: v for k, v in pinned.items() if k != 'shards'}
    inputs.update(name=NAME, total_docs=sum(s['rows'] for s in want), shards=want)
    manifest = run / 'inputs.json'
    manifest.write_text(json.dumps(inputs, indent=1))
    config = {k: v for k, v in json.loads(RECORD.read_text(encoding='utf-8')).items() if not k.startswith('_')}
    config.update(input_root=str((run / 'input').resolve()), manifest=str(manifest.resolve()),
                  manifest_sha256=sha256(manifest), expected_parts={'train': 4, 'heldout': 4},
                  output_root=str(run / 'clean'))
    (run / 'clean.json').write_text(json.dumps(config, indent=1))
    print(f'{len(want)} parts, {inputs["total_docs"]} documents; inputs.json sha256 {config["manifest_sha256"]}')


if __name__ == '__main__':
    main()
