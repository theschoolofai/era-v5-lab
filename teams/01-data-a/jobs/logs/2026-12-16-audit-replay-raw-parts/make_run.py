"""Set up the run of this folder's README: a clean job on 8 parts of tokenizer sample v0, and five raw folders to replay
its audit samples from.

    python -I teams/01-data-a/jobs/logs/2026-12-16-audit-replay-raw-parts/make_run.py --parts DIR      (from the repository root)

DIR is any folder that holds the sample's parts, in any layout: each part is found by its size and sha256 in the pinned
manifest (jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json). The parts are those of the
code-python, math-finemath and ind-bn-fw2 packs and the heldout part of en-dclm. Writes, under out/audit-replay/:
    input/<split>/<pack>/<part>     links to the parts, the layout the job reads
    inputs.json, clean.json         the 8 parts' entries of the pinned manifest, and the run of record's clean.json with
                                    this input set and output out/audit-replay/clean
    organized/<pack>/<split>/<part> the same links in the organized layout the clean job also reads
    alone/7c1e.parquet              the en-dclm part alone, under another name, as a streamed part is downloaded
    swapped/                        input/, but heldout/math-finemath/part-00000.parquet links to the train part
    edited/                         input/, but heldout/math-finemath/part-00000.parquet holds the same rows with the
                                    text upper-cased (a file of about 0.8 MB)
Downloads nothing.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

LOGS = Path(__file__).resolve().parent
DATA_A = LOGS.parents[2]
PINNED = DATA_A / 'jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json'
RECORD = DATA_A / 'jobs/2026-12-07-corpus-v1-stream-v14/run_of_record/cfg/clean.json'
PACKS = ('code-python', 'math-finemath', 'ind-bn-fw2')
CONTROL = 'heldout/en-dclm/part-00000.parquet'
CHANGED = 'heldout/math-finemath/part-00000.parquet'
OTHER = 'train/math-finemath/part-00000.parquet'
NAME = 'audit replay: 3 packs with switched-off rules + one en-dclm part'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def link(path, target):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_symlink():
        path.symlink_to(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--parts', type=Path, required=True, help='a folder holding the sample parts, any layout')
    args = parser.parse_args()
    pinned = json.loads(PINNED.read_text(encoding='utf-8'))
    want = [s for s in pinned['shards'] if s['pack_id'] in PACKS or s['path'] == CONTROL]
    files = [p for p in args.parts.rglob('*.parquet') if p.is_file()]
    run = Path('out/audit-replay')
    found = {}
    for shard in want:
        hits = [p for p in files if p.stat().st_size == shard['bytes'] and sha256(p) == shard['sha256']]
        if not hits:
            raise SystemExit(f'not found under --parts: {shard["path"]} (sha256 {shard["sha256"]})')
        found[shard['path']] = hits[0].resolve()
    for part, target in found.items():
        split, pack, name = Path(part).parts
        link(run / 'input' / part, target)
        link(run / 'organized' / pack / split / name, target)
        if part != CHANGED:
            link(run / 'swapped' / part, target)
            link(run / 'edited' / part, target)
    link(run / 'alone' / '7c1e.parquet', found[CONTROL])
    link(run / 'swapped' / CHANGED, found[OTHER])
    table = pq.read_table(found[CHANGED])
    table = table.set_column(table.schema.get_field_index('text'), 'text', pc.utf8_upper(table['text']))
    (run / 'edited' / CHANGED).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, run / 'edited' / CHANGED)
    inputs = {k: v for k, v in pinned.items() if k != 'shards'}
    inputs.update(name=NAME, total_docs=sum(s['rows'] for s in want), shards=want)
    manifest = run / 'inputs.json'
    manifest.write_text(json.dumps(inputs, indent=1))
    config = {k: v for k, v in json.loads(RECORD.read_text(encoding='utf-8')).items() if not k.startswith('_')}
    config.update(input_root=str((run / 'input').resolve()), manifest=str(manifest.resolve()),
                  manifest_sha256=sha256(manifest), expected_parts={'train': 4, 'heldout': 4},
                  output_root=str(run / 'clean'))
    (run / 'clean.json').write_text(json.dumps(config, indent=1))
    print(f'{len(want)} parts, {inputs["total_docs"]} documents; inputs.json sha256 {config["manifest_sha256"]}; '
          f'edited part: {table.num_rows} rows')


if __name__ == '__main__':
    main()
