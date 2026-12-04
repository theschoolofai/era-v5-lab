"""Run cleaner v1.2 and v1.3 on every document of the sample packs and list where they differ. IDs and counts only, no text.

python -I teams/01-data-a/spec_v1_3/scripts/compare_v1_2_v1_3.py --packs <folder with the 38 pack Parquets>
Every difference should be the key rule (DA-E3-005): v1.3 has EXAMPLE_SECRET where v1.2 did not.
"""
import argparse, importlib.util, sys
from pathlib import Path
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--packs', type=Path, required=True)
args = parser.parse_args()
A = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(A / 'harmtest'))
import harm_test as ht
import pyarrow.parquet as pq

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
old = load('clean_v12', A / 'spec_v1_1/clean.py')
new = load('clean_v13', A / 'spec_v1_3/clean.py')
total = same = 0
only_key = other = 0
print(f"{'pack':22} {'docs':>5} {'identical':>9} {'differ':>6} {'key-only':>8} {'other':>5} {'differ in gold':>14}  doc_ids that differ")
for path in sorted(args.packs.glob('*.parquet')):
    pack = path.stem
    names = pq.read_schema(path).names
    cols = [c for c in ('doc_id', 'text', 'url', 'lang_label') if c in names]
    rows = pq.read_table(path, columns=cols).to_pylist()
    gold_file = A / 'gold' / f'{pack}_gold.csv'
    if not gold_file.exists():
        gold_file = A.parent / '02-data-b' / 'gold' / f'{pack}_gold.csv'
    gold = set(ht.read_gold(gold_file)) if gold_file.exists() else set()
    n = d = k = o = g = 0
    ids = []
    for row in rows:
        doc = dict(row, pack_id=pack)
        a, b = old.clean(doc), new.clean(doc)
        n += 1
        if a == b:
            continue
        d += 1
        ids.append(row['doc_id'])
        g += row['doc_id'] in gold
        masked = b[0] != 'drop' and 'EXAMPLE_SECRET' in b[1] and 'EXAMPLE_SECRET' not in (a[1] if a[0] != 'drop' else '')
        if masked: k += 1
        else: o += 1
    total += n; same += n - d; only_key += k; other += o
    print(f"{pack:22} {n:5} {n - d:9} {d:6} {k:8} {o:5} {g:14}  {', '.join(ids)}")
print(f"{'all':22} {total:5} {same:9} {total - same:6} {only_key:8} {other:5}")
