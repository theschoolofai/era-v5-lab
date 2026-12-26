"""Each mutation breaks one check of heldout_shards.py, one at a time; test_heldout_shards.py must fail on each. The file is put back
afterwards. Run from the repo root: python3 teams/01-data-a/jobs/logs/2026-12-15-heldout-shards/scripts/mutations.py"""
import subprocess
import sys
from pathlib import Path
P = Path("teams/01-data-a/shards/heldout_shards.py")
TEST = "teams/01-data-a/shards/tests/test_heldout_shards.py"
MUTATIONS = {
    "no key-like check": ('problems["secret"] += secrets(texts_list, n_chars).tolist()', 'pass'),
    "no special-id check": ('out["special"] += chosen[np.unique(doc_of(inside, ends))].tolist()', 'pass'),
    "no byte-for-byte compare": ('bad[np.unique(doc_of(np.flatnonzero(decoded != joined), np.cumsum(n_bytes)))] = True', 'pass'),
    "no encoder byte count": ('bad = (got_bytes != n_bytes) | (nfc != n_bytes) | ~flags', 'bad = (got_bytes != n_bytes) | ~flags'),
    "no --rt-check flag": ('bad = (got_bytes != n_bytes) | (nfc != n_bytes) | ~flags', 'bad = (got_bytes != n_bytes) | (nfc != n_bytes)'),
    "a left-out document is dropped, not a stop": ('    if any(problems.values()):\n        fail(stop_message(a.input, problems, ids))', '    pass'),
    "no input sha256 check": ('if input_sha != a.input_sha256:', 'if False:'),
    "no repeated-id check": ('    if len(repeated):', '    if False:'),
    "the EOS left off the ids": ('ids = np.concatenate([d.ids for d in docs])', 'ids = np.concatenate([d.ids[:-1] for d in docs])'),
    "the input row from the encoder's order reversed": ('"input_row": pa.array(np.arange(len(counts), dtype=np.int64))', '"input_row": pa.array(np.arange(len(counts), dtype=np.int64)[::-1].copy())'),
    "no heldout_input_sha256 in the manifest": ('"heldout_input_sha256": ctx["input_sha256"], ', ''),
    "no dictionary_sha256 in the header": ('sw.stamp_tokenizer_sha(bin_path, ctx["dictionary_sha256"])', 'pass'),
    "no capability_lane or language in the manifest": ('"language": a.language, "capability_lane": a.lane, ', ''),
}
orig = P.read_text(encoding="utf-8")
try:
    for name, (old, new) in MUTATIONS.items():
        assert orig.count(old) == 1, name
        P.write_text(orig.replace(old, new), encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "pytest", TEST, "-q", "-p", "no:cacheprovider", "--tb=no"], capture_output=True, text=True)
        last = r.stdout.strip().splitlines()[-1]
        print(f"{'CAUGHT' if r.returncode else 'MISSED'}  {name}: {last}")
finally:
    P.write_text(orig, encoding="utf-8")
