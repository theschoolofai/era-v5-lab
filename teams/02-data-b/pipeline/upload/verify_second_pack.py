"""Step 4 of run_second_pack.sh: verify the COMMITTED object set of the store and write RESULT.json (V5-LD-003).

    python3 verify_second_pack.py STORE OUT_BASE RUN_ID PACK COMMIT NPARTS    (run from the repository root)
Env VERIFY_CHECKER: the shard checker script (default teams/02-data-b/pipeline/check_shard_v1.py; a test seam).
"""
import hashlib, json, os, subprocess, sys, tempfile
store, base, run_id, pack, commit, nparts = sys.argv[1:6] + [int(sys.argv[6])]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()
PINNED_CLEANER = json.load(open("teams/02-data-b/pipeline/pins_v1.json"))["pins"]["cleaner_sha256"]
problems, files, checks = [], [], []
done = sorted(f for f in os.listdir(os.path.join(store, "done")) if f.endswith(".json")) if os.path.isdir(os.path.join(store, "done")) else []
if len(done) != nparts:
    problems.append(f"{len(done)} done markers for {nparts} parts")
# V5-LD-003: the files are the COMMITTED object set (the keys the done markers list), not everything under the store: an orphan attempt that no marker
# refers to is not verified, counted or hashed. Each listed object is read once to check its size and sha256 against the marker.
sys.path.insert(0, "teams/01-data-a/pipeline")
import store_layout
committed = store_layout.committed_objects(store)      # [(part, key, bytes, sha256)]
shard_dirs = set()
for part, key, nbytes, want in committed:
    p = os.path.join(store, key)
    rel = os.path.relpath(p, base)
    try:
        size = os.path.getsize(p)
    except OSError:
        problems.append(f"{part}: {key} is listed by the done marker and is not in the store")
        continue
    got = sha(p)
    if size != nbytes or got != want:
        problems.append(f"{part}: {key} differs from the done marker (bytes {size} vs {nbytes}, sha256 {got[:12]} vs {str(want)[:12]})")
    files.append({"path": rel, "bytes": size, "sha256": got})
    if key.endswith(".idx.npy"):
        shard_dirs.add(os.path.dirname(p))
n_shards = 0
for d in sorted(shard_dirs):
    # check_shard_v1 wants ONE manifest in its --in: each committed shard's three files get a folder of links (no payload is copied; the immutable files are read in place)
    for n in sorted(os.listdir(d)):
        if not n.endswith(".idx.npy"):
            continue
        sid = n[: -len(".idx.npy")]
        with tempfile.TemporaryDirectory(dir=base) as inp, tempfile.TemporaryDirectory(dir=base) as out:
            for ext in (".json", ".bin", ".idx.npy"):
                os.symlink(os.path.abspath(os.path.join(d, sid + ext)), os.path.join(inp, sid + ext))
            r = subprocess.run([sys.executable, "-I", os.environ.get("VERIFY_CHECKER", "teams/02-data-b/pipeline/check_shard_v1.py"), "--in", inp, "--out", out], capture_output=True, text=True)
            if r.returncode:
                problems.append(f"check_shard_v1 {sid}: {(r.stdout + r.stderr)[-300:]}")
            else:
                checks.append(json.load(open(os.path.join(out, sid + ".check.json"))))
        n_shards += 1
markers = {}
for f in done:
    m = json.load(open(os.path.join(store, "done", f)))
    markers[f] = {k: m.get(k) for k in ("pins", "counts", "script_commit", "at") if k in m}
    pins = m.get("pins", {})
    for k in ("cleaner_sha256", "dictionary_sha256", "encoder_sha256", "tokenizer_sha256"):
        if not pins.get(k):
            problems.append(f"{f}: no {k} in the done marker")
    if pins.get("cleaner_sha256") != PINNED_CLEANER:
        problems.append(f"{f}: the cleaner in the done marker is not the pinned v1.5 cleaner {PINNED_CLEANER[:8]}")
if n_shards == 0:
    problems.append("no shard written")
res = {"run_id": run_id, "pack": pack, "script_commit": commit, "parts": nparts, "done_markers": len(done), "shards": n_shards,
       "problems": problems, "shard_checks": checks, "done_markers_summary": markers, "files": files}
json.dump(res, open(os.path.join(base, "RESULT.json"), "w"), indent=1, sort_keys=True)
print(f"verify: {n_shards} shard(s), {len(files)} file(s), problems: {problems or 'none'}")
sys.exit(1 if problems else 0)
