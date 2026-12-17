"""d3_select.py - select the long documents of COMMITTED shards for the D3 mix (review ROOT-002).

The older selector walked a folder for *.docs.parquet and trusted what it found; two attempts of one part, an orphan, a modified file or a half-written selection all passed. This one
reads only the winning objects of the release catalog (the winning_plan.json that finish_fetch.py makes from the done markers, one winning attempt per part), and for every shard
  - requires the docs table, the idx offsets and the token payload (.bin) to be listed in the plan, each with bytes and sha256;
  - checks size and sha256 of each (a finish_fetch receipt counts as the check; otherwise the file is hashed), so a same-length edit or a missing or extra file is refused;
  - validates the offsets: idx has n+1 entries, starts at 0, never decreases, equals the docs table's n_tokens, and ends exactly at the payload's token count;
  - keeps the shard's identity (object key, part, attempt, three digests) in the manifest, and a row names its shard by number.
Selection is deterministic: shards by key, documents in order; documents shorter than --min-tokens are left out; a document id seen before is skipped and counted; budgets (overall and
per source family, in tokens) stop the selection and the shortfall is recorded. The output is published atomically: selection.jsonl first, selection.manifest.json last. No manifest, no selection.

  d3_select.py select --plan winning_plan.json --root LOCAL --min-tokens N --out DIR [--budget-tokens N] [--family-budget fam=N ...] [--token-bytes 2]
  d3_select.py verify --out DIR --root LOCAL
"""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

SCHEMA = "era-d3-selection/1"
STEM = re.compile(r"^(?P<stem>.+)\.(?P<kind>docs\.parquet|idx\.npy|bin)$")


class SelectionRefused(SystemExit):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _receipt_ok(root, o):
    r = Path(root) / ".fetched" / (hashlib.sha256(o["key"].encode()).hexdigest() + ".json")
    try:
        return json.loads(r.read_text()) == {"key": o["key"], "bytes": o["bytes"], "sha256": o["sha256"]}
    except (OSError, ValueError):
        return False


def verified_path(root, o):
    f = Path(root) / o["key"]
    if not f.is_file():
        raise SelectionRefused(f"{o['key']}: in the release catalog but not in {root}")
    if f.stat().st_size != o["bytes"]:
        raise SelectionRefused(f"{o['key']}: {f.stat().st_size} bytes on disk, {o['bytes']} in the catalog")
    if not _receipt_ok(root, o) and sha256_file(f) != o["sha256"]:
        raise SelectionRefused(f"{o['key']}: sha256 differs from the catalog (the file was changed)")
    return f


def shards_of(plan):
    """{(part, attempt, stem): {kind: object}} for every shard of the catalog; refuses a shard that lacks a member and a stem used twice in one attempt."""
    groups = {}
    for o in plan["objects"]:
        parts = o["key"].split("/")
        if len(parts) < 4 or parts[0] != "out":
            continue
        m = STEM.match(parts[-1])
        if not m:
            continue
        gid = (o["part"], parts[2], "/".join(parts[3:-1] + [m["stem"]]))
        if m["kind"] in groups.setdefault(gid, {}):
            raise SelectionRefused(f"{o['key']}: two catalog objects for the same shard member")
        groups[gid][m["kind"]] = o
    for gid, g in groups.items():
        miss = {"docs.parquet", "idx.npy", "bin"} - set(g)
        if miss:
            raise SelectionRefused(f"shard {'/'.join(gid)}: the catalog lacks {sorted(miss)}")
    return dict(sorted(groups.items()))


def read_shard(root, g, token_bytes):
    """(docs dict of columns, idx array) of one verified shard; raises SelectionRefused when offsets and payload disagree."""
    import numpy as np
    import pyarrow.parquet as pq
    docs_f, idx_f, bin_f = (verified_path(root, g[k]) for k in ("docs.parquet", "idx.npy", "bin"))
    idx = np.load(idx_f, allow_pickle=False)
    t = pq.read_table(docs_f, columns=["doc_id", "n_tokens", "source_family"]).to_pydict()
    n = len(t["doc_id"])
    name = g["docs.parquet"]["key"]
    if idx.ndim != 1 or len(idx) != n + 1:
        raise SelectionRefused(f"{name}: idx has {len(idx)} entries for {n} documents")
    if int(idx[0]) != 0 or bool((np.diff(idx) < 0).any()):
        raise SelectionRefused(f"{name}: idx does not start at 0 or decreases")
    lens = np.diff(idx)
    if [int(x) for x in lens] != [int(x) for x in t["n_tokens"]]:
        raise SelectionRefused(f"{name}: n_tokens of the docs table differs from the idx offsets")
    if int(idx[-1]) * token_bytes != g["bin"]["bytes"]:
        raise SelectionRefused(f"{name}: idx ends at token {int(idx[-1])} but the payload holds {g['bin']['bytes'] // token_bytes} tokens")
    return t, idx


def select(plan_path, root, out_dir, min_tokens, budget_tokens=None, family_budget=None, token_bytes=2):
    plan_bytes = Path(plan_path).read_bytes()
    plan = json.loads(plan_bytes)
    out = Path(out_dir)
    if (out / "selection.manifest.json").exists():
        raise SelectionRefused(f"{out}/selection.manifest.json exists: a published selection is not overwritten")
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "selection.jsonl.tmp"
    family_budget = dict(family_budget or {})
    shards_meta, seen_ids = [], set()
    kept_docs = kept_tokens = dups = short = scanned = 0
    fam_tokens, fam_docs = {}, {}
    with open(tmp, "w", encoding="utf-8") as f:
        for gid, g in shards_of(plan).items():
            t, idx = read_shard(root, g, token_bytes)
            meta = {"part": gid[0], "attempt": gid[1], "stem": gid[2], "docs": {k: g["docs.parquet"][k] for k in ("key", "bytes", "sha256")},
                    "idx": {k: g["idx.npy"][k] for k in ("key", "bytes", "sha256")}, "bin": {k: g["bin"][k] for k in ("key", "bytes", "sha256")}, "documents": len(t["doc_id"])}
            sid = len(shards_meta)
            shards_meta.append(meta)
            for i, doc_id in enumerate(t["doc_id"]):
                scanned += 1
                n = int(idx[i + 1] - idx[i])
                fam = t["source_family"][i]
                if n < min_tokens:
                    continue
                if budget_tokens is not None and kept_tokens + n > budget_tokens:
                    continue
                if fam in family_budget and fam_tokens.get(fam, 0) + n > family_budget[fam]:
                    continue
                if doc_id in seen_ids:
                    dups += 1
                    continue
                seen_ids.add(doc_id)
                f.write(json.dumps({"shard": sid, "doc_id": doc_id, "doc_index": i, "start": int(idx[i]), "end": int(idx[i + 1]), "n_tokens": n, "source_family": fam}, sort_keys=True) + "\n")
                kept_docs, kept_tokens = kept_docs + 1, kept_tokens + n
                fam_tokens[fam], fam_docs[fam] = fam_tokens.get(fam, 0) + n, fam_docs.get(fam, 0) + 1
        f.flush()
        os.fsync(f.fileno())
    sel = out / "selection.jsonl"
    os.replace(tmp, sel)
    manifest = {"schema": SCHEMA, "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(), "params": {"min_tokens": min_tokens, "budget_tokens": budget_tokens,
                "family_budget": family_budget, "token_bytes": token_bytes}, "shards": shards_meta, "selection": {"file": sel.name, "rows": kept_docs, "tokens": kept_tokens,
                "sha256": sha256_file(sel)}, "documents_scanned": scanned, "duplicate_doc_ids_skipped": dups,
                "per_family": {k: {"documents": fam_docs[k], "tokens": fam_tokens[k]} for k in sorted(fam_tokens)},
                "shortfall": {"overall_tokens": (budget_tokens - kept_tokens) if budget_tokens is not None else None,
                              "family_tokens": {k: v - fam_tokens.get(k, 0) for k, v in sorted(family_budget.items())}}}
    manifest["digest"] = hashlib.sha256(json.dumps({k: v for k, v in manifest.items() if k != "digest"}, sort_keys=True).encode()).hexdigest()
    mtmp = out / "selection.manifest.json.tmp"
    mtmp.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(mtmp, out / "selection.manifest.json")      # LAST: only now is there a selection
    return manifest


def verify(out_dir, root):
    """Re-check a published selection: manifest digest, the selection file, every shard's three files, and that every row lies inside its shard."""
    out = Path(out_dir)
    try:
        m = json.loads((out / "selection.manifest.json").read_text())
    except (OSError, ValueError):
        raise SelectionRefused(f"{out}: no selection.manifest.json (no accepted selection)") from None
    if m.get("schema") != SCHEMA or hashlib.sha256(json.dumps({k: v for k, v in m.items() if k != "digest"}, sort_keys=True).encode()).hexdigest() != m.get("digest"):
        raise SelectionRefused("the manifest digest does not match its content")
    sel = out / m["selection"]["file"]
    if not sel.is_file() or sha256_file(sel) != m["selection"]["sha256"]:
        raise SelectionRefused("selection.jsonl does not match the manifest")
    for s in m["shards"]:
        for k in ("docs", "idx", "bin"):
            verified_path(root, s[k])
    rows = 0
    with open(sel, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            s = m["shards"][r["shard"]]
            if not (0 <= r["start"] < r["end"] <= s["bin"]["bytes"] // m["params"]["token_bytes"]) or r["end"] - r["start"] != r["n_tokens"]:
                raise SelectionRefused(f"row {rows}: outside its shard's payload")
            rows += 1
    if rows != m["selection"]["rows"]:
        raise SelectionRefused("row count differs from the manifest")
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--plan", required=True)
    s.add_argument("--root", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--min-tokens", type=int, required=True)
    s.add_argument("--budget-tokens", type=int)
    s.add_argument("--family-budget", action="append", default=[], metavar="FAMILY=TOKENS")
    s.add_argument("--token-bytes", type=int, default=2)
    v = sub.add_parser("verify")
    v.add_argument("--out", required=True)
    v.add_argument("--root", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "verify":
            m = verify(a.out, a.root)
            print(f"ok: {m['selection']['rows']} documents, {m['selection']['tokens']} tokens, {len(m['shards'])} shards")
            return 0
        if a.min_tokens < 1:
            ap.error("--min-tokens must be positive")
        fb = {}
        for x in a.family_budget:
            k, _, n = x.partition("=")
            fb[k] = int(n)
        m = select(a.plan, a.root, a.out, a.min_tokens, a.budget_tokens, fb, a.token_bytes)
        print(json.dumps({k: m[k] for k in ("selection", "per_family", "shortfall", "duplicate_doc_ids_skipped", "documents_scanned")}))
        return 0
    except SelectionRefused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
