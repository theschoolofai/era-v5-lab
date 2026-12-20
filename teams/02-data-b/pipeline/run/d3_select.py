"""d3_select.py - select the long documents of COMMITTED shards for the D3 mix (review ROOT-002).

The older selector walked a folder for *.docs.parquet and trusted what it found; two attempts of one part, an orphan, a modified file or a half-written selection all passed. This one
reads only the winning objects of the release catalog (the winning_plan.json that finish_fetch.py makes from the done markers, one winning attempt per part), and for every shard
  - requires the docs table, the idx offsets and the token payload (.bin) to be listed in the plan, each with bytes and sha256;
  - checks size and sha256 of each (a finish_fetch receipt counts as the check; otherwise the file is hashed), so a same-length edit or a missing or extra file is refused;
  - validates the offsets: idx has n+1 entries, starts at 0, never decreases, equals the docs table's n_tokens, and ends exactly at the payload's token count;
  - keeps the shard's identity (object key, part, attempt, three digests) in the manifest, and a row names its shard by number.
Selection is deterministic: shards by key, documents in order; documents shorter than --min-tokens are left out; a document id seen before is skipped and counted; budgets (overall and
per source family, in tokens) stop the selection and the shortfall is recorded. The output is published atomically: selection.jsonl first, selection.manifest.json last. No manifest, no selection.

The shard is the NATIVE one (shard_writer.py, format brahmic_u32_v2+doc_index): a 1024-byte header (256 little-endian int32: magic 20261025, version 2, token count, the dictionary
sha256 in slots 3-10), then uint32 ids. file size = 1024 + 4 * count; idx[0] = 0, idx[-1] = count, every document has at least one token and ends with the EOS id; the shard's own
<stem>.json says split, dictionary, counts and digests and must agree with the catalog and the files. Only split train is eligible. Rows hold TOKEN offsets: a raw reader seeks to
1024 + 4 * start, a reader on the native memmap (which skips the header) indexes tokens[start:end] and must not add the header again.

  d3_select.py select --plan winning_plan.json [--plan more.json ...] --root LOCAL --dictionary-sha256 D --min-tokens N --out DIR [--budget-tokens N] [--family-budget fam=N ...] [--require-family-allowlist]
                      [--fetch] [--shortfall-disposition TEXT]
  d3_select.py verify --out DIR --root LOCAL [--fetch]
--fetch: an object that is not under --root is fetched from the plan's own `store` (verified by size and sha256 as finish_fetch does), so the selection can be made, and re-opened, after the finish scratch is gone.
"""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SCHEMA = "era-d3-selection/2"
HEADER_BYTES, TOKEN_BYTES, MAGIC, VERSION = 1024, 4, 20261025, 2        # the native shard format (dataio.loader and shard_writer.py hold the same numbers; a test pins them)
SHARD_FORMAT, SHARD_DTYPE, ELIGIBLE_SPLIT = "brahmic_u32_v2+doc_index", "uint32", "train"
STEM = re.compile(r"^(?P<stem>.+)\.(?P<kind>docs\.parquet|idx\.npy|bin)$")
KINDS = ("docs.parquet", "idx.npy", "bin", "json")


class SelectionRefused(SystemExit):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def verified_path(root, o, store=None):
    """The local file of a catalog object, checked by size AND sha256 EVERY time (a receipt or a size match is not evidence that the bytes are unchanged). A bad cached copy is removed so
    that it is fetched again, not kept as a permanent failure. With `store`, a missing or bad object is fetched from it (finish_fetch.fetch_one verifies the fetch)."""
    f = Path(root) / o["key"]
    if store is not None and not (f.is_file() and f.stat().st_size == o["bytes"] and sha256_file(f) == o["sha256"]):
        f.unlink(missing_ok=True)
        import finish_fetch
        _, how = finish_fetch.fetch_one(store, root, o)
        if how.split(":")[0] in ("error", "mismatch"):
            raise SelectionRefused(f"{o['key']}: cannot fetch the winning object: {how}")
    if not f.is_file():
        raise SelectionRefused(f"{o['key']}: in the release catalog but not in {root}")
    if f.stat().st_size != o["bytes"]:
        raise SelectionRefused(f"{o['key']}: {f.stat().st_size} bytes on disk, {o['bytes']} in the catalog")
    if sha256_file(f) != o["sha256"]:
        f.unlink(missing_ok=True)
        raise SelectionRefused(f"{o['key']}: sha256 differs from the catalog (the file was changed; the bad copy was removed)")
    return f


def shards_of(plan):
    """{(part, attempt, stem): {kind: object}} for every shard of the catalog; refuses a shard that lacks a member (docs table, idx, payload, shard manifest) and a stem used twice in one attempt."""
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
    for o in plan["objects"]:   # the shard's own manifest <stem>.json (quality reports and the cleaning record have other names and are not shard members)
        parts = o["key"].split("/")
        if len(parts) >= 4 and parts[0] == "out" and parts[-1].endswith(".json"):
            gid = (o["part"], parts[2], "/".join(parts[3:-1] + [parts[-1][:-5]]))
            if gid in groups:
                groups[gid]["json"] = o
    for gid, g in groups.items():
        miss = set(KINDS) - set(g)
        if miss:
            raise SelectionRefused(f"shard {'/'.join(gid)}: the catalog lacks {sorted(miss)}")
    return dict(sorted(groups.items()))


def read_shard(root, g, dictionary_sha256, store=None):
    """(docs dict of columns, idx array, shard manifest dict) of one verified NATIVE shard. Refuses anything that is not a train shard of this dictionary whose header, size, offsets,
    docs table, shard manifest and EOS positions agree."""
    import numpy as np
    import pyarrow.parquet as pq
    docs_f, idx_f, bin_f, js_f = (verified_path(root, g[k], store) for k in KINDS)
    name = g["bin"]["key"]
    sm = json.loads(js_f.read_text(encoding="utf-8"))
    if sm.get("format") != SHARD_FORMAT or sm.get("token_dtype") != SHARD_DTYPE:
        raise SelectionRefused(f"{name}: format {sm.get('format')!r} / dtype {sm.get('token_dtype')!r} is not {SHARD_FORMAT} / {SHARD_DTYPE}")
    if sm.get("split") != ELIGIBLE_SPLIT:
        raise SelectionRefused(f"{name}: split {sm.get('split')!r}: only {ELIGIBLE_SPLIT} shards may enter D3")
    if sm.get("dictionary_sha256") != dictionary_sha256:
        raise SelectionRefused(f"{name}: the shard manifest names dictionary {str(sm.get('dictionary_sha256'))[:12]}, not the pinned {dictionary_sha256[:12]}")
    for k, obj, field in (("bin", g["bin"], "payload_sha256"), ("idx", g["idx.npy"], "index_sha256")):
        if sm.get(field) != obj["sha256"]:
            raise SelectionRefused(f"{name}: the shard manifest's {field} is not the catalog's {k} object")
    if sm.get("payload_bytes") != g["bin"]["bytes"]:
        raise SelectionRefused(f"{name}: payload_bytes in the shard manifest is not the catalog's size")
    header = np.fromfile(bin_f, dtype="<i4", count=HEADER_BYTES // 4)
    if len(header) != HEADER_BYTES // 4 or int(header[0]) != MAGIC or int(header[1]) != VERSION or int(header[2]) <= 0:
        raise SelectionRefused(f"{name}: not a native shard (magic {int(header[0]) if len(header) else None}, version {int(header[1]) if len(header) > 1 else None})")
    count = int(header[2])
    if g["bin"]["bytes"] != HEADER_BYTES + TOKEN_BYTES * count:
        raise SelectionRefused(f"{name}: {g['bin']['bytes']} bytes, but the header's {count} tokens need {HEADER_BYTES + TOKEN_BYTES * count}")
    slots = header[3:11]
    if not slots.any() or slots.tobytes().hex() != dictionary_sha256:
        raise SelectionRefused(f"{name}: the header does not name the pinned dictionary")
    if sm.get("token_count") != count:
        raise SelectionRefused(f"{name}: the shard manifest says {sm.get('token_count')} tokens, the header {count}")
    idx = np.load(idx_f, allow_pickle=False)
    t = pq.read_table(docs_f, columns=["doc_id", "n_tokens", "source_family"]).to_pydict()
    n = len(t["doc_id"])
    if idx.ndim != 1 or len(idx) != n + 1 or sm.get("doc_count") != n:
        raise SelectionRefused(f"{name}: idx has {len(idx)} entries for {n} documents (shard manifest: {sm.get('doc_count')})")
    if int(idx[0]) != 0 or int(idx[-1]) != count:
        raise SelectionRefused(f"{name}: idx runs from {int(idx[0])} to {int(idx[-1])}, the header has {count} tokens")
    lens = np.diff(idx)
    if bool((lens < 1).any()):
        raise SelectionRefused(f"{name}: a document with no tokens, or idx decreases")
    if [int(x) for x in lens] != [int(x) for x in t["n_tokens"]]:
        raise SelectionRefused(f"{name}: n_tokens of the docs table differs from the idx offsets")
    if len(set(t["doc_id"])) != n:
        raise SelectionRefused(f"{name}: a document id repeats inside the shard")
    tokens = np.memmap(bin_f, dtype="<u4", mode="r", offset=HEADER_BYTES, shape=(count,))   # the memmap skips the header: indexes are TOKEN offsets
    if not bool((tokens[idx[1:] - 1] == sm.get("eos_token_id")).all()):
        raise SelectionRefused(f"{name}: a document does not end with the EOS id {sm.get('eos_token_id')}")
    del tokens
    return t, idx, sm


def _open_store(plan):
    import stream_v1
    return stream_v1.open_store(plan["store"])


def select(plan_path, root, out_dir, min_tokens, budget_tokens=None, family_budget=None, dictionary_sha256=None, fetch=False, shortfall_disposition=None, require_family_allowlist=False):
    paths = [plan_path] if isinstance(plan_path, (str, Path)) else list(plan_path)
    if not (dictionary_sha256 and re.fullmatch(r"[0-9a-f]{64}", dictionary_sha256)):
        raise SelectionRefused("a selection needs the pinned dictionary sha256 (64 hex)")
    plan_bytes = b"".join(Path(p).read_bytes() for p in paths)
    plans = [json.loads(Path(p).read_bytes()) for p in paths]
    out = Path(out_dir)
    if (out / "selection.manifest.json").exists():
        raise SelectionRefused(f"{out}/selection.manifest.json exists: a published selection is not overwritten")
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "selection.jsonl.tmp"
    family_budget = dict(family_budget or {})
    if require_family_allowlist and not family_budget:
        raise SelectionRefused("--require-family-allowlist needs a family budget: it names the allowed families")
    shards_meta, seen_ids = [], set()
    kept_docs = kept_tokens = dups = short = scanned = 0
    fam_tokens, fam_docs = {}, {}
    with open(tmp, "w", encoding="utf-8") as f:
        all_shards = []
        for pl in plans:
            st = _open_store(pl) if fetch else None
            all_shards += [(gid, g, st, pl.get("store")) for gid, g in shards_of(pl).items()]
        keys = [gid for gid, _, _, _ in all_shards]
        if len(set(keys)) != len(keys):
            raise SelectionRefused("two plans list the same shard")
        for gid, g, st, store_uri in sorted(all_shards, key=lambda x: x[0]):
            t, idx, sm = read_shard(root, g, dictionary_sha256, st)
            meta = {"part": gid[0], "attempt": gid[1], "stem": gid[2], "docs": {k: g["docs.parquet"][k] for k in ("key", "bytes", "sha256")},
                    "idx": {k: g["idx.npy"][k] for k in ("key", "bytes", "sha256")}, "bin": {k: g["bin"][k] for k in ("key", "bytes", "sha256")},
                    "json": {k: g["json"][k] for k in ("key", "bytes", "sha256")}, "documents": len(t["doc_id"]), "tokens": int(idx[-1]), "eos_token_id": sm["eos_token_id"],
                    "store": store_uri}
            sid = len(shards_meta)
            shards_meta.append(meta)
            for i, doc_id in enumerate(t["doc_id"]):
                scanned += 1
                n = int(idx[i + 1] - idx[i])
                fam = t["source_family"][i]
                if require_family_allowlist and fam not in family_budget:     # a family with no cap would escape its limit: an unmapped or null family refuses the selection
                    raise SelectionRefused(f"document {doc_id!r} has source family {fam!r}, which is not in the family budget (allowed: {sorted(family_budget)})")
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
    if kept_tokens <= 0:
        tmp.unlink(missing_ok=True)
        raise SelectionRefused("the selection holds no tokens: an empty selection is never complete")
    sel = out / "selection.jsonl"
    os.replace(tmp, sel)
    manifest = {"schema": SCHEMA, "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(), "params": {"min_tokens": min_tokens, "budget_tokens": budget_tokens,
                "family_budget": family_budget, "require_family_allowlist": bool(require_family_allowlist), "dictionary_sha256": dictionary_sha256, "header_bytes": HEADER_BYTES, "token_bytes": TOKEN_BYTES, "offsets": "tokens", "split": ELIGIBLE_SPLIT}, "shards": shards_meta, "selection": {"file": sel.name, "rows": kept_docs, "tokens": kept_tokens,
                "sha256": sha256_file(sel)}, "documents_scanned": scanned, "duplicate_doc_ids_skipped": dups,
                "per_family": {k: {"documents": fam_docs[k], "tokens": fam_tokens[k]} for k in sorted(fam_tokens)},
                "shortfall": {"overall_tokens": max(0, budget_tokens - kept_tokens) if budget_tokens is not None else None,
                              "family_tokens": {k: max(0, v - fam_tokens.get(k, 0)) for k, v in sorted(family_budget.items())},
                              "family_excess": {k: max(0, fam_tokens.get(k, 0) - v) for k, v in sorted(family_budget.items())}}}
    sf = manifest["shortfall"]
    # review 92ed8006: the NET shortfall (total target minus total delivered, floored at zero) and each family's deficit or excess are DIFFERENT facts about the same tokens. They are reported and
    # resolved separately and never summed: 20B missing from family A of 150B is a 20B net shortfall AND a 20B family-A deficit, not 40B; 100/50 targets delivered as 80/70 is no net shortfall and still a composition error.
    owed = {"net": sf["overall_tokens"] or 0, "family": {k: v for k, v in sf["family_tokens"].items() if v > 0}, "family_excess": {k: v for k, v in sf["family_excess"].items() if v > 0}}
    short = bool(owed["net"] or owed["family"] or owed["family_excess"])
    if shortfall_disposition is not None and not (isinstance(shortfall_disposition, dict) and all(shortfall_disposition.get(k) not in (None, "") for k in ("decision_id", "reason", "destination")) and isinstance(shortfall_disposition.get("covers"), dict)):
        raise SelectionRefused("a shortfall disposition is a recorded decision: decision_id, reason, destination and covers ({net, family, family_excess} quantities)")
    if short and shortfall_disposition:
        got = {"net": shortfall_disposition["covers"].get("net", 0), "family": shortfall_disposition["covers"].get("family", {}), "family_excess": shortfall_disposition["covers"].get("family_excess", {})}
        if got != owed:
            raise SelectionRefused(f"the disposition covers {got}, the selection owes {owed}: each component is resolved on its own")
    manifest["complete"] = (not short) or bool(shortfall_disposition)      # a declared shortfall is not complete until somebody has said what happens to it
    manifest["shortfall"]["disposition"] = shortfall_disposition
    manifest["digest"] = hashlib.sha256(json.dumps({k: v for k, v in manifest.items() if k != "digest"}, sort_keys=True).encode()).hexdigest()
    mtmp = out / "selection.manifest.json.tmp"
    mtmp.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(mtmp, out / "selection.manifest.json")      # LAST: only now is there a selection
    return manifest


def verify(out_dir, root, fetch=False):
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
    if not m.get("complete"):
        raise SelectionRefused("the selection has an undisposed shortfall: it is not complete")
    dsha = m["params"]["dictionary_sha256"]
    for s in m["shards"]:
        g = {"docs.parquet": s["docs"], "idx.npy": s["idx"], "bin": s["bin"], "json": s["json"]}
        st = None
        if fetch:
            import stream_v1
            st = stream_v1.open_store(s["store"])
        _, idx, _ = read_shard(root, g, dsha, st)       # the whole native check again, on the permanent references
        if int(idx[-1]) != s["tokens"]:
            raise SelectionRefused(f"{s['bin']['key']}: token count differs from the manifest")
    # Data A review: a row must be a WHOLE real document of its shard (doc id, start and end from the shard's own docs table and idx), at least min_tokens long, unique, and the sums must be the claimed ones
    rows, total, cur, docs, idx, seen_ids, fam_seen = 0, 0, None, None, None, set(), {}
    min_tokens = m["params"].get("min_tokens") or 1
    with open(sel, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            si = r.get("shard")
            if not isinstance(si, int) or isinstance(si, bool) or not (0 <= si < len(m["shards"])):
                raise SelectionRefused(f"row {rows}: shard index {si!r} is not a shard of the selection")
            s = m["shards"][si]
            if not (0 <= r["start"] < r["end"] <= s["tokens"]) or r["end"] - r["start"] != r["n_tokens"]:
                raise SelectionRefused(f"row {rows}: outside its shard's payload")
            if si != cur:
                g = {"docs.parquet": s["docs"], "idx.npy": s["idx"], "bin": s["bin"], "json": s["json"]}
                st = None
                if fetch:
                    import stream_v1
                    st = stream_v1.open_store(s["store"])
                docs, idx, _ = read_shard(root, g, dsha, st)
                cur = si
            i = r.get("doc_index")
            if not isinstance(i, int) or isinstance(i, bool) or not (0 <= i < len(docs["doc_id"])):
                raise SelectionRefused(f"row {rows}: document index {i!r} is not a document of shard {si}")
            if docs["doc_id"][i] != r["doc_id"] or int(idx[i]) != r["start"] or int(idx[i + 1]) != r["end"]:
                raise SelectionRefused(f"row {rows}: is not the whole document {docs['doc_id'][i]!r} of its shard (doc id, start and end must be the shard's own)")
            if r["n_tokens"] < min_tokens:
                raise SelectionRefused(f"row {rows}: {r['n_tokens']} tokens, below min_tokens {min_tokens}")
            if r["doc_id"] in seen_ids:
                raise SelectionRefused(f"row {rows}: document {r['doc_id']!r} is selected twice")
            seen_ids.add(r["doc_id"])
            fam = r.get("source_family")
            if fam != docs["source_family"][i]:
                raise SelectionRefused(f"row {rows}: source family {fam!r} is not the shard's {docs['source_family'][i]!r}")
            f_ = fam_seen.setdefault(fam, {"documents": 0, "tokens": 0})
            f_["documents"] += 1
            f_["tokens"] += r["n_tokens"]
            total += r["n_tokens"]
            rows += 1
    if rows != m["selection"]["rows"]:
        raise SelectionRefused("row count differs from the manifest")
    if total != m["selection"].get("tokens"):
        raise SelectionRefused(f"the rows hold {total} tokens, the manifest says {m['selection'].get('tokens')}")
    if fam_seen != m.get("per_family"):
        raise SelectionRefused("per_family in the manifest is not what the rows hold (documents and tokens per source family are recomputed from the rows)")
    if m["params"].get("require_family_allowlist"):
        outside = sorted(str(k) for k in fam_seen if k not in (m["params"].get("family_budget") or {}))
        if outside:
            raise SelectionRefused(f"the manifest requires the family allowlist, and the rows hold families outside it: {outside}")
    bt = m["params"].get("budget_tokens")
    if bt is not None and total > bt:
        raise SelectionRefused(f"the rows hold {total} tokens, over the budget {bt}")
    # Data A review: the shortfall figures, the family budgets and the disposition are recomputed from the rows, not read back from the manifest
    fb = m["params"].get("family_budget") or {}
    want_sf = {"overall_tokens": max(0, bt - total) if bt is not None else None,
               "family_tokens": {k: max(0, v - fam_seen.get(k, {}).get("tokens", 0)) for k, v in sorted(fb.items())},
               "family_excess": {k: max(0, fam_seen.get(k, {}).get("tokens", 0) - v) for k, v in sorted(fb.items())}}
    got_sf = m.get("shortfall") or {}
    for k, v in want_sf.items():
        if got_sf.get(k) != v:
            raise SelectionRefused(f"shortfall {k} in the manifest is {got_sf.get(k)!r}, the rows give {v!r}")
    owed = {"net": want_sf["overall_tokens"] or 0, "family": {k: v for k, v in want_sf["family_tokens"].items() if v > 0}, "family_excess": {k: v for k, v in want_sf["family_excess"].items() if v > 0}}
    disp = got_sf.get("disposition")
    if owed["net"] or owed["family"] or owed["family_excess"]:
        if not (isinstance(disp, dict) and all(disp.get(x) not in (None, "") for x in ("decision_id", "reason", "destination")) and isinstance(disp.get("covers"), dict)):
            raise SelectionRefused(f"the selection owes {owed} and has no recorded disposition (decision_id, reason, destination, covers)")
        cov = {"net": disp["covers"].get("net", 0), "family": disp["covers"].get("family", {}), "family_excess": disp["covers"].get("family_excess", {})}
        if cov != owed:
            raise SelectionRefused(f"the disposition covers {cov}, the selection owes {owed}: each component is resolved on its own")
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--plan", required=True, action="append")
    s.add_argument("--dictionary-sha256", required=True)
    s.add_argument("--fetch", action="store_true")
    s.add_argument("--shortfall-disposition", help="a JSON file: decision_id, reason, destination, covers {net, family, family_excess}")
    s.add_argument("--root", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--min-tokens", type=int, required=True)
    s.add_argument("--budget-tokens", type=int)
    s.add_argument("--family-budget", action="append", default=[], metavar="FAMILY=TOKENS")
    s.add_argument("--require-family-allowlist", action="store_true", help="refuse a document whose source family is not a --family-budget key (production: always)")
    v = sub.add_parser("verify")
    v.add_argument("--out", required=True)
    v.add_argument("--root", required=True)
    v.add_argument("--fetch", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "verify":
            m = verify(a.out, a.root, a.fetch)
            print(f"ok: {m['selection']['rows']} documents, {m['selection']['tokens']} tokens, {len(m['shards'])} shards")
            return 0
        if a.min_tokens < 1:
            ap.error("--min-tokens must be positive")
        fb = {}
        for x in a.family_budget:
            k, _, n = x.partition("=")
            fb[k] = int(n)
        m = select(a.plan, a.root, a.out, a.min_tokens, a.budget_tokens, fb, a.dictionary_sha256, a.fetch, json.loads(Path(a.shortfall_disposition).read_text()) if a.shortfall_disposition else None, a.require_family_allowlist)
        print(json.dumps({k: m[k] for k in ("selection", "per_family", "shortfall", "duplicate_doc_ids_skipped", "documents_scanned")}))
        return 0
    except SelectionRefused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
