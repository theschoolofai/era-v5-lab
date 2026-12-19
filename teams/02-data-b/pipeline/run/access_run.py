"""access_run.py - the access PHASE: run the access plan under THIS node's own principal before any pack is leased (review 92ed8006 4.2).

  access_run.py --manifest M --controls DIR --supply DIR --region east --store s3://bucket/prefix --run RUN --out access_receipt.json [--expect-role era-v5-data-worker]

For every row of the plan (access_matrix.build) that belongs to this region and to the role this node holds it:
  * reads ONE range (bytes 0-0) of a representative selected file with the Hub credential of this node, through the downloader's own header rule (the token reaches huggingface.co only);
  * requires status 206 and a Content-Range that starts at 0 and carries a total; a plain 200 is RANGE_UNSUPPORTED (the file is only readable whole: not silently accepted);
  * classifies the rest (NO_CREDENTIAL, CREDENTIAL, NO_ACCESS, NOT_FOUND, UNREACHABLE) and retries only UNREACHABLE, with bounded backoff.
It also proves the node's identity (`aws sts get-caller-identity`, the role name must be the expected one) and that it can write and read back a probe object under its own run prefix of the store.
The receipt holds verdicts, the principal's ARN, a hash of the credential VERSION reference (never the token), the queue hashes, the time and an expiry; routes with a configuration failure are listed as
`suspended`. A receipt older than its expiry, or made for another queue hash, is not evidence.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import access_matrix  # noqa: E402
import stream_v1  # noqa: E402

CONFIG = {"NO_CREDENTIAL", "CREDENTIAL", "NO_ACCESS", "NOT_FOUND", "RANGE_UNSUPPORTED"}
VALID_S = 6 * 3600
CR = re.compile(r"bytes 0-0/(\d+)")


def probe(url, gated, env, opener=None):
    """(verdict, detail) of one range read."""
    headers = {"User-Agent": stream_v1.USER_AGENT, "Range": "bytes=0-0", **stream_v1.hf_auth_headers(url, env)}
    if gated and "Authorization" not in headers and stream_v1.hf_auth_headers(url, {"HF_TOKEN": "x"}):
        return "NO_CREDENTIAL", "HF_TOKEN is not set on this node"
    try:
        r = (opener or urllib.request.build_opener(stream_v1._DropAuthOnOtherHost()).open)(urllib.request.Request(stream_v1.request_url(url), headers=headers), timeout=60)
        code = getattr(r, "status", None) or r.getcode()
        cr = r.headers.get("Content-Range") if hasattr(r, "headers") else None
        try:
            body = r.read(2) if hasattr(r, "read") else b"x"      # the reader's real need: exactly ONE byte comes back
        except Exception:  # noqa: BLE001
            body = None
        try:
            r.close()
        except Exception:  # noqa: BLE001
            pass
    except urllib.error.HTTPError as e:
        code, cr = e.code, None
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        return "UNREACHABLE", f"network error: {type(e).__name__}"
    if code == 206:
        m = CR.fullmatch((cr or "").strip())
        if not m:
            return "RANGE_UNSUPPORTED", f"206 without a usable Content-Range ({cr!r})"
        if int(m.group(1)) <= 0:
            return "RANGE_UNSUPPORTED", "206 with a zero total: an empty file cannot be a selected shard"
        if body is None or len(body) != 1:
            return "RANGE_UNSUPPORTED", f"206 returned {'an unreadable body' if body is None else str(len(body)) + ' bytes'}, not exactly one byte"
        return "OK", f"206, total {m.group(1)}"
    if code == 200:
        return "RANGE_UNSUPPORTED", "200: the server ignored the Range header (the file is only readable whole)"
    return ({401: ("CREDENTIAL", "401: wrong, revoked or expired token"), 403: ("NO_ACCESS", "403: terms not accepted by this account"), 404: ("NOT_FOUND", "404: pinned file or revision missing")}.get(code)
            or ("UNREACHABLE" if code >= 500 or code in (408, 429) else "NOT_FOUND", f"HTTP {code}"))


def with_retry(fn, tries=3, sleep=time.sleep, base=2.0):
    for i in range(tries):
        v, d = fn()
        if v != "UNREACHABLE" or i == tries - 1:
            return v, d
        sleep(base * 2 ** i)


def _run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120, **kw)


def principal(aws):
    r = _run([aws, "sts", "get-caller-identity", "--query", "Arn", "--output", "text"])
    return r.stdout.strip() if r.returncode == 0 else None


def store_probe(aws, store_uri, run, node, tmp):
    """Write a small run-owned object under the store prefix and read it back: (ok, detail)."""
    body = f"{run} {node} {time.time()}\n"
    src, back = Path(tmp) / "probe.src", Path(tmp) / "probe.back"
    src.write_text(body)
    dst = f"{store_uri.rstrip('/')}/_access_probe/{node}.txt"
    if _run([aws, "s3", "cp", str(src), dst, "--only-show-errors"]).returncode != 0:
        return False, "the probe object could not be written under the store prefix"
    if _run([aws, "s3", "cp", dst, str(back), "--only-show-errors"]).returncode != 0 or back.read_text() != body:
        return False, "the probe object did not read back"
    return True, "written and read back"


def run_phase(rows, region, expect_role, env, store_uri, run, node, aws="aws", opener=None, sleep=time.sleep, tmp="/tmp", now=None, secret_version=None):
    now = now if now is not None else time.time()
    arn = principal(aws)
    mine = [r for r in rows if r["region"] == region]
    rec = {"schema": "era-access-receipt/1", "run": run, "node": node, "region": region, "principal": arn, "expected_role": expect_role, "time": now, "expires": now + VALID_S,
           "credential_version_sha256": hashlib.sha256(str(secret_version or "").encode()).hexdigest() if secret_version is not None else None, "routes": [], "suspended": [], "store": None}
    roles = [x for x in expect_role.split(",") if x]
    matched = next((x for x in roles if arn and (f"/{x}/" in arn or arn.endswith(f"/{x}"))), None)
    if not arn or matched is None:
        rec["verdict"] = "WRONG_PRINCIPAL"
        rec["detail"] = f"this node is {arn!r}, the plan expects role {expect_role!r}"
        return rec
    ok, why = store_probe(aws, store_uri, run, node, tmp)
    rec["store"] = {"uri": store_uri, "ok": ok, "detail": why}
    rec["role"] = matched
    seen = {}
    for r in mine:
        if r["role"] != matched:
            continue
        key = (r["hub"], r["revision"], r["probe_url"])
        if key not in seen:
            seen[key] = with_retry(lambda r=r: probe(r["probe_url"], str(r["gated"]) == "True" or r["gated"] is True, env, opener), sleep=sleep)
        v, d = seen[key]
        rec["routes"].append({"pack": r["pack"], "hub": r["hub"], "revision": r["revision"], "gated": bool(r["gated"]) if not isinstance(r["gated"], str) else r["gated"] == "True", "verdict": v, "detail": d,
                              "probe_url": r["probe_url"], "queue_sha256": r["queue_sha256"]})
        if v in CONFIG or v == "UNREACHABLE":
            rec["suspended"].append(r["pack"])
    rec["suspended"] = sorted(set(rec["suspended"]))
    rec["verdict"] = "OK" if ok and not rec["suspended"] and rec["routes"] else "SUSPENDED"
    return rec


def expected_keys(rows, region, role):
    """The exact composite routes a node of this role must have proven: (pack, hub, revision, probe_url, queue_sha256)."""
    return {(r["pack"], r["hub"], r["revision"], r["probe_url"], r["queue_sha256"]) for r in rows if r["region"] == region and r["role"] == role}


def valid(receipt, expected, run=None, node=None, region=None, now=None):
    """Problems that make a receipt not evidence for the planned route set. `expected` is the set from expected_keys(), rebuilt independently of the receipt. The receipt must cover EXACTLY
    that set (no missing, extra or duplicate route), every route OK, the verdict OK, the store probe OK, and be unexpired, not from the future and for this run, node and region."""
    now = now if now is not None else time.time()
    out = []
    if receipt.get("schema") != "era-access-receipt/1" or receipt.get("verdict") != "OK":
        return [f"not an OK access receipt (verdict {receipt.get('verdict')!r})"]
    for k, want in (("run", run), ("node", node), ("region", region)):
        if want is not None and receipt.get(k) != want:
            out.append(f"the receipt is for {k} {receipt.get(k)!r}, not {want!r}")
    if not isinstance(receipt.get("expires"), (int, float)) or receipt["expires"] < now:
        out.append("the receipt has expired")
    if not isinstance(receipt.get("time"), (int, float)) or receipt["time"] > now + 300:
        out.append("the receipt is from the future")
    keys = [(x.get("pack"), x.get("hub"), x.get("revision"), x.get("probe_url"), x.get("queue_sha256")) for x in receipt.get("routes") or []]
    if len(keys) != len(set(keys)):
        out.append("the receipt lists a route twice")
    for k in sorted(set(expected) - set(keys)):
        out.append(f"{k[0]}: no tested route for {k[2][:12]}")
    for k in sorted(set(keys) - set(expected)):
        out.append(f"{k[0]}: a route the plan does not contain")
    for x in receipt.get("routes") or []:
        if x.get("verdict") != "OK":
            out.append(f"{x.get('pack')}: {x.get('verdict')}")
    if not receipt.get("store") or not receipt["store"].get("ok"):
        out.append("the store probe is missing or failed")
    if receipt.get("suspended"):
        out.append(f"suspended routes: {receipt['suspended']}")
    return out


def plan_rows(manifest, supply, region=None, controls=None, east=None, west=None):
    """The planned access rows, rebuilt from the manifest, the control queues and the supply lists. Raises SystemExit(2) text via a tuple (rows, problems, manifest-view)."""
    import csv
    from collections import defaultdict
    m = json.loads(Path(manifest).read_text(encoding="utf-8"))
    src = defaultdict(list)
    for f in sorted(Path(supply).glob("source_list_v1_files*.csv")):
        for r in csv.DictReader(open(f, encoding="utf-8", newline="")):
            if r["pack_id"] in m["packs"]:
                src[r["pack_id"]].append(r)
    queues = {}
    if controls:
        for k, p in m["packs"].items():
            qf = Path(controls) / k / "queue.jsonl"
            if p["region"] == region and qf.is_file():
                queues[k] = [json.loads(l) for l in qf.read_text(encoding="utf-8").splitlines() if l.strip()]
        missing = sorted(k for k, p in m["packs"].items() if p["region"] == region and k not in queues)
        if missing:
            return [], [f"{len(missing)} pack(s) of this region have no queue in the control folder: {missing[:5]}"]
        m = dict(m, packs={k: v for k, v in m["packs"].items() if k in queues})
    else:
        for reg, path in (("east", east), ("west", west)):
            with tarfile.open(path) as z:
                for k, p in m["packs"].items():
                    if p["region"] == reg:
                        queues[k] = [json.loads(l) for l in z.extractfile(f"control/{k}/queue.jsonl") if l.strip()]
    return access_matrix.build(m, queues, src)


def main(argv=None, opener=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--east")
    ap.add_argument("--west")
    ap.add_argument("--controls", help="an extracted control folder (<pack>/queue.jsonl) of this node's region: used instead of --east/--west on a node")
    ap.add_argument("--supply", required=True)
    ap.add_argument("--region", required=True, choices=["east", "west"])
    ap.add_argument("--expect-role", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--node", default=os.uname().nodename)
    ap.add_argument("--out", required=True)
    ap.add_argument("--aws", required=True, help="the aws command line: an absolute path, as the bootstrap installed it (a bare name is looked up in a PATH the node may not have)")
    a = ap.parse_args(argv)
    if not os.path.isabs(a.aws) and shutil.which(a.aws) is None:
        print(f"ACCESS_PLAN_REFUSED the aws command {a.aws!r} is not an absolute path and not found")
        return 2
    rows, problems = plan_rows(a.manifest, a.supply, a.region, a.controls, a.east, a.west)
    if problems:
        print("ACCESS_PLAN_REFUSED " + "; ".join(problems[:5]))
        return 2
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        rec = run_phase(rows, a.region, a.expect_role, os.environ, a.store, a.run, a.node, a.aws, opener, tmp=td, secret_version=os.environ.get("HF_SECRET_VERSION"))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"ACCESS {rec['verdict']}: {len(rec['routes'])} routes, suspended {rec['suspended'][:6]}")
    return 0 if rec["verdict"] == "OK" else 3


if __name__ == "__main__":
    sys.exit(main())
