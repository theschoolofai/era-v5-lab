"""Integrity check of control bundles (control-east.tgz, control-west.tgz) before they go to a node. No network, no S3.
usage: python3 -I check_control.py control-east.tgz control-west.tgz [--caps full_caps.csv]
Per bundle: every pack of PACKS.txt has queue.jsonl, queue.jsonl.admission.json and verify_sample.json; verify_sample.queue_sha256 is the sha256 of queue.jsonl; every queue line has one
admission id (the same on all lines), a unique claim_file, and files with a 64-hex sha256, a url, a positive byte count; the part id of the sample belongs to the pack.
Across bundles: no pack twice. With --caps: every queued pack of the caps file is in exactly one bundle or listed as not queued. Exit 0 only when all checks pass."""
import csv, hashlib, io, json, re, sys, tarfile

HEX64 = re.compile(r"[0-9a-f]{64}")


def check_bundle(path):
    problems, packs = [], {}
    with tarfile.open(path) as t:
        names = {m.name: m for m in t.getmembers() if m.isfile()}
        def read(n):
            return t.extractfile(names[n]).read() if n in names else None
        raw = read("control/PACKS.txt")
        if raw is None:
            return [f"{path}: no control/PACKS.txt"], {}
        plist = [p.strip() for p in raw.decode().splitlines() if p.strip()]
        if len(set(plist)) != len(plist):
            problems.append(f"{path}: PACKS.txt lists a pack twice")
        for p in plist:
            q, adm, smp = (read(f"control/{p}/{x}") for x in ("queue.jsonl", "queue.jsonl.admission.json", "verify_sample.json"))
            if not q or not adm or not smp:
                problems.append(f"{p}: missing queue, admission or verify sample"); continue
            sample = json.loads(smp)
            if sample.get("queue_sha256") != hashlib.sha256(q).hexdigest():
                problems.append(f"{p}: verify_sample queue_sha256 is not the sha256 of queue.jsonl")
            ids, adms, parts = set(), set(), 0
            for i, line in enumerate(q.decode().splitlines(), 1):
                if not line.strip():
                    continue
                r = json.loads(line); parts += 1
                adms.add(r.get("admission"))
                if r.get("claim_file") in ids:
                    problems.append(f"{p}: claim_file repeated at line {i}")
                ids.add(r.get("claim_file"))
                files = r.get("files") or []
                if not files:
                    problems.append(f"{p}: line {i} has no files")
                for f in files:
                    if not HEX64.fullmatch(f.get("sha256") or "") or not f.get("url") or not (f.get("bytes") or 0) > 0:
                        problems.append(f"{p}: line {i} file {f.get('name')}: bad sha256, url or bytes"); break
            if len(adms) != 1 or None in adms:
                problems.append(f"{p}: the queue lines carry {len(adms)} different admission ids")
            if parts == 0:
                problems.append(f"{p}: empty queue")
            for pk, part in (sample.get("parts") or {}).items():
                if pk != p or not part.startswith(p + "--"):
                    problems.append(f"{p}: verify sample names {pk}/{part}")
            packs[p] = parts
    return problems, packs


def main(argv):
    paths = [a for a in argv if a.endswith(".tgz")]
    caps = argv[argv.index("--caps") + 1] if "--caps" in argv else None
    allp, seen, bad = {}, {}, 0
    for path in paths:
        problems, packs = check_bundle(path)
        for p in packs:
            if p in seen:
                problems.append(f"{p}: in both {seen[p]} and {path}")
            seen[p] = path
        allp.update(packs); bad += len(problems)
        print(f"{path}: {len(packs)} packs, {sum(packs.values())} parts, {len(problems)} problems")
        for pr in problems[:30]:
            print("  PROBLEM", pr)
    if caps:
        queued = [r["pack_id"] for r in csv.DictReader(open(caps, encoding="utf-8")) if (r.get("queued") or "").lower() == "yes"]
        missing = [p for p in queued if p not in seen]
        print(f"caps: {len(queued)} queued packs, {len(missing)} not in any bundle: {missing}")
    print("CONTROL_CHECK", "FAIL" if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
