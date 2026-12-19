"""dispatch_control.py - put the Dolma dispatch sidecar INTO the control archives (review a5f5dc8f: the shipped west archive had zero sidecars, so the optimisation never ran).

  dispatch_control.py --in control-west.tgz --out control-west.dispatch.tgz [--min-parts 2000]

Every pack of the archive with at least --min-parts parts gets <pack>/dispatch.jsonl, built from its own queue and verified against it (exact children, one queue). The archive is rewritten
deterministically (sorted names, zero mtimes, fixed gzip header), so the same input gives the same bytes and the run manifest can seal its hash. A pack that already has a sidecar is kept only if it verifies.
"""
import argparse
import gzip
import io
import json
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dolma_dispatch as dd  # noqa: E402


def add_sidecars(src, dst, min_parts=2000):
    """Returns {pack: groups} for the packs that got a sidecar."""
    members, built = {}, {}
    with tarfile.open(src) as z:
        for m in z.getmembers():
            members[m.name] = (m, z.extractfile(m).read() if m.isfile() else None)
    queues = {n.split("/")[1]: d for n, (m, d) in members.items() if m.isfile() and n.count("/") == 2 and n.endswith("/queue.jsonl")}
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        for pack, data in sorted(queues.items()):
            q = Path(td) / f"{pack}.jsonl"
            q.write_bytes(data)
            old = members.get(f"control/{pack}/dispatch.jsonl")
            if data.count(b"\n") < min_parts:
                if old is not None and old[1] is not None:     # Data 12 review: a sidecar that is kept must verify against its own queue
                    try:
                        old_groups = [json.loads(x) for x in old[1].decode().splitlines() if x.strip()]
                        problems = dd.verify(q, old_groups)
                    except (ValueError, KeyError, TypeError, AttributeError) as e:
                        problems = [f"unreadable sidecar: {type(e).__name__}"]
                    if problems:
                        raise SystemExit(f"{pack}: the existing dispatch.jsonl does not verify against its queue: {problems[:3]}")
                continue
            groups = dd.build(q, pack)
            problems = dd.verify(q, groups)
            if problems:
                raise SystemExit(f"{pack}: the sidecar does not verify: {problems[:3]}")
            built[pack] = groups
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as gz, tarfile.open(fileobj=gz, mode="w") as t:
        names = dict.fromkeys(sorted(members))
        for pack in built:
            names[f"control/{pack}/dispatch.jsonl"] = None
        for name in sorted(names):
            if name.endswith("/dispatch.jsonl") and name.split("/")[1] in built:
                data = "".join(json.dumps(g, sort_keys=True) + "\n" for g in built[name.split("/")[1]]).encode()
                ti = tarfile.TarInfo(name)
                ti.size, ti.mode = len(data), 0o644
                t.addfile(ti, io.BytesIO(data))
                continue
            m, data = members[name]
            ti = tarfile.TarInfo(name)
            ti.mtime, ti.mode, ti.type = 0, m.mode, m.type
            if m.isfile():
                ti.size = len(data)
                t.addfile(ti, io.BytesIO(data))
            else:
                t.addfile(ti)
    Path(dst).write_bytes(out.getvalue())
    return built


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-parts", type=int, default=2000)
    a = ap.parse_args(argv)
    built = add_sidecars(a.src, a.out, a.min_parts)
    print(f"DISPATCH_IN_ARCHIVE {a.out}: " + (", ".join(f"{p} {len(g)} groups" for p, g in sorted(built.items())) or "no pack is large enough"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
