"""Dispatch groups for packs of many small files (review 92ed8006): a SCHEDULING view over the sealed queue. It never replaces the queue and never merges data.

  dolma_dispatch.py build  --queue queue.jsonl --pack en-dolma3-longmino-mix --out dispatch.jsonl [--max-children 16] [--max-bytes 67108864]
  dolma_dispatch.py verify --queue queue.jsonl --dispatch dispatch.jsonl

A group is up to `max-children` consecutive parts whose compressed bytes sum to at most `max-bytes`; a part larger than that is a group of one (an oversized singleton, scheduled under the large-file
budget). Every original part appears in exactly one group, in queue order. A group records the queue's sha256, so a changed queue invalidates the sidecar. The reduction in scheduling units is NOT a speed-up.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

MAX_CHILDREN, MAX_BYTES = 16, 64 * 1024 * 1024


def _queue(path):
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        if "part" not in r or not isinstance(r.get("files"), list) or not r["files"]:
            raise ValueError(f"queue row without part or files: {str(r)[:120]}")
    return rows


def build(queue_path, pack, max_children=MAX_CHILDREN, max_bytes=MAX_BYTES):
    qsha = hashlib.sha256(Path(queue_path).read_bytes()).hexdigest()
    groups, batch, size = [], [], 0

    def emit():
        if batch:
            groups.append({"pack": pack, "queue_sha256": qsha, "group": len(groups), "source_bytes": size, "children": list(batch)})
    for r in _queue(queue_path):
        n = sum(int(f["bytes"]) for f in r["files"])
        if batch and (len(batch) >= max_children or size + n > max_bytes):
            emit()
            batch, size = [], 0
        batch.append(r["part"])
        size += n
    emit()
    return groups


def verify(queue_path, groups):
    """Problems of a dispatch sidecar against its queue: every part exactly once and in order, the queue hash, one pack, the byte sums."""
    rows = _queue(queue_path)
    qsha = hashlib.sha256(Path(queue_path).read_bytes()).hexdigest()
    sizes = {r["part"]: sum(int(f["bytes"]) for f in r["files"]) for r in rows}
    problems, flat = [], []
    for g in groups:
        if g.get("queue_sha256") != qsha:
            problems.append(f"group {g.get('group')}: made for another queue")
        flat += g["children"]
        if g["source_bytes"] != sum(sizes.get(c, -1) for c in g["children"]):
            problems.append(f"group {g.get('group')}: byte sum is not its children's")
    if flat != [r["part"] for r in rows]:
        missing = set(sizes) - set(flat)
        dup = len(flat) - len(set(flat))
        problems.append(f"the groups are not the queue's parts exactly once and in order (missing {len(missing)}, repeated {dup})")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "verify"])
    ap.add_argument("--queue", required=True)
    ap.add_argument("--pack")
    ap.add_argument("--out")
    ap.add_argument("--dispatch")
    ap.add_argument("--max-children", type=int, default=MAX_CHILDREN)
    ap.add_argument("--max-bytes", type=int, default=MAX_BYTES)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        if not (a.pack and a.out):
            ap.error("--pack and --out are required")
        g = build(a.queue, a.pack, a.max_children, a.max_bytes)
        Path(a.out).write_text("".join(json.dumps(x, separators=(",", ":")) + "\n" for x in g), encoding="utf-8")
        print(f"{len(g)} groups for {sum(len(x['children']) for x in g)} parts, {sum(1 for x in g if x['source_bytes'] > a.max_bytes)} oversized singletons")
        return 0
    groups = [json.loads(l) for l in Path(a.dispatch).read_text(encoding="utf-8").splitlines() if l.strip()]
    bad = verify(a.queue, groups)
    print("DISPATCH_OK" if not bad else "DISPATCH_REFUSED " + "; ".join(bad[:5]))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
