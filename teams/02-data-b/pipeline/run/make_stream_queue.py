"""The sealed queue of a pack that is ONE logical text stream (PT-001, PT-002): the eight IndicCorpV2 .txt packs.

Why: the pack's files are cut by byte count, not at document ends. A text file of IndicCorpV2 Hindi (hi-1, hi-2, hi-3) is one text, and the line at each file
joint runs across two files. text_to_part_v1.py refuses a piece at a joint, and refuses any part id that does not end in --pcNNNNNN, so a queue of whole files (the
old make_queue_one.sh, PIECE_BYTES=0) could not run at all. The join-aware converter is teams/04-ke2/txt_pieces/txt_to_part.py (TSAI's rulings on #1462 and #1511):
part ids <pack>--<path with / as __>--p<5 digits>, byte pieces of 128,000,000 bytes at line ends over the whole stream, a line that crosses a piece or a file joint
belongs to exactly one piece. This script lists those ids, numbers their shards, adds the lane, and seals the queue with the registry's admission, as make-queue does.

  python3 -I make_stream_queue.py --pack ind-hi-indiccorp --out out/control/ind-hi-indiccorp/queue.jsonl --caps caps.csv [--registry R] [--pilot-ledger L]
  python3 -I make_stream_queue.py --is-stream PACK        exit 0 when pack_converters_v1.json routes PACK through the stream converter, exit 3 when it does not; any other exit (an import failure is 1) is a failure, never "not a stream"

The queue lines have `files: []`: the part stage fetches its own byte range (a range request with the Content-Range check of the converter), reading across the joint.
No generic fallback exists: a pack in pack_converters_v1.json with queue=stream is never queued as whole files.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPELINE = HERE.parent
TEAMS = PIPELINE.parents[1]
sys.path.insert(0, str(PIPELINE))
sys.path.insert(0, str(PIPELINE.parent / "registry"))
sys.path.insert(0, str(TEAMS / "04-ke2" / "txt_pieces"))
sys.path.insert(0, str(TEAMS / "01-data-a" / "pipeline"))
import admission  # noqa: E402
import stream_v1  # noqa: E402
import txt_to_part  # noqa: E402
import verify_sample  # noqa: E402

TABLE = PIPELINE / "pack_converters_v1.json"
CONVERTER = "txt_to_part"
STREAM_RULE = "one logical text stream per pack; byte pieces at line ends over the whole stream (teams/04-ke2/txt_pieces/txt_pieces.py); a line across a joint belongs to one piece"


def is_stream_pack(pack, table=TABLE):
    row = json.loads(Path(table).read_text(encoding="utf-8"))["packs"].get(pack) or {}
    return row.get("converter") == CONVERTER


def stream_packs(table=TABLE):
    return sorted(p for p, r in json.loads(Path(table).read_text(encoding="utf-8"))["packs"].items() if r.get("converter") == CONVERTER)


def converter_sha256():
    h = hashlib.sha256()
    for name in ("txt_pieces.py", "txt_to_part.py"):
        h.update(name.encode() + b"\0" + (TEAMS / "04-ke2" / "txt_pieces" / name).read_bytes())
    return h.hexdigest()


def stream_parts(pack, source_list, worker, piece_bytes=txt_to_part.tp.PIECE_BYTES, caps=None, materialize=False):
    """The queue lines of a pack: one per piece of the stream, in stream order, with `files: []`. With `materialize`, only the first pieces the caps allow (ROOT-001).
    Returns (parts, places, report or None)."""
    ids = txt_to_part.part_ids(pack, Path(source_list), piece_bytes)
    mat = None
    if materialize:
        ids, mat = materialize_pieces(pack, ids, caps, piece_bytes)
    if not ids or len(set(ids)) != len(ids):
        raise stream_v1.QueueRefused(f"pack {pack}: no pieces, or a piece twice")
    parts = [{"part": pid, "worker": worker, "files": [], "pack": pack, "claim_file": pid,
              "stream": {"index": i, "of": len(ids), "piece_bytes": piece_bytes, "rule": STREAM_RULE}} for i, pid in enumerate(ids)]
    places = {p["part"]: (i, len(ids)) for i, p in enumerate(parts)}
    return parts, places, mat


def materialize_pieces(pack, ids, caps, piece_bytes):
    """ROOT-001 for a stream pack: the first ceil(fraction x pieces) pieces, fraction = min(1, cap_tokens_b / supply_tokens_b) from the caps file. The unit is a piece of
    `piece_bytes` source bytes. Returns (kept ids, report). A positive cap with no supply cannot be bounded and is refused."""
    import csv
    lane = {r["pack_id"]: r for r in csv.DictReader(open(caps, encoding="utf-8", newline=""))}.get(pack)
    if lane is None:
        raise stream_v1.QueueRefused(f"pack {pack}: no row in the caps file {caps}")
    cap, supply = float(lane["cap_tokens_b"] or 0), float(lane.get("supply_tokens_b") or 0)
    if cap <= 0 or supply <= 0:
        raise stream_v1.QueueRefused(f"pack {pack}: cap_tokens_b {cap} and supply_tokens_b {supply}: the cap cannot be turned into a selection")
    fraction = min(1.0, cap / supply)
    keep = len(ids) if fraction >= 1 else max(1, -(-int(len(ids) * fraction * 10**9) // 10**9))
    return ids[:keep], {"unit": f"pieces of {piece_bytes} source bytes; the cap and supply are billions of p1536 tokens", "cap_tokens_b": cap, "supply_tokens_b": supply,
                        "fraction": round(fraction, 9), "supply_files": len(ids), "supply_bytes": len(ids) * piece_bytes, "limit_bytes": int(len(ids) * piece_bytes * fraction),
                        "selected_files": keep, "selected_bytes": keep * piece_bytes, "overshoot_bytes": max(0, keep * piece_bytes - int(len(ids) * piece_bytes * fraction)),
                        "selection": "first pieces in stream order"}


def build(pack, out, caps, registry, source_list, pilot_ledger=None, sources=None, piece_bytes=txt_to_part.tp.PIECE_BYTES, materialize=False):
    """Write out (queue.jsonl), out.admission.json and verify_sample.json beside it. Returns (parts, manifest)."""
    out = Path(out)
    if not is_stream_pack(pack):
        raise stream_v1.QueueRefused(f"pack {pack} is not routed through the stream converter in {TABLE.name}")
    cut, src_sources, manifest = stream_v1.apply_registry(source_list, registry, [pack], sources, out, caps, pilot_ledger)
    workers = stream_v1.source_workers(src_sources)
    if pack not in workers:
        raise stream_v1.QueueRefused(f"pack {pack}: not in {src_sources}, so its worker class is unknown")
    # the stages call the converter without --source-list: it reads ITS default file list, so the queue must be cut from that same file
    if Path(source_list).resolve() != Path(txt_to_part.SOURCE_FILES).resolve():
        raise stream_v1.QueueRefused(f"the converter reads {txt_to_part.SOURCE_FILES} at run time; the queue must be made from that file, not {source_list}")
    parts, places, mat = stream_parts(pack, source_list, workers[pack], piece_bytes, caps, materialize)
    stream_v1.assign_first_shards(parts, places)
    stream_v1.add_lanes(parts, stream_v1.source_lanes(caps))
    allocation = stream_v1.allocation_identity(places, {pack}, 0, piece_bytes)
    allocation["stream_rule"] = STREAM_RULE
    extra = {"materialization": {pack: mat}} if mat is not None else {}
    manifest = admission.seal(manifest, parts, allocation,
                              {**extra, "registry_sha256": admission.file_sha256(registry), "caps_sha256": admission.file_sha256(caps),
                               "source_list_sha256": admission.file_sha256(source_list), "stream_converter_sha256": converter_sha256()})
    for p in parts:
        p["admission"] = manifest["digest"]
    stream_v1.check_admission(parts, manifest)
    stream_v1.write_queue_with_manifest(out, parts, manifest)
    sample = out.with_name("verify_sample.json")
    sample.write_text(json.dumps(verify_sample.plan(out), indent=1) + "\n", encoding="utf-8")
    problems = verify_sample.check(sample, out)
    if problems:
        raise stream_v1.QueueRefused("verify sample does not match the queue: " + "; ".join(problems))
    Path(str(cut)).unlink(missing_ok=True)
    return parts, manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--is-stream", metavar="PACK")
    ap.add_argument("--pack")
    ap.add_argument("--out")
    ap.add_argument("--caps")
    ap.add_argument("--materialize", action="store_true", help="ROOT-001: queue only the first pieces the caps file allows")
    ap.add_argument("--registry", default=str(PIPELINE.parent / "registry" / "source_registry_v1.csv"))
    ap.add_argument("--source-list", default=str(txt_to_part.SOURCE_FILES))
    ap.add_argument("--pilot-ledger")
    a = ap.parse_args(argv)
    if a.is_stream:
        return 0 if is_stream_pack(a.is_stream) else 3
    if not (a.pack and a.out and a.caps):
        ap.error("--pack, --out and --caps are required")
    try:
        parts, manifest = build(a.pack, a.out, a.caps, a.registry, a.source_list, a.pilot_ledger, materialize=a.materialize)
    except (stream_v1.QueueRefused, ValueError, OSError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(f"wrote {a.out}: {len(parts)} stream pieces of {a.pack}, admission {manifest['digest'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
