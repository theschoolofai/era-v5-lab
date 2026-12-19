"""The immutable run manifest: ONE record of what the run must produce (review gate G1, findings FL-002, FL-009, ROOT-001).

The manifest is made once, after the control bundles are built, and its sha256 is passed to the launcher as a trusted input (not read from inside
an archive it describes). Every node downloads the manifest, checks its sha256 against that trusted value, and then checks the code archive, the
control bundle, the dictionary, the encoder, the byte table and the cleaner against the identities in it. A node that finds any difference stops
before it runs fetched content. The completion of the run is judged against the manifest only: a pack that is in the manifest and not committed
in the store is unfinished, whatever any process list or exit code says.

  python3 -I run_manifest.py compile --run-id R --caps CAPS.csv --east control-east.tgz --west control-west.tgz --code-commit C40 --code-sha256 S
         --dictionary-sha256 D --encoder-sha256 E --byte-table-sha256 B --cleaner-sha256 L [--exclude PACK=REASON ...] --out run_manifest.json
  python3 -I run_manifest.py check --manifest run_manifest.json --east control-east.tgz --west control-west.tgz
  python3 -I run_manifest.py digest run_manifest.json

Counters are kept in separate fields on purpose (planned p1536 estimates, selected bytes, native tokens measured later): see RUN_MANIFEST_CONTRACT in the
review. Secrets are never in this file: gated sources name a secret reference only.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPELINE = HERE.parent
REGISTRY = PIPELINE.parent / "registry"
SCHEMA = "era-run-manifest/1"
HEX40 = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{2,63}")
REGIONS = ("east", "west")
IDENTITIES = ("code_sha256", "dictionary_sha256", "dictionary_archive_sha256", "encoder_sha256", "byte_table_sha256", "cleaner_sha256", "clean_config_sha256", "requirements_sha256", "caps_sha256")


class ManifestRefused(ValueError):
    pass


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def digest_of(manifest):
    """sha256 of the canonical manifest without its own `digest` field."""
    return hashlib.sha256(canonical({k: v for k, v in manifest.items() if k != "digest"})).hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_bundle(path):
    """{pack: {"queue": bytes, "admission": bytes, "sample": bytes}} and the PACKS.txt list of a control bundle (tgz with control/...)."""
    members = {}
    with tarfile.open(path) as t:
        for m in t.getmembers():
            if not m.isfile():
                continue
            if m.name.startswith("/") or ".." in Path(m.name).parts:
                raise ManifestRefused(f"{path}: unsafe member name {m.name!r}")
            members[m.name] = t.extractfile(m).read()
    raw = members.get("control/PACKS.txt")
    if raw is None:
        raise ManifestRefused(f"{path}: no control/PACKS.txt")
    packs = [p.strip() for p in raw.decode("utf-8").splitlines() if p.strip()]
    out = {}
    for p in packs:
        out[p] = {k: members.get(f"control/{p}/{n}") for k, n in (("queue", "queue.jsonl"), ("admission", "queue.jsonl.admission.json"), ("sample", "verify_sample.json"))}
    return packs, out


def queued_packs(caps_csv):
    with open(caps_csv, encoding="utf-8", newline="") as f:
        return [r["pack_id"] for r in csv.DictReader(f) if (r.get("queued") or "").strip().lower() == "yes"]


def queue_lines(queue_bytes):
    return [json.loads(x) for x in queue_bytes.decode("utf-8").splitlines() if x.strip()]


def pack_class(parts):
    if any("worker" not in p for p in parts):
        raise ManifestRefused("a queue part has no worker class: the manifest does not guess `shared`")
    classes = {p["worker"] for p in parts}
    if len(classes) != 1:
        raise ManifestRefused(f"a queue holds parts of {len(classes)} worker classes")
    return classes.pop()


def gated_packs(sources_csv):
    """{pack} whose dataset is gated on the Hub (source_list_v1.csv `gated` starts with yes): its files need a credential on the worker."""
    if not sources_csv:
        return set()
    if not Path(sources_csv).exists():
        raise ManifestRefused(f"the source list {sources_csv} that names the gated packs is missing: no pack would be marked gated")
    with open(sources_csv, encoding="utf-8", newline="") as f:
        return {r["pack_id"] for r in csv.DictReader(f) if (r.get("gated") or "").strip().lower().startswith("yes")}


def materialization_problems(pack, mat, parts):
    """ROOT-001: the recorded selection must be the queue. Counts distinct source files (by sha256) or, for a stream pack, pieces."""
    if not isinstance(mat, dict) or not mat.get("fraction") or mat.get("selected_files") is None:
        return [f"{pack}: no materialization record in its sealed admission (a queue of whole packs is not bounded by the caps)"]
    if parts and not parts[0].get("files"):
        selected_files, selected_bytes = len(parts), len(parts) * int(parts[0].get("stream", {}).get("piece_bytes", 0))
    else:
        uniq = {(f.get("url"), f["sha256"]): int(f["bytes"]) for x in parts for f in x["files"]}   # identical content under two names is two source files
        selected_files, selected_bytes = len(uniq), sum(uniq.values())
    out = []
    if selected_files != mat["selected_files"]:
        out.append(f"{pack}: the queue holds {selected_files} source files or pieces, the materialization record says {mat['selected_files']}")
    if mat.get("selected_bytes") is not None and selected_bytes != mat["selected_bytes"] and not (parts and not parts[0].get("files")):
        out.append(f"{pack}: the queue holds {selected_bytes:,} source bytes, the record says {mat['selected_bytes']:,}")
    if mat["fraction"] < 1 and mat["selected_bytes"] > mat["limit_bytes"] + mat.get("overshoot_bytes", 0):
        out.append(f"{pack}: selected bytes are over the limit plus the recorded overshoot")
    if mat["fraction"] < 1 and mat["selected_files"] >= mat["supply_files"] and mat["supply_files"] > 1:
        out.append(f"{pack}: the cap allows {mat['fraction']:.4f} of the pack but every file is selected")
    return out


def catalog_problems(pack, mat, adm_inputs, parts, supply_dir):
    """Review c3c7b77c A3: rebuild the pack's ELIGIBLE catalog independently (every source list, catalog.py) and compare it with what the sealed admission says it selected from. The selection record
    agrees with the queue by construction; it must also agree with the whole catalog. Stream packs (no per-file parts) have their own source binding and are skipped."""
    if not parts or not parts[0].get("files"):
        return []
    sys.path.insert(0, str(Path(supply_dir)))
    import catalog
    try:
        _, rows, rep = catalog.pack_catalog(pack, supply_dir)
    except catalog.CatalogRefused as e:
        return [f"{pack}: the source catalog refuses it: {e}"]
    out = []
    if mat["supply_files"] != rep["rows"] or mat["supply_bytes"] != rep["bytes"]:
        out.append(f"{pack}: the selection was made from {mat['supply_files']} files / {mat['supply_bytes']:,} bytes, the whole catalog holds {rep['rows']} files / {rep['bytes']:,} bytes")
    if len(rep["lists"]) > 1:
        rec = (adm_inputs or {}).get("catalog") or {}
        if rec.get("row_digest") != rep["row_digest"] or [x["sha256"] for x in rec.get("lists", [])] != [x["sha256"] for x in rep["lists"]]:
            out.append(f"{pack}: its sealed admission does not record the {len(rep['lists'])} source lists it must be built from (or they changed)")
    known = {r["sha256"] for r in rows}
    stray = {f["sha256"] for x in parts for f in x["files"]} - known
    if stray:
        out.append(f"{pack}: {len(stray)} queued file(s) are not in the source catalog")
    if mat.get("fraction", 0) >= 1 and (mat["selected_files"] != rep["rows"] or mat["selected_bytes"] != rep["bytes"]):
        out.append(f"{pack}: a full read is recorded but the selection is not the whole catalog")
    return out


def supply_fields(mat):
    """ROOT-001 (review a91c74fc): the target, the independent supply estimate, the measured native supply and the selection are DIFFERENT fields. A fraction of 1 is recorded as an intentional
    full read only when the estimate says the pack cannot meet its target; a target stood in for a supply is not an estimate."""
    if not mat:
        return {}
    return {"target_p1536_tokens_b": mat.get("cap_tokens_b"), "estimated_supply_p1536_tokens_b": mat.get("supply_tokens_b"), "measured_native_supply_tokens": None,
            "source_bytes_selected": mat.get("selected_bytes"), "selection_policy": mat.get("selection"),
            "full_read_intentional": bool(mat.get("fraction", 0) >= 1), "shortfall_p1536_tokens_b": max(0.0, round(float(mat.get("cap_tokens_b") or 0) - float(mat.get("supply_tokens_b") or 0), 6))
            if mat.get("fraction", 0) >= 1 else 0.0}


def compile_manifest(run_id, caps_csv, bundles, identities, code_commit, exclude=None, control_sha256=None, extra=None, sources_csv=None, require_materialization=True, fixed_slot_caps=None, require_recorded_caps=False, supply_dir=None, exposure_allocation=None):
    """bundles: {"east": path, "west": path}. identities: the six *_sha256 values (code_sha256 is the sha256 of the code archive). exclude: {pack: reason}."""
    if not RUN_ID.fullmatch(run_id or ""):
        raise ManifestRefused(f"run id {run_id!r} is not 3-64 characters of letters, digits, '.', '_' or '-'")
    if not HEX40.fullmatch(code_commit or ""):
        raise ManifestRefused("code commit is not 40 lowercase hex characters")
    identities = dict(identities)
    identities.setdefault("clean_config_sha256", sha256_file(RUN_OF_RECORD_CLEAN))   # the pinned cleaner configuration of the tree being compiled
    bad = [k for k in IDENTITIES if k != "caps_sha256" and not HEX64.fullmatch(str(identities.get(k) or ""))]
    if bad:
        raise ManifestRefused(f"identities missing or not sha256: {bad}")
    exclude = dict(exclude or {})
    if any(not (r or "").strip() for r in exclude.values()):
        raise ManifestRefused("every exclusion needs a reason")
    expected = queued_packs(caps_csv)
    gated = gated_packs(sources_csv if sources_csv is not None else PIPELINE.parent / "supply" / "source_list_v1.csv")
    packs, seen = {}, {}
    for region in REGIONS:
        if region not in bundles:
            raise ManifestRefused(f"no {region} bundle")
        listed, content = read_bundle(bundles[region])
        if len(set(listed)) != len(listed):
            raise ManifestRefused(f"{bundles[region]}: PACKS.txt lists a pack twice")
        for p in listed:
            if p in seen:
                raise ManifestRefused(f"pack {p} is in both the {seen[p]} and the {region} bundle")
            seen[p] = region
            c = content[p]
            if not (c["queue"] and c["admission"] and c["sample"]):
                raise ManifestRefused(f"pack {p}: the bundle lacks its queue, admission or verify sample")
            parts = queue_lines(c["queue"])
            if not parts:
                raise ManifestRefused(f"pack {p}: empty queue")
            adm = json.loads(c["admission"])
            entry = {"region": region, "class": pack_class(parts), "gated": p in gated, "parts": len(parts), "queue_sha256": sha256_bytes(c["queue"]),
                     "admission_digest": adm.get("digest"), "sample_sha256": sha256_bytes(c["sample"]),
                     "part_ids": sorted(x["part"] for x in parts)}
            mat = ((adm.get("inputs") or {}).get("materialization") or {}).get(p)
            if require_materialization:
                bad = materialization_problems(p, mat, parts)
                if bad:
                    raise ManifestRefused("; ".join(bad))
            if supply_dir is not None and mat is not None:
                bad = catalog_problems(p, mat, adm.get("inputs"), parts, supply_dir)
                if bad:
                    raise ManifestRefused("; ".join(bad))
            if mat is not None:
                entry["materialization"] = mat
                entry.update(supply_fields(mat))
            entry["caps_sha256"] = (adm.get("inputs") or {}).get("caps_sha256")
            packs[p] = entry
    base_caps, fixed_caps = sha256_file(caps_csv), (sha256_file(fixed_slot_caps) if fixed_slot_caps else None)
    for p, v in packs.items():
        if v["caps_sha256"] is None and not require_recorded_caps:
            continue                      # fixtures only: the production compile (CLI) requires every sealed admission to record the caps file it was built from
        if v["caps_sha256"] == base_caps:
            continue
        if fixed_caps is not None and v["caps_sha256"] == fixed_caps:
            with open(fixed_slot_caps, encoding="utf-8", newline="") as f:
                row = next((r for r in csv.DictReader(f) if r["pack_id"] == p), {})
            if not str(row.get("supply_basis", "")).startswith("estimated"):
                raise ManifestRefused(f"{p}: built from the fixed-slot caps file but its supply is not an independent estimate there")
            continue
        raise ManifestRefused(f"{p}: its sealed queue was built from a caps file ({str(v['caps_sha256'])[:12]}) that is neither the run's caps file nor its fixed-slot estimate file")
    missing = [p for p in expected if p not in packs and p not in exclude]
    unexpected = [p for p in packs if p not in expected]
    if missing or unexpected:
        raise ManifestRefused(f"the bundles and the caps file disagree: queued but neither built nor excluded {missing}; built but not queued {unexpected}")
    unknown_excl = [p for p in exclude if p not in expected]
    if unknown_excl:
        raise ManifestRefused(f"exclusions that are not queued packs: {unknown_excl}")
    manifest = {
        "schema": SCHEMA, "run_id": run_id, "code_commit": code_commit,
        "identities": dict(identities, caps_sha256=sha256_file(caps_csv), **({"fixed_slot_caps_sha256": fixed_caps} if fixed_caps else {})),
        "control_sha256": control_sha256 or {r: sha256_file(bundles[r]) for r in REGIONS},
        "packs": dict(sorted(packs.items())), "excluded": dict(sorted(exclude.items())),
        "totals": {"packs": len(packs), "parts": sum(v["parts"] for v in packs.values()),
                   "planned_materialization_bytes": sum(v.get("materialization", {}).get("selected_bytes", 0) for v in packs.values()),
                   "supply_bytes": sum(v.get("materialization", {}).get("supply_bytes", 0) for v in packs.values())},
        "materialization_required": bool(require_materialization),
    }
    manifest["allocation"] = load_allocation()        # the PHYSICAL planning allocation (approximate p1536 tokens): what is acquired
    if exposure_allocation is not None:               # the EXPOSURE allocation (native learner passes), kept apart: a reserve transfer lives in the allocation ledger and never changes this record
        manifest["exposure_allocation"] = load_allocation(exposure_allocation, profile="native")
    if extra:
        manifest.update(extra)
    manifest["digest"] = digest_of(manifest)
    validate(manifest)
    return manifest


RUN_OF_RECORD_CLEAN = PIPELINE.parent.parent / "01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record/cfg/clean.json"
ALLOCATION_FILE = PIPELINE.parent / "registry" / "stage_allocation_10t.json"


def load_allocation(path=None, profile="legacy"):
    """FL/ROOT-001: the one machine-readable stage allocation, in one stated unit. profile="legacy" (default) is era-stage-allocation/1: ceilings in approximate p1536 planning tokens.
    profile="native" selects an era-stage-allocation/2 file (meter: native non-padding learner passes), validated by registry/allocation.py. The two are never converted silently: the
    result names its unit and the manifest records which profile governs."""
    p = Path(path or ALLOCATION_FILE)
    a = json.loads(p.read_text(encoding="utf-8"))
    if profile == "native":
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "registry"))
        import allocation as _al
        try:
            prof = _al.load(p)
        except _al.AllocationRefused as e:
            raise ManifestRefused(f"{p}: {e}") from None
        if prof.get("schema") != "era-stage-allocation/2":
            raise ManifestRefused(f"{p} is not an era-stage-allocation/2 (the native profile)")
        return {"schema": prof["schema"], "profile": "native", "unit": prof["meter"], "ceiling_tokens": prof["ceiling_tokens"], "stages_tokens": prof["stages_tokens"],
                "allocation_digest": prof["digest"], "sha256": sha256_file(p)}
    if profile != "legacy":
        raise ManifestRefused(f"unknown allocation profile {profile!r}")
    if a.get("schema") != "era-stage-allocation/1" or not isinstance(a.get("stages_t"), dict) or not a["stages_t"]:
        raise ManifestRefused(f"{p} is not an era-stage-allocation/1")
    if abs(sum(a["stages_t"].values()) - a["total_t"]) > 1e-6:
        raise ManifestRefused(f"{p}: the stage ceilings add up to {sum(a['stages_t'].values())}, not {a['total_t']}")
    return dict(a, sha256=sha256_file(p), profile="legacy", unit="approximate p1536 planning tokens")


ENVELOPE_KEYS = ("threads_per_worker", "mem_gb_per_worker", "disk_gb_per_worker", "max_workers")


def worker_plan(envelope, vcpus, mem_gb, disk_gb):
    """FL-008: the node's worker count from the recorded envelope and the node's real CPU, memory and disk, never from nproc/8 alone.
    workers = min(vcpus // threads_per_worker, mem_gb // mem_gb_per_worker, disk_gb // disk_gb_per_worker, max_workers); fewer than one is refused (the node is too small).
    Returns {workers, threads_per_worker, limited_by, ...inputs}: the node records it as a receipt. Nothing here claims a speed-up."""
    for k in ENVELOPE_KEYS[:3]:
        if not isinstance(envelope.get(k), (int, float)) or envelope[k] <= 0:
            raise ManifestRefused(f"envelope.{k} must be a positive number")
    limits = {"cpu": int(vcpus // envelope["threads_per_worker"]), "memory": int(mem_gb // envelope["mem_gb_per_worker"]), "disk": int(disk_gb // envelope["disk_gb_per_worker"])}
    if envelope.get("max_workers"):
        limits["max_workers"] = int(envelope["max_workers"])
    limited_by = min(limits, key=lambda k: (limits[k], k))
    workers = limits[limited_by]
    if workers < 1:
        raise ManifestRefused(f"the node cannot run one worker of the envelope ({limits}): vcpus {vcpus}, memory {mem_gb} GB, disk {disk_gb} GB")
    return {"workers": workers, "threads_per_worker": int(envelope["threads_per_worker"]), "limited_by": limited_by, "limits": limits,
            "node": {"vcpus": vcpus, "mem_gb": mem_gb, "disk_gb": disk_gb}, "envelope": {k: envelope.get(k) for k in ENVELOPE_KEYS}}


def node_disk_gb(envelope, vcpus, mem_gb=None, base_gb=100, usable=0.95):
    """The volume a node needs so that DISK is not what limits its workers (review FL-008): the cpu (and memory) worker count of the envelope times the per-worker scratch, plus a base for the
    system, code, assets and logs, over the usable share of a formatted volume. Disk is cheap next to compute: the envelope's scratch is kept and the volume follows it, workers are not cut."""
    w = int(vcpus // envelope["threads_per_worker"])
    if mem_gb is not None:
        w = min(w, int(mem_gb // envelope["mem_gb_per_worker"]))
    if envelope.get("max_workers"):
        w = min(w, int(envelope["max_workers"]))
    if w < 1:
        raise ManifestRefused(f"a node of {vcpus} vCPUs cannot run one worker of the envelope")
    return w, int(-(-(w * envelope["disk_gb_per_worker"] + base_gb) // usable))


def validate(m):
    if not isinstance(m, dict) or m.get("schema") != SCHEMA:
        raise ManifestRefused("not an era-run-manifest/1")
    if m.get("digest") != digest_of(m):
        raise ManifestRefused("the manifest digest does not match its content")
    if not RUN_ID.fullmatch(m.get("run_id") or ""):
        raise ManifestRefused("bad run id")
    if not HEX40.fullmatch(m.get("code_commit") or ""):
        raise ManifestRefused("bad code commit")
    ids = m.get("identities") or {}
    for k in IDENTITIES:
        if not HEX64.fullmatch(str(ids.get(k) or "")):
            raise ManifestRefused(f"identity {k} is missing or not sha256")
    cs = m.get("control_sha256") or {}
    if sorted(cs) != sorted(REGIONS) or not all(HEX64.fullmatch(str(v)) for v in cs.values()):
        raise ManifestRefused("control_sha256 must hold one sha256 per region")
    packs = m.get("packs") or {}
    if not packs:
        raise ManifestRefused("the manifest lists no pack")
    for p, v in packs.items():
        if v.get("region") not in REGIONS or v.get("class") not in ("shared", "tsai-only"):
            raise ManifestRefused(f"pack {p}: bad region or class")
        if not isinstance(v.get("parts"), int) or v["parts"] < 1 or len(v.get("part_ids") or []) != v["parts"] or len(set(v["part_ids"])) != v["parts"]:
            raise ManifestRefused(f"pack {p}: part_ids do not match parts or repeat")
        for k in ("queue_sha256", "sample_sha256", "admission_digest"):
            if not HEX64.fullmatch(str(v.get(k) or "")):
                raise ManifestRefused(f"pack {p}: {k} is not sha256")
    both = set(packs) & set(m.get("excluded") or {})
    if both:
        raise ManifestRefused(f"packs both built and excluded: {sorted(both)}")
    want = {"packs": len(packs), "parts": sum(v["parts"] for v in packs.values()),
            "planned_materialization_bytes": sum(v.get("materialization", {}).get("selected_bytes", 0) for v in packs.values()),
            "supply_bytes": sum(v.get("materialization", {}).get("supply_bytes", 0) for v in packs.values())}
    if m["totals"] != want:
        raise ManifestRefused("totals do not match the packs")
    if "allocation" in m:
        a = m["allocation"]
        if a.get("profile", "legacy") != "legacy" or "stages_t" not in a:
            raise ManifestRefused("the manifest's physical allocation must be the legacy (p1536) profile; a native profile goes in exposure_allocation")
        if abs(sum(a["stages_t"].values()) - a["total_t"]) > 1e-6:
            raise ManifestRefused("the manifest's stage allocation does not add up to its total")
    if "exposure_allocation" in m:
        e = m["exposure_allocation"]
        if e.get("profile") != "native" or e.get("schema") != "era-stage-allocation/2" or not isinstance(e.get("stages_tokens"), dict) or sum(e["stages_tokens"].values()) != e.get("ceiling_tokens"):
            raise ManifestRefused("the manifest's exposure allocation is not a consistent native era-stage-allocation/2")
    if m.get("materialization_required") and any("materialization" not in v for v in packs.values()):
        raise ManifestRefused("the manifest requires a materialization record for every pack")
    return m


def load(path, expected_digest=None):
    """Load and validate. expected_digest is the TRUSTED launch input (sha256 of the manifest file); a manifest that hashes to anything else is refused."""
    raw = Path(path).read_bytes()
    if expected_digest is not None and sha256_bytes(raw) != expected_digest:
        raise ManifestRefused(f"{path}: file sha256 {sha256_bytes(raw)[:12]} is not the trusted {str(expected_digest)[:12]}")
    return validate(json.loads(raw.decode("utf-8")))


def _admission_module():
    sys.path.insert(0, str(REGISTRY))
    import admission
    return admission


def _stream_module():
    sys.path.insert(0, str(PIPELINE))
    import stream_v1
    return stream_v1


def validate_pack_content(pack, c, expected=None):
    """Problems of one pack's queue, sealed admission and verify sample, with the real validators. With `expected` (a manifest pack entry) the
    admission digest, part ids and worker class must also equal the manifest's."""
    admission, stream = _admission_module(), _stream_module()
    problems = []
    if not (c["queue"] and c["admission"] and c["sample"]):
        return [f"{pack}: missing queue, admission or verify sample"]
    try:
        adm = json.loads(c["admission"].decode("utf-8"))
        if adm.get("schema") != admission.SCHEMA or admission.manifest_digest(adm) != adm.get("digest") or not adm.get("parts"):
            raise admission.AdmissionRefused("not a sealed admission manifest with a matching digest")
        parts = queue_lines(c["queue"])
        if not parts:
            raise admission.AdmissionRefused("empty queue")
        admission.check_queue(parts, adm, stream._pack_of)
        if {stream._pack_of(x["part"]) for x in parts} != {pack}:
            raise admission.AdmissionRefused("the queue holds parts of another pack")
        if sorted(adm["parts"]) != sorted(x["part"] for x in parts):
            raise admission.AdmissionRefused("the admission lists parts the queue does not hold, or the reverse")
        if expected is not None:
            if adm["digest"] != expected["admission_digest"]:
                raise admission.AdmissionRefused("admission digest differs from the manifest's")
            if sorted(x["part"] for x in parts) != expected["part_ids"]:
                raise admission.AdmissionRefused("queue part ids differ from the manifest")
            if pack_class(parts) != expected["class"]:
                raise admission.AdmissionRefused("worker class differs from the manifest")
    except (admission.AdmissionRefused, ManifestRefused, ValueError, KeyError) as e:
        return [f"{pack}: {e}"]
    with tempfile.TemporaryDirectory() as td:
        q, s = Path(td) / "queue.jsonl", Path(td) / "verify_sample.json"
        q.write_bytes(c["queue"])
        s.write_bytes(c["sample"])
        r = subprocess.run([sys.executable, "-I", str(PIPELINE.parent.parent / "01-data-a" / "pipeline" / "verify_sample.py"), "check", "--sample", str(s), "--queue", str(q)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            problems.append(f"{pack}: verify sample check failed: {(r.stderr or r.stdout).strip()[:160]}")
    return problems


def check_bundle(manifest, region, bundle_path):
    """Problems of one bundle against the manifest. Reuses the real validators: admission.load rules (digest + sealed parts), admission.check_queue
    (every part carries the digest, is admitted, and its record equals the admitted record), and the verify sample's own check."""
    problems = []
    try:
        listed, content = read_bundle(bundle_path)
    except (ManifestRefused, tarfile.TarError, OSError) as e:
        return [f"{bundle_path}: {e}"]
    want = {p for p, v in manifest["packs"].items() if v["region"] == region}
    if len(set(listed)) != len(listed):
        problems.append(f"{bundle_path}: PACKS.txt lists a pack twice")
    for p in sorted(want - set(listed)):
        problems.append(f"{p}: required by the manifest, absent from the {region} bundle")
    for p in sorted(set(listed) - want):
        problems.append(f"{p}: in the {region} bundle, not in the manifest for this region")
    if sha256_file(bundle_path) != manifest["control_sha256"][region]:
        problems.append(f"{bundle_path}: sha256 is not the manifest's control_sha256 for {region}")
    for p in sorted(want & set(listed)):
        v, c = manifest["packs"][p], content[p]
        if not (c["queue"] and c["admission"] and c["sample"]):
            problems.append(f"{p}: missing queue, admission or verify sample")
            continue
        if sha256_bytes(c["queue"]) != v["queue_sha256"]:
            problems.append(f"{p}: queue.jsonl is not the manifest's queue (stale or changed)")
            continue
        if sha256_bytes(c["sample"]) != v["sample_sha256"]:
            problems.append(f"{p}: verify_sample.json is not the manifest's sample")
        problems += validate_pack_content(p, c, expected=v)
    return problems


def check(manifest, bundles):
    problems = []
    for region in REGIONS:
        if region not in bundles:
            problems.append(f"no {region} bundle given")
            continue
        problems += check_bundle(manifest, region, bundles[region])
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile")
    c.add_argument("--run-id", required=True)
    c.add_argument("--caps", required=True)
    c.add_argument("--east", required=True)
    c.add_argument("--west", required=True)
    c.add_argument("--code-commit", required=True)
    for k in IDENTITIES:
        if k not in ("caps_sha256", "clean_config_sha256"):
            c.add_argument("--" + k.replace("_", "-"), required=True)
    c.add_argument("--exposure-allocation", help="an era-stage-allocation/2 file (native learner passes), recorded beside the legacy physical allocation; never replaces it")
    c.add_argument("--supply-dir", help="the folder of the source_list_v1_files*.csv catalog (default: the committed supply folder)")
    c.add_argument("--fixed-slot-caps", help="the caps file whose fixed slots hold an independent supply estimate (source_list_v1_caps_10t_fixed_slots_estimated.csv)")
    c.add_argument("--exclude", action="append", default=[], metavar="PACK=REASON")
    c.add_argument("--envelope-json", help='{"threads_per_worker": T, "mem_gb_per_worker": M, "disk_gb_per_worker": D, "max_workers": null}: the worker envelope the run is planned with (FL-008)')
    c.add_argument("--out", required=True)
    k = sub.add_parser("check")
    k.add_argument("--manifest", required=True)
    k.add_argument("--trusted-sha256", help="the trusted sha256 of the manifest file (a launch input)")
    k.add_argument("--east", required=True)
    k.add_argument("--west", required=True)
    d = sub.add_parser("digest")
    d.add_argument("file")
    pk = sub.add_parser("packs", help="print the pack ids of a region and class, one per line")
    pk.add_argument("--manifest", required=True)
    pk.add_argument("--trusted-sha256")
    pk.add_argument("--region", required=True)
    pk.add_argument("--class", dest="cls", required=True)
    en = sub.add_parser("workers", help="print WORKERS and THREADS for this node from the manifest's envelope (and write the plan as a receipt with --receipt)")
    en.add_argument("--manifest", required=True)
    en.add_argument("--trusted-sha256")
    en.add_argument("--vcpus", type=int, required=True)
    en.add_argument("--mem-gb", type=float, required=True)
    en.add_argument("--disk-gb", type=float, required=True)
    en.add_argument("--receipt")
    ns_ = sub.add_parser("node-size", help="print WORKERS and VOLUME_GB for a node of --vcpus (and --mem-gb): the volume that does not limit its workers")
    ns_.add_argument("--manifest", required=True)
    ns_.add_argument("--trusted-sha256")
    ns_.add_argument("--vcpus", type=int, required=True)
    ns_.add_argument("--mem-gb", type=float)
    qo = sub.add_parser("queue-ok", help="exit 0 when a queue file is the manifest's queue of the pack")
    qo.add_argument("--manifest", required=True)
    qo.add_argument("--pack", required=True)
    qo.add_argument("--queue", required=True)
    qo.add_argument("--sample", help="also require this verify sample to be the manifest's sample of the pack")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "compile":
            excl = dict(x.split("=", 1) for x in a.exclude)
            ids = {k: getattr(a, k) for k in IDENTITIES if k not in ("caps_sha256", "clean_config_sha256")}
            extra = None
            if a.envelope_json:
                env = json.loads(a.envelope_json)
                worker_plan(env, 10 ** 9, 10 ** 9, 10 ** 9)          # shape check
                extra = {"envelope": {k: env.get(k) for k in ENVELOPE_KEYS}}
            m = compile_manifest(a.run_id, a.caps, {"east": a.east, "west": a.west}, ids, a.code_commit, excl, extra=extra, fixed_slot_caps=a.fixed_slot_caps, require_recorded_caps=True, supply_dir=a.supply_dir or str(PIPELINE.parent / 'supply'), exposure_allocation=a.exposure_allocation)
            Path(a.out).write_text(json.dumps(m, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            print(f"{a.out}: {m['totals']['packs']} packs, {m['totals']['parts']} parts, digest {m['digest'][:12]}, file sha256 {sha256_file(a.out)}")
            return 0
        if a.cmd == "check":
            m = load(a.manifest, a.trusted_sha256)
            problems = check(m, {"east": a.east, "west": a.west})
            for p in problems[:50]:
                print("PROBLEM", p)
            print("RUN_MANIFEST_CHECK", "FAIL" if problems else "PASS")
            return 1 if problems else 0
        if a.cmd == "packs":
            m = load(a.manifest, a.trusted_sha256)
            print("\n".join(p for p, v in sorted(m["packs"].items()) if v["region"] == a.region and v["class"] == a.cls))
            return 0
        if a.cmd == "workers":
            m = load(a.manifest, a.trusted_sha256)
            if "envelope" not in m:
                raise ManifestRefused("the manifest has no worker envelope: compile it with --envelope-json")
            plan = worker_plan(m["envelope"], a.vcpus, a.mem_gb, a.disk_gb)
            if a.receipt:
                Path(a.receipt).write_text(json.dumps(dict(plan, run_id=m["run_id"], manifest_digest=m["digest"]), indent=1, sort_keys=True) + "\n", encoding="utf-8")
            print(f"WORKERS={plan['workers']} THREADS={plan['threads_per_worker']} LIMITED_BY={plan['limited_by']}")
            return 0
        if a.cmd == "node-size":
            m = load(a.manifest, a.trusted_sha256)
            w, vol = node_disk_gb(m["envelope"], a.vcpus, a.mem_gb)
            print(f"WORKERS={w} VOLUME_GB={vol}")
            return 0
        if a.cmd == "queue-ok":
            m = load(a.manifest)
            v = m["packs"].get(a.pack)
            if v is None or sha256_file(a.queue) != v["queue_sha256"]:
                print(f"refused: {a.queue} is not the manifest's queue of {a.pack}", file=sys.stderr)
                return 1
            if a.sample is not None and sha256_file(a.sample) != v["sample_sha256"]:
                print(f"refused: {a.sample} is not the manifest's verify sample of {a.pack}", file=sys.stderr)
                return 1
            return 0
        print(sha256_file(a.file))
        return 0
    except (ManifestRefused, OSError, ValueError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
