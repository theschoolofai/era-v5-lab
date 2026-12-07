"""Preflight: refuse to start a download when an ACTIVE source is not READY, or when a required local file, pin or artifact is missing.

  python3 preflight.py [--registry CSV] [--dict-dir D --encoder E --byte-table-dir B]
Without the artifact flags the artifacts are NOT checked (the output says so). Exit 0 only when: every ACTIVE row of source_registry_v1.csv is READY; no non-training row (HOLD, DEFER, UTILITY, EVAL) is active; every PILOT has ceilings;
the repo-local imports of the pipeline resolve; the pins file matches the cleaner on disk; and, with the artifact flags, the dictionary, encoder and byte table match their hashes.
"""
import argparse
import ast
import csv
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
TEAMS = HERE.parents[1]
REPO = TEAMS.parent
ENTRY_FILES = [
    "02-data-b/pipeline/stream_v1.py", "02-data-b/pipeline/general_to_part_v1.py", "02-data-b/pipeline/hub_to_part_v1.py",
    "01-data-a/pipeline/clean_job.py", "01-data-a/shards/shard_writer.py", "01-data-a/pipeline/finish_data_a.py",
    "06-performance/dataio/mixture/loader.py", "10-post-training/chat-format/render.py", "10-post-training/chat-format/splice_encode.py",
    "10-post-training/sft/convert.py", "10-post-training/rl-loop/train.py",
]
THIRD_PARTY = {"numpy", "pandas", "pyarrow", "scipy", "torch", "tokenizers", "ftfy", "pygments", "yaml", "transformers", "jinja2", "zstandard", "requests", "boto3", "botocore", "tqdm",
               "huggingface_hub", "datasets", "tree_sitter", "tree_sitter_language_pack", "vllm", "peft", "triton", "psutil", "pytest", "fsspec", "orjson", "xxhash", "regex", "sentencepiece", "safetensors"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def registry_problems(path=None):
    out = []
    with (path or HERE / "source_registry_v1.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            r = {k: (v or "").strip() for k, v in r.items()}
            r["decision"] = r["decision"].upper()
            r["active"] = r["active"].lower()
            if r["decision"] not in ("CORE", "PILOT", "RESERVE", "HOLD", "DEFER", "UTILITY", "EVAL"):
                out.append(f"{r['dataset_id']}: unknown decision {r['decision']!r}")
                continue
            if r["active"] not in ("yes", "no"):
                out.append(f"{r['dataset_id']}: active must be yes or no, got {r['active']!r}")
            if r["active"] == "yes" and r["decision"] not in ("CORE", "PILOT"):
                out.append(f"{r['dataset_id']}: {r['decision']} source is active")
            if r["decision"] in ("HOLD", "DEFER", "UTILITY", "EVAL") and r["active"] == "yes":
                out.append(f"{r['dataset_id']}: {r['decision']} source is active")
            if r["decision"] in ("CORE", "PILOT") and r["status"] not in ("READY", "HELD_NO_ROUTE"):
                out.append(f"{r['dataset_id']}: unknown status {r['status']}")
            if r["active"] == "yes" and r["status"] != "READY":
                out.append(f"{r['dataset_id']} ({r['decision']}): {r['blockers']}")
            if r["decision"] == "PILOT" and not (r["pilot_ceiling_bytes"] and r["pilot_ceiling_tokens"]):
                out.append(f"{r['dataset_id']}: PILOT without ceilings")
    return out


def import_problems():
    """Repo-local imports of the entry files that resolve to no file under teams/ (a flat script folder is searched like sys.path would)."""
    local = {p.stem for p in TEAMS.rglob("*.py")} | {p.name for p in TEAMS.rglob("*") if p.is_dir()}
    out = []
    for rel in ENTRY_FILES:
        path = TEAMS / rel
        if not path.exists():
            out.append(f"{rel}: file missing")
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else [node.module.split(".")[0]] if isinstance(node, ast.ImportFrom) and node.module and node.level == 0 else []
            for n in names:
                if n in local or n in THIRD_PARTY or n in sys.stdlib_module_names:
                    continue
                out.append(f"{rel}: imports {n}, found nowhere under teams/")
    return sorted(set(out))


def pin_problems():
    pins = json.loads((TEAMS / "02-data-b" / "pipeline" / "pins_v1.json").read_text())["pins"]
    got = sha256(TEAMS / "01-data-a" / "spec_v1_5" / "clean.py")
    return [] if pins["cleaner_sha256"] == got else [f"pins_v1.json cleaner_sha256 {pins['cleaner_sha256'][:12]} is not spec_v1_5/clean.py {got[:12]}"]


def artifact_problems(dict_dir, encoder, bt_dir):
    pins = json.loads((TEAMS / "02-data-b" / "pipeline" / "pins_v1.json").read_text())["pins"]
    out = []
    if encoder:
        got = sha256(encoder) if pathlib.Path(encoder).is_file() else "missing"
        if got != pins["encoder_sha256"]:
            out.append(f"encoder sha256 {got[:12]}, pin {pins['encoder_sha256'][:12]}")
    if dict_dir:
        m = pathlib.Path(dict_dir) / "MANIFEST.json"
        got = json.loads(m.read_text()).get("dictionary_sha256") if m.is_file() else "missing"
        if got != pins["dictionary_sha256"]:
            out.append(f"dictionary_sha256 {str(got)[:12]}, pin {pins['dictionary_sha256'][:12]}")
    if bt_dir:
        f = pathlib.Path(bt_dir) / "byte_table.sha256"
        got = sha256(f) if f.is_file() else "missing"
        if got != "5e8ba0108010c3c75944ad357e0763da610daf3d7240885ed3a0f08db58b1edb":
            out.append(f"byte_table.sha256 {got[:12]} is not the pin 5e8ba010")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", type=pathlib.Path)
    ap.add_argument("--dict-dir")
    ap.add_argument("--encoder")
    ap.add_argument("--byte-table-dir")
    a = ap.parse_args(argv)
    problems = {"registry": registry_problems(a.registry), "imports": import_problems(), "pins": pin_problems(), "artifacts": artifact_problems(a.dict_dir, a.encoder, a.byte_table_dir)}
    held = sum(1 for r in csv.DictReader((a.registry or HERE / "source_registry_v1.csv").open(encoding="utf-8", newline="")) if r["status"] == "HELD_NO_ROUTE")
    ok = not any(problems.values())
    checked = {"artifacts_checked": bool(a.dict_dir or a.encoder or a.byte_table_dir)}
    print(json.dumps({"ok": ok, "held_no_route": held, **checked, **{k: v for k, v in problems.items()}}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
