"""Build the source registry: one row per dataset of the 7 Dec decisions, bound to the executable pieces (packs, cleaner, converter, stage file,
pack table, adapter), and say for each ACTIVE row whether it can run. `preflight.py` refuses an ACTIVE row that is not READY, before any download.

  python3 build_registry.py            writes source_registry_v1.csv next to this file
A CORE or PILOT row with no executable route (no pack, converter, cleaner scope or adapter) is HELD_NO_ROUTE: inactive, with the reason listed, until the route is registered.
Statuses: CORE and PILOT are active (a PILOT only up to its ceiling); RESERVE is inactive until promoted; HOLD, DEFER, UTILITY and EVAL never train.
"""
import csv
import importlib.util
import json
import pathlib
import re

import admission

HERE = pathlib.Path(__file__).resolve().parent
TEAMS = HERE.parents[1]
ROLE_NO_TRAIN = {"HOLD", "DEFER", "UTILITY", "EVAL"}
PILOT_CEILING = {"bytes": 5_000_000_000, "tokens": 500_000_000}   # a PILOT is a bounded trial until a promotion is recorded
# post-training adapters that exist in teams/10-post-training (adapters/post_adapters.py, sft/convert.py): dataset id (lower case) -> adapter
ADAPTERS = {
    "nvidia/nemotron-sft-instruction-following-chat-v4": "convert.ADAPTERS sft-chat-nemotron-chat-v4 (registered once its licence row exists, #1608)",
    "nvidia/when2call": "convert.ADAPTERS sft-agentic-when2call (#1635)",
    "open-thoughts/openthoughts3-1.2m": "convert.ADAPTERS sft-stem-code-openthoughts3",
    # code and agentic SFT sets whose adapter is in sft/convert.py ADAPTERS (added 16 Dec 2026)
    "agent-ark/toucan-1.5m": "convert.ADAPTERS sft-agentic-toucan",
    "bigcode/self-oss-instruct-sc2-exec-filter-50k": "convert.ADAPTERS sft-code-self-oss-instruct",
    "internlm/swe-fixer-train-110k": "convert.ADAPTERS sft-code-swe-fixer",
    "ise-uiuc/magicoder-oss-instruct-75k": "convert.ADAPTERS sft-code-magicoder-oss",
    "m-a-p/codefeedback-filtered-instruction": "convert.ADAPTERS sft-code-codefeedback",
    "microsoft/rstar-coder": "convert.ADAPTERS sft-rl-code-rstar-coder",
    "nebius/swe-rebench-openhands-trajectories": "convert.ADAPTERS sft-code-swe-rebench-openhands",
    "nvidia/nemotron-agentic-v1": "convert.ADAPTERS sft-agentic-nemotron-agentic-v1",
    "nvidia/nemotron-cascade-sft-swe": "convert.ADAPTERS sft-code-nemotron-cascade-swe",
    "nvidia/nemotron-sft-agentic-v2": "convert.ADAPTERS sft-agentic-nemotron-sft-agentic-v2-tool-calling",
    "nvidia/nemotron-sft-cuda-v1": "convert.ADAPTERS sft-code-nemotron-cuda",
    "nvidia/nemotron-sft-opencode-v1": "convert.ADAPTERS sft-code-nemotron-opencode",
    "nvidia/nemotron-sft-swe-v3": "convert.ADAPTERS sft-code-nemotron-swe-v3",
    "nvidia/nemotron-terminal-corpus": "convert.ADAPTERS sft-code-nemotron-terminal",
    "nvidia/open-swe-traces": "convert.ADAPTERS sft-code-open-swe-traces",
    "nvidia/opencodeinstruct": "convert.ADAPTERS sft-code-opencodeinstruct",
    "nvidia/opencodereasoning": "convert.ADAPTERS sft-code-opencodereasoning",
    "nvidia/opencodereasoning-2": "convert.ADAPTERS sft-code-opencodereasoning-2",
    "nvidia/swe-hero-openhands-trajectories": "convert.ADAPTERS sft-code-swe-hero-openhands",
    "nvidia/swe-zero-openhands-trajectories": "convert.ADAPTERS sft-code-swe-zero-openhands",
    "open-r1/codeforces-cots": "convert.ADAPTERS sft-code-codeforces-cots",
    "oss-codes/coding-conversational-dataset-indic": "convert.ADAPTERS sft-indic-code-oss-codes-coding",
    "oss-codes/computer-science-conversational-dataset-indic": "convert.ADAPTERS sft-indic-code-oss-codes-cs",
    "personalailab/afm-codeagent-sft-dataset": "convert.ADAPTERS sft-code-afm-codeagent",
    "swe-bench/swe-smith-trajectories": "convert.ADAPTERS sft-agentic-swe-smith-trajectories",
    "swe-gym/openhands-sft-trajectories": "convert.ADAPTERS sft-code-swe-gym-trajectories",
    "teknium/openhermes-2.5": "convert.ADAPTERS sft-chat-openhermes-2-5",
    "open-r1/mixture-of-thoughts": "convert.ADAPTERS sft-reasoning-mixture-of-thoughts-all",
    "primeintellect/synthetic-1": "convert.ADAPTERS sft-reasoning-synthetic-1",
    "open-thoughts/openthoughts2-1m": "convert.ADAPTERS sft-reasoning-openthoughts2-1m-all",
    "glaiveai/glaive-function-calling-v2": "convert.ADAPTERS sft-agentic-glaive-function-calling-v2",
    "nousresearch/hermes-function-calling-v1": "convert.ADAPTERS sft-agentic-hermes-function-calling-v1",
    "team-ace/toolace": "convert.ADAPTERS sft-agentic-toolace",
    # Only a REGISTERED converter counts (sft/convert.py ADAPTERS). Helper functions in post_adapters.py (when2call_config, helpsteer3_pair,
    # rstar_seed_sft_positive, problem_family) are not adapters: a source that has only a helper stays HELD_NO_ROUTE (audit PT-009).
}


def load_cleaner():
    p = TEAMS / "01-data-a" / "spec_v1_5" / "clean.py"
    spec = importlib.util.spec_from_file_location("clean_v15", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def adapter_exists(text):
    """Every dotted name 'module.function' in the adapter text must be a def in teams/10-post-training; a text with 'no ... yet' is not an adapter."""
    if " yet" in text:
        return False
    m = re.search(r"convert\.ADAPTERS ([\w.-]+)", text)
    if m:   # a registered SFT converter: its set id is in the licence table (that is what registers it) and in sft/convert.py
        lic = (TEAMS / "10-post-training" / "licences" / "licence_table.md").read_text(encoding="utf-8")
        conv = (TEAMS / "10-post-training" / "sft" / "convert.py").read_text(encoding="utf-8")
        return f"| {m.group(1)} |" in lic and m.group(1) in conv
    names = re.findall(r"post_adapters\.(\w+)", text)
    src = (TEAMS / "10-post-training" / "adapters" / "post_adapters.py").read_text(encoding="utf-8")
    return bool(names) and all(re.search(rf"^def {n}\b", src, re.M) for n in names)


def file_manifest_packs():
    """{hub_id lower: {pack_id}} from the per-file source lists."""
    out = {}
    for f in sorted((TEAMS / "02-data-b" / "supply").glob("source_list_v1_files*.csv")):
        with f.open(encoding="utf-8", newline="") as s:
            for r in csv.DictReader(s):
                if r.get("hub_id") and r.get("pack_id"):
                    out.setdefault(r["hub_id"].lower(), set()).add(r["pack_id"])
    return out


H40, H64 = re.compile(r"[0-9a-f]{40}"), re.compile(r"[0-9a-f]{64}")


def pack_admission(packs):
    """V3-PK-008: per pack, can the real admission gate (registry/admission.py) pass it on its file list and caps row? {pack: [reasons]}; an empty
    list means admitted-source-ready. These are the same four data tests admission.build applies (caps row queued=yes, positive cap, 64-hex sha256, 40-hex
    revision) and the held-packs list (admission.held_packs); tests/test_registry.py checks that both agree on the committed registry. Note limits.py (make-queue --registry) admits by status READY and
    admission.build then refuses the rest, so `active` here is the planning view, the gate is the authority. Route-ready (status READY) says the code exists; this says the data prerequisites do. Nothing is downloaded."""
    caps = {}
    with (TEAMS / "02-data-b" / "supply" / "source_list_v1_caps_10t.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("pack_id"):
                caps[r["pack_id"]] = r
    files = {}
    for f in sorted((TEAMS / "02-data-b" / "supply").glob("source_list_v1_files*.csv")):
        with f.open(encoding="utf-8", newline="") as s:
            for r in csv.DictReader(s):
                if r.get("pack_id"):
                    files.setdefault(r["pack_id"], []).append(r)
    held = admission.held_packs()
    out = {}
    for p in packs:
        why, c = [], caps.get(p)
        if p in held:
            why.append(f"held by Data A: {held[p]}")
        try:
            cap = float((c or {}).get("cap_tokens_b", "") or "x")
        except ValueError:
            cap = None
        if not c or (c.get("queued") or "").strip().lower() != "yes":
            why.append("caps row not queued")
        if cap is None or cap <= 0:
            why.append("no positive cap")
        rows = files.get(p, [])
        bad = sum(1 for x in rows if not H64.fullmatch((x.get("sha256") or "").strip()) or not admission.revision_ok((x.get("revision") or "").strip(), x.get("url")))
        if not rows:
            why.append("no file rows")
        elif bad:
            why.append(f"{bad} of {len(rows)} files lack a 64-hex sha256 or 40-hex revision")
        out[p] = why
    return out


ID_FIXES = json.loads((HERE / "id_fixes_17dec.json").read_text(encoding="utf-8"))   # dataset ids that are not real Hub repos, with the evidence and the real id


def build():
    cleaner = load_cleaner()
    converters = json.loads((TEAMS / "02-data-b" / "pipeline" / "pack_converters_v1.json").read_text())["packs"]
    pack_table = json.loads((TEAMS / "01-data-a" / "shards" / "pack_table.json").read_text())["packs"]
    stages = {p.stem.replace("stages_top1m_", "") for p in (TEAMS / "02-data-b" / "pipeline" / "stages_packs").glob("stages_top1m_*.json")}
    packs_of = file_manifest_packs()
    rows = []
    with (HERE / "dataset_decisions_7dec.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            ds, dec = r["dataset"].strip(), r["decision"].strip()
            key = ds.lower()
            packs = sorted(packs_of.get(key, ()))
            active = dec in ("CORE", "PILOT")
            problems = []
            if packs:
                for p in packs:
                    if p not in cleaner._FAMILY:
                        problems.append(f"pack {p} is not in the cleaner registry")
                    if p not in pack_table:
                        problems.append(f"pack {p} has no pack_table row")
                    if p not in stages and p not in converters and not p.startswith("ind-"):
                        problems.append(f"pack {p} has no converter row or stage file")
            adapter = ADAPTERS.get(key, "")
            if adapter and not adapter_exists(adapter):
                problems.append(f"adapter {adapter!r} does not resolve to code")
                adapter = ""
            if not packs and not adapter:
                problems.append("no pack in the file manifests and no post-training adapter")
            if not active:
                status = "INACTIVE" if dec == "RESERVE" else "NOT_FOR_TRAINING"
            else:
                status = "READY" if not problems else "HELD_NO_ROUTE"
            adm = pack_admission(packs) if status == "READY" else {}
            admitted = [p for p, w in adm.items() if not w]
            adm_block = " | ".join(f"{p}: {'; '.join(w)}" for p, w in adm.items() if w)
            rows.append({
                "dataset_id": ds, "decision": dec, "active": "yes" if status == "READY" and (admitted or not packs) else "no", "recommended_stage": r.get("recommended_stage", ""),
                "packs": ";".join(packs), "adapter": adapter, "status": status, "blockers": " | ".join((problems if active else []) + ([ID_FIXES[key]] if key in ID_FIXES else [])) if (active or key in ID_FIXES) else "",
                "pilot_ceiling_bytes": PILOT_CEILING["bytes"] if dec == "PILOT" else "", "pilot_ceiling_tokens": PILOT_CEILING["tokens"] if dec == "PILOT" else "",
                "revision_pin": r.get("revision_pin", ""), "licence_note": r.get("reviewed_license_note", ""),
                "admitted_packs": ";".join(admitted), "admission_blockers": adm_block,
            })
    return rows


def main():
    rows = build()
    out = HERE / "source_registry_v1.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    held = [r for r in rows if r["status"] == "HELD_NO_ROUTE"]
    lines = ["# Decided CORE/PILOT sources with no executable route yet (inactive until a route is registered)", "",
             "Generated by build_registry.py from source_registry_v1.csv. Do not edit by hand.", "", "| Decision | Dataset | Missing |", "|---|---|---|"]
    lines += [f"| {r['decision']} | {r['dataset_id']} | {r['blockers']} |" for r in held]
    (HERE / "HELD_NO_ROUTE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    from collections import Counter
    print(len(rows), "rows", dict(Counter((r["decision"], r["status"]) for r in rows)))


if __name__ == "__main__":
    main()
