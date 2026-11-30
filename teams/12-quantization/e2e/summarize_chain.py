#!/usr/bin/env python3
"""The results document of the chain, written from its files: stages and hashes, the packaged files, scores and rollout mismatch.

    python summarize_chain.py --chain chain.json --release release.json --paired paired.md --scores scores_long.json \\
        --environment environment.json --out RESULTS.md

Every number is read from chain.json (which carries the hashes and the attached scores), release.json, scores_long.json and the
paired table that eval_wide's `paired.py` wrote (copied line for line, not retyped). Refuses a chain that does not verify.
"""
from __future__ import annotations

import argparse, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chain as ch  # noqa: E402


def pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def stage_rows(chain: dict) -> list[str]:
    rows = ["| # | Stage | Format | Tool | Inputs | Outputs |", "|---|---|---|---|---|---|"]
    for i, s in enumerate(chain["stages"]):
        ins = f"{len(s['inputs'])} file(s), first `{s['inputs'][0]['name']}` ({s['inputs'][0]['sha256'][:12]})"
        outs = f"{len(s['outputs'])} file(s), first `{s['outputs'][0]['name']}` ({s['outputs'][0]['sha256'][:12]})"
        rows.append(f"| {i} | {s['stage']} | {s.get('format', '')} | {s['tool']} | {ins} | {outs} |")
    return rows


def file_rows(rel: dict) -> list[str]:
    rows = ["| File | Stage | Kept as a file | Bytes | sha256 |", "|---|---|---|---:|---|"]
    for f in rel["files"]:
        kept = "yes" if f.get("kept") else ("no (hash only)" if "kept" in f else "-")
        rows.append(f"| `{f['file']}` | {f['stage']} | {kept} | {f['bytes']:,} | `{f['sha256']}` |")
    return rows


def paired_lines(text: str) -> list[str]:
    return [l for l in text.splitlines() if l.startswith("|")]


def score_rows(scores: list[dict]) -> list[str]:
    tasks = sorted({s["task"] for s in scores})
    fmts = [f for f in ("bf16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M") if any(s["format"] == f for s in scores)]
    by = {(s["format"], s["task"]): s for s in scores}
    rows = ["| Format | " + " | ".join(f"{t} (n)" for t in tasks) + " | Guard |", "|---|" + "---|" * len(tasks) + "---|"]
    for f in fmts:
        cells = [f"{by[(f, t)]['score']} ({by[(f, t)]['n']:,})" for t in tasks]
        guards = sorted({by[(f, t)]["guard"] for t in tasks})
        rows.append(f"| {f} | " + " | ".join(cells) + f" | {', '.join(guards)} |")
    return rows


def rollout_rows(block: dict) -> list[str]:
    rows = ["| Format | Outside [0.8, 1.2] (95% interval) | k3 (95% interval) | Top-1 (95% interval) |", "|---|---|---|---|"]
    for name, r in block["formats"].items():
        o, k, t = r["outside_ci95"], r["k3_ci95"], r["top1_ci95"]
        rows.append(f"| {name} | {pct(r['outside'])} [{pct(o[0])}, {pct(o[1])}] | {r['k3']:.5f} [{k[0]:.5f}, {k[1]:.5f}] | {pct(r['top1_agreement'])} [{pct(t[0])}, {pct(t[1])}] |")
    return rows


def gpu_label(env: dict) -> str:
    lines = [l for l in env.get("gpu", "").splitlines() if l.strip()]
    return f"{len(lines)} x {lines[0].split(',')[0]}" if lines else "GPU"


_CI = re.compile(r"([+-]\d+\.\d) \(([+-]\d+\.\d) to ([+-]\d+\.\d)\)")


def paired_rows(paired: str) -> list[dict]:
    """The rows of paired.py's table: format, task, n, difference, interval, p. The printed numbers carry their sign, also a rounded zero
    ("-0.0" is a negative number below 0.05 in size), so an interval is read as excluding zero when both ends have the same sign."""
    rows = []
    for line in paired.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 8 or cells[0] in ("Format", "---") or not (m := _CI.fullmatch(cells[5])):
            continue
        lo, hi = m.group(2), m.group(3)
        rows.append({"format": cells[0], "task": cells[1], "diff": m.group(1), "lo": lo, "hi": hi, "ci": cells[5], "p": cells[7],
                     "excludes_zero": (hi.startswith("-")) or (lo.startswith("+"))})
    return rows


def reading_notes(paired: str, chain: dict) -> list[str]:
    notes = []
    ex = [r for r in paired_rows(paired) if r["excludes_zero"]]
    if ex:
        notes.append("Intervals that exclude zero in the paired table (a measured difference from bf16, whatever the p < 0.01 rule says): "
                     + "; ".join(f"{r['format']} {r['task']} {r['ci']}, p {'< 0.001' if r['p'] == '0.000' else r['p']}" for r in ex) + ".")
    q6 = [r for r in ex if r["format"] == "Q6_K" and r["task"] == "mmlu"]
    if q6:
        notes.append(f"Q6_K passes `docs/bitwidth_proposal.md`'s rule (an MMLU p below 0.01 fails; here p {q6[0]['p']}), but its MMLU interval excludes zero: it is a small measured loss, "
                     "not a zero as for Q8_0. The proposal names Q6_K as the candidate when size matters; on its three earlier Q6_K models the MMLU p was 1.00, 0.47 and 0.50.")
    for key in ("rollout_mismatch_w8a16", "rollout_mismatch_gguf"):
        b = chain.get("scores", {}).get(key)
        for name, r in (b or {}).get("formats", {}).items():
            lo, hi = r["k3_ci95"]
            if lo <= b["limit_k3"] <= hi:
                notes.append(f"{name}: the rollout k3 {r['k3']:.5f} has a 95% interval [{lo:.5f}, {hi:.5f}] that straddles Team 10's limit of {b['limit_k3']}: the data do not say whether it is under the limit.")
    return notes


def render(chain: dict, rel: dict, paired: str, scores: list[dict], env: dict) -> str:
    L = [f"# One checkpoint to packaged files: {chain['model']} @ `{chain['revision'][:12]}`", "",
         f"**Run:** Kaggle ({gpu_label(env)}), notebook `{env.get('notebook_version')}`, "
         f"{env.get('started')} to {env.get('finished')}, run by {env.get('run_by')}. One checkpoint, one seed, MMLU and ARC-Challenge only (full splits). "
         "Every number below is read from `chain.json`, `release.json`, `scores_long.json` and `paired.md`.", "",
         "## The chain", "", "Each stage's inputs are the outputs of an earlier stage or files of the checkpoint, byte for byte (sha256); `chain.py verify` checks it.", ""]
    L += stage_rows(chain)
    ck = rel["checkpoint"][0]
    L += ["", f"Checkpoint: `{ck['file']}` {ck['bytes']:,} bytes, sha256 `{ck['sha256']}`, equal to the sha256 Hugging Face lists for revision `{chain['revision']}`.", "",
          "## The files", "", f"{rel.get('kept_in', '')}", ""]
    L += file_rows(rel)
    L += ["", "## GGUF scores against bf16 (llama.cpp b11669, llama-cpp-python, guard checks 1 to 4 at their defaults)", ""]
    L += score_rows(scores)
    L += ["", "Paired against bf16 on the same items (differences in points, McNemar test), from `paired.md`:", ""] + paired_lines(paired)
    notes = reading_notes(paired, chain)
    if notes:
        L += ["", "## Reading the tables", ""] + [f"- {n}" for n in notes]
    sc = chain.get("scores", {})
    if "rollout_mismatch_w8a16" in sc:
        b = sc["rollout_mismatch_w8a16"]
        L += ["", f"## Rollout mismatch of the W8A16 copy in vLLM, against the PyTorch bf16 reference (Team 10's limit: k3 {b['limit_k3']})", "", b.get("note", ""), ""] + rollout_rows(b)
    if "rollout_mismatch_gguf" in sc:
        b = sc["rollout_mismatch_gguf"]
        L += ["", "## Rollout mismatch of the GGUF samplers, against the PyTorch bf16 reference", "", b.get("note", ""), ""] + rollout_rows(b)
    L += ["", "## Limits", "",
          "- One checkpoint, one seed; MMLU and ARC-Challenge are English tasks (Belebele is left out: every request is truncated at the 4,096-token context with this tokenizer).",
          "- The bf16, Q6_K, Q5_K_M and Q4_K_M GGUFs were deleted after scoring; their hashes are in the chain. Only the Q8_0 GGUF and the W8A16 folder exist as files (private Kaggle dataset, lab tests only).",
          "- The W8A16 stage ran in another notebook; its input checkpoint was not hashed there. It is tied to the revision and to Hugging Face's sha256, and its outputs are those listed by that run's own manifest.",
          "- The rollout-mismatch scores come from separate notebooks (their GGUF files were not hashed; sizes match); they are attached to the chain, not produced by it.", ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for n in ("chain", "release", "paired", "scores", "environment", "out"):
        ap.add_argument(f"--{n}", required=True, type=Path)
    a = ap.parse_args()
    chain = json.loads(a.chain.read_text())
    bad = ch.problems(chain)
    if bad:
        sys.exit("the chain does not verify: " + "; ".join(bad))
    a.out.write_text(render(chain, json.loads(a.release.read_text()), a.paired.read_text(), json.loads(a.scores.read_text()), json.loads(a.environment.read_text())))
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
