#!/usr/bin/env python3
"""Team 10's results note for the short chain, written from short_chain.json (no number typed by hand).

    python make_note.py --report <results>/short_chain.json --report-md <results>/short_chain.md --pr-this <link> --pr-trainers <link> --out note.md

Layout follows results/dt_quantized_base.md and results/lab5_dt_muon_recompute.md: scope and limits first, what the numbers say, then the
generated report (tables and the exact reproduction command) as run_short_chain.py wrote it.
"""
from __future__ import annotations

import argparse, json, re, sys
from pathlib import Path


def micro_tokens(rep: dict) -> str:
    m = re.search(r"--micro-tokens (\d+)", rep.get("command", ""))
    return m.group(1) if m else "n/a"


def findings(rep: dict) -> list[str]:
    arms = rep["arms"]; names = [n for n in ("full", "lora", "dt") if n in arms]
    base = arms["base"]["eval"]
    out = []
    nll = ", ".join(f"{n} {arms[n]['eval']['target_nll']:.4f} ({arms[n]['eval']['target_nll_change_vs_base']:+.4f})" for n in names)
    out.append(f"**Every arm learns the slice.** Held-out target NLL, base {base['target_nll']:.4f}: {nll}. The mean training loss over the first 20 and the last 20 of "
               + "; ".join(f"{n} {arms[n]['sft']['mean_loss_first_20']:.4f} to {arms[n]['sft']['mean_loss_last_20']:.4f}" for n in names)
               + f" ({arms[names[0]]['sft']['steps']} equal steps each). The single-step first and last losses in the table are single batches and noisy: use the means and the held-out NLL.")
    if all("text_bpb_change_vs_base" in arms[n]["eval"] for n in names):
        ch = {n: arms[n]["eval"]["text_bpb_change_vs_base"] for n in names}
        out.append(f"**Forgetting check (WikiText-2 bits per byte against the base model's {base['text_bpb']:.4f}):** "
                   + ", ".join(f"{n} {ch[n]:+.4f}" for n in names) + ". "
                   + ("Full fine-tuning moved it most. " if max(ch, key=lambda k: abs(ch[k])) == "full" else "")
                   + "The arms used different learning rates and learned different amounts, one seed, one text: read it as a direction, not a test.")
    mem = ", ".join(f"{n} {arms[n]['sft']['cuda_peak_allocated_mb'] / 1000:.1f} GB" for n in names)
    sh = ", ".join(f"{n} {100 * arms[n]['sft']['optim_step_share']:.1f}%" for n in names)
    sec = ", ".join(f"{n} {arms[n]['sft']['train_seconds']:.0f} s" for n in names)
    out.append(f"**Cost on one T4 (fp32, micro-batches of up to {micro_tokens(rep)} tokens):** peak CUDA memory {mem}; the optimizer's share of the step {sh}; training time {sec}.")
    if "dt" in arms:
        di, df = arms["dt"]["sft"]["deletion_at_init"], arms["dt"]["sft"]["deletion_final"]
        out.append(f"**DT:** {di['deleted']:,} of {di['targeted']:,} targeted gate_proj weights deleted at init ({100 * di['deleted_frac_of_targeted']:.3f}%) and {df['deleted']:,} after "
                   f"{arms['dt']['sft']['steps']} steps ({100 * df['deleted_frac_of_targeted']:.3f}%).")
    checks = {n: all(arms[n]["sft"]["checks"].values()) for n in names}
    out.append("**Harness checks:** " + ("every trainer check passed for every arm (reload parity: the saved model reloads bit for bit; frozen weights unchanged for LoRA and DT; bake parity for DT)"
               if all(checks.values()) else "FAILED: " + ", ".join(n for n, v in checks.items() if not v))
               + "; RL: " + ("every run resumed from its saved state at the step where leg 1 ended" if all(a["rl"]["resume_ok"] for a in arms.values()) else "A RESUME DID NOT MATCH") + ".")
    rl = {n: a["rl"]["heldout_change"] for n, a in arms.items()}
    sig = [n for n, c in rl.items() if c.get("ci_excludes_zero")]
    out.append("**RL (toy verifiable task, " + f"{arms['base']['rl']['steps']} objective_v1 steps):** held-out reward change "
               + ", ".join(f"{n} {c['diff']:+.3f}" for n, c in rl.items()) + "; "
               + ("no interval excludes zero, so no measurable change in any arm." if not sig else f"the interval excludes zero for: {', '.join(sig)}.")
               + " The rewards are near the toy task's chance level; this run shows that the loop, the checkpoint and the resume work, not that RL helps here.")
    out.append("**No router freeze test:** the model is dense, so the RL loop records `dense model: no router`; a MoE stand-in is needed for that check.")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", required=True, type=Path); ap.add_argument("--report-md", required=True, type=Path)
    ap.add_argument("--pr-this", required=True); ap.add_argument("--pr-trainers", default=None); ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    rep = json.loads(a.report.read_text())
    md = a.report_md.read_text().split("\n", 1)[1].lstrip("\n")                                    # the generated report without its first heading
    head = ["# Short SFT comparison and DT-then-RL rehearsal on Qwen2.5-Coder-0.5B (Team 12 for Team 10, TSAI's 30 Nov task)", "",
            "**Scope and limits:** a short end-to-end rehearsal on a small public model, not a result about which method is better and not the dry run 2 comparison: Qwen2.5-Coder-0.5B, "
            "a 2,000-row Dolly slice in Qwen's chat template (public stand-in: no code, no Indic), 150 equal optimizer steps per arm, one seed, each arm at its own learning rate, an RL run of "
            "30 steps on the toy verifiable task from each arm. Team 10's own trainers (`sft/bench/train.py`, `rl-loop/train.py`, commit "
            f"`{rep.get('g10_commit')}`); the glue and the notebook are in {a.pr_this}." + (f" For the RL-method comparison on real math, see {a.pr_trainers}." if a.pr_trainers else ""), "",
            "## What the numbers say", ""] + [f"- {f}" for f in findings(rep)] + ["", "## The generated report", "", md]
    a.out.write_text("\n".join(head))
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
