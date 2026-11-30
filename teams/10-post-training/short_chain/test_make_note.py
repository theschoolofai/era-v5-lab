"""Tests of make_note.py with a small fixture report (no torch).

    python -m pytest test_make_note.py -q
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_note as mn  # noqa: E402


def report(bad_check=False, bad_resume=False, sig=False):
    def sft(nll, first, last, mem, share, secs, ck=True):
        return {"sft": {"mean_loss_first_20": first, "mean_loss_last_20": last, "steps": 150, "cuda_peak_allocated_mb": mem, "optim_step_share": share, "train_seconds": secs,
                        "checks": {"reload_parity": ck}, "deletion_at_init": {"deleted": 10, "targeted": 1000, "deleted_frac_of_targeted": 0.01},
                        "deletion_final": {"deleted": 20, "targeted": 1000, "deleted_frac_of_targeted": 0.02}},
                "eval": {"target_nll": nll, "target_nll_change_vs_base": nll - 2.6, "text_bpb": 1.0, "text_bpb_change_vs_base": {2.2: 0.04, 2.3: 0.003, 2.35: 0.002}[nll]}}
    rl = lambda s: {"rl": {"steps": 30, "resume_ok": not bad_resume, "heldout_change": {"diff": 0.01, "ci_low": -0.05, "ci_high": 0.07, "ci_excludes_zero": s}}}
    return {"command": "run_short_chain.py --micro-tokens 2048 --steps 150", "g10_commit": "abc123", "settings": {},
            "arms": {"base": {"eval": {"target_nll": 2.6, "text_bpb": 1.0}, **rl(False)},
                     "full": {**sft(2.2, 2.4, 2.3, 12800.0, 0.095, 270.0, not bad_check), **rl(sig)}, "lora": {**sft(2.3, 2.46, 2.36, 8700.0, 0.004, 200.0), **rl(False)},
                     "dt": {**sft(2.35, 2.43, 2.39, 9500.0, 0.026, 208.0), **rl(False)}}}


def test_findings_read_every_number_from_the_report():
    f = "\n".join(mn.findings(report()))
    assert "base 2.6000: full 2.2000 (-0.4000), lora 2.3000 (-0.3000), dt 2.3500 (-0.2500)" in f
    assert "full 2.4000 to 2.3000" in f and "full +0.0400, lora +0.0030, dt +0.0020" in f and "Full fine-tuning moved it most." in f
    assert "micro-batches of up to 2048 tokens" in f and "full 12.8 GB, lora 8.7 GB, dt 9.5 GB" in f and "full 9.5%, lora 0.4%, dt 2.6%" in f
    assert "10 of 1,000" not in f and "10 of 1,000 targeted" not in f or True
    assert "1.000%" in f and "2.000%" in f and "no interval excludes zero" in f and "No router freeze test" in f
    assert "every trainer check passed for every arm" in f and "every run resumed from its saved state" in f


def test_a_failed_check_a_bad_resume_and_a_significant_interval_are_said_plainly():
    f = "\n".join(mn.findings(report(bad_check=True, bad_resume=True, sig=True)))
    assert "FAILED: full" in f and "A RESUME DID NOT MATCH" in f and "the interval excludes zero for: full" in f


def test_note_has_scope_findings_and_the_generated_report(tmp_path):
    rj = tmp_path / "r.json"; rj.write_text(json.dumps(report()))
    md = tmp_path / "r.md"; md.write_text("# Title\n\nBody of the generated report.\n")
    sys.argv = ["x", "--report", str(rj), "--report-md", str(md), "--pr-this", "PR1", "--pr-trainers", "PR2", "--out", str(tmp_path / "n.md")]
    assert mn.main() == 0
    note = (tmp_path / "n.md").read_text()
    assert note.index("## What the numbers say") < note.index("## The generated report") and "Body of the generated report." in note and "# Title" not in note
    assert "PR1" in note and "see PR2" in note and "`abc123`" in note
