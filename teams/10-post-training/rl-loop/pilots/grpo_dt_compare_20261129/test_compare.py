"""The GRPO comparison's report reproduces the note's numbers from the committed evidence, and the three arms differ
only in their method settings (CPU, no Modal, no network)."""
import ast
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("grpo_compare_report", HERE / "report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def arm_config():
    """modal_app.arm_config without importing modal (the module builds a Modal image at import)."""
    tree = ast.parse((HERE / "modal_app.py").read_text())
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == "arm_config")
            or (isinstance(n, ast.Assign) and {t.id for t in n.targets if isinstance(t, ast.Name)} & {"MODEL", "WEIGHTS"})]
    ns = {}
    exec(compile(ast.Module(keep, []), "modal_app.py", "exec"), ns)  # noqa: S102
    return ns["arm_config"]


def test_arms_differ_only_in_method_settings():
    cfg = {arm: arm_config()(arm, 40, 1234, 64, 8, 1024, "/h", 10, 2, f"/out/{arm}", 1.0e-5) for arm in report.ARMS}
    for arm in ("lora", "dt"):
        a, b = json.loads(json.dumps(cfg["full"])), json.loads(json.dumps(cfg[arm]))
        for c in (a, b):
            c.pop("out_dir")
            for k in ("lr", "lora", "dt"):
                c["train"].pop(k, None)
        assert a == b, arm
    assert cfg["full"]["train"]["lr"] == 1.0e-6 and cfg["lora"]["train"]["lr"] == 1.0e-5
    assert cfg["dt"]["train"]["lr"] == 3.0e-4 and cfg["dt"]["train"]["dt"]["alpha_steps"] == 40


def test_committed_configs_match_arm_config():
    # the YAMLs the arms actually ran with = arm_config for the same arguments, apart from run paths
    for arm in report.ARMS:
        ran = report.load(report.EVIDENCE)[arm]["cfg"]
        want = arm_config()(arm, 40, 1234, 64, 8, 1024, "/h", 10, 2, "/o", 1.0e-5)
        for c in (ran, want):
            c.pop("out_dir")
            c["task"].pop("train_ids"), c["task"].pop("heldout_ids")
            for k in ("state_dir", "state_every", "deadline_unix"):
                c["train"].pop(k, None)
        assert ran == want, arm


def test_paired_rows_must_cover_the_same_steps():
    a = [{"step": 1, "train_reward": 0.5}, {"step": 2, "train_reward": 0.5}]
    for b in ([{"step": 1, "train_reward": 0.5}],                                    # a step missing
              [{"step": 1, "train_reward": 0.5}, {"step": 3, "train_reward": 0.5}]):  # same length, other steps
        with pytest.raises(ValueError):
            report.paired_diff(a, b, 1, 3)


def test_report_prints_the_notes_numbers(tmp_path, capsys):
    train_ids = (report.EVIDENCE / "train_ids_screened.txt").read_text().split()
    drop = tmp_path / "drop.json"
    drop.write_text(json.dumps({"flagged_docs": [{"doc_id": train_ids[0], "item_ids": ["math:test:1"]},
                                                 {"doc_id": "not-in-our-sets", "item_ids": ["mmlu_pro:test:2"]}]}))
    report.main(["--v3-drop-list", str(drop)])
    out = capsys.readouterr().out
    for line in ("full: 0: 2.9%, 10: 3.1%, 20: 2.7%, 30: 3.7%, 40: 3.9% | change +1.0 pt (-1.2 to +3.1)",
                 "lora: 0: 2.9%, 10: 2.0%, 20: 2.5%, 30: 2.9%, 40: 3.1% | change +0.2 pt (-2.0 to +2.3)",
                 "dt: 0: 2.9%, 10: 3.3%, 20: 3.7%, 30: 1.6%, 40: 3.9% | change +1.0 pt (-1.2 to +2.9)",
                 "problems solved at least once across the five checkpoints: full 49, lora 50, dt 51 of 256",
                 "a true change would be caught 80% of the time only from about 3.1 pt",
                 "full: steps 1-10 / 11-20 / 21-30 / 31-40: 12.5% / 14.8% / 15.7% / 20.1% | climb (31-40 minus 1-10) +7.6 pt,"
                 " 31-40 minus step 1 +6.3 pt",
                 "lora: step 1 0.00081; by 10-step block 0.00076 / 0.00076 / 0.00074 / 0.00073",
                 "dt vs full, per kept token: old log-probs 9.8% less, update 27.7% less, old log-probs + update + sync 23.7% less",
                 "lora vs full, per kept token: old log-probs 4.6% more, update 19.7% less, old log-probs + update + sync 13.9% less",
                 "full - lora: steps 1-10 +0.5 pt (-0.3 to +1.6), steps 31-40 +5.7 pt (+4.2 to +7.3), gap grew +5.2 pt (+3.4 to +7.0)",
                 "dt - lora: steps 1-10 +2.0 pt (+1.4 to +2.5), steps 31-40 +4.3 pt (+3.3 to +5.4), gap grew +2.4 pt (+1.2 to +3.6)",
                 "full - dt: steps 1-10 -1.5 pt (-2.5 to -0.4), steps 31-40 +1.3 pt (-0.2 to +3.0), gap grew +2.8 pt (+0.9 to +4.8)",
                 "step-1 rollouts identical in full and lora (same base, prompts, seed): True",
                 "lora vs full: step time 12.5% less, update 26.8% less, old log-probs + update + sync 21.7% less, peak memory 47.6% less",
                 "dt vs full: step time 6.7% less, update 24.5% less, old log-probs + update + sync 20.2% less, peak memory 36.2% less",
                 "13.1 MB as a packed bitmap, 0.78 MB as int32 indices of the 195,237 deleted weights",
                 "end: 195,237 of 104,595,456 gate weights deleted = 0.1867% (0.0395% of all 494,032,768 weights)",
                 "45,649 to deleted, 42,542 back; net +3,107",
                 "lora: ok True | 0.0007 / 14.5401 / 0.0079 / 0.0011 | unsynced/synced 1,829x, synced/before 11.4x",
                 "main3 per arm: full 1.62 (1.45 h), lora 1.45 (1.30 h), dt 1.55 (1.39 h)",
                 "all runs: 6.19, of which 0.47 estimated",
                 "train_ids_screened.txt (439): 1 flagged, benchmarks ['math']",
                 "heldout_ids.txt (256): 0 flagged",
                 "full - lora by 10-step block: +0.5 / +1.6 / +3.0 / +5.7 pt",
                 "dt - lora by 10-step block: +2.0 / +2.8 / +4.0 / +4.3 pt",
                 "545 / 1,756 = 31.0% (selected on these draws); a fresh draw at step 1 gives 13.9%",
                 "full: step 1 100.00%, step 40 100.00%", "lora: step 1 50.00%, step 40 100.00%",
                 "dt: step 1 8.81%, step 40 0.21%",
                 "fp32 master copies of the trained values: full 494,032,768, lora 2,199,552, dt 0",
                 "full 10,750 tok/s, lora 10,678 tok/s, dt 9,416 tok/s; highest / lowest 1.142",
                 "per-step flips by 10-step block: 59,829 / 20,125 / 6,586 / 1,651 (68% in steps 1-10)",
                 "full: kl 0: 0.0000, 10: 0.0008, 20: 0.0018, 30: 0.0040, 40: 0.0070 | cut off at max_new 25.4%, 25.6%,"
                 " 23.2%, 19.9%, 19.7%",
                 "cut off at max_new 28.7%, 25.6%, 23.1%, 22.9%, 25.0%",
                 "cut off at max_new 25.4%, 27.7%, 27.9%, 25.6%, 26.2%"):
        assert line in out, line
    assert out.count("ok True") == 3


def test_forgetting_refuses_reports_that_measured_different_things(tmp_path, capsys):
    for f in list(report.EVIDENCE.glob("forget_*.json")) + [report.EVIDENCE / "forgetting_models.txt"]:
        (tmp_path / f.name).write_text(f.read_text())
    report.forgetting(tmp_path)  # the committed reports agree with each other and with the built models
    out = capsys.readouterr().out
    for line in ("base: 0.9154",
                 "full: 0.9154, change +0.0000 (+0.00%)",
                 "lora: 0.9154, change +0.0000 (+0.00%)",
                 "dt: 0.9173, change +0.0019 (+0.21%) | groups english +0.0008, code +0.0004, indic_mean +0.0024",
                 "15 of 15 slices up, from code +0.0004 to or +0.0071 | no forgetting by the 0.05 rule",
                 "9 of 15 slices up, from kn -0.0018 to math +0.0012"):
        assert line in out, line
    for key, value in (("heldout_sha256", "0" * 64), ("tokenizer_sha256", "2" * 64), ("device", "mps"),
                       ("model_safetensors_sha256", "1" * 64)):
        r = json.loads((report.EVIDENCE / "forget_dt.json").read_text())
        (r["forgetting"] if key == "heldout_sha256" else r)[key] = value
        (tmp_path / "forget_dt.json").write_text(json.dumps(r))
        with pytest.raises(ValueError, match="forget_dt.json"):
            report.forgetting(tmp_path)
    r = json.loads((report.EVIDENCE / "forget_dt.json").read_text())  # a rise past the limit is called forgetting
    r["forgetting"]["bpb_all"] += 0.06
    (tmp_path / "forget_dt.json").write_text(json.dumps(r))
    capsys.readouterr()
    report.forgetting(tmp_path)
    dt_line = capsys.readouterr().out.split("\n  dt: ")[1].splitlines()[0]
    assert dt_line.startswith("0.9773, change +0.0619") and dt_line.endswith("| FORGETTING by the 0.05 rule"), dt_line
