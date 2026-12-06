"""CPU checks for src/r1_rerun.py: the shape as a variable, the values used, and the three timers' records.

The timers themselves need a GPU; here subprocess.run is faked, so these run anywhere.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "src"))

import r1_rerun  # noqa: E402

pytestmark = pytest.mark.no_kronecker

STAGES = TEAM / "results/timing/r1_rerun/stages_used.json"


def test_set_alone_makes_one_stage_with_the_defaults():
    (st,) = r1_rerun.stages_from(None, {"width": "4096", "seq_len": "8192", "rows": "1", "layers": "24"})
    assert st == {"name": "set", "width": 4096, "seq_len": 8192, "rows": 1, "layers": 24, "lattn_heads": 1, "kegram_n": 3,
                  "hash_slots": 0}


@pytest.mark.parametrize("given", [{"d_model": 1024, "seq": 512, "batch": 2, "n_layer": 8},
                                   {"model_width": 1024, "sequence_length": 512, "batch_size": 2, "n_layers": 8}])
def test_the_other_spellings_of_the_keys_are_taken(given):
    st = r1_rerun.normalise(given, {}, 3)
    assert (st["name"], st["width"], st["seq_len"], st["rows"], st["layers"]) == ("stage3", 1024, 512, 2, 8)


def test_set_overrides_every_stage_of_the_list(tmp_path):
    f = tmp_path / "stages.json"
    f.write_text(json.dumps([{"name": "a", "width": 4096, "seq_len": 4096, "rows": 1, "layers": 24},
                             {"name": "b", "width": 2048, "seq_len": 2048, "rows": 4, "layers": 16}]))
    a, b = r1_rerun.stages_from(f, {"seq": "1024", "lattn_heads": "2"})
    assert (a["seq_len"], b["seq_len"], a["lattn_heads"], b["lattn_heads"]) == (1024, 1024, 2, 2)
    assert (a["width"], b["width"]) == (4096, 2048)


def test_the_committed_stage_list_reads():
    stages = r1_rerun.stages_from(STAGES, {})
    assert [s["name"] for s in stages] == ["s4096", "s8192", "w2048_s2048_r4"]
    assert stages[0] | {"name": "x"} == r1_rerun.normalise({"d_model": 4096, "seq": 4096, "batch": 1, "n_layer": 24}, {}, 0) | {"name": "x"}


@pytest.mark.parametrize("stage, message", [
    ({"width": 4096, "seq_len": 4096, "rows": 1}, "no value for layers"),
    ({"width": 4096, "seq_len": 4096, "rows": 1, "layers": 24, "widht": 8}, "unknown key 'widht'"),
    ({"width": 4096, "d_model": 2048, "seq_len": 4096, "rows": 1, "layers": 24}, "width is given twice"),
    ({"width": 40.5, "seq_len": 4096, "rows": 1, "layers": 24}, "not a whole number"),
    ({"width": True, "seq_len": 4096, "rows": 1, "layers": 24}, "not a whole number"),
    ({"width": "-8", "seq_len": 4096, "rows": 1, "layers": 24}, "not a whole number"),
    ({"width": 4096, "seq_len": 4096, "rows": 0, "layers": 24}, "rows=0 is below 1"),
    ({"width": 4096, "seq_len": 4096, "rows": 1, "layers": 1}, "layers=1 is below 2"),
    ({"name": "a/b", "width": 4096, "seq_len": 4096, "rows": 1, "layers": 24}, "stage name"),
])
def test_a_bad_stage_is_refused(stage, message):
    with pytest.raises(SystemExit, match=message):
        r1_rerun.normalise(stage, {}, 0)


def test_repeated_stage_names_and_empty_lists_are_refused(tmp_path):
    f = tmp_path / "stages.json"
    one = {"name": "a", "width": 64, "seq_len": 8, "rows": 1, "layers": 2}
    f.write_text(json.dumps({"stages": [one, one]}))
    with pytest.raises(SystemExit, match="stage names repeat"):
        r1_rerun.stages_from(f, {})
    f.write_text(json.dumps({"stages": []}))
    with pytest.raises(SystemExit, match="non-empty list"):
        r1_rerun.stages_from(f, {})
    with pytest.raises(SystemExit, match="give --stages"):
        r1_rerun.stages_from(None, {})


def test_the_fp32_config_is_1329s_with_the_stage_shape():
    committed = json.loads((TEAM / "results/timing/provisional/w4096_s4096_b1.json").read_text(encoding="utf-8"))
    st = r1_rerun.normalise({"width": 4096, "seq_len": 4096, "rows": 1, "layers": 24}, {}, 0)
    assert r1_rerun.arch_config(st) == committed
    other = r1_rerun.arch_config(r1_rerun.normalise({"width": 2048, "seq_len": 2048, "rows": 4, "layers": 16, "hash_slots": 7}, {}, 0))
    assert (other["model_width"], other["sequence_length"], other["batch_size"], other["n_layers"], other["hash_slots"]) == (2048, 2048, 4, 16, 7)


def test_commands_in_the_report_carry_no_local_path(tmp_path):
    review, out = tmp_path / "review", tmp_path / "out"
    (review / "v5").mkdir(parents=True)
    cmd = [sys.executable, "-B", str(r1_rerun.HERE / "run_capped.py"), "--review", str(review), "--json",
           str(out / "s1/x.json"), "--table", str(r1_rerun.BYTE_TABLE), str(tmp_path / "elsewhere.npz")]
    text = r1_rerun.shown(cmd, review, out)
    assert text == ("python -B teams/04-ke2/src/run_capped.py --review <review> --json <out>/s1/x.json --table "
                    "teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz <elsewhere.npz>")
    assert str(tmp_path) not in text


def fake_timers(fail: dict[str, str] | None = None):
    """A stand-in for subprocess.run that answers like the timers. fail maps a timer to stderr text; a timer is its script
    name, or for bench_arch_step.py "bench_arch_step.py:<component>"."""
    fail = fail or {}

    def run(cmd, cwd=None, capture_output=True, text=True):
        script = next(Path(a).name for a in cmd if a.endswith(".py") and Path(a).name != "run_capped.py")
        key = f"{script}:{cmd[cmd.index('--components') + 1]}" if "--components" in cmd else script
        cap = 'run_capped {"cap_fraction": 0.9, "device_total_gib": 15.99, "peak_allocated_gib": 2.5, "peak_reserved_gib": 3.0}\n'
        if key in fail:
            return SimpleNamespace(returncode=3 if "memory" in fail[key] else 1, stdout="",
                                   stderr=f"Traceback\n{fail[key]}\n" + cap)
        js = Path(cmd[cmd.index("--json") + 1]) if "--json" in cmd else None
        if script == "bench_arch_step.py":
            parts = cmd[cmd.index("--components") + 1:]
            results = []
            if "kegram" in parts:
                results += [{"component": "kegram_g2", "median_ms_per_forward_backward_step": 10.04},
                            {"component": "kegram_g3", "median_ms_per_forward_backward_step": 12.0}]
            if "layer_attention" in parts:
                results += [{"component": "production_layer_attention", "median_ms_per_forward_backward_step": 30.0}]
            rep = {"results": results, "kegram_source_sha256": "a" * 64, "layer_attention_source_sha256": "b" * 64}
            return SimpleNamespace(returncode=0, stdout=json.dumps(rep), stderr=cap)
        if script == "bench_kegram_step.py":
            rep = {"ms_per_step_median": 5.54, "peak_memory_mib": 900.4, "kegram_sha256": "c" * 64, "matches_pin": True}
        else:
            n = int(cmd[cmd.index("--n-layer") + 1])
            rep = {"ms_per_block_median": {str(k): float(k) for k in range(1, n)}, "ms_per_step_sum_over_timed_blocks":
                   float(sum(range(1, n))), "peak_memory_mib": 2048.6, "lattn_sha256": "d" * 64, "matches_pin": True}
        js.write_text(json.dumps(rep), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout=json.dumps(rep), stderr=cap)

    return run


def test_a_stage_runs_the_timers_with_its_shape(tmp_path, monkeypatch):
    calls = []
    fake = fake_timers()
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: calls.append(cmd) or fake(cmd, **k))
    st = r1_rerun.normalise({"name": "s1", "width": 256, "seq_len": 64, "rows": 2, "layers": 4, "lattn_heads": 2}, {}, 0)
    res = r1_rerun.run_stage(st, tmp_path / "review", tmp_path / "out", 40, 20)
    assert list(res) == list(r1_rerun.TIMERS) and [r["status"] for r in res.values()] == ["ok"] * 4
    fk, fl, kg, lt = calls
    cfg = json.loads((tmp_path / "out/s1/arch_config.json").read_text(encoding="utf-8"))
    assert (cfg["model_width"], cfg["sequence_length"], cfg["batch_size"], cfg["n_layers"], cfg["layer_attention_heads"]) == (256, 64, 2, 4, 2)
    for cmd, comp in ((fk, "kegram"), (fl, "layer_attention")):
        assert cmd[cmd.index("--warmup") + 1] == "40" and cmd[cmd.index("--repeats") + 1] == "20"
        assert cmd[cmd.index("--components") + 1:] == [comp], "one fp32 component per process"
    for cmd in (kg, lt):
        assert cmd[cmd.index("--dtype") + 1] == "bf16"
        assert (cmd[cmd.index("--d-model") + 1], cmd[cmd.index("--seq") + 1], cmd[cmd.index("--batch") + 1]) == ("256", "64", "2")
        assert cmd[cmd.index("--review") + 1] == str(tmp_path / "review")
    assert [Path(c[2]).name for c in calls] == ["run_capped.py"] * 4, "every timer runs under the memory cap"
    assert [Path(c[3]).name for c in calls] == ["bench_arch_step.py"] * 2 + ["bench_kegram_step.py", "bench_lattn_step.py"]
    assert "--all-blocks" in lt and lt[lt.index("--n-heads") + 1] == "2"
    assert all(r["run_capped"]["peak_allocated_gib"] == 2.5 for r in res.values())
    s = r1_rerun.summary(st, res)
    assert s["fp32_ms"] == {"kegram_g2": 10.0, "kegram_g3": 12.0, "production_layer_attention": 30.0}
    assert (s["bf16_kegram_step_ms"], s["bf16_lattn_sum_ms"], s["bf16_lattn_deepest_block_ms"], s["bf16_lattn_peak_mib"]) == (5.5, 6.0, 3.0, 2049)
    assert (tmp_path / "out/s1/fp32_kegram.json").is_file() and (tmp_path / "out/s1/bf16_lattn_all_blocks.log").is_file()


def test_an_out_of_memory_timer_is_recorded_and_the_others_still_run(tmp_path, monkeypatch):
    oom = "run_capped: out of memory under the 90% cap"
    monkeypatch.setattr(subprocess, "run", fake_timers({"bench_lattn_step.py": oom, "bench_arch_step.py:layer_attention": oom}))
    st = r1_rerun.normalise({"name": "big", "width": 4096, "seq_len": 65536, "rows": 1, "layers": 24}, {}, 0)
    res = r1_rerun.run_stage(st, tmp_path / "review", tmp_path / "out", 1, 2)
    assert [r["status"] for r in res.values()] == ["ok", "OOM", "ok", "OOM"]
    assert res["bf16_lattn_all_blocks"]["message"] == oom, "the OOM line, not the memory line"
    assert res["bf16_lattn_all_blocks"]["run_capped"]["peak_allocated_gib"] == 2.5
    s = r1_rerun.summary(st, res)
    assert s["fp32_ms"] == {"kegram_g2": 10.0, "kegram_g3": 12.0, "production_layer_attention": "OOM"}, "KE-gram times kept"
    assert s["bf16_lattn_sum_ms"] == "OOM" and "bf16_lattn_peak_mib" not in s
    md = r1_rerun.markdown({"code_commit": "c", "gpu": "g", "torch": "t", "warmup": 1, "steps": 2,
                            "stages": [{"shape": st, "summary": s, "timers": res}]})
    assert "| big | 10.0 | 12.0 | OOM | 5.5 | 900 | OOM |" in md
    assert "| big | 2.5 | 2.5 | 2.5 | 2.5 |" in md
    assert f"Not timed: big fp32_lattn_deepest_block: {oom}; big bf16_lattn_all_blocks: {oom}." in md


def test_main_prints_the_values_used_and_writes_the_report(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    monkeypatch.setattr(subprocess, "run", fake_timers())
    monkeypatch.setattr(r1_rerun, "gpu_type", lambda: "one CUDA GPU, 16 GiB (hardware type only)")
    monkeypatch.setattr(r1_rerun, "code_commit", lambda: "0123abcd")
    code = r1_rerun.main(["--review-root", str(tmp_path / "review"), "--out", str(tmp_path / "out"), "--stages", str(STAGES),
                          "--set", "layers=4", "--warmup", "1", "--steps", "2"])
    assert code == 0
    printed = capsys.readouterr().out
    assert "name=s8192, width=4096, seq_len=8192, rows=1, layers=4, lattn_heads=1, kegram_n=3, hash_slots=0" in printed
    report = json.loads((tmp_path / "out/r1_rerun.json").read_text(encoding="utf-8"))
    assert [s["shape"]["layers"] for s in report["stages"]] == [4, 4, 4]
    assert report["code_commit"] == "0123abcd" and str(tmp_path) not in json.dumps(report)
    md = (tmp_path / "out/r1_rerun.md").read_text(encoding="utf-8")
    assert "| w2048_s2048_r4 | 2048 | 2048 | 4 | 4 | 1 | 3 | 0 |" in md


def test_a_timer_that_fails_for_another_reason_fails_the_run(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(subprocess, "run", fake_timers({"bench_kegram_step.py": "ValueError: bad table"}))
    monkeypatch.setattr(r1_rerun, "gpu_type", lambda: "x")
    monkeypatch.setattr(r1_rerun, "code_commit", lambda: "y")
    code = r1_rerun.main(["--review-root", str(tmp_path), "--out", str(tmp_path / "out"), "--set", "width=64", "seq_len=8",
                          "rows=1", "layers=2"])
    assert code == 1
    report = json.loads((tmp_path / "out/r1_rerun.json").read_text(encoding="utf-8"))
    kg = report["stages"][0]["timers"]["bf16_kegram_step"]
    assert (kg["status"], kg["message"]) == ("error", "ValueError: bad table"), "the error line, not the memory line"
    assert "result" not in kg and kg["run_capped"]["cap_fraction"] == 0.9


def test_local_paths_are_scrubbed_from_the_logs_and_the_json(tmp_path, monkeypatch):
    review, out = tmp_path / "review", tmp_path / "out"
    (out / "s").mkdir(parents=True)
    elsewhere = chr(92).join(["C:", "Users", "someone", "x.py"])  # a home folder that is none of the known roots
    trace = (f'Traceback (most recent call last):\n  File "{review / "v5" / "model" / "lattn.py"}", line 9\n'
             f'  File "{Path(sys.prefix) / "Lib" / "torch" / "nn.py"}", line 1\n  File "{elsewhere}", line 2\n'
             "ValueError: bad\n")
    payload = json.dumps({"table": str(review / "t.npz"), "other": elsewhere, "posix": "/".join(["", "home", "someone", "z"]), "ms": 1.0})
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: SimpleNamespace(
        returncode=1 if "fail" in cmd else 0, stdout=payload, stderr=trace))
    log, js = out / "s" / "t.log", out / "s" / "t.json"
    status, message, _ = r1_rerun.run([sys.executable, str(r1_rerun.HERE / "x.py"), "fail"], log, js, review=review, out_dir=out)
    text = log.read_text(encoding="utf-8")
    assert status == "error" and message == "ValueError: bad"
    for leak in (str(tmp_path), "someone", sys.prefix):
        assert leak.lower() not in text.lower(), leak
    assert "<review>" in text and "<python>" in text and text.startswith("$ python teams/04-ke2/src/x.py fail")
    r1_rerun.run([sys.executable, str(r1_rerun.HERE / "x.py")], log, js, review=review, out_dir=out)
    data = json.loads(js.read_text(encoding="utf-8"))
    assert data["table"].startswith("<review>") and data["ms"] == 1.0
    assert "someone" not in data["other"] + data["posix"]
