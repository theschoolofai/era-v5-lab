"""CPU tests of chain_gpu.py (no GPU, no llama.cpp, no weights): python -m pytest teams/12-quantization/scripts/test_chain_gpu.py -v"""
import csv, json, sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chain_gpu as cg  # noqa: E402

MACHINE = "SomeCPU 64GB, SomeOS 1.0, SomeGPU"


def inputs(tmp_path):
    for n in ("m.safetensors", "tok.json"):
        (tmp_path / n).write_text("{}")
    return ["--checkpoint", str(tmp_path / "m.safetensors"), "--tokenizer", str(tmp_path / "tok.json"),
            "--work", str(tmp_path / "w"), "--out", str(tmp_path / "out")]


class Done:
    returncode = 0


def fake_quantize_eval(tmp_path):
    out = tmp_path / "out"; out.mkdir(exist_ok=True)
    fmts = [dict(format=f, file=f"/home/someone/work/m-{f}.gguf", sha256=f"{i:064x}", size_gb=1.0 + i, score=0.5, gen_tok_s=100.0 + i, machine=MACHINE)
            for i, f in enumerate(cg.FORMATS)]
    (out / "scores.json").write_text(json.dumps(dict(machine=MACHINE, checkpoint="/home/someone/in/m.safetensors", tokenizer_sha256="ab",
                                                      eval_set="eval_mini_v1", n_items=10, context=4096, formats=fmts)))
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["format", "machine"]); w.writeheader()
        w.writerows({"format": x["format"], "machine": MACHINE} for x in fmts)
    return Done()


def test_command_covers_every_gguf_format_on_all_gpu_layers(tmp_path):
    a = cg.argparse.Namespace(checkpoint="c", tokenizer="t", tokenizer_sha256=None, eval=None, work="w", out="o", formats=cg.FORMATS, ctx=2048, qe_args=[])
    (cmd,) = cg.commands(a)
    assert cmd[cmd.index("--formats") + 1] == "bf16,Q8_0,Q6_K,Q5_K_M,Q4_K_M" and cmd[cmd.index("--ngl") + 1] == "99" and cmd[cmd.index("--ctx") + 1] == "2048"
    assert "--eval" not in cmd                       # no --eval: quantize_eval.py builds its stand-in set
    a.eval = "items.json"
    assert cg.commands(a)[0][-2:] == ["--eval", "items.json"] or "items.json" in cg.commands(a)[0]


def test_the_default_is_not_a_results_file(tmp_path):
    assert not hasattr(cg, "DEFAULT_EVAL")           # eval_mini_v1.json holds scores, not questions: quantize_eval.py cannot read it


def test_dry_run_checks_inputs_and_runs_nothing(tmp_path, capsys):
    assert cg.main(inputs(tmp_path) + ["--dry-run"], runner=lambda c: pytest.fail("ran")) == 0
    assert "dry run" in capsys.readouterr().out


def test_missing_input_is_exit_2(tmp_path):
    args = inputs(tmp_path); (tmp_path / "tok.json").unlink()
    assert cg.main(args + ["--dry-run"]) == 2


def test_no_gpu_means_needs_gpu_run_and_nothing_runs(tmp_path, capsys):
    assert cg.main(inputs(tmp_path), runner=lambda c: pytest.fail("ran"), gpu=lambda: None) == cg.NEEDS_GPU
    assert "needs GPU run" in capsys.readouterr().err


def test_full_run_writes_summary_with_hardware_type_only_and_no_paths(tmp_path, capsys):
    assert cg.main(inputs(tmp_path), runner=lambda c: fake_quantize_eval(tmp_path), gpu=lambda: "1 GPU, 15 GB") == 0
    out = tmp_path / "out"
    published = "".join((out / n).read_text() for n in ("chain_summary.md", "scores.json", "runs.csv"))
    assert "1 GPU, 15 GB" in published and MACHINE not in published and "/home/someone" not in published and "SomeGPU" not in published
    md = (out / "chain_summary.md").read_text()
    assert all(f"| {f} |" in md for f in cg.FORMATS) and "needs GPU run" in md and "| 104.0 |" in md


def test_a_failing_step_stops_with_its_exit_code(tmp_path):
    class Bad:
        returncode = 7
    assert cg.main(inputs(tmp_path), runner=lambda c: Bad(), gpu=lambda: "1 GPU, 15 GB") == 7
    assert not (tmp_path / "out" / "chain_summary.md").exists()


def test_gpu_type_reports_count_and_memory_without_a_name():
    class R:
        stdout = "16376\n8192\n"
    assert cg.gpu_type(run=lambda *a, **k: R, which=lambda x: "/bin/nvidia-smi") == "2 GPU, 16 GB"
    assert cg.gpu_type(which=lambda x: None) is None


def test_formats_must_start_with_bf16(tmp_path):
    assert cg.main(inputs(tmp_path) + ["--formats", "Q8_0,bf16", "--dry-run"]) == 2


def test_gpu_type_counts_only_the_visible_devices():
    class R:
        stdout = "15360\n15360\n"
    kw = dict(run=lambda *a, **k: R, which=lambda x: "/bin/nvidia-smi")
    assert cg.gpu_type(env={"CUDA_VISIBLE_DEVICES": "0"}, **kw) == "1 GPU, 15 GB"
    assert cg.gpu_type(env={"CUDA_VISIBLE_DEVICES": "0,1"}, **kw) == "2 GPU, 15 GB"
    assert cg.gpu_type(env={"CUDA_VISIBLE_DEVICES": ""}, **kw) is None
