"""stage.py helpers: splits, row tags, template install, GRPO config, command failure. Made-up fixtures, not data."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage  # noqa: E402

parametrize = pytest.mark.parametrize


def test_hash_split_is_fixed_and_order_free():
    ids = [f"r{i}" for i in range(100)]
    a = stage.hash_split(ids, 10, "s")
    assert len(a) == 10 and a == stage.hash_split(list(reversed(ids)), 10, "s")
    assert a != stage.hash_split(ids, 10, "other salt")


@parametrize("n", [0, -3, 5, 9])
def test_hash_split_bounds(n):
    with pytest.raises(ValueError, match="n_test"):
        stage.hash_split([f"r{i}" for i in range(5)], n, "s")


def test_tag_rows():
    rows = stage.tag_rows([{"id": "a", "x": 1}, {"id": "b", "x": 2}], {"b"})
    assert rows == [{"id": "a", "x": 1, "split": "train", "cluster": "a"},
                    {"id": "b", "x": 2, "split": "test", "cluster": "b"}]


def test_install_template_keeps_other_keys(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 8192, "chat_template": "old"}))
    stage.install_template(tmp_path)
    cfg = json.loads((tmp_path / "tokenizer_config.json").read_text())
    want = (stage.TEAM / "chat-format" / "chat_template.jinja").read_text(encoding="utf-8")
    assert cfg["model_max_length"] == 8192 and cfg["chat_template"] == want
    assert (tmp_path / "chat_template.jinja").read_text(encoding="utf-8") == want


def test_install_template_without_config(tmp_path):
    stage.install_template(tmp_path)
    assert "chat_template" in json.loads((tmp_path / "tokenizer_config.json").read_text())


@parametrize("optim", ["adamw", "hybrid_muon"])
def test_grpo_config_uses_the_rl_loop_keys(tmp_path, optim):
    cfg = stage.grpo_config(tmp_path, tmp_path / "m", tmp_path / "out", optim, 50, 3600)
    t = cfg["train"]
    assert cfg["task"]["chat_template_kwargs"] == {"effort": stage.EFFORT} and t["algo"] == "objective_v1"
    assert "kl_coef" not in t and "tis_clip" not in t and t["max_train_seconds"] == 3600
    assert "deadline_unix" not in t and t["save_trainable_dtype"] == "float32"
    assert cfg["model"]["dense"] is True and t["screen"]["n"] == 128 and t["sampler_max_rows"] == 64
    assert "state_dir" not in t  # each kept state is 4.3 GB of Kaggle's 20 GB working disk
    assert "screen" not in stage.grpo_config(tmp_path, tmp_path, tmp_path, optim, 2, None, screen=False)["train"]
    assert t.get("optimizer", "adamw") == optim and "optim" not in t
    assert ("muon_lr" in t) is (optim == "hybrid_muon")


def test_grpo_config_math_task_builds(tmp_path):
    sys.path.insert(0, str(stage.TEAM / "rl-loop"))
    import train  # noqa: PLC0415

    prep = tmp_path / "prep"
    prep.mkdir()
    (prep / "gsm_tasks.jsonl").write_text("".join(json.dumps({"id": f"gsm-{i}", "problem": f"{i}?", "answer": str(i)})
                                                  + "\n" for i in range(4)))
    (prep / "gsm_train_ids.txt").write_text("gsm-0\ngsm-1\n")
    (prep / "gsm_heldout_ids.txt").write_text("gsm-2\n")

    class Tok:
        def apply_chat_template(self, msgs, add_generation_prompt, tokenize, **kw):
            assert kw == {"effort": stage.EFFORT}
            return [ord(c) for c in msgs[0]["content"]]

    task = train.math_task(stage.grpo_config(tmp_path, tmp_path, tmp_path, "adamw", 1, None)["task"], Tok())
    assert len(task.train) == 2 and len(task.heldout) == 1


def test_run_raises_with_log_tail(tmp_path):
    log = tmp_path / "x.log"
    assert stage.run([sys.executable, "-c", "print('ok')"], log) >= 0
    with pytest.raises(RuntimeError, match="exit 3"):
        stage.run([sys.executable, "-c", "import sys; print('boom'); sys.exit(3)"], log)
    assert "boom" in log.read_text()


def test_decontam_passes_the_historical_v2_set_to_both_tools(tmp_path, monkeypatch):
    import subprocess  # noqa: PLC0415

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(stage.subprocess, "run", fake_run)
    docs = [{"id": "d1", "text": "ordinary text"}]
    assert stage.decontam(docs, tmp_path / "docs.jsonl", tmp_path / "stage.log") == set()
    expected = str(stage.REPO / "teams" / "09-evaluation" / "fingerprints" / "v2")
    assert len(calls) == 2
    for cmd in calls:
        assert "--fingerprints" in cmd
        assert cmd[cmd.index("--fingerprints") + 1] == expected


import push  # noqa: E402

SHA = "0123456789abcdef0123456789abcdef01234567"


@parametrize("kernel", ["full", "k0", "k1", "k3", "k4"])
def test_kernel_script_compiles_private_and_clean(kernel):
    script, meta = push.kernel_files(kernel, SHA, push.plans(100, 3600, "/kaggle/working/w/sft_adamw/model")[kernel])
    compile(script, "kernel.py", "exec")
    assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is True
    assert meta["id"].startswith(f"{push.USER}/") and SHA in script and push.FORK in script
    low = script.lower()
    assert "token" not in low and "kaggle.json" not in low and "/users/" not in low and "hf_" not in low


@parametrize("sha", ["main", "0123abc", SHA.upper(), SHA + "0", "; rm -rf /"])
def test_kernel_refuses_non_commit_sha(sha):
    with pytest.raises(SystemExit, match="40-hex"):
        push.kernel_files("k0", sha, push.plans(1, 1, "x")["k0"])


def test_parallel_groups_use_both_gpus():
    k1 = push.plans(1, 1, "x")["k1"]
    gpus = [argv[argv.index("--gpu") + 1] for argv in k1["groups"][1]]
    assert gpus == ["0", "1"]


def test_push_dry_run_writes_kernel_folder(tmp_path):
    assert push.main(["--kernel", "k0", "--sha", SHA, "--dir", str(tmp_path), "--dry-run"]) == 0
    meta = json.loads((tmp_path / "k0" / "kernel-metadata.json").read_text())
    assert meta["code_file"] == "kernel.py" and (tmp_path / "k0" / "kernel.py").is_file()


def test_grpo_no_go_is_a_failure(tmp_path, monkeypatch):
    def fake_run(cmd, log, env=None, timeout=None):
        out = Path(cmd[-1]).parent
        (out / "summary.json").write_text(json.dumps({"status": "NO_GO_MIXED_BAND", "screen": {"mixed": 3}}))
        return 1.0

    monkeypatch.setattr(stage, "run", fake_run)
    with pytest.raises(RuntimeError, match="NO_GO_MIXED_BAND"):
        stage.main(["grpo", "--work", str(tmp_path), "--sft-model", str(tmp_path / "m"), "--optim", "adamw",
                    "--steps", "5"])
    assert json.loads((tmp_path / "grpo_adamw" / "manifest.json").read_text())["stage"] == "grpo_adamw"


def test_sft_writes_no_resume_state():
    import inspect  # noqa: PLC0415

    assert '"--save-every", "0"' in inspect.getsource(stage.stage_sft)


@parametrize("bad", ["0", "-2"])
def test_eval_limit_must_be_positive(bad, capsys):
    with pytest.raises(SystemExit):
        stage.main(["eval", "--work", "w", "--model", "m", "--name", "n", "--limit", bad])
    assert "--limit must be at least 1" in capsys.readouterr().err


def test_longest_prompt_renders_only_rl_ids(tmp_path, monkeypatch):
    import transformers  # noqa: PLC0415

    prep = tmp_path / "prep"
    prep.mkdir()
    probs = {"gsm-0": "short", "gsm-1": "a much longer problem", "gsmtest-0": "x" * 500, "gsm-2": "mid one"}
    (prep / "gsm_tasks.jsonl").write_text("".join(json.dumps({"id": i, "problem": p}) + "\n" for i, p in probs.items()))
    (prep / "gsm_train_ids.txt").write_text("gsm-0\ngsm-1\n")
    (prep / "gsm_heldout_ids.txt").write_text("gsm-2\n")

    class Tok:
        def apply_chat_template(self, msgs, chat_template, add_generation_prompt, tokenize, effort):
            assert effort == stage.EFFORT and add_generation_prompt and tokenize
            return {"input_ids": [0] * (len(msgs[0]["content"]) + 3)}

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_a, **_k: Tok())
    assert stage.longest_prompt(tmp_path, prep) == len("a much longer problem") + 3  # the test row is not RL input


def test_probe_refuses_without_cuda(tmp_path, monkeypatch):
    import torch  # noqa: PLC0415

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        stage.main(["probe", "--work", str(tmp_path), "--model", str(tmp_path), "--optim", "adamw"])


@parametrize("optim", ["adamw", "hybrid_muon"])
def test_probe_run_on_cpu_tiny_llama(optim):
    import torch  # noqa: PLC0415
    from transformers import LlamaConfig, LlamaForCausalLM  # noqa: PLC0415

    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128))
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    info = stage.probe_run(model, optim, plen=7, max_new=9, rows=5, micro_rows=2)
    assert info["generated"] == [5, 16] and info["optim"]["kind"] == optim
    assert info["train_peak_bytes"] == 0 == info["generate_peak_bytes"]  # CPU: CUDA peaks only
    assert any(not torch.equal(before[n], p) for n, p in model.named_parameters())  # the optimizer stepped


@parametrize("elapsed, want", [(0, "16200"), (6 * 3600, str(int(push.SESSION_S - 6 * 3600 - push.AFTER_GRPO_S)))])
def test_resolve_group_fills_grpo_seconds(elapsed, want):
    group = push.plans(100, 16200, "m")["full"]["groups"][4]
    out, skip = push.resolve_group(group, elapsed, 16200)
    assert skip is None and [a[a.index("--max-seconds") + 1] for a in out] == [want, want]


def test_resolve_group_skips_grpo_without_time():
    group = push.plans(100, 16200, "m")["full"]["groups"][4]
    _, skip = push.resolve_group(group, push.SESSION_S - push.AFTER_GRPO_S - 60, 16200)
    assert skip and "left for GRPO" in skip
    other = push.plans(100, 16200, "m")["full"]["groups"][3]
    assert push.resolve_group(other, push.SESSION_S, 16200) == (other, None)  # evals still run


@parametrize("group, codes, stop", [([["prep"]], [1], True), ([["smoke"], ["eval"]], [0, 1], False),
                                    ([["smoke"], ["eval"]], [1, 0], True), ([["sft"], ["sft"]], [1, 0], False),
                                    ([["eval"], ["eval"]], [0, 0], False), ([["grpo"], ["grpo"]], [-9, 1], False)])
def test_stops_run_only_on_blocking_stages(group, codes, stop):
    assert push.stops_run(group, codes) is stop


FAKE_STAGE = """import json, os, pathlib, sys
argv = sys.argv[1:]
w = pathlib.Path(argv[argv.index("--work") + 1])
with open(os.environ["CALLS"], "a") as f:
    f.write(json.dumps(argv[:-2]) + "\\n")
if argv[0] == "prep":
    (w / "src" / "model").mkdir(parents=True, exist_ok=True)
    (w / "src" / "model" / "model.safetensors").write_text("x")
(w / ("keep_" + argv[0])).mkdir(exist_ok=True)
if argv[0] == "grpo":
    (w.parent / "links.json").write_text(json.dumps(sorted(p.name for p in w.iterdir() if p.is_symlink())))
fail = os.environ.get("FAIL", "")
name = argv[argv.index("--name") + 1] if "--name" in argv else argv[0]
sys.exit(1 if name in fail.split(",") else 0)
"""


def run_kernel(tmp_path, fail="", offset=0.0, kernel="full", inputs=()):
    """A generated kernel with /kaggle paths moved to tmp_path, no shell setup, and a fake stage.py; `inputs` are W
    folder names an earlier kernel left under /kaggle/input."""
    import subprocess  # noqa: PLC0415

    script, _ = push.kernel_files(kernel, SHA, {**push.plans(100, 16200, "m")[kernel], "grpo_seconds": 16200})
    root = tmp_path / "k"
    repo = root / "repo"
    (repo / push.STAGE).parent.mkdir(parents=True)
    (repo / push.STAGE).write_text(FAKE_STAGE)
    script = (script.replace("/kaggle/working", str(root / "working")).replace("/kaggle/repo", str(repo))
              .replace("/kaggle/input", str(root / "input")).replace("subprocess.run(cmd, shell=True, check=True)", "pass")
              .replace("t0 = time.time()", f"t0 = time.time() - {offset}"))
    (root / "input").mkdir()
    for name in inputs:
        d = root / "input" / "g10-e2e-full" / "w" / name
        d.mkdir(parents=True)
        (d / "manifest.json").write_text("{}")
    if inputs:  # an earlier kernel's src/model, so the kernel does not call fetch
        (root / "working" / "w" / "src" / "model").mkdir(parents=True)
        (root / "working" / "w" / "src" / "model" / "model.safetensors").write_text("x")
    (root / "kernel.py").write_text(script)
    calls = root / "calls.jsonl"
    proc = subprocess.run([sys.executable, str(root / "kernel.py")], env={"CALLS": str(calls), "FAIL": fail,
                                                                       "PATH": "/usr/bin:/bin"},
                          capture_output=True, text=True, check=False)
    status = json.loads((root / "working" / "status.json").read_text())
    called = [json.loads(x) for x in calls.read_text().splitlines()] if calls.exists() else []
    return proc.returncode, status, called


def test_kernel_runs_every_group_in_order(tmp_path):
    code, _, called = run_kernel(tmp_path)
    names = [c[0] for c in called]  # stages of one group start together, in any order
    assert code == 0 and names[0] == "prep" and sorted(names[1:3]) == ["eval", "smoke"]
    assert names[3:] == ["sft", "sft", "eval", "eval", "grpo", "grpo", "eval", "eval"]
    grpo = [c for c in called if c[0] == "grpo"]
    assert all(c[c.index("--max-seconds") + 1] == "16200" for c in grpo)


def test_kernel_failed_eval_does_not_stop_grpo(tmp_path):
    code, status, called = run_kernel(tmp_path, fail="sft_adamw,base")
    assert code == 1 and [c[0] for c in called].count("grpo") == 2 and len(status["groups"]) == 6


def test_kernel_failed_smoke_stops(tmp_path):
    code, status, called = run_kernel(tmp_path, fail="smoke")
    assert code == 1 and called[0] == ["prep"] and sorted(c[0] for c in called[1:]) == ["eval", "smoke"]
    assert len(status["groups"]) == 2


def test_kernel_skips_grpo_late_in_the_session(tmp_path):
    code, status, called = run_kernel(tmp_path, offset=push.SESSION_S - push.AFTER_GRPO_S - 600)
    assert "grpo" not in [c[0] for c in called] and "skipped" in status["groups"][4] and code == 1


def test_k5_links_only_prep_and_sft_and_runs_grpo_then_evals(tmp_path):
    code, status, called = run_kernel(tmp_path, kernel="k5",
                                      inputs=("prep", "sft_adamw", "grpo_adamw", "eval_grpo_adamw", "sft_hybrid_muon"))
    assert code == 0 and [c[0] for c in called] == ["grpo", "grpo", "eval", "eval"]
    work = tmp_path / "k" / "working"
    assert json.loads((work / "links.json").read_text()) == ["prep", "sft_adamw"]  # never v5's read-only grpo_*
    assert list((work / "w").iterdir()) == [] and len(status["groups"]) == 2  # links and stray folders cleaned


def test_grpo_config_stops_on_im_end_and_checks_the_cap(tmp_path):
    cfg = stage.grpo_config(tmp_path, tmp_path / "m", tmp_path / "out", "adamw", 5, None)
    assert cfg["model"]["stop_token"] == "<|im_end|>" and cfg["model"]["stop_at_eos"] is True
    assert cfg["train"]["screen"]["max_truncated"] == 0.5


def test_manifest_hashes_files(tmp_path):
    sd = tmp_path / "s"
    sd.mkdir()
    (sd / "a.txt").write_text("hi")
    stage.write_manifest(sd, {"stage": "s"}, [sd / "a.txt", sd / "missing"])
    m = json.loads((sd / "manifest.json").read_text())
    assert list(m["files"]) == ["s/a.txt"] and m["files"]["s/a.txt"]["bytes"] == 2
