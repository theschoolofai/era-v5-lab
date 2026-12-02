"""Tests of claim2_probe.py on tiny random models (CPU, offline).

    python -m pytest test_claim2_probe.py -q -p no:cacheprovider
Set G10_P1536_TOKENIZER to the frozen tokenizer.json for the end-to-end test (it is skipped without it).
"""
import json
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import claim2_probe as cp  # noqa: E402


def test_summarize_ratio_floor_and_flip_rates_on_known_numbers():
    n = 4
    dec = [torch.zeros(n, dtype=torch.float32) for _ in range(2)]
    train = [torch.full((n,), -0.10) for _ in range(2)]            # decode - train = +0.10 on every token
    var = [torch.full((n,), -0.15) for _ in range(2)]             # variant - train = -0.05
    seqs = [([1], [1] * n, dec[0]), ([1], [1] * n, dec[1])]
    r_train = [torch.zeros(3, n, dtype=torch.long) for _ in range(2)]
    r_var = [torch.zeros(3, n, dtype=torch.long) for _ in range(2)]
    r_var[0][1, :2] = 1                                            # layer 1: 2 of 8 tokens flip; layers 0 and 2: none
    s = cp.summarize(seqs, dict(enumerate(train)), dict(enumerate(var)), dict(enumerate(train)), dict(enumerate(r_train)), dict(enumerate(r_var)))
    assert s["tokens"] == 8 and s["gap_floor_mean_abs"] == 0.0
    assert s["gap_decode_train_mean_abs"] == pytest.approx(0.10, abs=1e-6) and s["gap_variant_train_mean_abs"] == pytest.approx(0.05, abs=1e-6)
    assert s["ratio_variant_over_decode_mean_abs"] == pytest.approx(0.5, abs=1e-5) and s["ratio_variant_over_decode_mean_sq"] == pytest.approx(0.25, abs=1e-4)
    assert s["top1_flip_rate_by_layer"] == pytest.approx([0.0, 0.25, 0.0])
    assert s["outside_0.8_1.2_decode_vs_train"] == 0.0


def test_the_variant_visits_rows_reversed_with_half_the_micro_batch(monkeypatch):
    seen = []

    class M:
        def __call__(self, input_ids, attention_mask, output_router_logits):
            seen.append(input_ids[:, 0].tolist())
            B, L = input_ids.shape
            return type("O", (), {"logits": torch.zeros(B, L, 5), "router_logits": (torch.zeros(B * L, 3),)})()
    seqs = [([10 + i], [1, 2], torch.zeros(2)) for i in range(4)]
    cp.teacher_forced(M(), seqs, [3, 2, 1, 0], 2, "cpu", 0)
    assert seen == [[13, 12], [11, 10]]


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny_olmoe")
    cfg = transformers.OlmoeConfig(vocab_size=131072, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2,
                                   num_key_value_heads=2, num_experts=4, num_experts_per_tok=2, max_position_embeddings=256)
    torch.manual_seed(0)
    transformers.OlmoeForCausalLM(cfg).save_pretrained(d)
    return d


def test_end_to_end_on_a_tiny_random_olmoe(tiny_model, tmp_path):
    tok = os.environ.get("G10_P1536_TOKENIZER")
    if not tok or not Path(tok).is_file():
        pytest.skip("G10_P1536_TOKENIZER not set")
    out = tmp_path / "c2.json"
    assert cp.main(["--model", str(tiny_model), "--tokenizer", tok, "--device", "cpu", "--dtype", "bfloat16", "--n-prompts", "3", "--k", "2",
                    "--max-new", "6", "--micro", "4", "--seed", "7", "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert len(r["top1_flip_rate_by_layer"]) == 3 and r["config"]["sequences"] == 6 and r["config"]["variant"] == "rows reversed, micro 2"
    assert 0 < r["tokens"] <= 36 and r["gap_floor_mean_abs"] == 0.0           # CPU forwards are deterministic: the floor is zero
    assert "prompt" not in json.dumps(r).lower().replace("prompts_sha256", "").replace("n_prompts", "")
    again = tmp_path / "c2b.json"
    cp.main(["--model", str(tiny_model), "--tokenizer", tok, "--device", "cpu", "--dtype", "bfloat16", "--n-prompts", "3", "--k", "2",
             "--max-new", "6", "--micro", "4", "--seed", "7", "--out", str(again)])
    a, b = json.loads(out.read_text()), json.loads(again.read_text())
    for k in ("tokens", "gap_decode_train_mean_abs", "gap_variant_train_mean_abs", "top1_flip_rate_by_layer"):
        assert a[k] == b[k]                                                  # same seed, same numbers


def test_main_runs_train_twice_in_order_and_the_variant_reversed_with_half_the_micro_batch(tiny_model, tmp_path, monkeypatch):
    tok = os.environ.get("G10_P1536_TOKENIZER")
    if not tok or not Path(tok).is_file():
        pytest.skip("G10_P1536_TOKENIZER not set")
    calls, real = [], cp.teacher_forced

    def spy(model, seqs, order, micro, device, pad_id):
        calls.append((list(order), micro))
        return real(model, seqs, order, micro, device, pad_id)
    monkeypatch.setattr(cp, "teacher_forced", spy)
    cp.main(["--model", str(tiny_model), "--tokenizer", tok, "--device", "cpu", "--dtype", "bfloat16", "--n-prompts", "2", "--k", "2",
             "--max-new", "4", "--micro", "4", "--seed", "3", "--out", str(tmp_path / "o.json")])
    n = len(calls[0][0])
    assert calls[0] == (list(range(n)), 4) and calls[1] == (list(range(n)), 4) and calls[2] == (list(range(n))[::-1], 2)
    assert json.loads((tmp_path / "o.json").read_text())["config"]["script_sha256"]
