"""CPU references for the training and verification paths."""
from fractions import Fraction
from math import sqrt
import random

import pytest
import torch

from artifacts_s55 import check_hashes, dump, seal
from g2rpo_s55 import (BF16SRMuon, compute_g2rpo_bonuses, cosine_distances, dbscan_labels,
                       extract_gsm8k_answer, gsm8k_exact_match, listing1, to_bf16_stochastic)
from study_s55 import (SamplerLogp, cluster_metrics, k3_logps, pass_at_n, response_mask,
                       surrogate, tensor_hash)
from verify_s55 import bootstrap


def test_listing_1():
    g = torch.tensor([0, 0, 0, 1])
    b = torch.tensor([0, 0, 1, 1])
    y = torch.tensor([0.75, 0.25], dtype=torch.float64)
    ly, lz, p = 0.625, 0.5, 0.5
    lam = 1.5 * sqrt(p/(1-p)) * (ly+lz)/(lz+0.5)
    raw = lam * (1/(2*y) - 1)
    expected_centered = raw - (y * raw).sum()
    centered, clipped, bad = listing1(g, b, 1.5, 0.05, 0.1, True, True)
    assert (y @ centered).item() == pytest.approx(0.0, abs=1e-14)
    torch.testing.assert_close(centered, expected_centered)
    torch.testing.assert_close(clipped, expected_centered.clamp(-0.1, 0.1))
    m1, s = float(y @ clipped), float(y.square() @ clipped)
    assert bad == pytest.approx((s - m1*((1-p)*ly - p*lz))/(p*(ly+lz)))
    assert m1 != 0.0
    _, _, no_bad = listing1(g, b, 1.5, 0.05, 0.1, False, True)
    assert no_bad == 0.0


@pytest.mark.parametrize("rewards", [[0, 0, 0], [0, 1, 0], [1, 1, 1]])
def test_no_active_bonus(rewards):
    assert not compute_g2rpo_bonuses(rewards, ["x", "y", "z"], mode="zero_emb").any()
    assert not compute_g2rpo_bonuses(rewards, ["x", "y", "z"], mode="grpo").any()


def test_matched_permutation():
    x = ["algebra solve variable x and isolate unknown"] * 3 + ["count total contributions",
                                                                  "no progress today", "no progress today"]
    r = [1, 1, 1, 1, 0, 0]
    z = compute_g2rpo_bonuses(r, x, mode="zero_emb", b_max=0.5)
    m = compute_g2rpo_bonuses(r, x, mode="matched_random", b_max=0.5, rng=random.Random(6))
    assert torch.equal(z[:4].sort().values, m[:4].sort().values)
    assert not torch.equal(z, m)
    assert torch.equal(z[4:], m[4:])
    assert z[:4].norm().item() == pytest.approx(m[:4].norm().item(), abs=1e-14)
    assert z[:4].mean().item() == pytest.approx(m[:4].mean().item(), abs=1e-14)


def test_zero_cluster():
    a = "Let x denote unknown. We isolate the variable with algebra."
    b = "We isolate the variable with algebra. Let x denote unknown."
    c = "Add eight counters, count the piles, subtract four blocks."
    d = "Apply the identity and solve the simultaneous balance equations."
    texts = [a, b, c, c, d]
    distances = cosine_distances(texts, "zero_emb")
    labels = dbscan_labels(distances, 0.35)
    assert labels.tolist() == [0, 0, 1, 1, 2]
    assert torch.equal(labels, dbscan_labels(cosine_distances(texts, "zero_emb"), 0.35))
    assert cluster_metrics(distances, torch.ones(5, dtype=torch.bool), 0.35)["K_good"] == 3
    assert dbscan_labels(torch.zeros((2, 2)), 0, min_samples=2).tolist() == [0, 0]


def test_minilm_no_fallback():
    with pytest.raises(RuntimeError, match="MiniLM"):
        compute_g2rpo_bonuses([1, 1, 0], ["x", "y", "z"], mode="minilm")

    class TinyEmbedder:
        def encode(self, texts, **_):
            return torch.eye(len(texts))

    assert not compute_g2rpo_bonuses([1, 1, 0], ["x", "y", "z"],
                                    mode="minilm", embedder=TinyEmbedder()).any()


@pytest.mark.parametrize(("text", "answer"), [
    ("12 + 2 = 14\n#### 1,234.0", 1234), ("We obtain $\\boxed{1,000}$.", 1000),
    ("Final answer: \\boxed{\\frac{-6}{8}}", Fraction(-3, 4)),
    ("#### 4/2", 2), ("work\n−42.0.", -42), ("The answer is 8.", 8),
    ("#### 5/0", None), ("#### 12,34", None), ("#### 5 or 6", None),
    ("#### 5 kg", None), ("compute total 5", None), ("#### 15xyz", None),
    ("#### 5\n#### 6", None), ("\\boxed{5} or 6", None), ("unfinished 5.", None),
    ("there is no solution: 5", None), ("", None),
    ("The answer is <<8=8>>8.\n#### 8", 8),
    ("The answer is therefore 3.\n#### 3", 3),
    ("Thus, the buyer saves \\boxed{460} dollars.", 460),
    ("Thus, the total is \\(\\boxed{68000}\\) units.", 68000),
    ("Amount saved = 460\n\n####\n\n460", 460),
    ("\\boxed{4} or \\boxed{5}", None),
])
def test_numeric_extraction(text, answer):
    assert extract_gsm8k_answer(text) == answer
    assert not gsm8k_exact_match(text, "#### 999999")
    if answer is not None:
        assert gsm8k_exact_match(text, f"#### {answer}")


def test_sr_frozen_and_updates_survive():
    w = torch.nn.Parameter(torch.ones((64, 64), dtype=torch.bfloat16))
    w.grad = torch.randn((64, 64), generator=torch.Generator().manual_seed(8)).bfloat16()
    router = torch.nn.Parameter(torch.ones((4, 8), dtype=torch.bfloat16), requires_grad=False)
    idle = torch.nn.Parameter(torch.ones((4, 8), dtype=torch.bfloat16))
    idle.grad = torch.zeros_like(idle)
    check = tensor_hash(router)
    initial = tensor_hash(w)
    opt = BF16SRMuon([w, idle, router])
    opt.step()
    assert tensor_hash(router) == check
    assert tensor_hash(w) != initial and opt.delta_stats[0] > 0
    assert set(opt.state) == {w} and set(opt.state[w]) == {"buf"}
    assert opt.state[w]["buf"].dtype == torch.bfloat16
    vals = to_bf16_stochastic(torch.tensor([1.0, -1.0, float("inf"), float("nan")]))
    assert vals.dtype == torch.bfloat16 and vals[:3].tolist() == [1.0, -1.0, float("inf")]
    assert torch.isnan(vals[3])


def test_sampling_and_loss_contract():
    tokens = torch.tensor([[3, 9, 0, 0], [3, 8, 5, 9], [1, 2, 3, 4]])
    keep, ended = response_mask(tokens, [9])
    assert keep.tolist() == [[1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]]
    assert ended.tolist() == [True, True, False]
    capture = SamplerLogp()
    scores = torch.tensor([[0.0, 1.0, 2.0], [2.0, 0.0, -1.0]])
    first = torch.tensor([[0, 1], [1, 2]])
    second = torch.nn.functional.pad(first, (0, 1), value=2)
    capture(first, scores)
    capture(second, scores + 3)
    lp = capture.finish(torch.nn.functional.pad(second, (0, 1), value=1), 2)
    torch.testing.assert_close(lp[:, 2], scores.log_softmax(-1)[:, 2])
    torch.testing.assert_close(lp[:, 3], scores.log_softmax(-1)[:, 1])
    loss, clipped = surrogate(torch.tensor([1.3, 0.6]).log(), torch.zeros(2), torch.tensor([1.0, -1.0]))
    torch.testing.assert_close(loss, torch.tensor([-1.28, 0.8]))
    assert clipped.all()
    current = torch.tensor([[0.75, 0.25]]).log()
    base = torch.tensor([[0.5, 0.5]]).log()
    torch.testing.assert_close(k3_logps(current, base), (current.exp() * (current-base)).sum(1))
    assert pass_at_n(8, 1, 4) == 0.5 and pass_at_n(8, 1, 8) == 1


def test_outputs_and_bootstrap(tmp_path):
    dump(tmp_path / "run.json", {"status": "test"})
    seal(tmp_path)
    assert list(check_hashes(tmp_path)) == ["run.json"]
    dump(tmp_path / "run.json", {"status": "tampered"})
    with pytest.raises(ValueError, match="mismatch"):
        check_hashes(tmp_path)

    def row(index, score):
        return {"id": index, **{f"pass@{k}": score for k in (1, 4, 8)},
                **{name: {"K_eff": 1.0} for name in ("zero_emb", "minilm")}}
    result = bootstrap([row(1, 1), row(0, 1)], [row(1, 0), row(0, 0)], 100)
    assert result["pass@1"]["ci95"] == [1.0, 1.0]
    with pytest.raises(ValueError, match="order"):
        bootstrap([row(1, 1), row(0, 1)], [row(0, 0), row(1, 0)], 100)


def test_tiny_olmoe_end_to_end(tmp_path, monkeypatch):
    """Exercise the actual HF packed-expert, generate, optimize and receipt paths."""
    from transformers import BatchEncoding, OlmoeConfig, OlmoeForCausalLM
    from study_s55 import (Problem, Shape, Update, arm_checkpoint, configure_model, eval_receipt,
                           preflight, require_router, reset_weights, sample, seeded, train_step,
                           weight_displacement)

    class Tokenizer:
        pad_token_id = 0

        def __call__(self, texts, **kwargs):
            ids = torch.tensor([[0, 1, 2 + i % 2, 3, 4] for i in range(len(texts))])
            return BatchEncoding({"input_ids": ids, "attention_mask": ids.ne(0).long()})

        def batch_decode(self, generated, **kwargs):
            # Fixture exercises extraction and clusters while actual model tokens drive the loss.
            return [f"{('apply algebra to isolate variable' if i % 4 < 2 else 'count the objects and add')}"
                    f"\n#### {i % 4 != 3 and 12 or 63}" for i in range(len(generated))]

    class Embedder:
        def encode(self, texts, **kwargs):
            return torch.tensor([[1., 0.] if "algebra" in t else [0., 1.] for t in texts])

    seeded(118)
    model = OlmoeForCausalLM(OlmoeConfig(
        vocab_size=64, hidden_size=32, intermediate_size=16, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, num_experts=4, num_experts_per_tok=2,
        max_position_embeddings=64, pad_token_id=0, eos_token_id=1, tie_word_embeddings=False,
        _attn_implementation="sdpa", _experts_implementation="grouped_mm",
    )).bfloat16()
    tok, embedder = Tokenizer(), Embedder()
    shape = Shape(steps=1, prompts=2, group=4, preflight=2, test=2, draws=8,
                  passages=2, new_tokens=5, text_tokens=5)
    cohort = [Problem(10, "first", Fraction(12)), Problem(11, "second", Fraction(12))]
    router = configure_model(model)
    device = torch.device("cpu")
    need_old = sample(model, tok, cohort, 4, 1.0, shape.new_tokens, device, retain_old=True)
    assert need_old.old_logp.shape == need_old.ids.shape
    assert need_old.old_logp[need_old.response].isfinite().all()
    gate = preflight(model, tok, cohort, embedder, shape, tmp_path, device)
    assert gate["passed"] and gate["active_g2_frac"] == 1.0
    assert "failure_examples" not in gate
    base = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    passages = ["A fully synthetic passage.", "A separate synthetic passage."]
    import time
    base_eval, ref = eval_receipt(model, tok, cohort, passages, embedder, shape, gate["eps"], device, 4,
                                  expected_router=router, before=router, ref=None, history=[],
                                  displacement=0.0, started=time.monotonic())
    assert base_eval["general"]["k3"] == 0.0
    assert "failure_examples" not in base_eval
    for mode in ("grpo", "zero_emb", "matched_random", "minilm"):
        reset_weights(model, base)
        update = Update(model, 5555)
        metric = train_step(model, tok, cohort, embedder, shape, mode, 0, gate["eps"], update, device, 4)
        assert metric["active_rows"] == 8
        assert metric["delta_stats"][0] > 0
        assert require_router(model, router) == router
        assert weight_displacement(model, base) > 0
    path = tmp_path / "resume.pt"
    arm_checkpoint(path, model, "fixture", "A3", [metric])
    trained = torch.load(path, weights_only=True)["weights"]
    reset_weights(model, base)
    assert weight_displacement(model, base) == 0
    reset_weights(model, trained)
    assert weight_displacement(model, base) > 0
    arm_eval, _ = eval_receipt(model, tok, cohort, passages, embedder, shape, gate["eps"], device, 4,
                               expected_router=router, before=router, ref=ref, history=[metric],
                               displacement=1.0, started=time.monotonic())
    assert arm_eval["general"]["k3"] >= 0 and arm_eval["delta_survival"] > 0
    assert arm_eval["math_rows"][0]["id"] == 10

    # Drive the actual journal and force one interruption after the pre-evaluation checkpoint.
    from argparse import Namespace
    from artifacts_s55 import ARMS
    from study_s55 import StudyStop, run_loaded
    from verify_s55 import verify
    reset_weights(model, base)
    args = Namespace(out=tmp_path / "result", checkpoint=tmp_path / "recovery.pt",
                     status=tmp_path / "amendment.md", microbatch=4,
                     deadline=None, startup_seconds=0, preflight_seconds=120, mode="run")
    data_ids = {"test_ids": [p.id for p in cohort]}

    def interrupt_arm_eval(*args, **kwargs):
        if kwargs["history"]:
            raise StudyStop("fixture interrupted after the pre-evaluation checkpoint")
        return eval_receipt(*args, **kwargs)

    monkeypatch.setattr("study_s55.eval_receipt", interrupt_arm_eval)
    assert run_loaded(args, shape, model, tok, cohort * 2, cohort, passages,
                      data_ids, embedder, device) == 2
    assert args.checkpoint.exists()
    assert list(verify(args.out, partial=True)[1]) == ["base"]
    reset_weights(model, base)
    monkeypatch.setattr("study_s55.eval_receipt", eval_receipt)
    assert run_loaded(args, shape, model, tok, cohort * 2, cohort, passages,
                      data_ids, embedder, device) == 0
    assert not args.checkpoint.exists()
    completed = verify(args.out, partial=True)[1]
    assert list(completed) == ["base", *ARMS]
    assert all(completed[arm]["steps"] == 1 for arm in ARMS)
    with pytest.raises(ValueError, match="horizon"):
        verify(args.out)
