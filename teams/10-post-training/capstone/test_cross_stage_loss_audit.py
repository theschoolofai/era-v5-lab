"""Cross-stage loss audit: SFT, RL (GRPO and CISPO) and DPO supervise the same answer on the same tokens, with the same stop id and the same shift.

One real `sft-record-v1` record (the stand-in codec of test_sft_g5_native.py, so the mask is the converter's own) is read three ways, each by the
code of its own stage:

  SFT  `train_probe.shift_labels` and `masked_nll_sum` (what `sft/bench/train.py` and `sft_g5.py` train with),
  RL   `rollout.completion_mask` and `grpo.policy_loss` (what `rl-loop/train.py` trains with),
  DPO  `preference_record.build_pair` and `post_adapters.branch_logp` / `dpo_loss` (the pair record and the pair loss).

The checks need no model. A free logits table `L[r]` stands for "the logits at position r", row r predicting `ids[r + 1]`, so every stage reads the
same numbers and what differs is only each stage's own mask, shift and normaliser:

  1. the supervised tokens are the same list in all three stages: the answer through the first `<|im_end|>`, never the prompt, never what follows it;
  2. SFT on the answer and GRPO with advantage 1 at ratio 1 (policy equal to its behaviour policy) give the same gradient on `L`, element by element;
  3. CISPO and Dr.GRPO divide by rows x padded width, not by the answer's length: the gradient on a token is `-1 / (k * T)`, checked for two widths;
  4. the DPO pair loss moves exactly the scored tokens: `d loss / d logp` is `-beta * sigmoid(-z)` on a chosen token, `+beta * sigmoid(-z)` on a rejected one
     and 0 on the prompt and on what follows the stop id (central finite differences on the real functions).

This pins today's conventions. A change to one stage's mask, shift or stop id that leaves the others behind fails here. Skipped without Team 5's harness,
like the other native tests.

Not covered: the native decoder (`g5_decode.py`) builds its completion mask inline in its decode loop (the first stop id of either `<|im_end|>` or
`<|endoftext|>` is kept, what follows is dropped), so checking it needs a model. The audit reads the same rule through `rollout.completion_mask`."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
HERE = Path(__file__).resolve().parent
TEAM10 = HERE.parent
for p in (HERE, TEAM10 / "adapters", TEAM10 / "rl-loop", TEAM10 / "sft", TEAM10 / "chat-format"):
    sys.path.insert(0, str(p))
try:
    import test_sft_g5_native as nat
except ImportError as exc:       # Team 5's harness is not in this checkout
    pytest.skip(f"Team 5 harness not available: {exc}", allow_module_level=True)
import grpo  # noqa: E402
import post_adapters as pa  # noqa: E402
import preference_record as pr  # noqa: E402
import rollout  # noqa: E402
import train_probe as probe  # noqa: E402

STOP_NAME, EOS_NAME = "<|im_end|>", "<|endoftext|>"
PROVENANCE = {"source": "x", "revision": "1" * 40, "config": "default", "split": "train", "language": "en", "transformation": "audit"}


@pytest.fixture(scope="module")
def view():
    """The record read three ways: the full ids (with junk after the stop id), the prompt, the answer through the stop id, the logits table."""
    codec = nat.codec_with()
    rec = nat.records(codec, 1, "train")[0]
    stop, eos = codec.markers[STOP_NAME], codec.markers[EOS_NAME]
    ids, mask = list(rec["input_ids"]), list(rec["loss_mask"])
    target_positions = [i for i, m in enumerate(mask) if m]
    start, end = target_positions[0], target_positions[-1]
    assert target_positions == list(range(start, end + 1)), "the single-turn stand-in record has one block of supervised tokens"
    answer = ids[start:end + 1]
    assert answer[-1] == stop, "SFT supervises the answer through the first <|im_end|>"
    junk = [eos, 5, 6]                                                           # material after the stop id: must stay out of every stage's loss
    full = ids[:end + 1] + junk
    full_mask = mask[:end + 1] + [0] * len(junk)
    gen = torch.Generator().manual_seed(7)
    logits = torch.randn(len(full) - 1, codec.provenance["vocab_size"], generator=gen, dtype=torch.float64)
    return dict(codec=codec, stop=stop, eos=eos, ids=full, mask=full_mask, prompt=ids[:start], answer=answer, junk=junk, start=start, logits=logits)


def _fresh(view):
    return view["logits"].clone().requires_grad_(True)


def test_the_three_stages_supervise_the_same_tokens_the_answer_through_the_first_stop_id(view):
    ids, mask, stop = view["ids"], view["mask"], view["stop"]
    labels = probe.shift_labels(ids, mask)
    sft = [t for t in labels if t != probe.IGNORE]
    assert sft == view["answer"]                                                  # SFT: the shifted targets are exactly the answer and its stop id
    comp = torch.tensor([ids[view["start"]:]])                                    # RL: the completion is what the policy sampled after the prompt
    cmask = rollout.completion_mask(comp, stop)
    assert comp[cmask].tolist() == view["answer"] and not cmask[0, len(view["answer"]):].any()          # up to and including the first stop id
    other = [11, 12, stop]
    rec = pr.build_pair("a", view["prompt"], view["answer"] + view["junk"], other, stop_id=stop, provenance=PROVENANCE)
    assert pr.scored_ids(rec, "chosen") == view["answer"]                         # DPO: the scored ids are the actions through the stop id
    assert rec["chosen_suffix"] == view["junk"] and pr.scored_ids(rec, "rejected") == other
    ids_pair, mask_pair = pr.branch_ids_and_mask(rec, "chosen")
    assert ids_pair == ids and mask_pair == [0] * len(view["prompt"]) + [1] * len(view["answer"]) + [0] * len(view["junk"])
    assert mask_pair == mask                                                      # the pair's score mask is the record's loss mask (and zero after the stop id)


def test_sft_on_the_answer_equals_grpo_with_advantage_one_at_ratio_one_on_the_gradient(view):
    ids, mask, stop, start = view["ids"], view["mask"], view["stop"], view["start"]
    n = len(view["answer"])
    L = _fresh(view)
    loss, count = probe.masked_nll_sum(L, torch.tensor(probe.shift_labels(ids, mask)))
    assert count == n
    (loss / count).backward()
    sft_grad = L.grad.clone()
    # the value: SFT's loss is the answer's summed NLL, read independently from the same table
    lp = torch.log_softmax(view["logits"], -1)
    expect = -sum(float(lp[start - 1 + j, ids[start + j]]) for j in range(n))
    assert float(loss) == pytest.approx(expect, rel=1e-6)                         # masked_nll_sum reads the logits in float32, hence 1e-6 and not 1e-12
    # RL: the log-prob of completion token j is row start - 1 + j (the row that predicts ids[start + j]); the rows after the stop id are padding here
    L2 = _fresh(view)
    comp = torch.tensor([ids[start:]])
    rows = torch.arange(start - 1, start - 1 + comp.shape[1])
    new_lp = torch.log_softmax(L2, -1)[rows, comp[0]][None]
    cmask = rollout.completion_mask(comp, stop)
    adv = torch.ones(1, dtype=torch.float64)
    rl_loss, _ = grpo.policy_loss(new_lp, new_lp.detach(), adv, cmask, "grpo")
    assert float(rl_loss) == pytest.approx(-1.0)                                  # -(sum of m * ratio * adv / n) with ratio 1, adv 1
    rl_loss.backward()
    assert torch.allclose(L2.grad, sft_grad, atol=1e-7, rtol=1e-5)                # the same gradient on every logit (SFT's float32 against GRPO's float64)
    supported = sorted(set(torch.nonzero(sft_grad.abs().sum(-1)).flatten().tolist()))
    assert supported == list(range(start - 1, start - 1 + n))                     # and only on the rows that predict the answer: not the prompt, not the junk


@pytest.mark.parametrize("pad", [0, 5])
@pytest.mark.parametrize("algo", ["cispo", "dr_grpo"])
def test_cispo_and_dr_grpo_divide_by_rows_times_padded_width_so_a_token_gets_one_over_k_t(view, algo, pad):
    ids, stop, start = view["ids"], view["stop"], view["start"]
    comp = torch.tensor([ids[start:] + [0] * pad])
    cmask = rollout.completion_mask(comp, stop)
    n, width = int(cmask.sum()), comp.shape[1]
    lp = torch.randn(1, width, dtype=torch.float64, generator=torch.Generator().manual_seed(3)).requires_grad_(True)
    loss, _ = grpo.policy_loss(lp, lp.detach(), torch.tensor([2.0], dtype=torch.float64), cmask, algo)
    loss.backward()
    assert n == len(view["answer"]) and width == len(ids) - start + pad
    expect = torch.where(cmask, torch.full_like(lp, -2.0 / (1 * width)), torch.zeros_like(lp))      # -adv / (k * T) on a supervised token, 0 elsewhere
    assert torch.allclose(lp.grad, expect, atol=1e-14)


def test_grpo_divides_by_the_answers_own_length_and_so_a_longer_pad_changes_nothing(view):
    ids, stop, start = view["ids"], view["stop"], view["start"]
    grads = []
    for pad in (0, 7):
        comp = torch.tensor([ids[start:] + [0] * pad])
        cmask = rollout.completion_mask(comp, stop)
        lp = torch.randn(1, comp.shape[1], dtype=torch.float64, generator=torch.Generator().manual_seed(3)).requires_grad_(True)
        loss, _ = grpo.policy_loss(lp, lp.detach(), torch.tensor([1.5], dtype=torch.float64), cmask, "grpo")
        loss.backward()
        grads.append(lp.grad[0, :len(view["answer"])].clone())
    assert torch.allclose(grads[0], grads[1]) and torch.allclose(grads[0], torch.full_like(grads[0], -1.5 / len(view["answer"])))


def _dpo_value(view, lp_chosen, lp_rejected, ref_chosen, ref_rejected, beta, rec):
    mc, mr = np.array(rec["chosen_mask"]), np.array(rec["rejected_mask"])
    # the pair's masks cover the actions and the suffix; branch_logp is handed per-token log-probs of the same shape
    return pa.dpo_loss(pa.branch_logp(lp_chosen, mc), pa.branch_logp(lp_rejected, mr), pa.branch_logp(ref_chosen, mc), pa.branch_logp(ref_rejected, mr), beta)


def test_dpo_moves_exactly_the_scored_tokens_by_minus_and_plus_beta_sigmoid_of_minus_z(view):
    stop, beta = view["stop"], 0.1
    rejected = [11, 12, 13, stop, view["eos"]]
    rec = pr.build_pair("a", view["prompt"], view["answer"] + view["junk"], rejected, stop_id=stop, provenance=PROVENANCE)
    n_c, n_r = len(rec["chosen_mask"]), len(rec["rejected_mask"])
    rng = np.random.default_rng(5)
    lp_c, lp_r = rng.normal(size=n_c), rng.normal(size=n_r)
    ref_c, ref_r = lp_c.copy(), lp_r.copy()                                       # policy = reference: z = 0, so the loss is log 2 and the slope is beta / 2
    base = _dpo_value(view, lp_c, lp_r, ref_c, ref_r, beta, rec)
    assert base == pytest.approx(np.log(2.0))
    eps = 1e-6

    def slope(which, t):
        up, dn = (lp_c.copy(), lp_r.copy()), (lp_c.copy(), lp_r.copy())
        i = 0 if which == "chosen" else 1
        up[i][t] += eps
        dn[i][t] -= eps
        return (_dpo_value(view, up[0], up[1], ref_c, ref_r, beta, rec) - _dpo_value(view, dn[0], dn[1], ref_c, ref_r, beta, rec)) / (2 * eps)
    n_actions_c, n_actions_r = len(rec["chosen_actions"]), len(rec["rejected_actions"])
    assert n_actions_c == len(view["answer"]) and rec["chosen_actions"][-1] == stop and rec["rejected_actions"][-1] == stop
    for t in range(n_c):                                                          # the suffix (after the stop id) carries no gradient, the actions (stop id included) do
        assert slope("chosen", t) == pytest.approx(-beta / 2 if t < n_actions_c else 0.0, abs=1e-8)
    for t in range(n_r):
        assert slope("rejected", t) == pytest.approx(beta / 2 if t < n_actions_r else 0.0, abs=1e-8)
    # away from z = 0 the slope is -beta * sigmoid(-z) on the chosen tokens: a policy that already prefers the chosen branch is pushed less
    better = lp_c + np.where(np.array(rec["chosen_mask"]) == 1, 0.5, 0.0)
    z = beta * ((pa.branch_logp(better, np.array(rec["chosen_mask"])) - pa.branch_logp(ref_c, np.array(rec["chosen_mask"])))
                - (pa.branch_logp(lp_r, np.array(rec["rejected_mask"])) - pa.branch_logp(ref_r, np.array(rec["rejected_mask"]))))
    up, dn = better.copy(), better.copy()
    up[0] += eps
    dn[0] -= eps
    got = (_dpo_value(view, up, lp_r, ref_c, ref_r, beta, rec) - _dpo_value(view, dn, lp_r, ref_c, ref_r, beta, rec)) / (2 * eps)
    assert got == pytest.approx(-beta / (1.0 + np.exp(z)), abs=1e-8) and z > 0


def test_the_dpo_branch_score_is_the_same_summed_log_prob_that_sft_averages(view):
    """The chosen branch's score is the sum, over the answer's tokens, of the log-prob of each token given what precedes it: the SFT loss times its count."""
    stop, ids, start = view["stop"], view["ids"], view["start"]
    rec = pr.build_pair("a", view["prompt"], view["answer"] + view["junk"], [11, stop], stop_id=stop, provenance=PROVENANCE)
    lp = torch.log_softmax(view["logits"], -1)
    token_lp = np.array([float(lp[start - 1 + j, ids[start + j]]) for j in range(len(view["answer"]))] + [0.0] * len(view["junk"]))
    score = pa.branch_logp(token_lp, np.array(rec["chosen_mask"]))
    loss, count = probe.masked_nll_sum(view["logits"], torch.tensor(probe.shift_labels(ids, view["mask"])))
    assert score == pytest.approx(-float(loss), rel=1e-6) and count == len(view["answer"])
