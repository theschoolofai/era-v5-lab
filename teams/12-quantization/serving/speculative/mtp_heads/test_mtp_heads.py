"""CPU tests for mtp_heads.py on a tiny random Llama in float64: the decoding loop returns plain greedy's tokens whatever
the draft, counts accepted drafts and forwards correctly, drops a rejected draft from the cache, the teacher-forced
targets are t+2, and head B starts as the base model's own next-token head."""
import math

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")

import mtp_heads as mh  # noqa: E402

V = 96


@pytest.fixture(scope="module")
def base():
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                                   tie_word_embeddings=True, initializer_range=1.0)
    m = transformers.LlamaForCausalLM(cfg).double().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def test_the_tiny_model_uses_its_context(base):
    # at the default init scale (0.02) a tiny random model repeats one token and ignores its context, and the cache and
    # hidden-state tests below would pass with those bugs in place
    seq = mh.plain_greedy(base, prompt(), 40)
    other = prompt().clone()
    other[0, 2] = (other[0, 2] + 7) % V
    assert len(set(seq)) >= 20
    assert sum(x != y for x, y in zip(seq, mh.plain_greedy(base, other, 40))) >= 20


def prompt(seed=1, n=12):
    return torch.randint(0, V, (1, n), generator=torch.Generator().manual_seed(seed))


class Scripted(torch.nn.Module):
    """Drafts from plain greedy's own tokens: always the right token (`right`), or always a wrong one. Checks that the
    loop hands it the x1 that plain greedy has at that point, and the hidden state whose greedy next token is x1."""

    def __init__(self, base, seq, right):
        super().__init__()
        self.base, self.seq, self.right, self.i = base, seq, right, 0

    def forward(self, h, x1):
        assert x1.item() == self.seq[self.i]
        assert self.base.lm_head(h).argmax().item() == x1.item()
        nxt = self.seq[self.i + 1]
        tok = nxt if self.right else (nxt + 1) % V
        self.i += 2 if self.right else 1
        out = torch.full((1, 1, V), -1e9, dtype=torch.float64)
        out[0, 0, tok] = 0.0
        return out


@pytest.mark.parametrize("n", [1, 2, 7, 30])
def test_every_draft_right(base, n):
    seq = mh.plain_greedy(base, prompt(), n + 2)
    toks, st = mh.spec_greedy(base, Scripted(base, seq, True), prompt(), n)
    assert toks == seq[:n]
    assert st["forwards"] == math.ceil((n - 1) / 2) and st["accepted"] == st["forwards"]


@pytest.mark.parametrize("n", [1, 2, 7, 30])
def test_every_draft_wrong(base, n):
    # each rejected draft must leave the cache: a stale entry would change the later tokens
    seq = mh.plain_greedy(base, prompt(), n + 2)
    toks, st = mh.spec_greedy(base, Scripted(base, seq, False), prompt(), n)
    assert toks == seq[:n]
    assert st["forwards"] == n - 1 and st["accepted"] == 0


@pytest.mark.parametrize("arm", ["A", "B"])
def test_real_heads_give_plain_greedy(base, arm):
    torch.manual_seed(3)
    head = mh.make_head(arm, base)
    with torch.no_grad():
        for p in mh.trainable(head):
            p.add_(torch.randn_like(p) * 0.1)
    for s in range(4):
        n = 40
        toks, st = mh.spec_greedy(base, head, prompt(s), n)
        assert toks == mh.plain_greedy(base, prompt(s), n)
        assert st["forwards"] + st["accepted"] >= n - 1          # each forward gives 1 token, or 2 if accepted


def test_gaps_line_up_with_tokens(base):
    g_plain, g_spec = [], []
    toks = mh.plain_greedy(base, prompt(), 20, g_plain)
    seq = mh.plain_greedy(base, prompt(), 22)
    mh.spec_greedy(base, Scripted(base, seq, True), prompt(), 20, g_spec)
    assert len(g_plain) == len(toks) == 20
    np.testing.assert_allclose(g_spec[:20], g_plain, rtol=1e-9, atol=1e-9)


def test_teacher_forced_targets_are_t_plus_2(base):
    # tokens where x_{t+2} = x_{t+1} + 1: a head that drafts x1 + 1 is always right, one that drafts x1 never
    held = (np.arange(2 * mh.T) % V).astype(np.int32)

    class Shift(torch.nn.Module):
        def __init__(self, k):
            super().__init__()
            self.k = k

        def forward(self, h, x1):
            return torch.nn.functional.one_hot((x1 + self.k) % V, V).double()

    assert mh.teacher_forced(base, Shift(1), held)["draft_top1_t2"] == 1.0
    assert mh.teacher_forced(base, Shift(0), held)["draft_top1_t2"] == 0.0


def test_head_b_starts_as_the_next_token_head(base):
    # at the start z = norm(h_t) (the embedding half of W_p is zero) and u = z (the MLP's last matrix is zero), so
    # head B is the base output head on a rescaled h_t: the same greedy token, whatever x1 is
    head = mh.make_head("B", base)
    h = base.model(input_ids=prompt(n=16)).last_hidden_state
    x1 = prompt(seed=5, n=16)
    expected = head.head(head.n_u(head.n_h(h.float())).to(h.dtype)).float()
    torch.testing.assert_close(head(h, x1), expected, rtol=0, atol=1e-6)
    assert torch.equal(head(h, x1).argmax(-1), base.lm_head(h).argmax(-1))


def test_head_a_starts_as_the_output_head(base):
    head = mh.make_head("A", base)
    h = base.model(input_ids=prompt(n=16)).last_hidden_state
    assert torch.equal(head(h).argmax(-1), base.lm_head(h).argmax(-1))
    assert [p is head.W for p in mh.trainable(head)] == [True]


def test_head_b_trains_only_its_own_block(base):
    head = mh.make_head("B", base)
    d = base.config.hidden_size
    shared = {id(p) for p in base.parameters()}
    params = mh.trainable(head)
    assert not any(id(p) in shared for p in params)
    assert sum(p.numel() for p in params) == 2 * d * d + 3 * (d * 2 * d) + 4 * d


@pytest.mark.parametrize("arm", ["A", "B"])
def test_checkpoint_keeps_every_trained_weight_and_nothing_shared(base, arm):
    head = mh.make_head(arm, base)
    own = {n for n, _ in head.named_parameters() if not n.startswith(("embed.", "head."))}
    assert set(mh.head_state(head)) == own
    assert len(mh.trainable(head)) == len(own)


def test_plain_greedy_matches_argmax_without_a_cache(base):
    p = prompt()
    ids, ref = p.clone(), []
    for _ in range(20):
        nxt = base(input_ids=ids).logits[0, -1].argmax().item()
        ref.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]])], 1)
    assert mh.plain_greedy(base, p, 20) == ref


def trained_like(arm, base, seed=0):
    torch.manual_seed(seed)
    head = mh.make_head(arm, base)
    with torch.no_grad():
        for p in mh.trainable(head):
            p.add_(torch.randn_like(p) * 0.1)
    return head


def test_head_b_uses_the_next_token_and_bh_does_not(base):
    h = base.model(input_ids=prompt(n=8)).last_hidden_state
    x, y = prompt(seed=2, n=8), prompt(seed=3, n=8)
    b, bh = trained_like("B", base), trained_like("Bh", base)
    assert not torch.allclose(b(h, x), b(h, y))
    assert torch.equal(bh(h, x), bh(h, y))


def test_bh_keeps_the_next_token_half_of_w_p_at_zero(base):
    head = mh.make_head("Bh", base)
    h = base.model(input_ids=prompt(n=8)).last_hidden_state
    head(h, prompt(seed=2, n=8)).sum().backward()
    d = base.config.hidden_size
    assert torch.count_nonzero(head.proj.weight.grad[:, d:]) == 0
    assert torch.count_nonzero(head.proj.weight.grad[:, :d]) > 0


def test_head_a_in_bf16_computes_in_bf16(base):
    head = mh.make_head("A", base)
    h = base.model(input_ids=prompt(n=8)).last_hidden_state
    ref = head(h)
    head.W.data = head.W.data.to(torch.bfloat16)
    out = head(h)
    assert out.dtype == torch.float32 and not torch.equal(out, ref)
    torch.testing.assert_close(out, ref, rtol=0.05, atol=0.05)


@pytest.mark.parametrize("arm", ["A", "B", "Bh"])
def test_load_head_round_trip(base, arm, tmp_path):
    import argparse
    head = trained_like(arm, base, seed=1)
    torch.save({"arm": arm, "state": mh.head_state(head)}, tmp_path / "h.pt")
    _, loaded = mh.load_head(argparse.Namespace(ckpt=tmp_path / "h.pt"), base, torch.device("cpu"))
    h = base.model(input_ids=prompt(n=8)).last_hidden_state
    x1 = prompt(seed=4, n=8)
    torch.testing.assert_close(loaded(h, x1), head(h, x1))


def test_teacher_forced_agreement_is_with_the_base_models_t2_choice(base):
    # a head that returns exactly the base model's logits at position t+1 agrees with its t+2 choice everywhere
    held = (np.random.default_rng(0).integers(0, V, 2 * mh.T)).astype(np.int32)
    ids = torch.from_numpy(held.reshape(2, mh.T).astype(np.int64))
    nxt = base.lm_head(base.model(input_ids=ids).last_hidden_state)[:, 1:-1]

    class PeekNext(torch.nn.Module):
        def forward(self, h, x1):
            return nxt

    r = mh.teacher_forced(base, PeekNext(), held)
    assert r["draft_top1_vs_base_greedy_t2"] == 1.0
    assert r["heldout_positions"] == 2 * (mh.T - 2)


def test_speculative_totals(base):
    held = np.random.default_rng(0).integers(0, V, 3 * mh.ROW).astype(np.int32)
    r = mh.speculative(base, mh.make_head("A", base), held, prompts=2, new_tokens=9)
    per = r["per_prompt"]
    assert r["drafts"] == sum(x["forwards"] for x in per) and r["accepted"] == sum(x["accepted"] for x in per)
    assert r["tokens_per_forward"] == pytest.approx(2 * 8 / r["drafts"])
    assert r["speedup"] == pytest.approx(r["tokens_per_forward"] / r["check_step_vs_plain_step"], rel=1e-9)
    assert r["prompts_differing_from_plain_greedy"] == 0
    assert [x["prompt"] for x in per] == [0, 1]


@pytest.mark.parametrize("arm", ["A", "B"])
def test_train_moves_only_the_head(arm, tmp_path, monkeypatch):
    # two real training steps through `train` on a tiny saved model (CPU): the loss is logged, the head's weights
    # move, and the checkpoint holds them
    import argparse
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
    transformers.LlamaForCausalLM(cfg).save_pretrained(tmp_path / "m")
    np.save(tmp_path / "train.npy", np.random.default_rng(0).integers(0, V, 8 * mh.T).astype(np.int32))
    monkeypatch.setattr(mh, "device", lambda: torch.device("cpu"))
    a = argparse.Namespace(model=str(tmp_path / "m"), data=str(tmp_path), arm=arm, seed=1, out=str(tmp_path / "h.pt"),
                           steps=2, lr=1e-2, stop_after=0)
    mh.train(a)
    ck = torch.load(tmp_path / "h.pt")
    start = mh.head_state(mh.make_head(arm, mh.load_base(a.model, torch.device("cpu"))))
    assert set(ck["state"]) == set(start) and len(ck["log"]) == 2 and ck["tokens"] == 2 * mh.B * mh.T
    assert any(not torch.equal(ck["state"][k], start[k]) for k in start)


def test_speculative_reports_where_the_texts_split(base, monkeypatch):
    held = np.random.default_rng(0).integers(0, V, 3 * mh.ROW).astype(np.int32)
    real = mh.spec_greedy

    def altered(*args, **kw):
        toks, st = real(*args, **kw)
        toks[3] = (toks[3] + 1) % V
        return toks, st

    monkeypatch.setattr(mh, "spec_greedy", altered)
    r = mh.speculative(base, mh.make_head("A", base), held, prompts=2, new_tokens=9)
    assert r["prompts_differing_from_plain_greedy"] == 2
    assert [x["first_difference"] for x in r["per_prompt"]] == [3, 3]


def test_speculative_ratios_on_a_fake_clock(base, monkeypatch):
    # plain takes 1 s and speculative 3 s per prompt on a fake clock, so every ratio is known exactly
    clock = [0.0]
    monkeypatch.setattr(mh.time, "perf_counter", lambda: clock[0])
    real_plain, real_spec = mh.plain_greedy, mh.spec_greedy

    def plain(*a, **k):
        clock[0] += 1.0
        return real_plain(*a, **k)

    def spec(*a, **k):
        clock[0] += 3.0
        return real_spec(*a, **k)

    held = np.random.default_rng(0).integers(0, V, 3 * mh.ROW).astype(np.int32)
    head = mh.make_head("A", base)
    monkeypatch.setattr(mh, "plain_greedy", plain)
    monkeypatch.setattr(mh, "spec_greedy", spec)
    r = mh.speculative(base, head, held, prompts=2, new_tokens=9)
    assert r["speedup"] == pytest.approx(1 / 3)
    assert r["check_step_vs_plain_step"] == pytest.approx((6.0 / r["drafts"]) / (2.0 / 16))
    assert r["plain_tok_s"] == pytest.approx(18 / 2.0) and r["spec_tok_s"] == pytest.approx(18 / 6.0)
