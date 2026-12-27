"""#2156: a multiple-choice continuation is scored with its own bytes when the tokenizer merges across the boundary.

HFLM's rule takes the continuation ids as the tail of the joint ids, after the context's. When the tokenizer merges the
context's last bytes with the continuation's first bytes, that tail drops or adds bytes at the boundary. LabLM (native)
and FixedTokensLM (GGUF, and Team 12's vLLM through it) then score the continuation's own ids and count the request.
The stand-in tokenizer has one id per byte plus two merges that cross a boundary, as p1536 does (":(" and ".\\n").

    pytest teams/09-evaluation/harness_lab/tests/test_continuation_ids.py -q

The real-tokenizer check runs when P1536_TOKENIZER names the frozen p1536 tokenizer.json (skipped, with a reason,
otherwise).
"""
import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import lm_eval_lab  # noqa: E402
from lm_eval_lab import LabLM  # noqa: E402
from minibench_gguf import FixedTokensLM  # noqa: E402
from test_lm_eval_lab import PAIRS, manual, reqs  # noqa: E402

MERGES = {b":(": 2 + 256, b".\n": 2 + 256 + 1}
V = 2 + 256 + len(MERGES)          # pad, bos, one id per byte, the merges


class MergingTokenizer:
    """One id per UTF-8 byte, except that ":(" and ".\\n" are one id each, merged left to right."""

    def encode(self, text, add_special_tokens=False):
        raw, ids, i = text.encode("utf-8"), [], 0
        while i < len(raw):
            if raw[i:i + 2] in MERGES:
                ids.append(MERGES[raw[i:i + 2]])
                i += 2
            else:
                ids.append(2 + raw[i])
                i += 1
        return SimpleNamespace(ids=ids)

    def encode_batch(self, texts, add_special_tokens=False):
        return [self.encode(t) for t in texts]


class MergingArtifacts:
    pad_id, bos_id = 0, 1

    def __init__(self):
        self.tokenizer = MergingTokenizer()
        self.bytes = np.zeros((V, 4), dtype=np.uint8)
        self.lengths = np.ones(V, dtype=np.int16)
        self.bytes[2:2 + 256, 0] = np.arange(256)
        for pair, i in MERGES.items():
            self.bytes[i, :2], self.lengths[i] = list(pair), 2


class StubModel(nn.Module):
    """test_lm_eval_lab's causal stand-in (mean of the embeddings so far), for this vocabulary."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.emb = nn.Embedding(V, 16)
        self.head = nn.Linear(16, V, bias=False)

    def hidden(self, ids, valid):
        e = self.emb(ids) * valid[..., None]
        steps = torch.arange(1, ids.shape[1] + 1, dtype=e.dtype, device=ids.device)[None, :, None]
        return e.cumsum(1) / steps


def ids(text):
    return MergingTokenizer().encode(text).ids


def native():
    return LabLM(StubModel().eval(), MergingArtifacts(), block_size=512, device="cpu", bf16=False,
                 max_batch_tokens=16384)


# context, continuation: Soma's example (":" + "(" merge), and the latex_v1_env layout (the prompt's final newline
# moves to the continuation, and "." + "\n" merge)
MERGED = [("Answer:", "(A) Paris"), ("\\begin{itemize}\n  \\item a.\n", "\\end{itemize}")]


def test_the_joint_tail_is_wrong_here():
    """The two cases really cross the boundary: the joint ids do not start with the context ids."""
    for context, continuation in MERGED:
        c, x = lm_eval_lab.split_pair(context, continuation)
        assert ids(c + x)[:len(ids(c))] != ids(c)


@pytest.mark.parametrize("pair", MERGED)
def test_a_merge_across_the_boundary_scores_the_continuations_own_ids(pair):
    lm = native()
    c, x = lm_eval_lab.split_pair(*pair)
    want = lm.loglikelihood_tokens([(np.array(ids(c)), np.array(ids(x)))])
    assert lm.loglikelihood(reqs([pair])) == want
    assert lm.boundary_merges == 1


def test_a_merge_that_leaves_no_tail_is_scored():
    """"Q." + ".\\n...": the joint ids after the context's are only the rest of the continuation; with a continuation of
    one newline, nothing is left, and the old code stopped with "a continuation produced no tokens"."""
    lm = native()
    (lp, _), = lm.loglikelihood(reqs([("Q.", "\n")]))
    assert lp == lm.loglikelihood_tokens([(np.array(ids("Q.")), np.array(ids("\n")))])[0][0]


def test_without_a_merge_hflms_tail_is_kept_and_nothing_is_counted():
    model, art = StubModel().eval(), MergingArtifacts()
    lm = LabLM(model, art, block_size=512, device="cpu", bf16=False, max_batch_tokens=16384)
    for (ctx, cont), (lp, _) in zip(PAIRS, lm.loglikelihood(reqs(PAIRS))):
        assert lp == pytest.approx(manual(model, art, ctx, cont, 512), abs=1e-4)
    assert lm.boundary_merges == 0


def test_merges_are_counted_per_request_and_add_up():
    lm = native()
    lm.loglikelihood(reqs(MERGED + [MERGED[0]] + PAIRS))
    lm.loglikelihood(reqs(MERGED))
    assert lm.boundary_merges == 5


def test_the_counter_is_in_the_guard_counts():
    assert "boundary_merges" in lm_eval_lab.LM_COUNTERS
    assert lm_eval_lab.lm_counts(native())["boundary_merges"] == 0


# ---- FixedTokensLM: the GGUF scorer, and Team 12's vLLM scorer, which inherits its loglikelihood -----------------

def gguf(cls=FixedTokensLM):
    logits = np.random.default_rng(0).normal(size=(64, V))
    llm = SimpleNamespace(n_vocab=lambda: V, token_bos=lambda: 1, scores=logits)
    backend = SimpleNamespace(llm=llm, _eval_reuse_prefix=lambda tokens: None)
    return cls(backend, MergingArtifacts(), 64)


@pytest.mark.parametrize("pair", MERGED)
def test_gguf_scores_the_continuations_own_ids_after_a_merge(pair):
    lm = gguf()
    c, x = lm_eval_lab.split_pair(*pair)
    assert lm.loglikelihood(reqs([pair])) == lm.loglikelihood_tokens([(ids(c), ids(x))])
    assert lm.boundary_merges == 1


def test_gguf_keeps_hflms_tail_without_a_merge():
    lm = gguf()
    for pair in PAIRS:
        c, x = lm_eval_lab.split_pair(*pair)
        assert lm.loglikelihood(reqs([pair])) == lm.loglikelihood_tokens([(ids(c), ids(c + x)[len(ids(c)):])])
    assert lm.boundary_merges == 0


def test_a_subclass_that_skips_fixedtokenslms_init_still_counts():
    """Team 12's VllmLM sets its own fields and does not call FixedTokensLM.__init__."""

    class NoInit(FixedTokensLM):
        def __init__(self, backend, art, block):
            self.backend, self.art, self.block_size, self.start = backend, art, block, art.bos_id

    lm = gguf(NoInit)
    lm.loglikelihood(reqs(MERGED))
    assert lm.boundary_merges == 2


# ---- minibench sidecars: a score from before the change is not paired with one from after it ----------------------

def sidecar(**extra):
    identity = dict.fromkeys(("suite_sha256", "items_sha256", "heldout_sha256", "heldout_sources_sha256",
                              "tokenizer_sha256"), "sha")
    return {**identity, "schema_version": "minibench_cont_v1", "profile": "quick", "suite": "minibench_v1",
            "items": {"task": [{"id": "1", "correct": True, "gold_nll_nats": 4.0, "utf8_bytes": 5}]},
            "heldout": {"val/bpb": 2.5}, **extra}


def test_every_sidecar_names_the_continuation_ids_rule():
    import minibench_lab

    suite = object.__new__(minibench_lab.MiniBenchmark)
    suite.a = SimpleNamespace(profile="quick", tokenizer_sha256="t" * 64)
    suite.revision, suite.suite_sha, suite.rule, suite.items_sha = 2, "s" * 64, "production", "i" * 64
    suite.heldout_text, suite.heldout_sources, suite.doc_counts, suite.art = b"", b"", {}, SimpleNamespace()
    assert suite.evidence_identity()["continuation_ids"] == "joint_tail_or_own"


def test_compare_refuses_a_sidecar_scored_before_the_change():
    from minibench_compare import compare

    new = sidecar(continuation_ids="joint_tail_or_own")
    assert compare(new, new)["heldout_bpb_delta"] == {"val/bpb": 0.0}
    for left, right in ((new, sidecar()), (sidecar(), new)):
        with pytest.raises(ValueError, match="continuation ids"):
            compare(left, right)
    assert compare(sidecar(), sidecar())["heldout_bpb_delta"] == {"val/bpb": 0.0}   # two old sidecars: as before


# ---- the real tokenizer ---------------------------------------------------------------------------------------------

P1536_SHA256 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
TOKENIZER = os.environ.get("P1536_TOKENIZER")


@pytest.mark.skipif(not TOKENIZER, reason="set P1536_TOKENIZER to the frozen p1536 tokenizer.json")
def test_real_latex_environment_items_cross_the_boundary_and_now_score_their_own_bytes():
    """minibench_v1 full, latex_v1_env (items made locally, no cache): with p1536, 38 of 50 items have choices whose
    joint tail is not the choice. The ids scored now rebuild each continuation's exact bytes."""
    from tokenizers import Tokenizer

    from minibench_items import latex_items

    assert hashlib.sha256(Path(TOKENIZER).read_bytes()).hexdigest() == P1536_SHA256, "not the frozen p1536 tokenizer"
    tok = Tokenizer.from_file(TOKENIZER)
    art = SimpleNamespace(tokenizer=tok, bytes=np.zeros((131072, 1), dtype=np.uint8),
                          lengths=np.ones(131072, dtype=np.int16), pad_id=0, bos_id=1)
    seen = []

    class Recording(LabLM):
        def loglikelihood_tokens(self, pairs, **kw):
            pairs = list(pairs)
            seen.extend(pairs)
            return [(0.0, False)] * len(pairs)

    lm = Recording(SimpleNamespace(head=nn.Linear(1, 131072, bias=False)), art, 2048, "cpu", False, 16384)
    items = latex_items("env", 50, 42)
    pairs = [lm_eval_lab.split_pair(item.prompt, choice) for item in items for choice in item.choices]
    lm.loglikelihood(reqs(pairs))
    moved = {i // 4 for i, (c, x) in enumerate(pairs)
             if tok.encode(c + x, add_special_tokens=False).ids[:len(seen[i][0])] != list(seen[i][0])}
    assert len(moved) == 38 and lm.boundary_merges == 152
    for (c, x), (_, cont) in zip(pairs, seen):
        assert tok.decode(list(cont)) == x
