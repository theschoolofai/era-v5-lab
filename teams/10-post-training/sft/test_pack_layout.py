"""Tests for pack_layout.py. Rows are code-generated lengths and token ids, never training data.

    python -m pytest teams/10-post-training/sft/test_pack_layout.py -q
"""

import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pack_layout as pl  # noqa: E402


def _load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bench = _load("g10_bench_train", HERE / "bench" / "train.py")


def make_rows(lengths, seed=0, vocab=50):
    rng = random.Random(seed)
    rows = []
    for i, n in enumerate(lengths):
        cut = rng.randint(0, n)                       # a context prefix, then a trained suffix
        rows.append({"id": i, "input_ids": [rng.randint(1, vocab - 1) for _ in range(n)], "loss_mask": [0] * cut + [1] * (n - cut)})
    return rows


@pytest.mark.parametrize("seed", range(40))
def test_the_packs_are_the_bench_packs(seed):
    rng = random.Random(seed)
    capacity = rng.choice([16, 64, 200, 1000])
    lengths = [rng.randint(1, capacity) for _ in range(rng.randint(0, 150))]
    rows = [{"id": i, "input_ids": [0] * n} for i, n in enumerate(lengths)]
    want = [[r["id"] for r in b] for b in bench.pack_bins(rows, capacity)]
    assert pl.plan_packs(lengths, capacity) == want


def test_the_packs_are_the_bench_packs_at_the_mix_capacity():
    rng = random.Random(11)
    lengths = [rng.randint(20, 3000) for _ in range(4000)]
    rows = [{"id": i, "input_ids": [0] * n} for i, n in enumerate(lengths)]
    assert pl.plan_packs(lengths, 32768) == [[r["id"] for r in b] for b in bench.pack_bins(rows, 32768)]


def test_every_row_once_and_no_pack_over_capacity():
    rng = random.Random(7)
    lengths = [rng.randint(1, 300) for _ in range(2000)]
    packs = pl.plan_packs(lengths, 1000)
    flat = sorted(i for p in packs for i in p)
    assert flat == list(range(len(lengths)))
    assert all(sum(lengths[i] for i in p) <= 1000 for p in packs)


def test_planner_edges():
    assert pl.plan_packs([], 10) == []
    assert pl.plan_packs([10], 10) == [[0]]                   # a row that fills a pack
    assert pl.plan_packs([5, 5, 5, 5], 10) == [[0, 1], [2, 3]]  # equal lengths keep input order
    with pytest.raises(ValueError, match="row 1 has 11 tokens"):
        pl.plan_packs([3, 11], 10)
    with pytest.raises(ValueError, match="row 0 has 0 tokens"):
        pl.plan_packs([0, 3], 10)
    with pytest.raises(ValueError, match="capacity"):
        pl.plan_packs([1], 0)


def test_planner_opens_many_packs():
    packs = pl.plan_packs([7] * 5000, 10)                       # one row per pack: the tree has to grow many times
    assert len(packs) == 5000 and packs[0] == [0] and packs[-1] == [4999]


def test_layout_fields():
    rows = [{"input_ids": [11, 12, 13], "loss_mask": [1, 0, 1]}, {"input_ids": [21, 22], "loss_mask": [0, 1]}]
    lay = pl.layout(rows, 8, pad_id=99)
    assert lay["input_ids"].tolist() == [11, 12, 13, 21, 22, 99, 99, 99]
    assert lay["doc_ids"].tolist() == [1, 1, 1, 2, 2, 0, 0, 0]
    assert lay["pos_ids"].tolist() == [0, 1, 2, 0, 1, 0, 0, 0]
    assert lay["loss_mask"].tolist() == [0, 0, 1, 0, 1, 0, 0, 0]          # first token of each document is never trained
    assert lay["cu_seqlens"].tolist() == [0, 3, 5] and lay["cu_seqlens"].dtype == np.int32
    assert lay["max_seqlen"] == 3 and lay["tokens"] == 5
    assert pl.shifted_labels(lay).tolist() == [pl.IGNORE, 13, pl.IGNORE, 22, pl.IGNORE, pl.IGNORE, pl.IGNORE]


def test_layout_refuses_bad_input():
    ok = {"input_ids": [1, 2], "loss_mask": [0, 1]}
    with pytest.raises(ValueError, match="does not fit"):
        pl.layout([ok, ok], 3)
    with pytest.raises(ValueError, match="loss_mask has 1 entries"):
        pl.layout([{"input_ids": [1, 2], "loss_mask": [1]}], 4)
    with pytest.raises(ValueError, match="other than 0 and 1"):
        pl.layout([{"input_ids": [1, 2], "loss_mask": [0, 2]}], 4)
    with pytest.raises(ValueError, match="empty"):
        pl.layout([{"input_ids": [], "loss_mask": []}], 4)
    assert pl.layout([], 4)["cu_seqlens"].tolist() == [0] and pl.layout([], 4)["max_seqlen"] == 0


def test_the_labels_are_the_bench_labels_and_never_cross_a_document():
    lengths = [37, 5, 21, 9, 60, 2]
    rows = make_rows(lengths, seed=3)
    for b in bench.pack_bins(rows, 100):
        lay = pl.layout(b, sum(len(r["input_ids"]) for r in b))     # the bench pads to the pack's own length: same T
        want = bench.collate_packed([b], 0).labels[0].numpy()
        assert pl.shifted_labels(lay).tolist() == want.tolist()
        cu = lay["cu_seqlens"].tolist()
        for end in cu[1:-1]:                                        # the last token of a document has no label
            assert pl.shifted_labels(lay)[end - 1] == pl.IGNORE


def test_shifted_labels_guard_a_layout_that_was_not_built_by_layout():
    """layout() zeroes the first token's mask, so the document check in shifted_labels only matters for a layout made some other way."""
    lay = {"input_ids": np.array([1, 2, 3, 4, 5, 0]), "doc_ids": np.array([1, 1, 2, 2, 2, 0]),
           "loss_mask": np.array([1, 1, 1, 1, 1, 1], dtype=np.uint8)}
    assert pl.shifted_labels(lay).tolist() == [2, pl.IGNORE, 4, 5, pl.IGNORE]


def test_cu_seqlens_agree_with_doc_ids_and_positions_restart():
    rows = make_rows([4, 7, 1, 9], seed=1)
    lay = pl.layout(rows, 30)
    cu = lay["cu_seqlens"]
    for k in range(len(cu) - 1):
        assert (lay["doc_ids"][cu[k]:cu[k + 1]] == k + 1).all()
        assert lay["pos_ids"][cu[k]:cu[k + 1]].tolist() == list(range(cu[k + 1] - cu[k]))
    assert (lay["doc_ids"][cu[-1]:] == 0).all()


# ---- the property that matters: a packed sequence trains exactly like its documents trained one by one

class TinyCausalLM(torch.nn.Module):
    """One attention layer with learned positions from pos_ids; the attention mask comes from doc_ids (dense, for a small T only)."""

    def __init__(self, vocab=50, d=16, max_pos=64):
        super().__init__()
        torch.manual_seed(0)
        self.tok, self.pos = torch.nn.Embedding(vocab, d), torch.nn.Embedding(max_pos, d)
        self.qkv, self.out, self.head = torch.nn.Linear(d, 3 * d), torch.nn.Linear(d, d), torch.nn.Linear(d, vocab)

    def forward(self, ids, pos, doc=None):
        x = self.tok(ids) + self.pos(pos)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        T = ids.shape[1]
        allow = torch.tril(torch.ones(T, T, dtype=torch.bool))
        if doc is not None:
            allow = allow & (doc[:, :, None] == doc[:, None, :])
        a = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None], attn_mask=allow[:, None] if doc is not None else None,
                                           is_causal=doc is None)[:, 0]
        return self.head(x + self.out(a))


def nll_sum(model, ids, pos, labels, doc=None):
    logits = model(ids, pos, doc)[:, :-1]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=pl.IGNORE, reduction="sum")


def test_packed_loss_equals_the_sum_of_the_separate_losses():
    model = TinyCausalLM().eval()
    rows = make_rows([9, 14, 6, 11], seed=5)
    lay = pl.layout(rows, 48)
    t = {k: torch.as_tensor(lay[k]).long()[None] for k in ("input_ids", "pos_ids", "doc_ids")}
    labels = torch.as_tensor(pl.shifted_labels(lay))[None]
    with torch.no_grad():
        packed = nll_sum(model, t["input_ids"], t["pos_ids"], labels, t["doc_ids"])
        separate = 0.0
        for r in rows:
            one = pl.layout([r], len(r["input_ids"]))
            ids = torch.as_tensor(one["input_ids"]).long()[None]
            pos = torch.as_tensor(one["pos_ids"]).long()[None]
            lab = torch.as_tensor(pl.shifted_labels(one))[None]
            separate += nll_sum(model, ids, pos, lab).item()
        # the same per-position logits too, not only the sum
        cu = lay["cu_seqlens"]
        for k, r in enumerate(rows):
            n = len(r["input_ids"])
            alone = model(torch.as_tensor(r["input_ids"])[None], torch.arange(n)[None])
            inside = model(t["input_ids"], t["pos_ids"], t["doc_ids"])[:, cu[k]:cu[k + 1]]
            assert torch.allclose(alone, inside, atol=1e-5)
    assert float(packed) == pytest.approx(separate, rel=1e-5)


def test_without_the_document_mask_the_equality_breaks():
    """Control: the same pack read as plain causal text (no mask) gives other logits, so the test above can fail."""
    model = TinyCausalLM().eval()
    rows = make_rows([9, 14], seed=5)
    lay = pl.layout(rows, 23)
    ids, pos = (torch.as_tensor(lay[k]).long()[None] for k in ("input_ids", "pos_ids"))
    with torch.no_grad():
        plain = model(ids, pos)[:, 9:23]
        alone = model(torch.as_tensor(rows[1]["input_ids"])[None], torch.arange(14)[None])
    assert not torch.allclose(plain, alone, atol=1e-5)


# ---- the numbers

def test_padded_positions_are_the_bench_batches():
    for seed in range(30):
        rng = random.Random(seed)
        lengths = [rng.randint(1, 400) for _ in range(rng.randint(0, 120))]
        micro = rng.choice([400, 1000, 4096])
        rows = [{"id": i, "input_ids": [0] * n} for i, n in enumerate(lengths)]
        want = sum(len(g) * max(len(r["input_ids"]) for r in g) for g in bench.plan_microbatches(rows, micro))
        assert pl.padded_positions(lengths, micro) == want


def test_stats_by_hand():
    lengths = [6, 4, 5, 5]                                      # capacity 10: [6, 4] and [5, 5]
    packs = pl.plan_packs(lengths, 10)
    assert packs == [[0, 1], [2, 3]]
    s = pl.pack_stats(lengths, packs, 10, micro_tokens=20)
    assert (s["rows"], s["tokens"], s["packs"], s["positions"], s["fill"]) == (4, 20, 2, 20, 1.0)
    assert s["rows_per_pack"] == {"min": 2, "max": 2, "mean": 2.0}
    # unpacked at 20 positions a batch: sorted 4, 5, 5, 6 -> [4, 5, 5] (3 x 5 = 15), then 6 alone (4 x 6 = 24 > 20): 15 + 6 = 21
    assert s["unpacked"] == {"micro_tokens": 20, "positions": 21, "fill": round(20 / 21, 6), "packed_positions_over_unpacked": round(20 / 21, 6)}
    assert pl.pack_stats([], [], 10)["fill"] is None


def test_cli_reads_jsonl_and_text_lengths(tmp_path, capsys):
    j = tmp_path / "rows.jsonl"
    j.write_text(json.dumps({"n_tokens": 6}) + "\n" + json.dumps({"input_ids": [1, 2, 3, 4]}) + "\n", encoding="utf-8")
    assert pl.main(["stats", "--lengths", str(j), "--capacity", "10", "--micro-tokens", "20"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["rows"] == 2 and out["packs"] == 1 and out["fill"] == 1.0 and "unpacked" in out
    t = tmp_path / "lengths.txt"
    t.write_text("6\n4\n\n", encoding="utf-8")
    assert pl.read_lengths(t) == [6, 4]
    bad = tmp_path / "bad.jsonl"
    bad.write_text('"x"\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="not a row object"):
        pl.read_lengths(bad)
    bad.write_text('{"id": 1}\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="none of"):
        pl.read_lengths(bad)


def test_read_lengths_takes_gz_and_the_tokens_field(tmp_path):
    import gzip
    g = tmp_path / "rows.jsonl.gz"
    with gzip.open(g, "wt", encoding="utf-8") as h:
        h.write(json.dumps({"tokens": 7}) + "\n" + json.dumps({"n_tokens": 3}) + "\n" + json.dumps({"input_ids": [1, 2]}) + "\n")
    assert pl.read_lengths(g) == [7, 3, 2]
    z = tmp_path / "lengths.txt.gz"
    with gzip.open(z, "wt", encoding="utf-8") as h:
        h.write("5\n6\n")
    assert pl.read_lengths(z) == [5, 6]


def test_cu_seqlens_stops_at_tokens_and_padding_is_no_segment():
    lay = pl.layout(make_rows([5, 3], seed=1), 20)
    assert lay["tokens"] == 8 and lay["cu_seqlens"].tolist() == [0, 5, 8]
    assert (lay["doc_ids"][8:] == 0).all() and len(lay["input_ids"]) == 20


def test_packed_gradients_equal_the_sum_of_the_separate_gradients():
    rows = make_rows([9, 14, 6, 11], seed=5)
    lay = pl.layout(rows, 48)
    t = {k: torch.as_tensor(lay[k]).long()[None] for k in ("input_ids", "pos_ids", "doc_ids")}
    labels = torch.as_tensor(pl.shifted_labels(lay))[None]
    torch.manual_seed(0)
    packed_model = TinyCausalLM().eval()
    sep_model = TinyCausalLM().eval()
    sep_model.load_state_dict(packed_model.state_dict())
    nll_sum(packed_model, t["input_ids"], t["pos_ids"], labels, t["doc_ids"]).backward()
    for r in rows:
        one = pl.layout([r], len(r["input_ids"]))
        ids = torch.as_tensor(one["input_ids"]).long()[None]
        pos = torch.as_tensor(one["pos_ids"]).long()[None]
        nll_sum(sep_model, ids, pos, torch.as_tensor(pl.shifted_labels(one))[None]).backward()
    for (name, a), (_, b) in zip(packed_model.named_parameters(), sep_model.named_parameters()):
        assert a.grad is not None and torch.allclose(a.grad, b.grad, atol=1e-5), name
