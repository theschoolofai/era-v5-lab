"""perfkit/heldout.py: G5 heldout_v1 bpb. Windows score every token once, the summed NLL equals the per-token sum, the
groups follow G5's scoring, and a wrong file or source binding stops the run."""
import hashlib
import json
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from models.config import ModelConfig
from models.gpt import GPT
from perfkit.heldout import (INDIC, bpb_report, group_metrics, heldout_windows, load_heldout_v1, score)

BOS = 9


def test_windows_follow_the_g5_rule():
    byte_len = np.ones(100, dtype=np.int64)
    recs = [("a", "x" * 5, "en"), ("b", "y" * 11, "code")]
    enc = {"x" * 5: [1, 2, 3, 4, 5], "y" * 11: list(range(10, 21))}.__getitem__
    w = heldout_windows(recs, enc, byte_len, T=4, bos=BOS)
    assert [len(t) for _, _, t in w] == [4, 1, 4, 4, 3]
    assert list(w[0][1]) == [BOS, 1, 2, 3] and list(w[1][1]) == [4] and list(w[1][2]) == [5]
    assert sum(len(t) for _, _, t in w) == 16                       # every token a target once, BOS never
    with pytest.raises(ValueError, match="byte conservation"):
        heldout_windows([("c", "zz", "en")], {"zz": [1]}.__getitem__, byte_len, T=4, bos=BOS)


@pytest.mark.parametrize("mtp", [False, True], ids=["ntp", "mtp"])
def test_summed_nll_equals_per_token_sum(mtp):
    """With mtp the model returns ntp + mtp; only the next-token NLL is scored."""
    torch.manual_seed(0)
    V, T = 50, 8
    model = GPT(ModelConfig(vocab_size=V, block_size=T, n_layer=1, n_head=2, n_embd=16, reversible=False,
                            mtp=mtp)).double()
    rng = np.random.default_rng(0)
    windows = [(sl, None, rng.integers(0, V, n)) for sl, n in [("en", 8), ("en", 3), ("code", 5), ("en", 6)]]
    windows = [(sl, np.concatenate([[BOS % V], t[:-1]]), t) for sl, _, t in windows]
    r = score(model, windows, T, batch_size=2, device="cpu", autocast=torch.no_grad)
    for sl in ("en", "code"):
        want = 0.0
        for s2, x, y in windows:
            if s2 == sl:
                logits = model(torch.from_numpy(x)[None])[0][0]
                want += float(F.cross_entropy(logits.float(), torch.from_numpy(y), reduction="sum"))
        assert r["nats"][sl] == pytest.approx(want, rel=1e-6)
        assert r["tokens"][sl] == sum(len(y) for s2, _, y in windows if s2 == sl)


def test_groups_follow_g5_scoring():
    bpbs = {"en": 1.0, "code": 0.5, "math": 9.0, "sci": 9.0, **{k: float(i) for i, k in enumerate(INDIC)}}
    g = group_metrics(bpbs)
    assert g["indic_mean_bpb"] == pytest.approx(5.0)
    assert g["three_group_bpb"] == pytest.approx((1.0 + 0.5 + 5.0) / 3)
    with pytest.raises(ValueError, match="missing"):
        group_metrics({"en": 1.0})
    names = ["en", "code", "math", "sci", *INDIC]
    rep = bpb_report({k: 1.0 for k in names}, {k: 1 for k in names}, {k: 2 for k in names})
    assert rep["slices"]["en"]["bpb"] == pytest.approx(1 / math.log(2) / 2)
    assert rep["bpb"] == pytest.approx(len(names) / math.log(2) / (2 * len(names)))


def _write(root, docs, sources, sha=None):
    d = root / "teams/05-architecture/heldout_v1/data"
    d.mkdir(parents=True)
    body = "".join(json.dumps(x) + "\n" for x in docs).encode("utf8")
    (d / "heldout_v1.jsonl").write_bytes(body)
    (d / "heldout_v1_sources.jsonl").write_text("".join(json.dumps(x) + "\n" for x in sources))
    r = root / "teams/05-architecture/results"
    r.mkdir(parents=True)
    digest = sha or hashlib.sha256(body).hexdigest()
    (r / "heldout_v1.sha256").write_text(digest + "  heldout_v1/data/heldout_v1.jsonl\n")


def _src(i, text, sl):
    return {"id": i, "slice": sl, "text_sha256": hashlib.sha256(text.encode("utf8")).hexdigest()}


def test_load_checks_file_hash_and_source_binding(tmp_path):
    docs = [{"id": "a", "text": "hello"}, {"id": "b", "text": "नमस्ते"}]
    _write(tmp_path / "ok", docs, [_src("a", "hello", "en"), _src("b", "नमस्ते", "hi")])
    held = load_heldout_v1(tmp_path / "ok")
    assert held["records"] == [("a", "hello", "en"), ("b", "नमस्ते", "hi")]
    _write(tmp_path / "sha", docs, [_src("a", "hello", "en"), _src("b", "नमस्ते", "hi")], sha="0" * 64)
    with pytest.raises(ValueError, match="sha256"):
        load_heldout_v1(tmp_path / "sha")
    _write(tmp_path / "text", docs, [_src("a", "hello!", "en"), _src("b", "नमस्ते", "hi")])
    with pytest.raises(ValueError, match="text hash"):
        load_heldout_v1(tmp_path / "text")
    _write(tmp_path / "order", docs, [_src("b", "नमस्ते", "hi"), _src("a", "hello", "en")])
    with pytest.raises(ValueError, match="order"):
        load_heldout_v1(tmp_path / "order")
