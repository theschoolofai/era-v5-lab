"""Tests of quant_rollout_mismatch.py with stub engines (numpy only, no model).

    python -m pytest test_quant_rollout_mismatch.py -q
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quant_rollout_mismatch as m  # noqa: E402

V = 7


def logits(seed, T=10, scale=1.0):
    return np.random.default_rng(seed).standard_normal((T, V)).astype(np.float32) * scale


def test_identical_models_have_ratio_one_and_no_kl():
    L = logits(0); toks = np.arange(10) % V
    per = m.position_stats(L, L, toks)
    agg = m.aggregate(per, np.arange(10))
    assert agg["outside"] == 0 and agg["max_abs_logratio"] == 0 and agg["k3"] == 0
    assert agg["mean_kl_ref_to_quant"] == 0 and agg["top1_agreement"] == 1.0


def test_kl_matches_the_definition():
    a, b = logits(1, 3), logits(2, 3)
    per = m.position_stats(a, b, np.array([0, 1, 2]))
    pa, pb = np.exp(m.log_softmax(a)), np.exp(m.log_softmax(b))
    assert np.allclose(per["kl"], (pa * np.log(pa / pb)).sum(-1))
    assert (per["kl"] >= 0).all()


def test_lp_is_the_log_softmax_of_the_sampled_token_and_chunking_does_not_change_it():
    a, b = logits(3, 150), logits(4, 150); toks = np.arange(150) % V
    whole = m.position_stats(a, b, toks, chunk=150)
    chunked = m.position_stats(a, b, toks, chunk=64)
    for k in whole:
        assert np.allclose(whole[k], chunked[k])
    assert np.allclose(whole["lp_ref"], m.log_softmax(a)[np.arange(150), toks])


def test_ratio_stats_counts_tokens_outside_the_trust_region():
    lr = np.log(np.array([1.0, 1.1, 0.7, 1.5]))                  # eps 0.2: 0.7 below, 1.5 above
    s = m.ratio_stats(lr, 0.2)
    assert (s["tokens"], s["below"], s["above"], s["outside"]) == (4, 0.25, 0.25, 0.5)
    assert math.isclose(s["k3"], float(np.mean(np.exp(lr) - lr - 1)))


def test_buckets_cover_every_token_once():
    per = m.position_stats(logits(5, 40), logits(6, 40), np.arange(40) % V)
    agg = m.aggregate(per, np.arange(40))
    assert sum(b["tokens"] for b in agg["by_sampler_prob"].values()) == 40
    assert sum(b["tokens"] for b in agg["by_position"].values()) == 40


def test_empty_input_is_reported_not_crashed():
    assert m.ratio_stats(np.array([]), 0.2) == {"tokens": 0}


class Stub:
    """Engine stub: fixed logits per sequence; sample() returns 3 tokens in 0.5 s of fake time."""
    def __init__(self, scale):
        self.scale = scale

    def sample(self, prompt_ids, max_new):
        return [1, 2, 3][:max_new], 0.5

    def logits(self, ids):
        return logits(len(ids), len(ids), self.scale)


def test_run_format_scores_the_same_ids_and_reports_speed():
    res = m.run_format("stub", Stub(1.0), Stub(1.0), [[5, 6, 4], [1, 2]], k=2, max_new=3, eps=0.2)
    assert res["rollouts"] == 4 and res["new_tokens"] == 12 and res["rollout_tokens_per_s"] == 6.0
    assert res["outside"] == 0 and res["top1_agreement"] == 1.0           # same stub logits for the same ids
    noisy = m.run_format("noisy", Stub(0.5), Stub(1.0), [[5, 6, 4]], k=2, max_new=3, eps=0.2)
    assert noisy["mean_kl_ref_to_quant"] > 0


def test_load_prompts_reads_prompt_statement_and_plain_lines(tmp_path):
    p = tmp_path / "p.jsonl"
    p.write_text(json.dumps({"prompt": "a"}) + "\n" + json.dumps({"statement": "b"}) + "\nplain c\n\n")
    assert m.load_prompts(p, 10) == ["a", "b", "plain c"] and m.load_prompts(p, 2) == ["a", "b"]


# ---- cluster intervals, the token dump and the PyTorch reference stage ----------------------------------------
def _per_pos(n=60, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    lp_q = np.log(rng.uniform(0.05, 0.95, n))
    return {"lp_ref": lp_q + shift + rng.normal(0, 0.05, n), "lp_q": lp_q, "kl": rng.uniform(0, 0.02, n),
            "agree": rng.random(n) < 0.9}


def test_cluster_bootstrap_brackets_the_estimate_and_is_deterministic():
    per = _per_pos(); clusters = np.repeat(np.arange(6), 10)
    a = m.cluster_bootstrap(per, clusters); b = m.cluster_bootstrap(per, clusters)
    assert a == b and a["clusters"] == 6
    est = {"outside": float(m.ratio_stats(per["lp_ref"] - per["lp_q"], m.EPS)["outside"]),
           "top1_agreement": float(per["agree"].mean())}
    for k, v in est.items():
        assert a[k][0] <= v <= a[k][1]


def test_cluster_bootstrap_has_no_width_for_identical_clusters():
    per = {"lp_ref": np.zeros(40), "lp_q": np.zeros(40), "agree": np.ones(40, dtype=bool)}
    ci = m.cluster_bootstrap(per, np.repeat(np.arange(4), 10))
    assert ci["outside"] == [0.0, 0.0] and ci["top1_agreement"] == [1.0, 1.0] and "mean_kl_ref_to_quant" not in ci


def test_aggregate_without_kl_and_with_clusters():
    per = _per_pos(); per.pop("kl")
    agg = m.aggregate(per, np.arange(60), clusters=np.repeat(np.arange(6), 10))
    assert "mean_kl_ref_to_quant" not in agg and "ci95_by_prompt" in agg and agg["tokens"] == 60


def test_run_format_dumps_ids_and_the_samplers_numbers(tmp_path):
    path = tmp_path / "d.jsonl"
    res = m.run_format("stub", Stub(1.0), Stub(1.0), [[5, 6, 4], [1, 2]], k=2, max_new=3, eps=0.2, dump_path=path)
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    assert len(rows) == 4 == res["rollouts"] and res["ci95_by_prompt"]["clusters"] == 2
    r0 = rows[0]
    assert r0["ids"] == [5, 6, 4, 1, 2, 3] and r0["prompt_len"] == 3 and len(r0["lp_q"]) == len(r0["top1_q"]) == 3


@pytest.fixture()
def toy_hf(tmp_path):
    tr = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    cfg = tr.Qwen3Config(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, tie_word_embeddings=True)
    model = tr.Qwen3ForCausalLM(cfg).eval()
    model.save_pretrained(tmp_path / "toy")
    return model, tmp_path / "toy"


def _records_from(model, n=3, plen=4, new=6, seed=0):
    import torch
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(n):
        ids = rng.integers(0, 64, plen + new).tolist()
        with torch.no_grad():
            logp = torch.log_softmax(model(input_ids=torch.tensor([ids])).logits[0, plen - 1:-1].float(), -1)
        comp = torch.tensor(ids[plen:])
        recs.append({"format": "toy", "prompt_idx": i % 2, "prompt_len": plen, "ids": ids,
                     "lp_q": logp.gather(-1, comp[:, None]).squeeze(-1).tolist(), "top1_q": logp.argmax(-1).tolist()})
    return recs


def test_torch_stage_gives_ratio_one_when_the_sampler_is_the_same_model(toy_hf):
    torch = pytest.importorskip("torch")
    import score_with_torch as st
    model, _ = toy_hf
    per, pos, cl = st.score_records(model, _records_from(model), torch.device("cpu"), "float32")
    agg = m.aggregate(per, pos, clusters=cl)
    assert agg["max_abs_logratio"] < 1e-5 and agg["outside"] == 0 and agg["top1_agreement"] == 1.0 and agg["tokens"] == 18


def test_torch_stage_sees_a_perturbed_sampler(toy_hf):
    torch = pytest.importorskip("torch")
    import score_with_torch as st
    model, _ = toy_hf
    recs = _records_from(model)
    for r in recs:
        r["lp_q"] = [x - 0.5 for x in r["lp_q"]]                # the sampler assigned less probability everywhere
    per, pos, cl = st.score_records(model, recs, torch.device("cpu"), "float32")
    agg = m.aggregate(per, pos, clusters=cl)
    assert abs(agg["mean_abs_logratio"] - 0.5) < 1e-4 and agg["outside"] == 1.0


def test_torch_stage_rejects_an_id_outside_the_vocabulary(toy_hf):
    torch = pytest.importorskip("torch")
    import score_with_torch as st
    model, _ = toy_hf
    recs = _records_from(model); recs[0]["ids"][-1] = 999
    with pytest.raises(ValueError):
        st.score_records(model, recs, torch.device("cpu"), "float32")


def test_select_prompts_first_and_balanced():
    rows = [(f"e{i}", "english") for i in range(6)] + [(f"c{i}", "code") for i in range(3)] + [(f"i{i}", "indic") for i in range(2)]
    assert [t for t, _ in m.select_prompts(rows, 4)] == ["e0", "e1", "e2", "e3"]
    bal = m.select_prompts(rows, 7, balanced=True)
    assert [t for t, _ in bal] == ["e0", "c0", "i0", "e1", "c1", "i1", "e2"]
    assert [c for _, c in m.select_prompts(rows, 100, balanced=True)].count("english") == 6        # asking for more returns all


def test_load_prompt_rows_reads_categories(tmp_path):
    p = tmp_path / "p.jsonl"
    p.write_text(json.dumps({"prompt": "a", "category": "code"}) + "\n" + json.dumps({"statement": "b"}) + "\nplain c\n")
    assert m.load_prompt_rows(p) == [("a", "code"), ("b", ""), ("plain c", "")]


def test_fixed_100_first_48_has_no_code_prompts_but_balanced_has_every_category():
    fixed = Path(__file__).resolve().parents[1] / "prompts" / "fixed_100.jsonl"
    if not fixed.exists():
        pytest.skip("fixed_100.jsonl not next to this folder")
    rows = m.load_prompt_rows(fixed)
    first = {c for _, c in m.select_prompts(rows, 48)}
    bal = {c for _, c in m.select_prompts(rows, 48, balanced=True)}
    assert "code" not in first and {"english", "indic", "code", "tool_call", "reasoning"} <= bal


# ---- Team 10 note generator -----------------------------------------------------------------------------------
def _llama_dir(tmp_path):
    d = tmp_path / "run"; d.mkdir()
    meta = {"reference": "m-bf16.gguf", "prompts": 50, "prompt_selection": "balanced",
            "prompt_categories": {"english": 10, "indic": 10, "code": 10, "tool_call": 10, "reasoning": 10}, "k": 8, "max_new": 256, "eps": 0.2, "temperature": 1.0}
    for fmt, tps in (("bf16", 100.0), ("Q8_0", 150.0)):
        (d / f"{fmt}.json").write_text(json.dumps({**meta, "formats": [{"format": fmt, "rollout_tokens_per_s": tps}]}))
    (d / "environment.json").write_text("{}")
    return d


def _torch_ref():
    ci = lambda o, k, t: {"outside": o, "k3": k, "top1_agreement": t, "mean_abs_logratio": [0, 0], "clusters": 50}
    row = lambda f, out, k3, top1: {"format": f, "outside": out, "below": out / 2, "above": out / 2, "k3": k3, "top1_agreement": top1,
                                    "abs_logratio_p50_p90_p99_p999": [0.01, 0.1, 0.5, 1.0], "ci95_by_prompt": ci([out * 0.8, out * 1.2], [k3 * 0.8, k3 * 1.2], [top1 - 0.02, top1 + 0.02])}
    return {"reference": "toy/model@rev", "dtype": "bfloat16", "device": "cuda", "torch": "2.11.0", "eps": 0.2,
            "formats": [row("bf16", 0.02, 0.003, 0.97), row("Q8_0", 0.09, 0.0065, 0.94), row("Q4_K_M", 0.41, 0.0739, 0.85)]}


def test_g10_rollout_note_columns_ratio_and_floor(tmp_path):
    import make_g10_note as g
    d = _llama_dir(tmp_path)
    ns = argparse.Namespace(model="toy", notebook_version="v9", pr_this="https://x/this", pr_baseline="https://x/894", hardware="Kaggle T4 x2", prompt_note="")
    md = g.render(g.load_llama(d), _torch_ref(), ns)
    q8 = [l for l in md.splitlines() if l.startswith("| `Q8_0`")][0]
    assert "9.00%" in q8 and "0.0065" in q8 and "1.50x" in q8                      # 150 / 100 tok/s against the bf16 sampler
    q4 = [l for l in md.splitlines() if l.startswith("| `Q4_K_M`")][0]
    assert q4.rstrip().endswith("| - | - |")                                       # no speed measured for that format here
    assert "engine-to-engine floor" in md and "not a speedup against PyTorch bf16" in md
    assert "under the limit: `bf16`, `Q8_0`" in md and "above the limit: `Q4_K_M`" in md                      # the stop-rule line sorts the formats
    assert "balanced" in md and "10 english" in md and "https://x/894" in md


def test_g10_rollout_note_without_a_bf16_sampler_gives_no_speed_ratio(tmp_path):
    import make_g10_note as g
    d = _llama_dir(tmp_path); (d / "bf16.json").unlink()
    ns = argparse.Namespace(model="toy", notebook_version="v9", pr_this="a", pr_baseline="b", hardware="Kaggle T4 x2", prompt_note="")
    md = g.render(g.load_llama(d), {**_torch_ref(), "formats": _torch_ref()["formats"][1:]}, ns)
    assert "No `bf16` sampler row was run" in md and "1.50x" not in md


def test_g10_rollout_note_for_a_run_that_did_not_record_its_prompt_selection(tmp_path):
    import make_g10_note as g
    d = tmp_path / "old"; d.mkdir()
    (d / "Q8_0.json").write_text(json.dumps({"reference": "m", "prompts": 48, "k": 8, "max_new": 256, "eps": 0.2, "temperature": 1.0,
                                             "formats": [{"format": "Q8_0", "rollout_tokens_per_s": 77.0}]}))
    ns = argparse.Namespace(model="toy", notebook_version="v1", pr_this="a", pr_baseline="b", hardware="Kaggle T4 x2", prompt_note="first 48 of the fixed prompts")
    md = g.render(g.load_llama(d), {**_torch_ref(), "formats": _torch_ref()["formats"][1:2]}, ns)
    assert "first (not recorded)" in md and "composition not recorded" in md and "first 48 of the fixed prompts" in md


def test_run_format_records_the_category_in_the_dump(tmp_path):
    path = tmp_path / "d.jsonl"
    m.run_format("stub", Stub(1.0), Stub(1.0), [[5, 6, 4], [1, 2]], k=1, max_new=3, eps=0.2, dump_path=path, categories=["code", "indic"])
    assert [json.loads(x)["category"] for x in path.read_text().splitlines()] == ["code", "indic"]


def test_torch_stage_reports_a_breakdown_by_category(toy_hf, tmp_path):
    torch = pytest.importorskip("torch")
    import score_with_torch as st
    model, _ = toy_hf
    recs = _records_from(model, n=4)
    for i, r in enumerate(recs):
        r["category"] = ["code", "indic"][i % 2]
    per, pos, cl = st.score_records(model, recs, torch.device("cpu"), "float32")
    cat = per.pop("category")
    assert set(cat) == {"code", "indic"}
    sub = {k: v[cat == "code"] for k, v in per.items()}
    agg = m.aggregate(sub, pos[cat == "code"], clusters=cl[cat == "code"])
    assert agg["tokens"] == 12 and agg["outside"] == 0                              # 2 rollouts x 6 tokens of an identical sampler


def test_categories_from_the_prompt_file_match_the_selection(tmp_path):
    import score_with_torch as st
    p = tmp_path / "p.jsonl"
    rows = [{"prompt": f"e{i}", "category": "english"} for i in range(3)] + [{"prompt": f"c{i}", "category": "code"} for i in range(3)]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    assert st.categories_from_prompt_file(p, 4, balanced=True) == ["english", "code", "english", "code"]
    assert st.categories_from_prompt_file(p, 4, balanced=False) == ["english", "english", "english", "code"]


def test_g10_note_has_a_category_table_when_the_run_has_one(tmp_path):
    import make_g10_note as g
    d = _llama_dir(tmp_path)
    t = _torch_ref()
    cat = {"outside": 0.2, "k3": 0.01, "top1_agreement": 0.9}
    t["formats"][1]["by_category"] = {"code": dict(cat), "indic": {**cat, "outside": 0.3}}
    ns = argparse.Namespace(model="toy", notebook_version="v9", pr_this="a", pr_baseline="b", hardware="Kaggle T4 x2", prompt_note="")
    md = g.render(g.load_llama(d), t, ns)
    assert "## By prompt category" in md and "code: outside / k3 / top-1" in md and "30.00% / 0.0100 / 90.00%" in md
    assert "## By prompt category" not in g.render(g.load_llama(d), _torch_ref(), ns)


def test_g10_note_prints_the_category_source_note(tmp_path):
    import make_g10_note as g
    d = _llama_dir(tmp_path)
    t = _torch_ref()
    t["formats"][1]["by_category"] = {"code": {"outside": 0.2, "k3": 0.01, "top1_agreement": 0.9}}
    t["category_note"] = "Per-category rows were recomputed on Apple MPS from the same dump."
    ns = argparse.Namespace(model="toy", notebook_version="v9", pr_this="a", pr_baseline="b", hardware="Kaggle T4 x2", prompt_note="")
    assert "recomputed on Apple MPS from the same dump" in g.render(g.load_llama(d), t, ns)


# ---- per-rollout rows and the per-prompt / per-step k3 spread ----------------------------------------------------
def test_rollout_stats_splits_at_rollout_starts_and_sums_k3():
    import score_with_torch as st
    lr = np.array([0.1, -0.2, 0.0, 0.3, 0.3])
    per = {"lp_ref": lr, "lp_q": np.zeros(5)}
    pos = np.array([0, 1, 2, 0, 1]); cl = np.array([7, 7, 7, 9, 9]); cat = np.array(["code"] * 3 + ["indic"] * 2, dtype=object)
    rows = st.rollout_stats(per, pos, cl, cat)
    assert [(r["prompt_idx"], r["category"], r["tokens"]) for r in rows] == [(7, "code", 3), (9, "indic", 2)]
    k3 = lambda x: np.exp(x) - x - 1
    assert np.isclose(rows[0]["k3_sum"], k3(0.1) + k3(-0.2) + k3(0.0)) and np.isclose(rows[1]["abs_logratio_sum"], 0.6)


def _fmt(k3_per_prompt, tokens=100, rollouts=2, cats=None):
    rows = []
    for i, k in enumerate(k3_per_prompt):
        for _ in range(rollouts):
            rows.append({"prompt_idx": i, "category": (cats[i] if cats else "english"), "tokens": tokens, "k3_sum": k * tokens, "abs_logratio_sum": 0.0})
    return {"format": "toy", "per_rollout": rows}


def test_spread_per_prompt_and_pooled_k3():
    import step_k3_spread as sp
    r = sp.analyse(_fmt([0.01, 0.02, 0.10, 0.20]), threshold=0.05, per_step=2, n_steps=2000)
    assert np.isclose(r["pooled_k3"], np.mean([0.01, 0.02, 0.10, 0.20])) and r["per_prompt"]["share_above"] == 0.5
    assert r["per_prompt"]["max"] == 0.2 and r["per_rollout"]["share_above"] == 0.5


def test_a_step_with_every_prompt_equals_the_pooled_k3_and_smaller_steps_vary():
    import step_k3_spread as sp
    fmt = _fmt([0.0, 0.0, 0.0, 0.4])
    full = sp.analyse(fmt, threshold=0.05, per_step=4, n_steps=500)
    assert np.isclose(full["per_step"]["median"], 0.1) and np.isclose(full["per_step"]["max"], 0.1) and full["per_step"]["share_above"] == 1.0
    two = sp.analyse(fmt, threshold=0.05, per_step=2, n_steps=20000)
    assert abs(two["per_step"]["share_above"] - 0.5) < 0.02                        # the bad prompt is in half of the 2-prompt draws
    assert two["per_step"]["max"] > full["per_step"]["max"]


def test_spread_is_deterministic_and_reports_categories():
    import step_k3_spread as sp
    fmt = _fmt([0.01, 0.2, 0.01, 0.2], cats=["code", "code", "indic", "indic"])
    a = sp.analyse(fmt, 0.05, 2, n_steps=500); b = sp.analyse(fmt, 0.05, 2, n_steps=500)
    assert a == b and a["by_category_per_prompt"]["code"]["share_above"] == 0.5 and a["by_category_per_prompt"]["indic"]["prompts"] == 2


def test_g10_note_speed_baseline_can_be_a_vllm_format(tmp_path):
    import make_g10_note as g
    d = tmp_path / "v"; d.mkdir()
    meta = {"reference": "m", "prompts": 50, "prompt_selection": "balanced", "prompt_categories": {"code": 50}, "k": 8, "max_new": 256, "eps": 0.2, "temperature": 1.0}
    for fmt, tps in (("vllm_fp16", 1000.0), ("vllm_W4A16", 1800.0)):
        (d / f"{fmt}.json").write_text(json.dumps({**meta, "formats": [{"format": fmt, "rollout_tokens_per_s": tps}]}))
    t = _torch_ref(); t["formats"] = [{**t["formats"][0], "format": "vllm_fp16"}, {**t["formats"][1], "format": "vllm_W4A16"}]
    ns = argparse.Namespace(model="toy", notebook_version="v", pr_this="a", pr_baseline="b", hardware="Kaggle T4 x2", prompt_note="", speed_base="vllm_fp16")
    md = g.render(g.load_llama(d), t, ns)
    assert [l for l in md.splitlines() if l.startswith("| `vllm_W4A16`")][0].rstrip().endswith("| 1800.0 | 1.80x |")
    assert "No `bf16` sampler row was run" not in md


def test_g10_note_names_the_formats_that_straddle_or_exceed_the_k3_limit(tmp_path):
    import make_g10_note as g
    d = _llama_dir(tmp_path)
    t = _torch_ref()                       # bf16 k3 0.003, Q8_0 0.0065, Q4_K_M 0.0739 with intervals at +-20%
    t["formats"][2]["k3"] = 0.047; t["formats"][2]["ci95_by_prompt"]["k3"] = [0.036, 0.062]       # straddles 0.05
    t["formats"] = t["formats"] + [{**t["formats"][2], "format": "Q3_K_M", "k3": 0.09, "ci95_by_prompt": {**t["formats"][2]["ci95_by_prompt"], "k3": [0.07, 0.11]}}]
    ns = argparse.Namespace(model="toy", notebook_version="v9", pr_this="a", pr_baseline="b", hardware="Kaggle T4 x2", prompt_note="")
    line = [l for l in g.render(g.load_llama(d), t, ns).splitlines() if l.startswith("- Team 10's stop rule")][0]
    assert "under the limit: `bf16`, `Q8_0`" in line and "interval contains the limit: `Q4_K_M` (0.0470, interval 0.0360 to 0.0620)" in line
    assert "above the limit: `Q3_K_M`" in line


def test_g10_note_wording_follows_the_engine(tmp_path):
    import make_g10_note as g
    d = tmp_path / "v"; d.mkdir()
    meta = {"reference": "m", "prompts": 50, "prompt_selection": "balanced", "prompt_categories": {"code": 50}, "k": 8, "max_new": 256, "eps": 0.2, "temperature": 1.0}
    for fmt, tps in (("vllm_fp16", 1000.0), ("vllm_W4A16", 1050.0)):
        (d / f"{fmt}.json").write_text(json.dumps({**meta, "formats": [{"format": fmt, "rollout_tokens_per_s": tps}]}))
    t = _torch_ref(); t["formats"] = [{**t["formats"][0], "format": "vllm_fp16"}, {**t["formats"][2], "format": "vllm_W4A16"}]
    ns = argparse.Namespace(model="toy", notebook_version="v", pr_this="a", pr_baseline="b", hardware="Kaggle T4 x2", prompt_note="", engine="vllm", speed_base=None)
    md = g.render(g.load_llama(d), t, ns)
    assert "The sampler is vLLM" in md and "llama.cpp GGUF" not in md and "llama-cpp-python" not in md
    assert "batched generation throughput" in md and "(G12 `rollout_vllm.ipynb`)" in md and "Speed vs the vLLM baseline" in md
    assert "The `vllm_fp16` row has no quantization in it: vLLM's unquantized model" in md and "1.05x" in md
    ns2 = argparse.Namespace(**{**vars(ns), "engine": "llama.cpp", "speed_base": "vllm_fp16"})
    md2 = g.render(g.load_llama(d), t, ns2)
    assert "The sampler is a quantized llama.cpp GGUF" in md2 and "llama-cpp-python decode" in md2          # the default wording is unchanged


def test_g10_note_names_the_scheme_and_ignores_the_other_json_files_of_the_folder(tmp_path):
    import make_g10_note as g
    d = tmp_path / "v"; d.mkdir()
    meta = {"reference": "m", "prompts": 50, "prompt_selection": "balanced", "prompt_categories": {"code": 50}, "k": 8, "max_new": 256, "eps": 0.2, "temperature": 1.0}
    for fmt, tps in (("vllm_fp16", 1000.0), ("vllm_W8A16", 1020.0)):
        (d / f"{fmt}.json").write_text(json.dumps({**meta, "formats": [{"format": fmt, "rollout_tokens_per_s": tps}]}))
    # files of the same folder that sort first and carry a "formats" key (the spread output), or none (check, manifest)
    (d / "spread_x.json").write_text(json.dumps({"formats": [{"format": "vllm_fp16", "per_step": {}}]}))
    (d / "check_W8A16.json").write_text(json.dumps({"packed": 196}))
    (d / "W8A16_manifest.json").write_text(json.dumps({"files": {}}))
    loaded = g.load_llama(d)
    assert loaded["meta"]["k"] == 8 and set(loaded["rows"]) == {"vllm_fp16", "vllm_W8A16"}
    t = _torch_ref(); t["formats"] = [{**t["formats"][0], "format": "vllm_fp16"}, {**t["formats"][2], "format": "vllm_W8A16"}]
    ns = argparse.Namespace(model="toy", notebook_version="v", pr_this="a", pr_baseline="b", hardware="Kaggle T4 x2", prompt_note="", engine="vllm", speed_base=None)
    md = g.render(loaded, t, ns)
    assert "a W8A16 GPTQ copy" in md and "W4A16" not in md and "None" not in md.split("Scope and limits")[1].split("Reference model")[0]
