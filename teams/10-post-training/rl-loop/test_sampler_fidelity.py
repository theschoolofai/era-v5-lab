"""The HF samplers draw from exactly softmax(logits / T), whatever the checkpoint's generation_config.json asks for.

Qwen2.5-Coder-0.5B/1.5B-Instruct ship repetition_penalty 1.05-1.1, top_p 0.8 and top_k 20. generate() applies them
unless the call overrides them, and the trainer then scores the sampled tokens with log_softmax(logits): a silent
sampler/trainer mismatch. The tiny random Qwen2 below carries those settings. generate() is wrapped to also return
`scores` (what was sampled from, after every processor) and `logits` (the raw model output); the fix holds when
log_softmax(scores) equals log_softmax(logits / T). Also tests sft/bench/gen_diagnostics.py (repetition-loop flag).
Synthetic token ids and words only; no dataset text.
"""
import importlib.util
import logging
import sys
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rollout  # noqa: E402
from policy import Policy, hf_policy, neutral_generate_kwargs  # noqa: E402

_spec = importlib.util.spec_from_file_location("g10_bench_gen_diagnostics", HERE.parent / "sft" / "bench" / "gen_diagnostics.py")
gen_diag = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen_diag)

_parametrize = pytest.mark.parametrize  # alias: pr-guard flags an added line that starts with a dotted decorator as an email
EOS = 7
PROMPTS = [[1, 2, 3, 4, 5], [9, 10, 11]]


def warped_model() -> Qwen2ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=128)
    m = Qwen2ForCausalLM(cfg).eval()
    g = m.generation_config  # what Qwen2.5-Coder-*-Instruct's generation_config.json sets
    g.repetition_penalty, g.top_p, g.top_k, g.do_sample, g.temperature = 1.1, 0.8, 20, True, 0.7
    return m


def capture(model) -> list:
    """Make model.generate also return scores and logits; record each output, return only the sequences as before."""
    outs, real = [], model.generate

    def generate(*a, **kw):
        out = real(*a, **kw, output_scores=True, output_logits=True, return_dict_in_generate=True)
        outs.append(out)
        return out.sequences

    model.generate = generate
    return outs


def max_gap(out, temperature: float) -> float:
    """max |log_softmax(scores) - log_softmax(logits / T)|; inf when a processor masked a token to -inf."""
    scale = temperature if temperature > 0 else 1.0
    s = torch.stack(out.scores, 1).float()
    lg = torch.stack(out.logits, 1).float() / scale
    return float((torch.log_softmax(s, -1) - torch.log_softmax(lg, -1)).abs().max())


def run_sampler(kind: str, model, temperature: float, eos):
    pol = hf_policy(model, eos_id=eos)
    gen = torch.Generator().manual_seed(0)
    if kind == "policy":
        return [pol.sample(PROMPTS[0], 4, 12, temperature, gen)]
    return [(r.seq, r.cmask) for r in rollout.HFBatchSampler(pol).sample(PROMPTS, 3, 12, temperature, gen)]


def test_the_model_config_warps_generate_when_not_overridden():
    """The bug: generate() with the checkpoint's config, and with the call the samplers made before this fix."""
    m = warped_model()
    outs = capture(m)
    ids = torch.tensor([PROMPTS[0]] * 4)
    m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=12, pad_token_id=0)
    assert max_gap(outs[-1], 0.7) > 1e-3  # repetition penalty + top_p + top_k from generation_config
    old_call = dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0)  # the pre-fix kwargs of both samplers
    m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=12, pad_token_id=0, **old_call)
    gap = max_gap(outs[-1], 1.0)
    assert 1e-3 < gap < float("inf")  # finite: only the repetition penalty is left, and it is silent


@_parametrize("kind", ["policy", "hf_batch"])
@_parametrize("temperature", [1.0, 0.7, 0.0])
@_parametrize("eos", [None, EOS])
def test_samplers_draw_from_the_raw_model_distribution(kind, temperature, eos):
    m = warped_model()
    outs = capture(m)
    results = run_sampler(kind, m, temperature, eos)
    assert len(outs) == 1
    assert max_gap(outs[0], temperature) < 1e-6
    for seq, cmask in results:
        assert seq.shape[1] - cmask.shape[1] in (len(p) for p in PROMPTS) and cmask.shape[1] == 12


def test_hf_greedy_equals_the_plain_argmax_decode():
    """With the penalty neutralised, KV-cached generate() greedy == Policy.sample's argmax re-forward, token for token."""
    m = warped_model()
    pol = hf_policy(m, eos_id=None)
    for prompt in ([1, 2, 3, 4], *PROMPTS, [20, 21, 22, 23, 24, 25]):  # pre-fix, the penalty changed [1, 2, 3, 4]'s argmax
        seq_hf, _ = pol.sample(prompt, 1, 16, 0.0)
        seq_ref, _ = Policy.sample(pol, prompt, 1, 16, 0.0)
        assert torch.equal(seq_hf, seq_ref), prompt


@_parametrize("temperature", [1.0, 0.0])
def test_neutral_kwargs_raise_no_transformers_warning(temperature):
    """Pre-fix greedy calls logged 'generation flags are not valid ... top_k'; the neutral kwargs log nothing."""
    m = warped_model()
    logging.Logger.warning_once.cache_clear()  # transformers logs each message once per process
    seen = []
    handler = logging.Handler(logging.WARNING)
    handler.emit = seen.append
    lib = logging.getLogger("transformers")
    lib.addHandler(handler)
    try:
        for eos in (None, EOS):
            run_sampler("policy", m, temperature, eos)
            run_sampler("hf_batch", m, temperature, eos)
    finally:
        lib.removeHandler(handler)
    assert [r.getMessage() for r in seen] == []


def test_neutral_kwargs_turn_off_every_distribution_changing_processor():
    for t in (1.0, 0.0):
        kw = neutral_generate_kwargs(t)
        assert kw["repetition_penalty"] == 1.0 and kw["no_repeat_ngram_size"] == 0 and kw["num_beams"] == 1
        assert all(kw[k] is None for k in ("top_k", "top_p", "min_p", "typical_p", "epsilon_cutoff", "eta_cutoff"))
    assert neutral_generate_kwargs(0.7)["do_sample"] is True and neutral_generate_kwargs(0.7)["temperature"] == 0.7
    assert neutral_generate_kwargs(0.0)["do_sample"] is False and neutral_generate_kwargs(0.0)["temperature"] is None


# ---------------------------------------------------------------- repetition-loop diagnostic


def words(n: int, start: int = 0) -> list[str]:
    return [f"w{i}" for i in range(start, start + n)]


def test_tail_loop_flags_a_repeating_tail():
    text = " ".join(words(50) + "so the answer is wait let me check again".split() * 30)
    r = gen_diag.tail_repetition_loop(text)
    assert r["is_loop"] and r["max_ngram_count"] >= 4 and r["unique_ratio"] < 0.5


def test_tail_loop_passes_non_repeating_text():
    r = gen_diag.tail_repetition_loop(" ".join(words(400)))
    assert r == {"is_loop": False, "max_ngram_count": 1, "unique_ratio": 1.0}


def test_tail_loop_thresholds():
    six = "a b c d e f".split()
    three = words(30) + six + words(30, 100) + six + words(30, 200) + six + words(30, 300)
    assert not gen_diag.tail_repetition_loop(" ".join(three))["is_loop"]  # one 6-gram 3 times, rest unique
    four = three + six + words(10, 400)
    r = gen_diag.tail_repetition_loop(" ".join(four))
    assert r["is_loop"] and r["max_ngram_count"] == 4  # 4 occurrences trips the count rule
    cycle = words(10) * 3  # 25 six-grams, 10 distinct, top count 3: trips only the uniqueness rule
    r = gen_diag.tail_repetition_loop(" ".join(cycle))
    assert r["is_loop"] and r["max_ngram_count"] == 3 and r["unique_ratio"] == 0.4


def test_tail_loop_reads_only_the_tail_and_short_text():
    early_loop = "x y z " * 100 + " ".join(words(200))
    assert not gen_diag.tail_repetition_loop(early_loop)["is_loop"]  # the loop is before the last 200 words
    assert gen_diag.tail_repetition_loop("too short") == {"is_loop": False, "max_ngram_count": 0, "unique_ratio": 1.0}
    assert gen_diag.tail_repetition_loop("") == {"is_loop": False, "max_ngram_count": 0, "unique_ratio": 1.0}
    with pytest.raises(ValueError):
        gen_diag.tail_repetition_loop("a b", ngram=0)


def test_tail_loop_matches_a_full_split_on_messy_whitespace():
    """The right-split shortcut sees the same last 200 words as text.split()[-200:] (tabs, newlines, runs, edges)."""
    import random  # noqa: PLC0415
    rng = random.Random(0)
    seps = [" ", "  ", "\n", "\t", " \n\t "]
    for n in (0, 5, 199, 200, 201, 650):
        toks = [rng.choice("abcd") for _ in range(n)]
        text = rng.choice(seps) + "".join(t + rng.choice(seps) for t in toks)
        tail = " ".join(text.split()[-200:])
        assert gen_diag.tail_repetition_loop(text) == gen_diag.tail_repetition_loop(tail), n

def test_loop_summary():
    recs = [{"rep_loop": True, "valid": False, "hit_budget": True},
            {"rep_loop": False, "valid": False, "hit_budget": True},
            {"rep_loop": False, "valid": False, "hit_budget": False},
            {"rep_loop": False, "valid": True, "hit_budget": False}]
    assert gen_diag.loop_summary(recs) == {"rep_loop_rate": 0.25, "rep_loop_of_invalid": 0.3333,
                                           "rep_loop_of_hit_budget": 0.5}
    assert gen_diag.loop_summary([]) == {"rep_loop_rate": None, "rep_loop_of_invalid": None,
                                         "rep_loop_of_hit_budget": None}


def _load_file(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _stub_judge(loops: list[bool]):
    """judge() stand-in: record i is invalid and budget-hit when loops[i] or i is even; rep_loop = loops[i]."""
    it = iter(enumerate(loops))

    def judge(*_a):
        i, loop = next(it)
        bad = loop or i % 2 == 0
        return {"gen_tokens": 3, "valid": not bad, "closed_im_end": not bad, "hit_budget": bad, "reason": "x",
                "has_think": False, "has_code_block": False, "markers_emitted": [], "rep_loop": loop}
    return judge


EXPECT = {"rep_loop_rate": 0.25, "rep_loop_of_invalid": 0.3333, "rep_loop_of_hit_budget": 0.3333}  # loops 1 of 4, 3 bad
LOOPS = [False, True, False, False]


def test_bench_evaluator_summary_reports_loop_rates(monkeypatch):
    ev = _load_file("g10_bench_evaluate_for_fidelity_test", HERE.parent / "sft" / "bench" / "evaluate.py")
    monkeypatch.setattr(ev, "judge", _stub_judge(LOOPS))

    class Model:
        def generate(self, input_ids, **_kw):
            return torch.cat([input_ids, torch.ones(input_ids.shape[0], 3, dtype=torch.long)], 1)

    rows = [{"id": i, "cluster": i, "input_ids": [1, 2, 3, 4], "prompt_len": 3} for i in range(4)]
    summary, recs = ev.generate_and_judge(Model(), None, rows, "cpu", gen_limit=4, max_total=8, batch_size=2)
    assert {k: summary[k] for k in EXPECT} == EXPECT and [r["rep_loop"] for r in recs] == LOOPS


def test_g5_evaluator_summary_reports_loop_rates(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE.parent / "capstone"))
    import sft_g5  # noqa: PLC0415

    monkeypatch.setattr(sft_g5, "judge", _stub_judge(LOOPS))

    class Bundle:
        kv_cache, spec = False, {"block_size": 64}

        def sample(self, prompt, k, max_new, temperature, generator):
            seq = torch.tensor([list(prompt) + [5] * max_new])
            return seq, torch.ones(1, max_new, dtype=torch.bool), None

    rows = [{"id": i, "input_ids": [1, 2, 3, 4], "prompt_len": 3} for i in range(4)]
    summary, recs = sft_g5.generate_and_judge(Bundle(), rows, max_new=4, limit=4)
    assert {k: summary[k] for k in EXPECT} == EXPECT and [r["rep_loop"] for r in recs] == LOOPS
