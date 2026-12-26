"""Tests of LlamaCppLM's refusal of a lab model above p1536 (#2059), with no GGUF and no llama-cpp-python.

    python -m pytest test_p1536_refusal.py -q

LlamaCppLM scores text that llama.cpp tokenizes with the GGUF's own merges. Above p1536 that is not the production
encoder's segmentation, so a lab model with the final dictionary must not be scored this way. quantize_eval.py refuses
it since #2066 and Team 9's scorers since #1945; this covers run_mini_gguf.py, run_wide_gguf.py, run_code_indic_gguf.py
and run_loop.py's mini stage, which all load the model through LlamaCppLM. A public model keeps its own tokenizer, so
gemma-2-2b (256,000 ids) is still scored.
"""
import importlib, sys, types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
LAB = "granite-embed-multi-97m"


@pytest.fixture()
def lm_module(monkeypatch):
    """llamacpp_lm imported with stand-ins for llama_cpp and lm_eval (neither is needed to test the refusal)."""
    class Llama:
        n_vocab_ = 131_072
        pre = LAB

        def __init__(self, model_path, **kw):
            self.metadata = {"tokenizer.ggml.add_bos_token": "true"}
            if Llama.pre is not None:
                self.metadata["tokenizer.ggml.pre"] = Llama.pre

        def n_vocab(self):
            return Llama.n_vocab_

        def token_bos(self):
            return 1

        def token_eos(self):
            return 2

    llama_cpp = types.ModuleType("llama_cpp")
    llama_cpp.Llama = Llama
    api, model = types.ModuleType("lm_eval.api"), types.ModuleType("lm_eval.api.model")
    model.LM = type("LM", (), {"__init__": lambda self: None})
    monkeypatch.setitem(sys.modules, "llama_cpp", llama_cpp)
    monkeypatch.setitem(sys.modules, "lm_eval", types.ModuleType("lm_eval"))
    monkeypatch.setitem(sys.modules, "lm_eval.api", api)
    monkeypatch.setitem(sys.modules, "lm_eval.api.model", model)
    monkeypatch.syspath_prepend(str(HERE))
    sys.modules.pop("llamacpp_lm", None)
    mod = importlib.import_module("llamacpp_lm")
    yield mod, Llama
    sys.modules.pop("llamacpp_lm", None)


def test_rule_at_the_boundary(lm_module):
    mod, _ = lm_module
    mod.refuse_text_scoring_above_p1536(131_072, LAB, "p1536.gguf")          # p1536 itself is scored
    with pytest.raises(SystemExit, match="#2059"):
        mod.refuse_text_scoring_above_p1536(131_073, LAB, "dict.gguf")


def test_public_model_with_a_large_vocabulary_is_scored(lm_module):
    mod, _ = lm_module
    mod.refuse_text_scoring_above_p1536(256_000, "default", "gemma-2-2b.gguf")   # gemma-2-2b, wide benchmark
    mod.refuse_text_scoring_above_p1536(256_000, None, "no-pre.gguf")             # no pre-tokenizer key


def test_constructor_refuses_the_final_dictionary(lm_module):
    mod, Llama = lm_module
    Llama.n_vocab_, Llama.pre = 1_288_064, LAB                               # indic3, head padded
    with pytest.raises(SystemExit, match="1,288,064 ids"):
        mod.LlamaCppLM("indic3.gguf")


def test_constructor_scores_p1536_and_public_models(lm_module):
    mod, Llama = lm_module
    Llama.n_vocab_, Llama.pre = 131_072, LAB
    assert mod.LlamaCppLM("p1536.gguf").add_bos
    Llama.n_vocab_, Llama.pre = 256_000, "default"
    assert mod.LlamaCppLM("gemma-2-2b.gguf").prefix_token == 1
