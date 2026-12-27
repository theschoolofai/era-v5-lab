"""Tests of LlamaCppLM._encode_pair with the frozen p1536 tokenizer and no GGUF (no llama.cpp needed).

    python -m pytest test_encode_pair.py -q

The continuation tokens must hold exactly the continuation's bytes. The joint tail does that only when the joint
tokens start with the context's tokens; across a merged boundary (":" + "(", "." + newline) the continuation's own
tokens are scored and the request is counted (#2156).
"""
import importlib.util, sys, types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TOKENIZER = HERE.parents[1] / "03-tokenizer" / "release" / "tokenizer.json"
tokenizers = pytest.importorskip("tokenizers")


def load_lm_class():
    """llamacpp_lm with llama_cpp, lm_eval and tqdm stubbed: _encode_pair needs none of them."""
    stubs = {"llama_cpp": types.SimpleNamespace(Llama=object), "lm_eval": types.ModuleType("lm_eval"),
             "lm_eval.api": types.ModuleType("lm_eval.api"),
             "lm_eval.api.model": types.SimpleNamespace(LM=object), "tqdm": types.SimpleNamespace(tqdm=iter)}
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location("llamacpp_lm_under_test", HERE / "llamacpp_lm.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return mod.LlamaCppLM


class FakeLlama:
    def __init__(self, tok):
        self.tok = tok

    def tokenize(self, text, add_bos=False, special=False):
        return self.tok.encode(text.decode("utf-8"), add_special_tokens=False).ids


@pytest.fixture(scope="module")
def lm():
    tok = tokenizers.Tokenizer.from_file(str(TOKENIZER))
    obj = object.__new__(load_lm_class())
    obj.llm, obj.add_bos, obj.prefix_token, obj.boundary_merges = FakeLlama(tok), False, 0, 0
    obj.decode = lambda ids: tok.decode(ids)
    return obj


@pytest.mark.parametrize("context, continuation", [("Answer:", "(A) Paris"), ("Q: 2+2=", "(4)"),
                                                   ("See the proof.", "\nThen")])
def test_a_merged_boundary_scores_the_continuations_own_tokens(lm, context, continuation):
    before = lm.boundary_merges
    _, cont = lm._encode_pair(context, continuation)
    assert lm.decode(cont) == continuation
    assert lm.boundary_merges == before + 1


@pytest.mark.parametrize("context, continuation", [("The capital of France is", " Paris"),
                                                   ("Question: 2+2=? Answer:", " 4")])
def test_a_clean_boundary_keeps_the_joint_tail(lm, context, continuation):
    before = lm.boundary_merges
    ctx, cont = lm._encode_pair(context, continuation)
    assert ctx + cont == lm.llm.tokenize((context + continuation).encode())
    assert lm.boundary_merges == before
