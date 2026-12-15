"""verify_bpb_scorer.py loads the checkpoint on the CPU, memory-mapped, and moves only the model to --device (#2058).

    pytest teams/09-evaluation/harness_lab/tests/test_bpb_scorer_loads_on_cpu.py -q

The checkpoint file also holds both optimizers' state. Loaded with map_location=--device, all of it went to the GPU
before the model was built there, so a production checkpoint could not be scored on a GPU. val_bpb.py and
run_lab_ckpt.py already load it with map_location="cpu", mmap=True.

CPU only. The scorer's own independent_bpb runs end to end with stand-ins for Team 5's model, loader and config, as in
test_bpb_scorer_no_added_specials.py; torch.load is a spy around the real one, on a real checkpoint file. Text is made up.
"""
import json
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("tokenizers")
torch = pytest.importorskip("torch")
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402

HERE = Path(__file__).resolve().parent
HARNESS = HERE.parent
sys.path.insert(0, str(HARNESS))

import verify_bpb_scorer  # noqa: E402

VOCAB = 4


def test_checkpoint_loads_on_the_cpu_memory_mapped_and_only_the_model_moves_to_the_device(tmp_path, monkeypatch):
    events, loads = [], []

    class StandInModel(torch.nn.Module):
        def __init__(self, *args):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(VOCAB))
            events.append(("built", self.w.device.type))

        def load_state_dict(self, state, *a, **k):
            events.append(("weights", {n: t.device.type for n, t in state.items()}))
            return super().load_state_dict(state, *a, **k)

        def to(self, *a, **k):
            events.append(("to", str(a[0]) if a else k.get("device")))
            return super().to(*a, **k)

        def forward(self, x, valid):
            return torch.zeros(x.shape[0], x.shape[1], VOCAB) + self.w

    week2 = types.ModuleType("week2")
    week2.__path__ = []
    parts = {
        "week2.model": {"LanguageModel": StandInModel},
        "week2.artifacts": {"Artifacts": lambda *a, **k: types.SimpleNamespace(bos_id=VOCAB - 1, bytes=None, lengths=None)},
        "week2.config": {"load_runtime": lambda path: {"model": {"vocab_size": VOCAB, "block_size": 16}}},
        "week2.scoring": {"source_slices": lambda *a, **k: [], "group_metrics": lambda slice_bpb: {}},
    }
    monkeypatch.setitem(sys.modules, "week2", week2)
    for name, attrs in parts.items():
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(sys, "path", list(sys.path))
    real_load = torch.load
    monkeypatch.setattr(torch, "load", lambda *a, **k: (loads.append(k), real_load(*a, **k))[1])

    ckpt = tmp_path / "checkpoint.pt"
    torch.save({"model": {"w": torch.zeros(VOCAB)}, "optimizer": {"state": {0: {"momentum": torch.ones(8)}}}, "step": 1}, ckpt)
    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1, "b": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))
    heldout = tmp_path / "heldout.jsonl"
    heldout.write_text(json.dumps({"text": "a b a"}) + "\n", encoding="utf-8")

    result = verify_bpb_scorer.independent_bpb(ckpt, heldout, None, block_size=16, device="cpu", config_path="stand-in",
                                               tokenizer_path=tok_path, table_path="stand-in")

    assert loads == [dict(map_location="cpu", weights_only=False, mmap=True)]
    assert events[0] == ("built", "cpu")                       # built on the CPU, not on --device
    assert events[1] == ("weights", {"w": "cpu"})             # the weights come from the CPU copy
    assert events[2] == ("to", "cpu")                          # then the model alone moves to --device
    assert result["checkpoint_step"] == 1 and result["scored_tokens"] == 3
