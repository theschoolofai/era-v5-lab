"""EXPERIMENTAL input layout (d_width): a whole-module pickle written by main's KASInput still loads and runs.

torch.save(model) pickles the module object, not only its state_dict. A KASInput pickled on main (before the layout option)
has no `layout` and no `width` attribute; KASInput.__setstate__ gives it the default layout and the width of its
projection, so it loads, has no logical_transpose flag, and its forward, forward_bags and gradients equal main's, bit-equal.
State-dict checkpoints never needed this (they rebuild the module from the config).
"""
from __future__ import annotations

import importlib.util
import io
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from head_v5 import embedding_head as eh

ROOT = Path(__file__).resolve().parents[1]
MAIN_BEFORE = "fed6faa57222457d384336973867e893d88911ef"   # class main just before the layout change
V, W, MAX_POS = 40, 24, eh.MAX_POS


def _main_module(tmp_path):
    try:
        src = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{MAIN_BEFORE}:teams/06-performance/head_v5/embedding_head.py"],
                                      stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip(f"no git checkout with commit {MAIN_BEFORE[:8]} to read main's embedding_head.py from")
    assert b"table_dw" not in src
    (tmp_path / "eh_main.py").write_bytes(src)
    spec = importlib.util.spec_from_file_location("eh_main", tmp_path / "eh_main.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pickled_on_main(main, module):
    """torch.save(module) as main writes it: the pickle names head_v5.embedding_head.KASInput, resolved to main's class."""
    names = [c for c in vars(main).values() if isinstance(c, type) and c.__module__ == "eh_main"]
    saved = sys.modules["head_v5.embedding_head"]
    try:
        for c in names:
            c.__module__ = "head_v5.embedding_head"
        sys.modules["head_v5.embedding_head"] = main
        buf = io.BytesIO()
        torch.save(module, buf)
    finally:
        sys.modules["head_v5.embedding_head"] = saved
        for c in names:
            c.__module__ = "eh_main"
    return buf.getvalue()


@pytest.mark.parametrize("identity", [True, False])
@pytest.mark.parametrize("residual", [False, True])
def test_whole_module_pickle_from_main_loads_and_runs_as_main(tmp_path, identity, residual):
    main = _main_module(tmp_path)
    g = torch.Generator().manual_seed(0)
    rows = torch.randint(0, 256, (V, MAX_POS), generator=g, dtype=torch.uint8)
    lens = torch.randint(1, MAX_POS + 1, (V,), generator=g)
    if identity:
        codec = main.KASCodec.onehot8192()
    else:
        g7 = torch.Generator().manual_seed(7)
        codec = main.KASCodec(torch.randn(256, 16, generator=g7, dtype=torch.float64),
                              torch.linalg.qr(torch.randn(MAX_POS, MAX_POS, generator=g7, dtype=torch.float64))[0])
    torch.manual_seed(11)
    old = main.KASInput(rows, lens, W, codec, input_residual=residual)
    if residual:
        with torch.no_grad():
            old.res_w2.weight.normal_(0, 0.05, generator=torch.Generator().manual_seed(3))
    blob = _pickled_on_main(main, old)

    new = torch.load(io.BytesIO(blob), weights_only=False)
    assert type(new) is eh.KASInput
    assert new.layout == "width_d" and new.width == W
    assert not getattr(new.projection.weight, "logical_transpose", False)
    assert new.logical_transpose_parameters() == []

    ids = torch.randint(0, V, (3, 5), generator=torch.Generator().manual_seed(1))
    bags = torch.randint(1, V, (3, 4, 6), generator=torch.Generator().manual_seed(2))
    bag_len = torch.randint(0, 7, (3, 4), generator=torch.Generator().manual_seed(5))
    bags = bags * (torch.arange(6) < bag_len[..., None])          # real tokens first, then padding (0)
    calls = {"forward": lambda m: m(ids), "forward_bags": lambda m: m.forward_bags(bags, bag_len)}
    for fn, call in calls.items():
        out_old, out_new = call(old), call(new)
        assert torch.equal(out_old, out_new), fn
        up = torch.randn(out_old.shape, generator=torch.Generator().manual_seed(4))
        old.zero_grad(set_to_none=True)
        new.zero_grad(set_to_none=True)
        (out_old * up).sum().backward()
        (out_new * up).sum().backward()
        for (n, pa), (_, pb) in zip(old.named_parameters(), new.named_parameters()):
            assert torch.equal(pa.grad, pb.grad), (fn, n)
    assert set(new.state_dict()) == set(old.state_dict())
