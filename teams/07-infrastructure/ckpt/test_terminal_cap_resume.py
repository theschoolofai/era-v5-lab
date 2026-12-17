"""Cap-transition proof used by both checkpoint backends, with the real G6 loader."""

import copy
import importlib
from pathlib import Path
import sys
import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "teams/06-performance"), str(REPO / "teams/06-performance/correctness")]
from dataio.mixture import loader as ml
from test_mixture_loader import Corpus, Fixed


@pytest.mark.parametrize("backend", ["ckpt.ckpt", "ckpt.ds_ckpt"])
@pytest.mark.parametrize("prefetch", [0, 1])
def test_terminal_cap_change_proof(tmp_path, backend, prefetch):
    compare = importlib.import_module(backend).next_batch_matches
    c = Corpus(
        tmp_path / "c", packs={"en-web": ("english", "en", [2, 2])}, rng=Fixed([3]), split_rows=[]
    )
    cfg = c.config(
        rows=2, seq_len=4, lanes={"english": 1}, always_on=[], caps={"max_source_passes": 1}
    )
    cfg["runtime"]["prefetch"] = prefetch
    with ml.MixtureLoader(cfg) as loader:
        while loader.next_batch_id().get("status") != "exhausted":
            loader.next()
        saved, identity = copy.deepcopy(loader.state_dict()), loader.next_batch_id()
    with ml.MixtureLoader(cfg) as unchanged:
        unchanged.load_state_dict(saved)
        assert compare(identity, unchanged.next_batch_id(), saved, unchanged.state_dict())
        with pytest.raises(ml.CapReached):
            unchanged.next()
        assert not compare(
            identity,
            {"position": identity["position"], "sha256": "a" * 64},
            saved,
            unchanged.state_dict(),
        )
    changed = copy.deepcopy(cfg)
    changed["caps"] = {"max_source_passes": 3}
    with ml.MixtureLoader(changed) as denied:
        with pytest.raises(ValueError, match="caps differ"):
            denied.load_state_dict(saved)
    changed["caps"]["allow_change_on_resume"] = True
    with ml.MixtureLoader(changed) as resumed:
        with pytest.warns(UserWarning, match="resuming with changed caps"):
            resumed.load_state_dict(saved)
        current = resumed.next_batch_id()
        assert compare(identity, current, saved, resumed.state_dict())
        assert compare(identity, current, {"sampler": saved}, {"sampler": resumed.state_dict()})
        assert not compare(
            identity, dict(current, position=current["position"] + 1), saved, resumed.state_dict()
        )
        assert not compare(dict(identity, reason="other"), current, saved, resumed.state_dict())
        assert not compare(
            {"position": current["position"], "sha256": "b" * 64},
            current,
            saved,
            resumed.state_dict(),
        )
        resumed.next()


@pytest.mark.parametrize("prefetch", [0, 1])
def test_real_checkpoint_restores_terminal_cursor_with_authorized_caps(tmp_path, prefetch):
    import torch
    from ckpt.ckpt import Checkpointer, DataManifestError

    corpus = Corpus(
        tmp_path / "data",
        packs={"en-web": ("english", "en", [2, 2])},
        rng=Fixed([3]),
        split_rows=[],
    )
    cfg = corpus.config(
        rows=2, seq_len=4, lanes={"english": 1}, always_on=[], caps={"max_source_passes": 1}
    )
    cfg["runtime"]["prefetch"] = prefetch
    torch.manual_seed(7)
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    probe = lambda module: float(module(torch.ones(1, 1)).detach().sum())
    remote = str(tmp_path / "store")
    with ml.MixtureLoader(cfg) as loader:
        while loader.next_batch_id().get("status") != "exhausted":
            batch = loader.next()
            inputs = (batch[:, 0].float() % 17).reshape(-1, 1)
            optimizer.zero_grad()
            model(inputs).square().mean().backward()
            optimizer.step()
        position = loader.position
        saved_model = copy.deepcopy(model.state_dict())
        saved_optimizer = copy.deepcopy(optimizer.state_dict())
        checkpoint = Checkpointer("terminal", str(tmp_path / "save"), remote, seed=7)
        assert checkpoint.save(position, model, optimizer, loader, probe)
        assert checkpoint.wait()
    for kind in ("unchanged", "unauthorized", "raised"):
        resumed_cfg = copy.deepcopy(cfg)
        if kind != "unchanged":
            resumed_cfg["caps"] = {"max_source_passes": 3}
        if kind == "raised":
            resumed_cfg["caps"]["allow_change_on_resume"] = True
        other_model = torch.nn.Linear(1, 1)
        other_optimizer = torch.optim.AdamW(other_model.parameters(), lr=0.01)
        reader = Checkpointer("terminal", str(tmp_path / kind), remote, seed=7)
        with ml.MixtureLoader(resumed_cfg) as resumed:
            if kind == "unauthorized":
                with pytest.raises(DataManifestError, match="caps differ"):
                    reader.restore(other_model, other_optimizer, resumed, probe)
                continue
            if kind == "raised":
                with pytest.warns(UserWarning, match="resuming with changed caps"):
                    info = reader.restore(other_model, other_optimizer, resumed, probe)
            else:
                info = reader.restore(other_model, other_optimizer, resumed, probe)
            assert info["step"] == resumed.position == position
            torch.testing.assert_close(other_model.state_dict(), saved_model, rtol=0, atol=0)
            torch.testing.assert_close(
                other_optimizer.state_dict(), saved_optimizer, rtol=0, atol=0
            )
            if kind == "unchanged":
                with pytest.raises(ml.CapReached):
                    resumed.next()
            else:
                assert resumed.next_batch_id()["position"] == position
                resumed.next()
                assert resumed.position == position + 1


@pytest.mark.parametrize("backend", ["ckpt.ckpt", "ckpt.ds_ckpt"])
def test_unsupported_cap_metadata_does_not_bypass_identity_proof(backend):
    compare = importlib.import_module(backend).next_batch_matches
    terminal = {"position": 2, "status": "exhausted", "reason": "CapReached"}
    readable = {"position": 2, "sha256": "a" * 64}
    different = dict(readable, sha256="b" * 64)
    for invalid in (None, {}, {"sampler": None}, {"sampler": []}, {"sampler": "opaque"}):
        assert not compare(terminal, readable, invalid, {"caps": {"max_source_passes": 3}})
        assert not compare(terminal, readable, {"caps": {"max_source_passes": 1}}, invalid)
        assert not compare(readable, different, invalid, invalid)
