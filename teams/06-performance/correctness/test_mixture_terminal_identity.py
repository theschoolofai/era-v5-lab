"""A source-cap endpoint is checkpointable, never a fabricated readable batch."""

import copy
import json

import pytest

from dataio.mixture import loader as ml
from test_mixture_loader import Corpus, Fixed


def config(tmp_path, prefetch=0):
    corpus = Corpus(
        tmp_path / "c", packs={"en-web": ("english", "en", [2, 2])}, rng=Fixed([3]), split_rows=[]
    )
    cfg = corpus.config(
        rows=2, seq_len=4, lanes={"english": 1}, always_on=[], caps={"max_source_passes": 1}
    )
    cfg["stages"][0]["mtp_depths"] = 0
    cfg["runtime"]["prefetch"] = prefetch
    return cfg


@pytest.mark.parametrize("prefetch", [0, 1])
@pytest.mark.parametrize("trainer", [False, True])
@pytest.mark.parametrize("rank,world", [(0, 1), (0, 2), (1, 2)])
def test_terminal_identity_round_trip(tmp_path, prefetch, trainer, rank, world):
    cfg = config(tmp_path, prefetch)
    loader = ml.MixtureLoader(cfg, dp_rank=rank, dp_world=world)
    stream = loader.trainer() if trainer else loader
    try:
        for n in range(8):
            before = copy.deepcopy(stream.state_dict())
            identity = stream.next_batch_id()
            assert stream.state_dict() == before
            if identity.get("status") == "exhausted":
                break
            assert set(identity) == {"position", "sha256"}  # existing representation
            if trainer:
                tokens, mask, docs, _ = ml.to_trainer_rows(loader.global_batch(n), 4, 0)
                expected = ml.trainer_sha256(tokens, mask, docs)
            else:
                expected = ml.batch_sha256(loader.global_batch(n))
            assert identity == {"position": n, "sha256": expected}
            stream.next()
        else:
            pytest.fail("fixture never reached its cap")
        assert n > 0
        assert identity == {"position": n, "status": "exhausted", "reason": "CapReached"}
        for _ in range(2):
            assert stream.next_batch_id() == identity
            with pytest.raises(ml.CapReached):
                stream.next()
            assert stream.state_dict() == before
        fresh = ml.MixtureLoader(cfg, dp_rank=rank, dp_world=world)
        other = fresh.trainer() if trainer else fresh
        try:
            other.load_state_dict(json.loads(json.dumps(before)))
            assert other.next_batch_id() == identity
            with pytest.raises(ml.CapReached):
                other.next()
        finally:
            fresh.close()
    finally:
        loader.close()


@pytest.mark.parametrize("fault", ["missing", "truncated", "header"])
@pytest.mark.parametrize("trainer", [False, True])
def test_io_errors_are_not_terminal(tmp_path, fault, trainer):
    cfg = config(tmp_path)
    loader = ml.MixtureLoader(cfg)
    try:
        lay = loader.layout(0)
        pack = loader.packs[int(lay.pack[0])]
        table = loader.tables[pack]
        path = table.shards[int(table.shard[int(lay.doc[0])])].bin_path
        if fault == "missing":
            path.unlink()
        elif fault == "truncated":
            path.write_bytes(path.read_bytes()[:-4])
        else:
            raw = bytearray(path.read_bytes())
            raw[:4] = b"\0" * 4
            path.write_bytes(raw)
        before = copy.deepcopy(loader.state_dict())
        with pytest.raises((OSError, ValueError)):
            (loader.next_trainer_batch_id if trainer else loader.next_batch_id)()
        assert loader.state_dict() == before
    finally:
        loader.close()


@pytest.mark.parametrize("field", ["manifest", "catalog", "config_sha256", "caps"])
def test_terminal_state_still_checks_pins(tmp_path, field):
    cfg = config(tmp_path)
    with ml.MixtureLoader(cfg) as loader:
        while loader.next_batch_id().get("status") != "exhausted":
            loader.next()
        state = copy.deepcopy(loader.state_dict())
    if field == "caps":
        state[field]["max_source_passes"] = 2
    else:
        state[field] = "wrong"
    with ml.MixtureLoader(cfg) as fresh:
        with pytest.raises(ValueError):
            fresh.load_state_dict(state)


def test_explicit_cap_change_resumes_terminal_cursor(tmp_path):
    cfg = config(tmp_path)
    with ml.MixtureLoader(cfg) as loader:
        while loader.next_batch_id().get("status") != "exhausted":
            loader.next()
        state = copy.deepcopy(loader.state_dict())
    changed = copy.deepcopy(cfg)
    changed["caps"] = {"max_source_passes": 2, "allow_change_on_resume": True}
    with ml.MixtureLoader(changed) as fresh:
        with pytest.warns(UserWarning, match="resuming with changed caps"):
            fresh.load_state_dict(state)
        assert fresh.position == state["position"]
        assert "sha256" in fresh.next_batch_id()
        fresh.next()
