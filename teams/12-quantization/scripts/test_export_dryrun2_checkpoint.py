"""Tests of export_dryrun2_checkpoint.py on a tiny checkpoint (no network, no real weights).

    python -m pytest teams/12-quantization/scripts/test_export_dryrun2_checkpoint.py -q -p no:cacheprovider
"""
import hashlib
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
np = pytest.importorskip("numpy")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_dryrun2_checkpoint as ex  # noqa: E402


def g5_model_hash(sd):
    """A copy of teams/05-architecture/harness/train_week2.py model_hash, to compare against."""
    h = hashlib.sha256()
    for name, value in sorted(sd.items()):
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def tiny_state():
    g = torch.Generator().manual_seed(0)
    return {"embedding.rows": torch.randint(0, 255, (6, 4), dtype=torch.uint8, generator=g),
            "embedding.lengths": torch.arange(6, dtype=torch.int64),
            "codec.G": torch.randn(3, 2, dtype=torch.float64, generator=g),
            "blocks.0.n1.weight": torch.randn(4, generator=g)}


def make_checkpoint(path, sd):
    torch.save({"model": sd, "step": 7, "run_id": "tiny", "identity_sha256": "0" * 64,
                "numpy_rng": ("MT19937", np.arange(5, dtype=np.uint32), 1, 0, 0.0)}, path)


def test_model_hash_is_g5s_and_depends_on_names_dtypes_and_values():
    sd = tiny_state()
    assert ex.model_hash(sd) == g5_model_hash(sd)
    renamed = {("x." + k if k == "codec.G" else k): v for k, v in sd.items()}
    retyped = dict(sd, **{"embedding.lengths": sd["embedding.lengths"].to(torch.int32)})
    changed = dict(sd, **{"blocks.0.n1.weight": sd["blocks.0.n1.weight"] + 1e-7})
    assert len({ex.model_hash(x) for x in (sd, renamed, retyped, changed)}) == 4


def test_export_roundtrips_through_safetensors_and_checks_the_expected_hash(tmp_path):
    sd, ck, out = tiny_state(), tmp_path / "checkpoint.pt", tmp_path / "model.safetensors"
    make_checkpoint(ck, sd)
    r = ex.export(str(ck), str(out), g5_model_hash(sd))
    assert r["match"] and r["step"] == 7 and r["tensors"] == 4 and r["model_hash_safetensors"] == g5_model_hash(sd)
    assert not ex.export(str(ck), str(out), "0" * 64)["match"]


def test_cli_exit_code_follows_the_hash(tmp_path, capsys):
    sd, ck, out = tiny_state(), tmp_path / "checkpoint.pt", tmp_path / "model.safetensors"
    make_checkpoint(ck, sd)
    assert ex.main(["--checkpoint", str(ck), "--out", str(out), "--expect-sha", g5_model_hash(sd)]) == 0
    assert "MATCH" in capsys.readouterr().out
    assert ex.main(["--checkpoint", str(ck), "--out", str(out), "--expect-sha", "1" * 64]) == 1


def test_a_checkpoint_that_needs_another_global_is_refused(tmp_path):
    class Boom:
        def __reduce__(self):
            return (print, ("must never run",))
    ck = tmp_path / "evil.pt"
    torch.save({"model": tiny_state(), "x": Boom()}, ck)
    with pytest.raises(Exception, match="(?i)weights.only|unsupported|global"):
        ex.load_checkpoint(str(ck))


def test_the_same_checkpoint_always_gives_the_same_file_bytes(tmp_path):
    """safetensors orders metadata keys differently from run to run, so the file is written without any."""
    sd, ck = tiny_state(), tmp_path / "checkpoint.pt"
    make_checkpoint(ck, sd)
    digests = set()
    for i in range(8):
        out = tmp_path / f"m{i}.safetensors"
        ex.export(str(ck), str(out), None)
        digests.add(hashlib.sha256(out.read_bytes()).hexdigest())
    assert len(digests) == 1
