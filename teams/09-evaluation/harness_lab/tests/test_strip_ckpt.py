"""strip_ckpt.py and run_lab_ckpt.py --weights, on a commit saved through Team 7's Checkpointer (CPU, no network).

Needs torch >= 2.14.1 and safetensors, as run_lab_ckpt.py does; skipped otherwise.

    python -m pytest teams/09-evaluation/harness_lab/tests/test_strip_ckpt.py -q
"""
import hashlib
import importlib.util
import json
import os
import sys
import textwrap
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("run_lab_ckpt", HERE.parent / "run_lab_ckpt.py")
rl = importlib.util.module_from_spec(_spec)
sys.modules["run_lab_ckpt"] = rl
_spec.loader.exec_module(rl)   # puts Team 7's folders on sys.path
if rl.version_key(torch.__version__) < rl.version_key(rl.MIN_TORCH):
    pytest.skip(f"run_lab_ckpt.py needs torch {rl.MIN_TORCH}", allow_module_level=True)
_spec2 = importlib.util.spec_from_file_location("strip_ckpt", HERE.parent / "strip_ckpt.py")
sc = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(sc)

STUB = textwrap.dedent('''
    import torch

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Linear(512, 512)
            self.b = torch.nn.Linear(512, 8)
            self.register_buffer("scale", torch.tensor(2.0))                  # 0-dim
            self.register_buffer("mask", torch.tensor([True, False, True]))    # bool
            self.register_buffer("lens", torch.arange(5, dtype=torch.int16))   # int16, as Team 5's embedding

        def forward(self, x):
            return self.b(torch.relu(self.a(x)))

    def probe(model):
        with torch.no_grad():
            return float(model(torch.ones(2, 512)).square().mean())

    class Scorer:
        name = "stub"

        def __init__(self, argv):
            self.argv = argv

        def check(self, manifest):
            pass

        def factory(self):
            torch.manual_seed(0)
            return Tiny()

        def probe(self, model):
            return probe(model)

        def score(self, model, device):
            return [{"task": "stub_task", "metric": "acc", "filter": "none", "primary": True,
                     "value": round(100 * probe(model), 4) % 100, "stderr": None, "n_items": 2,
                     "item_set": "limit:2", "num_fewshot": 0, "decoding": "loglikelihood", "notes": [],
                     "seed": {"random": 7, "numpy": 7, "torch": 7, "fewshot": 7},
                     "harness": {"name": "stub", "version": "1"},
                     "dtype": str(next(model.parameters()).dtype).removeprefix("torch.")}]

    def make(argv):
        return Scorer(argv)
''')
COMMIT = "main/step_00000010-e1"


@pytest.fixture
def store(tmp_path, monkeypatch):
    """One commit at step 10 (weights and AdamW state), probe bits for cpu; the stub scorer on sys.path."""
    (tmp_path / "stub_scorer.py").write_text(STUB, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "events"))
    import stub_scorer
    from ckpt.ckpt import Checkpointer
    from trainer.tiny import SyntheticLoader

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    model = stub_scorer.Scorer([]).factory()
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model(torch.ones(2, 512)).sum().backward()
    optim.step()                                   # so the commit holds the optimizer state too
    ck = Checkpointer("run-s", str(tmp_path / "local"), str(tmp_path / "store"), seed=0)
    assert ck.save(10, model, optim, SyntheticLoader(0, 2, 0, 1), stub_scorer.probe, tokens=40) and ck.wait()
    yield tmp_path / "store" / "run-s"
    sys.modules.pop("stub_scorer", None)


def score(store, tmp_path, *extra) -> dict:
    out = tmp_path / f"out{len(list(tmp_path.glob('out*.json')))}.json"
    assert rl.main(["--run-dir", str(store), "--step", "10", "--scorer", "stub_scorer:make", "--out", str(out),
                    *extra]) == 0
    return json.loads(out.read_text(encoding="utf-8"))["records"][0]


def test_the_strip_holds_the_same_tensors_as_the_export(store, tmp_path):
    import stub_scorer
    from ckpt.ckpt import export_safetensors
    from safetensors.torch import load_file

    exported = tmp_path / "export.safetensors"
    export_safetensors(store.as_posix(), stub_scorer.Scorer([]).factory, stub_scorer.probe, str(exported), step=10)
    rec = sc.strip(store, 10, tmp_path / "s.safetensors")
    a, b = load_file(str(exported)), load_file(str(tmp_path / "s.safetensors"))
    assert set(a) == set(b) and all(a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]) for k in a)
    manifest = store / COMMIT / "MANIFEST.json"
    assert rec["model_revision"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert rec["weights_sha256"] == hashlib.sha256((tmp_path / "s.safetensors").read_bytes()).hexdigest()
    assert rec["path"] == COMMIT and rec["step"] == 10 and rec["tensors"] == 7
    assert rec["parameters"] == 512 * 512 + 512 + 512 * 8 + 8 + 1 + 3 + 5


@pytest.mark.parametrize("group_bytes", [1, 4096, 256 << 20])
def test_streaming_in_any_group_size_gives_the_same_valid_file(store, tmp_path, group_bytes):
    """One tensor per group, a few per group, all in one group: the same tensors as the export, and a file that
    safetensors' own reader opens (header, offsets, 0-dim, bool and int16 tensors)."""
    import stub_scorer
    from ckpt.ckpt import export_safetensors
    from safetensors import safe_open
    from safetensors.torch import load_file
    exported = tmp_path / "export.safetensors"
    export_safetensors(store.as_posix(), stub_scorer.Scorer([]).factory, stub_scorer.probe, str(exported), step=10)
    rec = sc.strip(store, 10, tmp_path / "s.safetensors", group_bytes=group_bytes)
    assert rec["groups"] == (7 if group_bytes == 1 else 1 if group_bytes == 256 << 20 else rec["groups"])
    a, b = load_file(str(exported)), load_file(str(tmp_path / "s.safetensors"))
    assert set(a) == set(b) and all(a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]) for k in a)
    with safe_open(str(tmp_path / "s.safetensors"), framework="pt") as f:
        assert sorted(f.keys()) == sorted(a) and f.metadata()["model_revision"] == rec["model_revision"]
    assert b["scale"].dim() == 0 and b["mask"].dtype == torch.bool and b["lens"].dtype == torch.int16


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc/self/io counts the bytes read")
def test_the_strip_does_not_read_the_optimizer_state(store, tmp_path):
    """Weights 267,272 floats and AdamW 2 x 267,272: a weights-only load reads about a third of the shard file."""
    rec = sc.strip(store, 10, tmp_path / "s.safetensors", verify="none")
    weights = rec["parameters"] * 4
    shards = sum(f.stat().st_size for f in (store / COMMIT).glob("*.distcp"))
    assert shards > 2.5 * weights
    # read: the dcp metadata and the weight bytes; the written file is hashed on the way, never read back
    assert rec["io"]["read_bytes"] < 0.8 * shards


def test_a_damaged_shard_is_refused_and_nothing_is_written(store, tmp_path):
    shard = next((store / COMMIT).glob("*.distcp"))
    data = bytearray(shard.read_bytes())
    data[len(data) // 2] ^= 0xFF
    shard.write_bytes(bytes(data))
    with pytest.raises(sc.StripError, match="damaged"):
        sc.strip(store, 10, tmp_path / "s.safetensors")
    assert not (tmp_path / "s.safetensors").exists() and not (tmp_path / "s.safetensors.json").exists()
    assert sc.main(["--run-dir", str(store), "--step", "10", "--out", str(tmp_path / "s.safetensors")]) == 1


def test_an_incomplete_commit_is_refused(store, tmp_path):
    (store / COMMIT / "MANIFEST.json").unlink()
    with pytest.raises(sc.StripError, match="incomplete"):
        sc.strip(store, 10, tmp_path / "s.safetensors")


def add_fingerprints(store):
    """MANIFEST.json fingerprints of the model.* tensors, as Team 7's save would keep them (proposal)."""
    import torch.distributed.checkpoint as dcp
    from ckpt.ckpt import fingerprints
    path = store / COMMIT / "MANIFEST.json"
    man = json.loads(path.read_text())
    want = {k[len("model."):]: torch.empty(v[0], dtype=getattr(torch, v[1].removeprefix("torch.")))
            for k, v in man["keys"].items() if k.startswith("model.")}
    dcp.load({"model": want}, checkpoint_id=str(store / COMMIT))
    man["fingerprints"] = fingerprints({"model": want})
    path.write_text(json.dumps(man))
    return man


def model_byte(store, key):
    """The file and the offset of one byte inside the stored data of a model tensor."""
    import torch.distributed.checkpoint as dcp
    meta = dcp.FileSystemReader(str(store / COMMIT)).read_metadata()
    for index, info in meta.storage_data.items():
        if index.fqn == key:  # the middle of the item: the tensor's data, not the zip header or directory
            return store / COMMIT / info.relative_path, info.offset + info.length // 2
    raise KeyError(key)


def test_auto_uses_fingerprints_when_the_manifest_has_them(store, tmp_path):
    assert sc.strip(store, 10, tmp_path / "a.safetensors")["verify"] == "files"     # no fingerprints yet
    add_fingerprints(store)
    rec = sc.strip(store, 10, tmp_path / "b.safetensors")
    assert rec["verify"] == "fingerprints"
    from safetensors.torch import load_file
    a, b = load_file(str(tmp_path / "a.safetensors")), load_file(str(tmp_path / "b.safetensors"))
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_fingerprints_catch_a_damaged_weight(store, tmp_path):
    add_fingerprints(store)
    shard, at = model_byte(store, "model.a.weight")
    data = bytearray(shard.read_bytes())
    data[at] ^= 0x10
    shard.write_bytes(bytes(data))
    with pytest.raises(sc.StripError, match="differ from their MANIFEST.json fingerprint"):
        sc.strip(store, 10, tmp_path / "s.safetensors", verify="fingerprints")
    assert not (tmp_path / "s.safetensors").exists()


def test_fingerprints_asked_for_but_missing_is_an_error(store, tmp_path):
    with pytest.raises(sc.StripError, match="no fingerprints"):
        sc.strip(store, 10, tmp_path / "s.safetensors", verify="fingerprints")


def test_a_shard_deleted_during_the_strip_is_a_clean_error(store, tmp_path):
    """Retention can delete a commit while it is read: a StripError, no traceback, nothing left behind."""
    next((store / COMMIT).glob("*.distcp")).unlink()
    for verify in ("files", "none"):
        with pytest.raises(sc.StripError):
            sc.strip(store, 10, tmp_path / "s.safetensors", verify=verify)
    assert sorted(p.name for p in tmp_path.iterdir() if "s.safetensors" in p.name) == []


@pytest.mark.skipif(sys.platform == "win32", reason="Windows refuses os.replace onto a file another process has open; "
                                                   "the eval node is Linux")
def test_two_strips_of_one_commit_at_once_leave_a_matching_file_and_record(store, tmp_path):
    """Two processes strip the same commit to the same file at the same moment: each writes its own temporary files,
    and the file and the record that remain agree."""
    import subprocess
    out = tmp_path / "s.safetensors"
    cmd = [sys.executable, str(HERE.parent / "strip_ckpt.py"), "--run-dir", str(store), "--step", "10",
           "--out", str(out)]
    procs = [subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(2)]
    assert [p.wait(timeout=120) for p in procs] == [0, 0]
    rec = json.loads(out.with_name(out.name + ".json").read_text())
    assert rec["weights_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".")) == []   # no temporary file left


def test_no_room_on_the_disk_is_refused_before_writing(store, tmp_path, monkeypatch):
    real = sc.shutil.disk_usage
    monkeypatch.setattr(sc.shutil, "disk_usage", lambda p: real(p)._replace(free=1000))
    with pytest.raises(sc.StripError, match="GB free"):
        sc.strip(store, 10, tmp_path / "s.safetensors")
    assert [p for p in tmp_path.iterdir() if "s.safetensors" in p.name] == []


FSDP = textwrap.dedent('''
    import json, os, socket, sys
    from pathlib import Path
    sys.path[:0] = sys.argv[2].split(os.pathsep)
    import torch, torch.distributed as dist, torch.multiprocessing as mp

    def run(rank, world, out, port):
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world),
                          LOCAL_RANK=str(rank), V5_EVENTS_DIR=str(out / "events"))
        dist.init_process_group("gloo", rank=rank, world_size=world)
        from torch.distributed.fsdp import fully_shard
        from ckpt.ckpt import Checkpointer, fingerprints
        from trainer.tiny import SyntheticLoader
        torch.manual_seed(0)
        m = torch.nn.Sequential(torch.nn.Linear(512, 512), torch.nn.ReLU(), torch.nn.Linear(512, 8))
        m.register_buffer("lens", torch.arange(7, dtype=torch.int16))
        fully_shard(m)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        m(torch.ones(2, 512)).sum().backward()
        opt.step()
        probe = lambda mm: float(mm(torch.ones(2, 512)).square().mean().detach())
        ck = Checkpointer("fsdp", str(out / f"local{rank}"), str(out / "store"), seed=0)
        assert ck.save(1, m, opt, SyntheticLoader(0, 2, rank, world), probe) and ck.wait()
        fp = fingerprints({"model": m.state_dict()})      # on the shards (collective), as Team 7's save makes them
        full = {k: (v.full_tensor() if hasattr(v, "full_tensor") else v) for k, v in m.state_dict().items()}
        if rank == 0:
            torch.save(full, out / "full.pt")
            (out / "fingerprints.json").write_text(json.dumps(fp))
        dist.barrier()
        dist.destroy_process_group()

    if __name__ == "__main__":
        out = Path(sys.argv[1])
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        mp.spawn(run, args=(2, out, port), nprocs=2)
''')


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="2 gloo processes; run on the Linux test image")
@pytest.mark.parametrize("save_threads", [1, 8])
def test_a_commit_sharded_over_two_ranks_strips_to_the_full_tensors(tmp_path, save_threads):
    """FSDP2 over 2 ranks (DTensor shards, an int16 buffer): one process strips it to the full tensors, and
    fingerprints made on the shards match the ones made on the full tensors. Team 7's checkpointer writes
    V5_SAVE_THREADS files per rank (#1367, default 8), so the commit holds 2 x save_threads .distcp files: 1 is the
    layout this test was written for, 8 the default a run's checkpoints have."""
    import subprocess
    from safetensors.torch import load_file
    script = tmp_path / "fsdp_save.py"
    script.write_text(FSDP)
    paths = os.pathsep.join(str(HERE.parents[2] / "07-infrastructure" / x) for x in ("", "support/simulation"))
    # CUDA_VISIBLE_DEVICES="": the save runs on gloo/CPU; with one visible GPU, fully_shard's device mesh would put
    # rank 1 on cuda:1, which a one-GPU machine does not have ("invalid device ordinal")
    env = dict(os.environ, V5_SAVE_THREADS=str(save_threads), CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, str(script), str(tmp_path), paths], check=True, capture_output=True, timeout=300,
                   env=env)
    run_dir = tmp_path / "store" / "fsdp"
    folder = next(run_dir.glob("main/step_*"))
    assert len(list(folder.glob("*.distcp"))) == 2 * save_threads
    man = json.loads((folder / "MANIFEST.json").read_text())
    assert man["world_size"] == 2
    full = torch.load(tmp_path / "full.pt")
    rec = sc.strip(run_dir, 1, tmp_path / "s.safetensors", verify="files")
    got = load_file(str(tmp_path / "s.safetensors"))
    assert set(got) == set(full) and all(torch.equal(got[k], full[k]) for k in full) and rec["tensors"] == 5
    man["fingerprints"] = json.loads((tmp_path / "fingerprints.json").read_text())
    (folder / "MANIFEST.json").write_text(json.dumps(man))
    rec = sc.strip(run_dir, 1, tmp_path / "h.safetensors", dtype="bfloat16")
    half = load_file(str(tmp_path / "h.safetensors"))
    assert rec["verify"] == "fingerprints" and half["lens"].dtype == torch.int16
    assert all(torch.equal(half[k], full[k].to(torch.bfloat16) if full[k].is_floating_point() else full[k])
               for k in full)


def test_bf16_halves_the_file_and_rounds_as_a_cast_does(store, tmp_path):
    from safetensors.torch import load_file
    full = sc.strip(store, 10, tmp_path / "f.safetensors")
    half = sc.strip(store, 10, tmp_path / "h.safetensors", dtype="bfloat16")             # converted by the load
    assert half["dtype"] == "bfloat16" and half["weights_bytes"] < 0.6 * full["weights_bytes"]
    add_fingerprints(store)
    half_fp = sc.strip(store, 10, tmp_path / "g.safetensors", dtype="bfloat16")          # converted after the check
    assert half_fp["verify"] == "fingerprints"
    f, h, g = (load_file(str(tmp_path / n)) for n in ("f.safetensors", "h.safetensors", "g.safetensors"))
    for k in f:   # floats are rounded as a cast does; int and bool tensors stay as they are
        want = f[k].to(torch.bfloat16) if f[k].is_floating_point() else f[k]
        assert h[k].dtype == want.dtype and torch.equal(h[k], want) and torch.equal(h[k], g[k]), k
    assert h["mask"].dtype == torch.bool and h["lens"].dtype == torch.int16 and h["scale"].dtype == torch.bfloat16


def test_weights_score_the_same_as_the_export_and_check_the_probe(store, tmp_path, capsys):
    via_export = score(store, tmp_path)
    sc.strip(store, 10, tmp_path / "s.safetensors")
    capsys.readouterr()
    via_strip = score(store, tmp_path, "--weights", str(tmp_path / "s.safetensors"))
    assert via_strip["value"] == via_export["value"] and via_strip["model_revision"] == via_export["model_revision"]
    assert via_strip["checkpoint"] == via_export["checkpoint"]
    assert "probe loss bits equal the saved ones" in capsys.readouterr().out


def score_doc(store, tmp_path, *extra) -> dict:
    out = tmp_path / f"doc{len(list(tmp_path.glob('doc*.json')))}.json"
    assert rl.main(["--run-dir", str(store), "--step", "10", "--scorer", "stub_scorer:make", "--out", str(out),
                    *extra]) == 0
    return json.loads(out.read_text(encoding="utf-8"))


def test_weights_and_the_export_write_the_same_v1_record(store, tmp_path):
    """The same commit scored through the export and through --weights: the whole v1 document is the same, every
    record field (model, model_revision, checkpoint, format, backend, dtype, value, seed, harness, hardware, run_date)
    and the sources. So a score from a strip is the same evidence as a score from the export."""
    via_export = score_doc(store, tmp_path)
    sc.strip(store, 10, tmp_path / "s.safetensors")
    via_strip = score_doc(store, tmp_path, "--weights", str(tmp_path / "s.safetensors"))
    assert len(via_export["records"]) == len(via_strip["records"]) == 1
    for k in sorted(set(via_export["records"][0]) | set(via_strip["records"][0])):
        assert via_strip["records"][0].get(k) == via_export["records"][0].get(k), k
    assert via_strip == via_export


def test_weights_converted_to_bf16_are_refused(store, tmp_path):
    """A bf16 strip of an fp32 run scores differently (the stub: 29.4690 against 29.4698) but its records
    would carry the same model_revision, format and dtype: one v1 key for two scores. It is for Team 12 only."""
    rec = sc.strip(store, 10, tmp_path / "h.safetensors", dtype="bfloat16")
    assert rec["converted"] == 5      # a.weight, a.bias, b.weight, b.bias and scale; mask (bool) and lens (int16) stay
    with pytest.raises(SystemExit, match="converted to bfloat16"):
        score(store, tmp_path, "--weights", str(tmp_path / "h.safetensors"))


def test_float32_on_an_fp32_run_converts_nothing_and_is_probe_compared(store, tmp_path, capsys):
    rec = sc.strip(store, 10, tmp_path / "s.safetensors", dtype="float32")
    assert rec["converted"] == 0
    capsys.readouterr()
    score(store, tmp_path, "--weights", str(tmp_path / "s.safetensors"))
    assert "probe loss bits equal the saved ones" in capsys.readouterr().out


def test_weights_not_checked_against_the_commit_are_refused(store, tmp_path):
    sc.strip(store, 10, tmp_path / "s.safetensors", verify="none")
    with pytest.raises(SystemExit, match="were not checked against the commit"):
        score(store, tmp_path, "--weights", str(tmp_path / "s.safetensors"))


def test_a_file_whose_tensors_differ_from_the_manifest_keys_is_refused(store, tmp_path):
    """A file that matches its own record but not the commit's keys (a tensor of another dtype): the export's key
    check, done on the file too."""
    from safetensors.torch import load_file, save_file
    w = tmp_path / "s.safetensors"
    sc.strip(store, 10, w)
    t = load_file(str(w))
    t["b.bias"] = t["b.bias"].double()
    save_file(t, str(w))
    rec_path = w.with_name(w.name + ".json")
    rec = json.loads(rec_path.read_text())
    rec_path.write_text(json.dumps(dict(rec, weights_sha256=hashlib.sha256(w.read_bytes()).hexdigest())))
    with pytest.raises(SystemExit, match="safetensors differs from MANIFEST.json keys"):
        score(store, tmp_path, "--weights", str(w))


def test_a_record_that_cannot_be_moved_into_place_leaves_no_file(store, tmp_path, monkeypatch):
    """The record is moved last; if that fails, the file goes too, so a file never stays without its record."""
    real, calls = os.replace, []

    def flaky(src, dst):
        calls.append(dst)
        if str(dst).endswith(".json"):
            raise OSError("disk gone")
        return real(src, dst)
    monkeypatch.setattr(sc.os, "replace", flaky)
    with pytest.raises(sc.StripError):
        sc.strip(store, 10, tmp_path / "s.safetensors")
    assert sorted(p.name for p in tmp_path.iterdir() if "s.safetensors" in p.name) == []


def test_weights_of_another_commit_or_a_changed_file_are_refused(store, tmp_path):
    w = tmp_path / "s.safetensors"
    sc.strip(store, 10, w)
    rec_path = w.with_name(w.name + ".json")
    rec = json.loads(rec_path.read_text())
    rec_path.write_text(json.dumps(dict(rec, model_revision="ab" * 32)))
    with pytest.raises(SystemExit, match="is the strip of"):
        score(store, tmp_path, "--weights", str(w))
    rec_path.write_text(json.dumps(rec))
    data = bytearray(w.read_bytes())
    data[-1] ^= 0x01
    w.write_bytes(bytes(data))
    with pytest.raises(SystemExit, match="its record says"):
        score(store, tmp_path, "--weights", str(w))
    w.unlink()
    rec_path.unlink()
    sc.strip(store, 10, w)
    rec_path.unlink()                              # the record is written last: no record, no finished strip
    with pytest.raises(SystemExit, match="did not finish"):
        score(store, tmp_path, "--weights", str(w))


def test_weights_with_a_team5_run_is_an_error(tmp_path):
    with pytest.raises(SystemExit) as e:
        rl.main(["--team5-run", str(tmp_path), "--scorer", "no_such_module:make", "--weights", str(tmp_path / "w")])
    assert e.value.code == 2
