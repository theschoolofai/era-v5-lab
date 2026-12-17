"""Run the real trainer in a separate process for checkpoint recovery tests."""

import copy
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

root = Path(os.environ["TERMINAL_TEST_ROOT"])
repo = Path(__file__).resolve().parents[3]
steps = int(os.environ.get("TERMINAL_TEST_STEPS", "1"))
for p in [
    "teams/06-performance",
    "teams/06-performance/correctness",
    "teams/05-architecture/tests",
    "teams/05-architecture/harness",
    "teams/07-infrastructure",
    "teams/02-data-b/registry",
    "teams/10-post-training/rl-loop",
]:
    sys.path.insert(0, str(repo / p))
import numpy as np
import torch
import yaml
import test_mixture_loader as mixture_fixture
from dataio.mixture import loader as mixture_loader
from week2 import mixture_source
import test_week2_exposure_commit as exposure_fixture
import train_week2 as trainer
from ckpt.ckpt import Checkpointer

mode = sys.argv[1]
case = root / sys.argv[2]
case.mkdir(exist_ok=True)
mixture_fixture.EOS_ID = 30
mixture_fixture.SPECIALS.update(eos_id=30, bos_id=30, pad_id=29)
mixture_fixture.byte_lengths = lambda ids: np.where(np.asarray(ids) == 30, 13, 1)
if mode == "setup":
    c = mixture_fixture.Corpus(
        case / "corpus", packs={"en-web": ("english", "en", [3, 3])}, max_len=3, split_rows=[]
    )
    np.savez(
        c.byte_table,
        lengths=mixture_fixture.byte_lengths(np.arange(31)).astype(np.int16),
        tokenizer_sha256=np.array(mixture_fixture.P1536_SHA256),
    )
    config = c.config(rows=1, seq_len=8, lanes={"english": 1}, always_on=[])
    config["shards"].update(verify="full")
    config["shards"].pop("allow_verify_size")
    config["runtime"]["prefetch"] = int(os.environ["TERMINAL_TEST_PREFETCH"])
    config["stages"] = [
        {"from_batch": 0, "rows": 1, "seq_len": 8},
        {"from_batch": 1, "rows": 1, "seq_len": 8},
    ]
    config["caps"] = {"max_source_passes": 1} if sys.argv[2].startswith("capped-") else {}
    (case / "mix.yaml").write_text(yaml.safe_dump(config))
    (case / "val.jsonl").write_text('{"text":"bbbb"}\n')
    l = mixture_loader.MixtureLoader(config)
    s = mixture_source.MixtureStream(l, 1, 8)
    shards = s.shards()
    summary = {
        "passed": True,
        "leaks": {"pairs": 0},
        "settings": {"dictionary_sha256": mixture_fixture.DICT_SHA256},
        "sets": {
            "train": {"shard_list_sha256": s.shard_manifest(), "shards": len(shards)},
            "validation": {"shards": 1},
        },
        "heldout_sets": [{"sha256": hashlib.sha256((case / "val.jsonl").read_bytes()).hexdigest()}],
        "shards": {k: {"set": "train", "payload_sha256": v} for k, v in shards.items()},
    }
    (case / "leak.json").write_text(json.dumps(summary))
    exposure_fixture.Commit().budget(case)
    print(json.dumps({"cap_check": l.cap_check(steps), "supply": l.supply}))
    l.close()
    sys.exit()
exposure_checks = exposure_fixture.Commit()
config, artifacts, common = exposure_checks.setup_run(case)
config["run"]["pack"] = True
artifacts.bos_id = 30
artifacts.pad_id = 29
artifacts.lengths = mixture_fixture.byte_lengths(np.arange(31)).astype(np.int16)
artifacts.table_file_sha = hashlib.sha256((case / "corpus/bytes.npz").read_bytes()).hexdigest()
# synthetic codec rows and encoding, with real dictionary-stamped shard-v1 IO
common = common[: common.index("--train-data")] + [
    "--heldout-data",
    str(case / "val.jsonl"),
    "--eval-batch-tokens",
    "64",
    "--smoke",
    "--smoke-steps",
    str(steps),
    "--smoke-batch-size",
    "1",
    "--mixture-config",
    str(case / "mix.yaml"),
    "--leak-check",
    str(case / "leak.json"),
]
extra = [
    "--exposure-budget",
    str(case / "budget.json"),
    "--checkpoint-store",
    str(case / "store"),
    "--checkpoint-interval-s",
    str(0.0001 if steps > 1 else 1000),
    "--run-id",
    "r1",
]
extra += ["--resume-committed"] if mode.startswith("resume") else ["--checkpoint-at-start"]
if mode == "resume-raised":
    mixture_config = yaml.safe_load((case / "mix.yaml").read_text())
    mixture_config["caps"] = {"max_source_passes": 3, "allow_change_on_resume": True}
    (case / "mix.yaml").write_text(yaml.safe_dump(mixture_config))
if mode == "resume-invalid":
    latest = json.loads((case / "store/r1/latest.json").read_text())
    manifest = case / "store/r1" / latest["path"] / "MANIFEST.json"
    saved = json.loads(manifest.read_text())
    saved["next_batch"]["position"] += 1
    manifest.write_text(json.dumps(saved))
    extra += ["--from-step", "1"]
models = []
optimizers = []
streams = []
observed = {}
real_model = trainer.LanguageModel
real_opt = trainer.build_optimizer
real_save = Checkpointer.save
real_next = mixture_source.MixtureStream.next
real_rank = mixture_source.rank_stream
real_restore = Checkpointer._restore_one


def model(*a, **kw):
    m = real_model(*a, **kw)
    models.append(m)
    return m


def opt(*a, **kw):
    o = real_opt(*a, **kw)
    optimizers.append(o)
    real_step = o.step

    def step(*args, **kwargs):
        result = real_step(*args, **kwargs)
        observed.setdefault("updates", []).append(
            {"model": digest(models[0].state_dict()), "optimizer": digest(o.state_dict())}
        )
        return result

    o.step = step
    return o


def digest(x):
    h = hashlib.sha256()

    def add(v):
        if isinstance(v, torch.Tensor):
            h.update(v.detach().cpu().numpy().tobytes())
        elif isinstance(v, dict):
            for k in sorted(v, key=str):
                h.update(str(k).encode())
                add(v[k])
        elif isinstance(v, (list, tuple)):
            for w in v:
                add(w)
        else:
            h.update(repr(v).encode())

    add(x)
    return h.hexdigest()


def rank(*a, **kw):
    stream = real_rank(*a, **kw)
    streams.append(stream)
    return stream


def restore(self, *a, **kw):
    try:
        return real_restore(self, *a, **kw)
    except Exception as error:
        observed["restore_error"] = str(error)
        raise


def save(self, *a, **kw):
    try:
        r = real_save(self, *a, **kw)
        if self._thread is not None:
            self._thread.join(30)
            assert not self._thread.is_alive()
        observed.setdefault("commits", []).append(self.last_commit_step)
        return r
    except mixture_loader.CapReached as e:
        observed["cap_during_save"] = str(e)
        observed["failed_save_reason"] = kw.get("reason")
        observed["failed_save_step"] = a[0] if a else None
        raise


def nxt(self, device):
    if self not in streams:
        streams.append(self)
    before = (
        digest(models[0].state_dict()),
        digest(optimizers[0].state_dict()),
        copy.deepcopy(self.state_dict()),
        exposure_checks.totals(case),
    )
    try:
        n = self.loader.position
        batch = real_next(self, device)
        observed.setdefault("batches", []).append(
            {
                "position": n,
                "hash": digest(batch),
                "scored": int((batch[1] != -100).sum()),
                "state": copy.deepcopy(self.state_dict()),
            }
        )
        return batch
    except mixture_loader.CapReached as e:
        after = (
            digest(models[0].state_dict()),
            digest(optimizers[0].state_dict()),
            self.state_dict(),
            exposure_checks.totals(case),
        )
        assert before == after
        observed["cap_during_fetch"] = str(e)
        observed["failed_fetch_unchanged"] = True
        raise


try:
    with patch.object(trainer, "LanguageModel", model), patch.object(
        trainer, "build_optimizer", opt
    ), patch.object(Checkpointer, "save", save), patch.object(
        mixture_source.MixtureStream, "next", nxt
    ), patch.object(
        mixture_source, "rank_stream", rank
    ), patch.object(
        Checkpointer, "_restore_one", restore
    ):
        exposure_checks.run_main(config, artifacts, common, case / mode, *extra)
    assert mode != "resume-invalid" and (
        mode == "resume-raised" or steps == 1 or not sys.argv[2].startswith("capped-")
    ), "expected hold did not occur"
except SystemExit as e:
    assert e.code == 78 and (
        mode == "resume-invalid"
        or (mode != "resume-raised" and sys.argv[2].startswith("capped-") and steps > 1)
    ), (type(e), e)
    observed["exit_code"] = e.code
finally:
    for stream in streams:
        observed["final_sampler"] = stream.state_dict()
        observed["next_batch"] = stream.next_batch_id()
        observed["epoch_accounting"] = stream.loader.epoch_accounting(stream.loader.position)
        if mode != "resume-invalid" and observed["next_batch"].get("status") == "exhausted":
            before = (
                digest(models[0].state_dict()),
                digest(optimizers[0].state_dict()),
                copy.deepcopy(stream.state_dict()),
                exposure_checks.totals(case),
            )
            try:
                stream.next("cpu")
            except mixture_loader.CapReached:
                pass
            else:
                raise AssertionError("terminal cursor returned a batch")
            assert before == (
                digest(models[0].state_dict()),
                digest(optimizers[0].state_dict()),
                stream.state_dict(),
                exposure_checks.totals(case),
            )
            observed["terminal_fetch_unchanged"] = True
        stream.loader.close()
    observed["totals"] = exposure_checks.totals(case)
    observed["torch_rng"] = digest(torch.get_rng_state())
    if models:
        observed["model"] = digest(models[0].state_dict())
        observed["optimizer"] = digest(optimizers[0].state_dict())
    (case / (mode + "-result.json")).write_text(json.dumps(observed, indent=2))
    print("RESULT", mode, observed.get("exit_code", 0), flush=True)
