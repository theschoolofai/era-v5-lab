"""Restore test: a run restored from a checkpoint continues exactly as if it had never stopped.

In simple words:
- Run A trains the Team 05 tiny MoE from step 0 to 200 with no stop, and saves a checkpoint at step 100.
- Run B trains from step 0, saves at step 100, and stops at step 150 (its processes exit). New processes then
  restore Run B's step-100 checkpoint with our Checkpointer and train on to step 200.
- For every step 101..200 the training losses (next-token and t+2) must be bit-equal and the batch data ID
  (global batch position + sha256 of the batch tokens) must be the same. Then the data stream resumed at the
  right place and nothing was lost in the save and restore.

Exit 0 and one PASS line when everything matches; exit 1 and the first step that differs otherwise;
exit 78 if a run crashed. Writes only to --out (default out/ next to this script, git-ignored).

    python restore_test.py                       # 1 CPU process
    python restore_test.py --nproc 2             # 2 CPU processes (gloo, DDP)
    python restore_test.py --nproc 2 --device cuda
    python restore_test.py --nproc 2 --optim muon                       # Muon (2D) + AdamW (1D), TSAI 28 Nov
    python restore_test.py --nproc 2 --resume-nproc 1 --optim muon      # restore at another world size
    PYTHONPATH=<team 6> G6_MIXTURE_CONFIG=<yaml> python restore_test.py --nproc 2 --resume-nproc 1 \
        --loader-factory dataio.mixture:contract_factory                  # another team's loader (below)

--loader-factory module:function takes any loader that passes ckpt/loader_contract.py, factory(rank, world), in
place of Team 05's stream. The Checkpointer saves and restores that loader's own state, and the batch data ID is
that loader's next_batch_id() (its whole batch). The tiny model only needs token ids, so it trains on row 0 of a
packed [rows, 5, L] batch (input_ids, Team 05's format #890) or on a 2D batch as is, taken modulo tiny.vocab
and cut to data.seq_len. The losses then say the model saw the same tokens; they say nothing about the
loader's targets or masks.

At another world size the sums over ranks run in another order, so the loss bits cannot be equal. Then the
data ids must still be equal, and at the first step after the restore (weights equal to the saved ones) the loss
gap to Run A may be no larger than that of Run C, a straight run at the new world size, at its step 1 (equal
weights too). What this proves, and no more (Team 05 review, #899): the data stream continues at the right batch,
and the first forward pass after the restore sees the saved weights. It does not prove that later updates equal a
run at the new world size: they drift like any two world sizes, and both drifts are printed and kept in
result.json. Run C's step-1 gap is an empirical reference for this seed and model, not a guaranteed rounding bound;
the tolerance is never below ULPS float32 units of the loss, since one sample of Run C can round to exactly 0.
"""
import argparse
import hashlib
import json
import os
import shutil
import socket
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
TEAM = HERE.parents[1]                                   # teams/07-infrastructure
HARNESS = TEAM.parent / "05-architecture" / "harness"    # Team 05's tiny MoE (imported, never edited)
# code_sha256 (issue #298): this trainer and loss, Team 05's model, the synthetic data loader
CODE_PATHS = (str(HERE / "restore_test.py"), str(HARNESS / "train.py"), str(HARNESS / "week2" / "optim.py"),
              str(TEAM / "support" / "simulation" / "trainer" / "tiny.py"))
sys.path[:0] = [str(TEAM), str(TEAM / "support" / "simulation"), str(HARNESS)]
from check_config import errors_for, load_settings, merge  # noqa: E402
from ckpt.ckpt import EXIT_FATAL, Checkpointer, float_bits  # noqa: E402
from train import TinyMoE, as_map, stream_for  # noqa: E402
import importlib  # noqa: E402
from trainer.tiny import SyntheticLoader  # noqa: E402

CONFIGS = TEAM.parent / "05-architecture" / "configs"
MIN_TORCH = "2.14.1"
FIELDS = ("loss_ntp_bits", "loss_mtp_bits", "batch_id")
ULPS = 4      # rounding floor of the reshard loss check: a mean over 2 or 4 ranks moves a few float32 units


class StreamLoader(SyntheticLoader):
    """Team 05's seeded stream behind the loader contract (ckpt/loader_contract.py).

    Global batch p is rows p*B..(p+1)*B of stream_for(); each rank takes rows rank::world. Position, skip list,
    state_dict and next_batch_id come from SyntheticLoader unchanged."""

    def __init__(self, cfg: dict, seed: int, rank: int, world: int):
        super().__init__(seed, int(cfg["tiny.batch"]), rank, world)
        self.stream = stream_for(cfg, seed)
        self.manifest = hashlib.sha256(self.stream.numpy().tobytes()).hexdigest()

    def _global(self, p: int) -> torch.Tensor:
        return self.stream[p * self.global_batch:(p + 1) * self.global_batch]


class FactoryLoader:
    """Another team's loader behind --loader-factory: its own state, skip list and batch ids, unchanged; only
    next() is cut down to token ids the tiny model can embed (module docstring)."""

    def __init__(self, inner, vocab: int, seq_len: int):
        self.inner, self.vocab, self.seq_len = inner, vocab, seq_len

    def next(self) -> torch.Tensor:
        b = self.inner.next()
        ids = b[:, 0, :] if b.dim() == 3 else b            # packed rows: row 0 is input_ids
        return ids[:, :self.seq_len].long().remainder(self.vocab)

    def next_batch_id(self):
        return self.inner.next_batch_id()

    def add_skip(self, k: int):
        self.inner.add_skip(k)

    def state_dict(self):
        return self.inner.state_dict()

    def load_state_dict(self, d):
        self.inner.load_state_dict(d)


def make_loader(cfg: dict, seed: int, rank: int, world: int, factory: str = None):
    """Team 05's stream, or factory(rank, world) from "module:function" (--loader-factory)."""
    if not factory:
        return StreamLoader(cfg, seed, rank, world)
    mod, fn = factory.split(":")
    inner = getattr(importlib.import_module(mod), fn)(rank, world)
    return FactoryLoader(inner, int(cfg["tiny.vocab"]), int(cfg["data.seq_len"]))


def load_cfg(config: Path, tiny: Path, steps: int) -> dict:
    settings = merge(load_settings(config), tiny)
    found = errors_for(settings)
    if found:
        raise SystemExit("\n".join(found))
    cfg = as_map(settings)
    cfg["tiny.steps"] = steps   # the stream must hold `steps` batches; Team 05's file says 40
    return cfg


def losses(model, tokens):
    """Team 05's loss, exactly as in harness/train.py run()."""
    logits, mtp_logits = model(tokens)
    ntp = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1))
    mtp = F.cross_entropy(mtp_logits[:, :-2].reshape(-1, mtp_logits.shape[-1]), tokens[:, 2:].reshape(-1))
    return ntp, mtp


def make_optim(model, cfg: dict, kind: str, muon_lr: float) -> tuple:
    """adamw: AdamW on every weight. muon: TSAI's rule (28 Nov), chosen by tensor shape, not by name: Team 05's
    Muon on every 2D weight (embedding, attention, experts, router, heads), AdamW on the 1D rest, no weight
    decay on Muon."""
    lr = float(cfg["optim.lr"])
    if kind == "adamw":
        return (torch.optim.AdamW(model.parameters(), lr=lr),)
    from week2.optim import MUON, Muon
    two = [p for p in model.parameters() if p.ndim == 2]
    rest = [p for p in model.parameters() if p.ndim != 2]
    return Muon(two, lr=muon_lr, weight_decay=0.0, **MUON), torch.optim.AdamW(rest, lr=lr)


def global_mean(x: torch.Tensor, world: int) -> float:
    if world == 1:
        return float(x.detach())
    t = x.detach().clone()
    dist.all_reduce(t)
    return float(t / world)


def segment(rank: int, world: int, a: argparse.Namespace, run_id: str, label: str, restore: bool, stop_at: int):
    """One launch of a run: fresh processes, fresh model. Rank 0 writes <out>/<label>.jsonl."""
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank), RUN_ID=run_id)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    if a.device == "cuda":
        dev = torch.device("cuda", rank)
        torch.cuda.set_device(dev)
    else:
        dev = torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl" if dev.type == "cuda" else "gloo", rank=rank, world_size=world)

    cfg = load_cfg(a.config, a.tiny, a.steps)
    seed = int(cfg["run.seed"])
    torch.manual_seed(seed)
    model = TinyMoE(cfg).to(dev)
    net = model
    if world > 1:
        # No buffer sync at all: the embedding's int16 length buffer cannot go through gloo ("Invalid scalar
        # type"), and the buffers are built the same way on every rank and never change. init_sync=False skips
        # DDP's start-up broadcast of weights AND buffers, so we broadcast the weights ourselves.
        for t in model.parameters():
            dist.broadcast(t.data, src=0)
        net = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[dev.index] if dev.type == "cuda" else None,
            init_sync=False, forward_sync_buffers=False)
    optims = make_optim(model, cfg, a.optim, a.muon_lr)
    # a tuple, as train_week2.py hands Muon + AdamW to the Checkpointer: one optimizer state, both groups
    optim = optims[0] if len(optims) == 1 else optims
    loader = make_loader(cfg, seed, rank, world, a.loader_factory)
    clip = float(cfg["run.grad_clip"])
    probe_batch = stream_for(cfg, seed + 1)[:int(cfg["tiny.batch"])]

    def probe(m) -> float:
        m = getattr(m, "module", m)
        m.eval()
        with torch.no_grad():
            ntp, _ = losses(m, probe_batch.to(dev))
        m.train()
        return ntp.item()

    ck = Checkpointer(run_id, str(a.local / label), str(a.store),
                      config_path=str(a.tiny), seed=seed, code_paths=CODE_PATHS)
    step = 0
    if restore:
        info = ck.restore(net, optim, loader, probe, from_step=a.save_at)
        if info["step"] != a.save_at:
            raise RuntimeError(f"restored step {info['step']}, wanted {a.save_at}")
        if a.perturb:   # test only (T39): a wrong restore that moves the weights a little must still fail
            with torch.no_grad():   # every weight x (1 + perturb): a uniform shift of one tensor a norm can cancel
                for q in model.parameters():
                    q.mul_(1 + a.perturb)
        step = a.save_at

    rows = []
    while step < stop_at:
        batch_id = loader.next_batch_id()
        tokens = loader.next().to(dev)
        for o in optims:
            o.zero_grad(set_to_none=True)
        ntp, mtp = losses(net, tokens)
        (ntp + mtp).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        for o in optims:
            o.step()
        step += 1
        n, m = global_mean(ntp, world), global_mean(mtp, world)
        rows.append({"step": step, "loss_ntp": n, "loss_mtp": m, "loss_ntp_bits": float_bits(n),
                     "loss_mtp_bits": float_bits(m), "batch_id": batch_id})
        if step == a.save_at and not restore:
            if not (ck.save(step, net, optim, loader, probe, reason="restore_test") and ck.wait()):
                raise RuntimeError(f"checkpoint at step {step} was not committed")

    if rank == 0:
        with open(a.out / f"{label}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def launch(a, run_id: str, label: str, restore: bool, stop_at: int, nproc: int = None) -> list:
    nproc = nproc or a.nproc
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(s.getsockname()[1]))
    mp.spawn(segment, args=(nproc, a, run_id, label, restore, stop_at), nprocs=nproc)
    with open(a.out / f"{label}.jsonl") as f:
        return [json.loads(line) for line in f]


def first_diff(run_a: list, run_b: list, first: int, last: int, fields=FIELDS):
    by_a, by_b = {r["step"]: r for r in run_a}, {r["step"]: r for r in run_b}
    for step in range(first, last + 1):
        if step not in by_a or step not in by_b:
            return {"step": step, "field": "missing", "a": step in by_a, "b": step in by_b}
        for field in fields:
            if by_a[step][field] != by_b[step][field]:
                return {"step": step, "field": field, "a": by_a[step][field], "b": by_b[step][field]}
    return None


def max_loss_gap(run_a: list, run_b: list, first: int, last: int) -> float:
    by_a, by_b = {r["step"]: r for r in run_a}, {r["step"]: r for r in run_b}
    return max(abs(by_a[s][k] - by_b[s][k]) for s in range(first, last + 1) for k in ("loss_ntp", "loss_mtp"))


def reshard_gaps(run_a: list, run_b: list, run_c: list, save_at: int, last: int) -> dict:
    """At the first step after the restore the weights are the saved ones, so the loss can differ from Run A only
    by the order of the sum over ranks. That gap may be no larger than Run C's at its step 1 (same weights as
    Run A, new world size), and never below ULPS float32 units at the loss's size: Run C is one sample, and its
    gap can round to exactly 0 by chance (a 2 -> 1 restore of Team 06's loader shape, 29 Nov), which would fail a
    one-unit rounding gap. Later steps drift apart like any two world sizes do: reported, not judged."""
    row = {r["step"]: r for r in run_a}[save_at + 1]
    floor = ULPS * float(torch.finfo(torch.float32).eps) * max(abs(row["loss_ntp"]), abs(row["loss_mtp"]))
    return {"first_step": max_loss_gap(run_a, run_b, save_at + 1, save_at + 1),
            "first_step_tolerance": max(max_loss_gap(run_a, run_c, 1, 1), floor),
            "run_c_first_step": max_loss_gap(run_a, run_c, 1, 1), "ulp_floor": floor,
            "window_max": max_loss_gap(run_a, run_b, save_at + 1, last),
            "window_max_run_c": max_loss_gap(run_a, run_c, save_at + 1, last)}


def parse(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nproc", type=int, default=1, help="devices: CPU processes, or GPUs with --device cuda")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--save-at", type=int, default=100)
    ap.add_argument("--stop-at", type=int, default=150, help="Run B's first launch stops here")
    ap.add_argument("--out", type=Path, default=HERE / "out")
    ap.add_argument("--config", type=Path, default=CONFIGS / "config_v0.yaml")
    ap.add_argument("--tiny", type=Path, default=CONFIGS / "small" / "tiny_moe.yaml")
    ap.add_argument("--optim", default="adamw", choices=["adamw", "muon"],
                    help="muon: Muon on every 2D weight, AdamW on the 1D rest (TSAI, 28 Nov)")
    ap.add_argument("--muon-lr", type=float, default=0.006, help="Muon rate (config_v1.yaml optim.muon_lr)")
    ap.add_argument("--resume-nproc", type=int, default=None,
                    help="Run B resumes on this many processes (default --nproc): a restore at another world size")
    ap.add_argument("--loader-factory", default=None, metavar="MODULE:FUNCTION",
                    help="factory(rank, world) of a loader that passes loader_contract.py, in place of Team 05's "
                         "stream (module on PYTHONPATH)")
    ap.add_argument("--run-id", default=None,
                    help="job mode (queue rules v1): everything goes to ./out/<run_id>/ under the current folder")
    ap.add_argument("--max-time-min", type=int, default=30, help="job mode: recorded in result.json (R8)")
    ap.add_argument("--perturb", type=float, default=0.0, help=argparse.SUPPRESS)   # test only: see segment()
    a = ap.parse_args(argv)
    a.resume_nproc = a.resume_nproc or a.nproc
    if a.loader_factory and a.loader_factory.count(":") != 1:
        ap.error("--loader-factory must be module:function")
    if torch.__version__ < MIN_TORCH:
        ap.error(f"needs torch {MIN_TORCH} or newer (DDP init_sync / forward_sync_buffers), found {torch.__version__}")
    if not 0 < a.save_at < a.stop_at <= a.steps:
        ap.error("need 0 < --save-at < --stop-at <= --steps")
    for n in {a.nproc, a.resume_nproc}:
        if a.device == "cuda" and torch.cuda.device_count() < n:
            ap.error(f"{n} processes need {n} GPUs, found {torch.cuda.device_count()}")
    if a.run_id:
        sys.path.insert(0, str(HERE.parent / "restart_test"))
        from restart_test import RUN_ID_RE
        if not RUN_ID_RE.match(a.run_id):
            ap.error(f"--run-id {a.run_id!r} must look like g7-<short-name>-<YYYYMMDD>-<NN> (queue rules R5)")
        root = (Path("out") / a.run_id).resolve()
        shutil.rmtree(root, ignore_errors=True)
        a.out, a.store, a.local, events = root / "rows", root / "ckpt", root / "scratch", root / "logs" / "events.d"
    else:
        a.out = a.out.resolve()
        a.store, a.local, events = a.out / "ckpt_store", a.out / "ckpt_local", a.out / "events"
    a.config, a.tiny = a.config.resolve(), a.tiny.resolve()
    # A fresh store every time: an old commits.jsonl or latest.json would be restored from instead.
    for d in (a.local, a.store, events):
        shutil.rmtree(d, ignore_errors=True)
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ["V5_EVENTS_DIR"] = str(events)
    if a.run_id:
        os.environ["RUN_ID"] = a.run_id
    return a


def run(a) -> tuple:
    """The test; returns (exit code, the numbers for result.json)."""
    # cuBLAS needs a fixed workspace to give the same bits every run (PyTorch reproducibility notes).
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    try:
        # arm names a, b, c: the checkpoint folders ckpt/<arm>/ (queue rules R4: lowercase letters and digits)
        run_a = launch(a, "a", "run_a", False, a.steps)
        run_b1 = launch(a, "b", "run_b_before_stop", False, a.stop_at)
        run_b2 = launch(a, "b", "run_b_after_restore", True, a.steps, a.resume_nproc)
        resharded = a.resume_nproc != a.nproc
        # Another world size sums the gradients in another order, so the loss bits differ. The tolerance is
        # measured, not guessed: Run C trains the whole run at the new world size, and the resumed run may be
        # no further from Run A than Run C is.
        run_c = launch(a, "c", "run_c", False, a.steps, a.resume_nproc) if resharded else None
    except Exception as e:  # noqa: BLE001 - a crash in any run is a failed test, not a mismatch
        print(f"FAIL restore_test: a run crashed: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_FATAL, {"crash": f"{type(e).__name__}: {str(e)[:600]}"}

    first, last = a.save_at + 1, a.steps
    diff = first_diff(run_a, run_b2, first, last, ("batch_id",) if resharded else FIELDS)
    gaps = None
    if resharded and diff is None:
        gaps = reshard_gaps(run_a, run_b2, run_c, a.save_at, last)
        if gaps["first_step"] > gaps["first_step_tolerance"]:
            diff = {"step": first, "field": "loss", "a": f"tolerance {gaps['first_step_tolerance']:.3g}",
                    "b": f"gap {gaps['first_step']:.3g}"}
    result = {"pass": diff is None, "first_diff": diff, "nproc": a.nproc, "resume_nproc": a.resume_nproc,
              "optim": a.optim, "device": a.device, "steps": a.steps, "loader": a.loader_factory or "stream",
              "save_at": a.save_at, "stop_at": a.stop_at, "compared_steps": [first, last], "fields": FIELDS,
              "reshard_loss_gaps": gaps, "torch": torch.__version__, "run_a": run_a,
              "run_b": [r for r in run_b1 if r["step"] <= a.save_at] + run_b2, "run_c": run_c}
    (a.out / ("detail.json" if a.run_id else "result.json")).write_text(json.dumps(result, indent=1) + "\n")
    numbers = {k: result[k] for k in ("pass", "first_diff", "nproc", "resume_nproc", "optim", "loader", "steps",
                                      "save_at", "stop_at", "reshard_loss_gaps", "torch")}
    where = (f"nproc={a.nproc}->{a.resume_nproc} {a.optim} {a.device}"
             + (f" loader={a.loader_factory}" if a.loader_factory else "") + f": steps {first}-{last}")
    if diff is None and resharded:
        print(f"PASS restore_test {where}: data ids equal; first forward loss after the restore differs by "
              f"{gaps['first_step']:.3g}, within {gaps['first_step_tolerance']:.3g} (the larger of a straight run at "
              f"{a.resume_nproc} processes at its step 1, {gaps['run_c_first_step']:.3g}, and {ULPS} float32 units "
              f"of the loss, {gaps['ulp_floor']:.3g}); later updates "
              f"not compared: drift {gaps['window_max']:.3g}, straight run {gaps['window_max_run_c']:.3g}")
        return 0, numbers
    if diff is None:
        print(f"PASS restore_test {where}: loss_ntp and loss_mtp bit-equal, data ids equal")
        return 0, numbers
    print(f"FAIL restore_test {where}: first difference at step {diff['step']} in {diff['field']}: "
          f"a={diff['a']} b={diff['b']}")
    return 1, numbers


def main(argv=None) -> int:
    a = parse(argv)
    if not a.run_id:
        return run(a)[0]
    # Job mode (queue rules v1, docs/queue_rules_v1.md), the same helpers as restart_test.py: everything goes to
    # ./out/<run_id>/: logs/job.log (R3), logs/events.jsonl (R3), ckpt/<arm>/ (R4), result.json written last (R8)
    sys.path.insert(0, str(HERE.parent / "restart_test"))
    from restart_test import RESULT_SCHEMA, Tee, merge_events, utc
    root = a.out.parent
    tee = Tee(root / "logs" / "job.log")
    started = time.time()
    try:
        code, numbers = run(a)
    finally:
        tee.close()
    merge_events(root)
    shutil.rmtree(a.local, ignore_errors=True)            # node-local copies; the store copies stay (R4)
    ended = time.time()
    status = {0: "pass", 1: "fail"}.get(code, "fail")
    gpus = max(a.nproc, a.resume_nproc) if a.device == "cuda" else 0
    (root / "result.json").write_text(json.dumps({
        "schema": RESULT_SCHEMA, "run_id": a.run_id, "status": status, "exit_code": code,
        "device_kind": "gpu" if gpus else "cpu", "device_count": gpus, "max_time_min": a.max_time_min,
        "elapsed_s": round(ended - started, 1), "started_utc": utc(started), "ended_utc": utc(ended),
        "numbers": numbers}, indent=1) + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
