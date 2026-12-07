"""Data A's post-stream phase of a streamed run, as one command: store check, R2b, reconcile (check, then stamp), the stamped
store check, verify_shards.py --final on one sampled part per pack, and the sync-up of the stamped part manifests with the
S3 read-back of the whole store, in that order, stopping at the first failure.

  python -I teams/01-data-a/pipeline/finish_data_a.py --config <finish config>.json [--plan]

The documentation is teams/01-data-a/pipeline/RUNBOOK_streamed_run.md (steps 5 to 8). This script never reimplements a
step: each one is the team's script, run as it is (python -I <script>, from the repository root), and this script checks
that each step follows from the one before (counts and sha256 links, below) before it starts the next.

STEPS (the step's report and log go to <out>/<step>/ and <out>/logs/<step>.log)
  1 store_check       pipeline/part_invariants.py --store --queue --run-of-record --expect-pins: every queued part done
                      and uploaded, nothing extra, the pins, the balances, every uploaded file's sha256
  2 r2b               dedup/global_dedup_sharded.py --config <r2b_config>: drop_list.csv and global_dedup_summary.json
  3 reconcile_check   shards/reconcile_drop_list.py without --stamp: the drop list and the parts agree; nothing written
  4 reconcile_stamp   the same with --stamp: every part manifest names the drop list (a manifest that names it already is
                      left as it is)
  5 stamped_check     part_invariants.py as in 1, with --drop-list and --stamped: every part manifest names this list, applied
  6 verify_shards     shards/verify_shards.py --final on the sampled parts only (verify_sample, below): one part per pack,
                      checked against its cleaned part, which the keep stage uploaded as <store>/out/<part>/final_sample/
  7 s3_readback       pipeline/s3_readback.py --store --queue --s3 --sync-stamped: uploads the part manifests the stamp
                      changed (only those: the runbook's parts/** sync), then reads back from S3 every object on each done
                      marker's upload list and the marker itself, the stamped manifests with their stamped bytes. The
                      upload-time read-back of stream_v1.py checks each object once, at write time; this catches a later
                      overwrite or delete, and shows the stamped manifests reached S3. With "s3": null it does not run,
                      and the receipt says so.

LINKS (checked after each step; a link that does not hold fails that step)
  - every step exits 0 and its report says ok (R2b: status complete and every invariant true)
  - the parts: the queue's part count is step 1's, R2b's (manifest_checked.queue_parts), the reconcile's (counts.parts)
    and step 5's
  - the sample: verify_sample's parts are the rule's choice for this queue (one per pack, the first part id), and every
    sampled part's upload holds final_sample/
  - the queue: R2b's config names this store and this queue, and its summary's queue_sha256 is the queue file's
  - the drop list: the sha256 of drop_list.csv is the one R2b's summary records, the one both reconcile reports name, and
    step 5 counts every part manifest as stamped with it
  - the read-back (step 7): verified true, of this s3 prefix and this queue (queue_sha256), every queued part covered,
    and the restamped count equal to the queue's part count (every stamped part manifest is in S3 with its new bytes)

CONFIG (JSON; every key is required, no value has a default: TSAI fills them in at run time. A key starting with "_" is
a comment; any other unknown key is refused. A relative path is relative to the repository root.)
  store            the store synced to a local folder (out/<part id>/, done/)
  queue            the stream's queue.jsonl
  r2b_config       R2b's config (a copy of jobs/2026-12-05-r2b-global-dedup-sharded/global_dedup_sharded.json with
                   this run's store, queue and out); its store and queue must be the two above
  run_of_record    the run of record (its cfg/clean.json gives the cleaner pins)
  expect_pins      the approved run's pins, a JSON {pin: value}
  pack_table       the pack metadata table the shards were written with
  verify_sample    the sample file verify_sample.py plan wrote before the stream (TSAI on #1546: the full --final check
                   is skipped, since each worker verifies its shards before the upload and keeps no cleaned part; one
                   cleaned part per pack, the first part by id, is kept by the stages and checked here)
  out              this script's folder: the step reports, the logs and finish_receipt.json
  s3               the store's S3 prefix, s3://<bucket>/<store prefix> (the folder `store` is synced from), or null: then
                   step 7 does not run and the receipt records it as skipped. Credentials: boto3's own chain.
  shards           the shard values, as the stage file passed them to run_shards.py:
                   tokenizer, tokenizer_sha256, vocab_size, eos_id, special_start, special_end, forced_rows, forced_start,
                   forced_placeholders. special_start, special_end and the three forced values may be null (not
                   passed: p1536 has no forced rows); forced_rows, forced_start and forced_placeholders are all null or all set

RECEIPT  <out>/finish_receipt.json, rewritten (.tmp, then renamed) after every step: the config and its sha256, every
script's sha256, and per step its command, exit code, seconds, the sha256 of its reports and the values the links read.
"status" is "complete" when every step that runs passed; a step 7 that did not run ("s3": null) is "skipped" in "steps".
The receipt's "verify_sample" holds the rule, the sample file's sha256 and {pack: part}; step 6 holds every sampled
part's exit code. "status" is "complete" only when every step that runs passed; otherwise "failed" with the step and the
reason. A failed step 6 stops the stage: tell the team channel which sampled part failed (the receipt and
logs/verify_shards.log say why).

RESUME  Run the same command again. R2b keeps the jobs it finished (.done files); the stamp leaves a manifest that already
names this drop list as it is; the checks run again. A receipt in <out> for another config is refused.

--plan checks the config and prints every step's command, without running or writing anything.
EXIT 0 when every step passed, 1 when a step failed, 2 when the config is refused.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse, hashlib, json, os, subprocess, time  # noqa: E402,E401
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import verify_sample as vs  # noqa: E402
SCRIPTS = {"part_invariants": "teams/01-data-a/pipeline/part_invariants.py",
           "r2b": "teams/01-data-a/dedup/global_dedup_sharded.py",
           "reconcile": "teams/01-data-a/shards/reconcile_drop_list.py",
           "verify_shards": "teams/01-data-a/shards/verify_shards.py",
           "s3_readback": "teams/01-data-a/pipeline/s3_readback.py"}
KEYS = ("store", "queue", "r2b_config", "run_of_record", "expect_pins", "pack_table", "verify_sample", "out", "shards", "s3")
SHARD_KEYS = ("tokenizer", "tokenizer_sha256", "vocab_size", "eos_id", "special_start", "special_end", "forced_rows",
              "forced_start", "forced_placeholders")
FORCED = ("forced_rows", "forced_start", "forced_placeholders")
NULLABLE = ("special_start", "special_end") + FORCED
STEPS = ("store_check", "r2b", "reconcile_check", "reconcile_stamp", "stamped_check", "verify_shards", "s3_readback")
RECEIPT = "finish_receipt.json"


class Refused(Exception):
    """The config is refused before anything runs."""


class Failed(Exception):
    """A step failed or a link between two steps does not hold."""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def path_of(value):
    p = Path(value)
    return p if p.is_absolute() else REPO / p


def load_config(path):
    path = Path(path)
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise Refused(f"{path}: {e}")
    if not isinstance(cfg, dict):
        raise Refused(f"{path}: not a JSON object")
    unknown = sorted(k for k in cfg if k not in KEYS and not k.startswith("_"))
    missing = [k for k in KEYS if k not in cfg]
    if unknown or missing:
        raise Refused(f"{path}: unknown keys {unknown}, missing keys {missing}")
    sh = cfg["shards"]
    if not isinstance(sh, dict):
        raise Refused("shards must be an object")
    unknown = sorted(k for k in sh if k not in SHARD_KEYS and not k.startswith("_"))
    missing = [k for k in SHARD_KEYS if k not in sh]
    if unknown or missing:
        raise Refused(f"shards: unknown keys {unknown}, missing keys {missing}")
    for k in SHARD_KEYS:
        v = sh[k]
        if v is None and k in NULLABLE:
            continue
        if k in ("vocab_size", "eos_id", "special_start", "special_end", "forced_rows", "forced_start"):
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                raise Refused(f"shards.{k} must be an integer >= 0, not {v!r}")
        elif not isinstance(v, str) or not v:
            raise Refused(f"shards.{k} must be a non-empty string, not {v!r}")
    if len({sh[k] is None for k in FORCED}) != 1:
        raise Refused("shards: forced_rows, forced_start and forced_placeholders are all null or all set")
    for k in KEYS:
        if k not in ("shards", "s3") and (not isinstance(cfg[k], str) or not cfg[k]):
            raise Refused(f"{k} must be a non-empty string")
    s3 = cfg["s3"]
    if s3 is not None and (not isinstance(s3, str) or not s3.startswith("s3://") or len(s3[5:].strip("/").split("/", 1)) != 2):
        raise Refused(f"s3 must be s3://<bucket>/<store prefix> or null, not {s3!r}")
    for k in ("store", "queue", "r2b_config", "run_of_record", "expect_pins", "pack_table", "verify_sample"):
        if not path_of(cfg[k]).exists():
            raise Refused(f"{k}: {cfg[k]} does not exist")
    for k in ("tokenizer",) + (("forced_placeholders",) if sh["forced_placeholders"] else ()):
        if not path_of(sh[k]).is_file():
            raise Refused(f"shards.{k}: {sh[k]} is not a file")
    try:
        r2b = json.loads(path_of(cfg["r2b_config"]).read_text(encoding="utf-8"))
    except ValueError as e:
        raise Refused(f"r2b_config: {e}")
    for k in ("store", "queue", "out"):
        if not isinstance(r2b.get(k), str):
            raise Refused(f"r2b_config has no {k}")
    for k in ("store", "queue"):
        if path_of(r2b[k]).resolve() != path_of(cfg[k]).resolve():
            raise Refused(f"r2b_config's {k} is {r2b[k]}, not this run's {cfg[k]}")
    if path_of(cfg["out"]).resolve() == path_of(r2b["out"]).resolve():
        raise Refused("out must not be R2b's out folder")
    return cfg, r2b


def queue_parts(queue):
    try:
        return vs.queue_parts(path_of(queue))
    except ValueError as e:
        raise Refused(str(e))


def sample_of(cfg, parts):
    """The sample file's {pack: part}, which must be the rule's choice for this queue."""
    try:
        sample = vs.read_sample(path_of(cfg["verify_sample"]))
        want = vs.choose(parts)
    except ValueError as e:
        raise Refused(f"verify_sample: {e}")
    if sample["parts"] != want:
        diff = sorted(k for k in set(want) | set(sample["parts"]) if want.get(k) != sample["parts"].get(k))
        raise Refused(f"verify_sample is not the rule's choice for this queue (packs {diff[:10]}): make it with "
                      "verify_sample.py plan from this queue")
    return sample["parts"]


def spec_argv(sh):
    argv = ["--tokenizer", sh["tokenizer"], "--tokenizer-sha256", sh["tokenizer_sha256"], "--vocab-size", str(sh["vocab_size"]),
            "--eos-id", str(sh["eos_id"])]
    if sh["special_start"] is not None:
        argv += ["--special-start", str(sh["special_start"])]
    if sh["special_end"] is not None:
        argv += ["--special-end", str(sh["special_end"])]
    if sh["forced_rows"] is not None:
        argv += ["--forced-rows", str(sh["forced_rows"]), "--forced-start", str(sh["forced_start"]),
                 "--forced-placeholders", sh["forced_placeholders"]]
    return argv


def commands(cfg, r2b, parts, sample):
    """{step: [command, ...]}: every command each step runs, from the repository root."""
    py, out, r2b_out = sys.executable, path_of(cfg["out"]), path_of(r2b["out"])
    dl, gs = str(r2b_out / "drop_list.csv"), str(r2b_out / "global_dedup_summary.json")
    inv = [py, "-I", SCRIPTS["part_invariants"], "--store", cfg["store"], "--queue", cfg["queue"],
           "--run-of-record", cfg["run_of_record"], "--expect-pins", cfg["expect_pins"]]
    rec = [py, "-I", SCRIPTS["reconcile"], "--parts", str(path_of(cfg["store"]) / "out"), "--drop-list", dl,
           "--global-summary", gs]
    store = path_of(cfg["store"]) / "out"
    verify = [[py, "-I", SCRIPTS["verify_shards"], "--out", str(store / p), "--final", str(store / p / vs.SAMPLE_DIR),
               *spec_argv(cfg["shards"]), "--pack-table", cfg["pack_table"]] for p in sample.values()]
    s3 = [[py, "-I", SCRIPTS["s3_readback"], "--store", cfg["store"], "--queue", cfg["queue"], "--s3", cfg["s3"],
           "--sync-stamped", "--out", str(out / "s3_readback" / "receipt.json")]] if cfg["s3"] else []
    return {"store_check": [inv + ["--out", str(out / "store_check")]],
            "r2b": [[py, "-I", SCRIPTS["r2b"], "--config", cfg["r2b_config"]]],
            "reconcile_check": [rec + ["--out", str(out / "reconcile_check" / "reconcile_check.json")]],
            "reconcile_stamp": [rec + ["--out", str(out / "reconcile_stamp" / "reconcile.json"), "--stamp"]],
            "stamped_check": [inv + ["--drop-list", dl, "--stamped", "--out", str(out / "stamped_check")]],
            "verify_shards": verify,
            "s3_readback": s3}


def read_json(path, step):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise Failed(f"{step}: its report {path} cannot be read: {e}")


def link(step, cond, what):
    if not cond:
        raise Failed(f"{step}: {what}")


def check_step(step, cfg, r2b, parts, state):
    """Read the step's reports, check the links to the steps before, and return what the receipt records."""
    out, r2b_out, n = path_of(cfg["out"]), path_of(r2b["out"]), len(parts)
    if step in ("store_check", "stamped_check"):
        rep = read_json(out / step / "part_invariants.json", step)
        link(step, rep.get("ok") is True, f"part_invariants.py is not ok: {rep.get('problems', [])[:5]}")
        link(step, rep["totals"]["parts"] == n, f"{rep['totals']['parts']} parts checked, the queue has {n}")
        got = {"report_sha256": sha256(out / step / "part_invariants.json"), "parts": rep["totals"]["parts"],
               "shards": rep["totals"]["shards"], "written_docs": rep["totals"]["written_docs"],
               "written_tokens": rep["totals"]["written_tokens"]}
        if step == "stamped_check":
            stamped = rep["run"].get("part_manifests_stamped_with_this_list")
            link(step, rep["run"].get("drop_list_check") == "post-stamp", "the check did not run after the stamp")
            link(step, stamped == n, f"{stamped} part manifests stamped with this drop list, the queue has {n} parts")
            link(step, rep["run"].get("drop_list_sha256", state["drop_list_sha256"]) == state["drop_list_sha256"],
                 "the check read another drop list")
            got["part_manifests_stamped_with_this_list"] = stamped
            link(step, got["written_docs"] == state["written_docs"] and got["written_tokens"] == state["written_tokens"],
                 "the written documents or tokens changed between the store check and now")
        else:
            state.update(written_docs=got["written_docs"], written_tokens=got["written_tokens"])
        return got
    if step == "r2b":
        s = read_json(r2b_out / "global_dedup_summary.json", step)
        link(step, s.get("status") == "complete", f"status is {s.get('status')}")
        link(step, all(s.get("invariants", {}).values()) and s.get("invariants"), f"invariants {s.get('invariants')}")
        mc = s["manifest_checked"]
        link(step, mc["queue_parts"] == n, f"R2b read a queue of {mc['queue_parts']} parts, this queue has {n}")
        link(step, mc["queue_sha256"] == sha256(path_of(cfg["queue"])), "R2b read another queue (queue_sha256)")
        dl_sha = sha256(r2b_out / "drop_list.csv")
        link(step, s["outputs"]["drop_list.csv"]["sha256"] == dl_sha, "drop_list.csv is not the one the summary records")
        state["drop_list_sha256"] = dl_sha
        return {"summary_sha256": sha256(r2b_out / "global_dedup_summary.json"), "drop_list_sha256": dl_sha,
                "drop_list_rows": s["outputs"]["drop_list.csv"]["rows"], "documents_in": s["documents_in"],
                "documents_dropped": s["documents_dropped"], "dropped_by_reason": s["dropped_by_reason"],
                "lanes": sorted(s["per_lane"]), "lanes_file": s.get("lanes_file"),
                "same_as_single_machine_path": s.get("same_as_single_machine_path"),
                "mixed_code_text_pairs_unresolved": s.get("mixed_code_text_pairs_unresolved"),
                "peak_rss_mb": s.get("peak_rss_mb"), "wall_seconds": s.get("wall_seconds")}
    if step in ("reconcile_check", "reconcile_stamp"):
        f = out / step / ("reconcile_check.json" if step == "reconcile_check" else "reconcile.json")
        rep = read_json(f, step)
        link(step, rep.get("ok") is True, f"the reconcile is not ok: {rep.get('problems', [])[:5]}")
        link(step, rep["drop_list_sha256"] == state["drop_list_sha256"], "the reconcile read another drop list")
        link(step, rep["counts"]["parts"] == n, f"{rep['counts']['parts']} part manifests, the queue has {n} parts")
        if step == "reconcile_stamp":
            link(step, rep.get("stamped") is True, "nothing was stamped")
        return {"report_sha256": sha256(f), "parts": rep["counts"]["parts"], "drop_list_rows": rep["counts"]["drop_list_rows"],
                "by_status": rep["counts"]["by_status"], "stamped": rep.get("stamped")}
    if step == "verify_shards":
        return {"sampled_parts": len(state["sample"])}
    if step == "s3_readback":
        f = out / step / "receipt.json"
        rep = read_json(f, step)
        counts = rep.get("counts") or {}
        link(step, rep.get("verified") is True, f"the read-back is not verified: {rep.get('problems', [])[:5]}")
        link(step, rep.get("s3") == cfg["s3"], f"the read-back read {rep.get('s3')}, not this run's {cfg['s3']}")
        link(step, rep.get("queue_sha256") == sha256(path_of(cfg["queue"])), "the read-back read another queue (queue_sha256)")
        link(step, rep.get("queue_parts") == n and counts.get("parts") == n,
             f"the read-back covers {counts.get('parts')} of {rep.get('queue_parts')} queued parts, the queue has {n}")
        link(step, counts.get("restamped") == n,
             f"{counts.get('restamped')} stamped part manifests read back with their stamped bytes, the queue has {n} parts")
        return {"report_sha256": sha256(f), "objects": counts.get("objects"), "bytes": counts.get("bytes"),
                "restamped": counts.get("restamped"), "synced": counts.get("synced")}
    raise AssertionError(step)


def write_receipt(out, receipt):
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f".{RECEIPT}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8", newline="\n")
    for attempt in range(20):  # Windows refuses the rename while another process (a virus scanner, an indexer) holds the
        try:                   # old receipt open for a moment; Linux never does
            os.replace(tmp, out / RECEIPT)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.25)


def run_command(cmd, log):
    """Run one command from the repository root, its stdout and stderr to the log; its exit code."""
    with open(log, "a", encoding="utf-8", newline="\n") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        rc = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT).returncode
        f.write(f"exit {rc}\n")
    return rc


def finish(config_path):
    cfg, r2b = load_config(config_path)
    parts = queue_parts(cfg["queue"])
    sample = sample_of(cfg, parts)
    out = path_of(cfg["out"])
    config_sha = sha256(config_path)
    old = out / RECEIPT
    if old.is_file():
        prev = json.loads(old.read_text(encoding="utf-8"))
        if prev.get("config_sha256") != config_sha:
            raise Refused(f"{old} is the receipt of another config ({prev.get('config_sha256')}); use another out folder")
    (out / "logs").mkdir(parents=True, exist_ok=True)
    cmds = commands(cfg, r2b, parts, sample)
    receipt = {"tool": "finish_data_a.py", "code_sha256": sha256(__file__), "config": cfg, "config_sha256": config_sha,
               "scripts_sha256": {k: sha256(REPO / v) for k, v in SCRIPTS.items()}, "queue_parts": len(parts),
               "verify_sample": {"rule": vs.RULE, "file_sha256": sha256(path_of(cfg["verify_sample"])), "parts": sample},
               "status": "running", "steps": {}, "failed_step": None, "reason": None}
    state = {"sample": sample}
    for step in STEPS:
        if step == "s3_readback" and not cfg["s3"]:
            receipt["steps"][step] = {"status": "skipped", "reason": "s3 is null: the S3 read-back did not run"}
            write_receipt(out, receipt)
            print(f"finish_data_a: {step} skipped (s3 is null)", flush=True)
            continue
        t0 = time.time()
        log = out / "logs" / f"{step}.log"
        log.write_text("", encoding="utf-8")
        (out / step).mkdir(exist_ok=True)
        missing = [p for p in sample.values() if not (path_of(cfg["store"]) / "out" / p / vs.SAMPLE_DIR).is_dir()] \
            if step == "verify_shards" else []
        codes = [] if missing else [run_command(c, log) for c in cmds[step]]
        entry = {"commands": cmds[step] if step != "verify_shards" else len(cmds[step]), "exit": codes,
                 "seconds": round(time.time() - t0, 1), "log": str(log)}
        if step == "verify_shards":
            entry["exit_by_part"] = dict(zip(sample.values(), codes))
        receipt["steps"][step] = entry
        try:
            if missing:
                raise Failed(f"{step}: sampled parts with no {vs.SAMPLE_DIR}/ in their upload (the keep stage did not "
                             f"run or its files were not uploaded): {missing[:10]}")
            bad = [(c, i) for i, c in enumerate(codes) if c != 0]
            if bad:
                what = (f"verify_shards.py found problems in {len(bad)} of {len(codes)} sampled parts: "
                        f"{[list(sample.values())[i] for _, i in bad][:10]}; tell the team channel"
                        if step == "verify_shards" else f"exit {bad[0][0]}")
                raise Failed(f"{step}: {what} (see {log})")
            entry["checked"] = check_step(step, cfg, r2b, parts, state)
            entry["status"] = "passed"
        except Failed as e:
            entry["status"] = "failed"
            receipt.update(status="failed", failed_step=step, reason=str(e))
            write_receipt(out, receipt)
            return receipt
        write_receipt(out, receipt)
        print(f"finish_data_a: {step} passed ({entry['seconds']} s)", flush=True)
    receipt["status"] = "complete"
    write_receipt(out, receipt)
    return receipt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--plan", action="store_true", help="check the config and print the commands; run and write nothing")
    a = ap.parse_args(argv)
    try:
        if a.plan:
            cfg, r2b = load_config(a.config)
            parts = queue_parts(cfg["queue"])
            for step, cmds in commands(cfg, r2b, parts, sample_of(cfg, parts)).items():
                print(f"== {step}")
                for c in cmds:
                    print("  " + " ".join(c))
                if not cmds:
                    print("  (does not run: s3 is null)")
            return 0
        r = finish(a.config)
    except Refused as e:
        print(f"finish_data_a: config refused: {e}", file=sys.stderr)
        return 2
    if r["status"] != "complete":
        print(f"finish_data_a: FAILED at {r['failed_step']}: {r['reason']}", file=sys.stderr)
        return 1
    print(f"finish_data_a: complete; drop list {r['steps']['r2b']['checked']['drop_list_sha256']}, "
          f"{r['steps']['r2b']['checked']['documents_dropped']} documents dropped, {r['queue_parts']} parts; "
          f"receipt {path_of(r['config']['out']) / RECEIPT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
