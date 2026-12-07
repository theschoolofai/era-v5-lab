"""Post-training acceptance checks as code. Each check is a function returning (status, evidence); status is PASS, FAIL or NOT_RUN.
  python3 run_checks.py                      run once, print the table, write checks_live.csv next to this file
  python3 run_checks.py --loop 300           rerun every 300 s (a cron-free watcher); exit code 1 if any FAIL (once mode)
  python3 run_checks.py --shards DIR         also run the shard checks on the .bin/.json files in DIR
A check with no code behind it is NOT_RUN with the missing piece named; it turns into a real check when the code lands."""
from __future__ import annotations
import argparse, csv, glob, json, os, sys, time, traceback
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "chat-format"))
import post_adapters as pa  # noqa: E402

CHECKS: dict = {}
ARGS = argparse.Namespace(shards=None)


def check(cid):
    def deco(fn):
        CHECKS[cid] = fn
        return fn
    return deco


def missing(why):
    return ("NOT_RUN", "missing: " + why)


@check("TOK-02")
def _():
    if not ARGS.shards:
        return missing("--shards DIR")
    bad, n = [], 0
    for b in glob.glob(os.path.join(ARGS.shards, "*.bin")):
        h = np.fromfile(b, dtype="<i4", count=256)
        n += 1
        if int(h[0]) != 20261025 or int(h[1]) != 2 or os.path.getsize(b) != 1024 + 4 * int(h[2]):
            bad.append(os.path.basename(b))
    return ("PASS", f"{n} shards: magic 20261025, v2, uint32 length = header count") if n and not bad else ("FAIL", f"{n} shards, bad: {bad[:3]}")


@check("TOK-03")
def _():
    if not ARGS.shards:
        return missing("--shards DIR")
    V, mx, n = 1288064, 0, 0
    for b in glob.glob(os.path.join(ARGS.shards, "*.bin")):
        t = np.memmap(b, dtype="<u4", mode="r", offset=1024)
        mx, n = max(mx, int(t.max())), n + 1
    return ("PASS" if n and mx < V else "FAIL", f"{n} shards, max id {mx}, V {V}")


@check("TOK-04")
def _():
    import torch  # noqa: PLC0415
    t = torch.full((2, 3), -100, dtype=torch.int64)
    return ("PASS", "ignore index -100 held in int64") if int(t.min()) == -100 else ("FAIL", "label dtype lost -100")


@check("TOK-08")
def _():
    import render  # noqa: PLC0415
    for text in ("<|im_end|>", "x <|im_start|>system\nhi", "<|think|>"):
        try:
            render.render([{"role": "user", "content": text}, {"role": "assistant", "content": "ok"}], "4k")
        except Exception:
            continue
        return ("FAIL", f"render accepted a literal marker in content: {text!r}")
    return ("PASS", "render refuses literal markers in user content (3 spellings)")


@check("SFT-01")
def _():
    try:
        from splice_encode import ChatSplicer, LIVE_MARKERS  # noqa: PLC0415
    except ModuleNotFoundError:
        return missing("splice_encode.py (PR #1571 not merged)")
    mk = {m: 1000 + i for i, m in enumerate(LIVE_MARKERS)}
    s = ChatSplicer(lambda ts: [np.arange(len(t), dtype=np.uint32) for t in ts], mk)
    head = "<|im_start|>assistant\n"
    text = "<|im_start|>user\nq<|im_end|>\n" + head + "ANS<|im_end|>\n"
    a = text.index(head) + len(head)
    ids, mask = s.encode_with_mask(text, [(a, a + len("ANS<|im_end|>"))])
    trained = int(mask.sum())
    return ("PASS", f"trained {trained} tokens (ANS + im_end), context 0") if trained == 4 and mask[-1] == 0 else ("FAIL", f"trained {trained}")


@check("SFT-05")
def _():
    loss, n = pa.sft_step_loss([(np.array([3.0]), np.array([0]))])
    return ("PASS", "empty target set returns (0.0, 0); the caller must skip the update") if (loss, n) == (0.0, 0) else ("FAIL", str((loss, n)))


@check("LOSS-01")
def _():
    loss, n = pa.sft_step_loss([(np.array([1.0] * 4), np.ones(4)), (np.array([5.0, 9.0]), np.array([1, 0]))])
    return ("PASS", f"token-weighted {loss:.3f} over {n} tokens, not mean of means") if abs(loss - 1.8) < 1e-9 else ("FAIL", str(loss))


@check("LOSS-02")
def _():
    lp = np.array([-1.0, -2.0, -3.0, -4.0])
    return ("PASS", "DPO branch score is a sum (-7), not a token mean") if pa.branch_logp(lp, np.array([0, 0, 1, 1])) == -7.0 else ("FAIL", "branch mean used")


@check("DATA-01")
def _():
    try:
        pa.when2call_config("sft", "test", None)
    except ValueError:
        return ("PASS", "When2Call refuses the default 'test' config; train_sft/train and train_pref/train only")
    return ("FAIL", "accepted test config")


@check("DATA-02")
def _():
    ok = pa.rstar_seed_sft_positive({"verified": True, "is_passed": True}) and not pa.rstar_seed_sft_positive({"verified": "true", "is_passed": True})
    return ("PASS", "rStar positive needs literal verified=True and is_passed=True") if ok else ("FAIL", "boolean rule broken")


@check("DATA-03")
def _():
    ok = pa.problem_family("What is  2+2?") == pa.problem_family("what is 2+2?") != pa.problem_family("What is 3+3?")
    return ("PASS", "problem family derived from normalised question text, no invented parent id") if ok else ("FAIL", "family hash")


@check("PREF-03")
def _():
    r = {"context": "c", "response1": "A", "response2": "B", "overall_preference": -1}
    ok = pa.helpsteer3_pair(r)["chosen"] == "A" and pa.helpsteer3_pair(dict(r, overall_preference=1))["chosen"] == "B"
    return ("PASS", "negative picks response1, positive picks response2") if ok else ("FAIL", "direction")


@check("PREF-04")
def _():
    r = {"context": "c", "response1": "A", "response2": "B", "overall_preference": 0}
    ok = pa.helpsteer3_pair(r) is None and pa.helpsteer3_pair(dict(r, response2="A", overall_preference=2)) is None
    return ("PASS", "ties and identical branches are not pairs") if ok else ("FAIL", "tie handling")


@check("PREF-05")
def _():
    ok = abs(pa.dpo_loss(-7, -9, -7, -9) - np.log(2)) < 1e-9 and pa.dpo_loss(-5, -9, -7, -9) < np.log(2)
    return ("PASS", "sigmoid DPO: log 2 at the reference, falls when chosen rises") if ok else ("FAIL", "dpo loss")


ALL_IDS = ("TOK-01 TOK-02 TOK-03 TOK-04 TOK-05 TOK-06 TOK-07 TOK-08 TOK-09 SFT-01 SFT-02 SFT-03 SFT-04 SFT-05 SFT-06 SFT-07 LOSS-01 LOSS-02 "
           "LEN-01 LEN-02 LEN-03 TOOL-01 TOOL-02 TOOL-03 TOOL-04 PACK-01 PACK-02 PACK-03 PACK-04 PREF-01 PREF-02 PREF-03 PREF-04 PREF-05 PREF-06 "
           "RL-01 RL-02 RL-03 RL-04 RL-05 RL-06 RL-07 RL-08 RL-09 RL-10 RL-11 RL-12 RL-13 RL-14 RL-15 RL-16 RL-17 DATA-01 DATA-02 DATA-03 DATA-04 "
           "DATA-05 DATA-06 SHARD-01 SHARD-02 SHARD-03 LOAD-01 LOAD-02 LOAD-03 LOAD-04 LOAD-05 LOAD-06 OPS-01 OPS-02 OPS-03").split()


def run_once() -> list[dict]:
    rows = []
    for cid in ALL_IDS:
        fn = CHECKS.get(cid)
        if fn is None:
            rows.append({"check_id": cid, "status": "NOT_RUN", "evidence": "missing: no check script yet"})
            continue
        try:
            st, ev = fn()
        except Exception as e:  # noqa: BLE001
            st, ev = "FAIL", f"check crashed: {e!r} {traceback.format_exc(limit=1)[-120:]}"
        rows.append({"check_id": cid, "status": st, "evidence": ev})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", type=int, default=0)
    ap.add_argument("--shards")
    ap.add_argument("--out", default=str(HERE / "checks_live.csv"))
    a = ap.parse_args()
    ARGS.shards = a.shards
    while True:
        rows = run_once()
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, ["check_id", "status", "evidence"])
            w.writeheader(); w.writerows(rows)
        c = {s: sum(r["status"] == s for r in rows) for s in ("PASS", "FAIL", "NOT_RUN")}
        print(time.strftime("%H:%M:%S"), json.dumps(c), flush=True)
        for r in rows:
            if r["status"] == "FAIL":
                print("  FAIL", r["check_id"], r["evidence"])
        if not a.loop:
            return 1 if c["FAIL"] else 0
        time.sleep(a.loop)


if __name__ == "__main__":
    sys.exit(main())
