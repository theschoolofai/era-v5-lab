"""Evaluate one Part A arm (or the base model): Team 10's `sft/bench/evaluate.py` in its own processes for test
(bpb, forget), format (greedy generation subset) and dev (bpb), then, in this process, the per-row NLL and the
`<|im_end|>` closure probe (prereg 5.4).

    python eval_arm.py --model W/sft/A2/model --prep W/prep --out-dir W/eval/A2 --device cuda [--neutralise]
    python eval_arm.py ... --limit 8 --skip-forget       (CPU dry run)

Closure probe (teacher forced, no generation): mean log p(<|im_end|>) at supervised turn ends (where the target is
<|im_end|>) and at mid-reply positions (supervised targets that are not <|im_end|>). Per-row NLL (nats) and target bytes
go to rows_nll.json for the paired bootstrap; both are numbers keyed by row id, never text.
Hot path: rows are grouped by a token budget (rows x longest <= budget) and each group is one forward; the LM head runs
only at target positions, in chunks. `row_stats(..., budget=0)` is the row-at-a-time oracle kept for the tests.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reh_common as C  # noqa: E402  (not "common": that name is Team 7's package)

EVAL_PY = C.TEAM / "sft" / "bench" / "evaluate.py"
HEAD_CHUNK = 2048


def neutral_copy(model_dir: Path, dest: Path) -> Path:
    """Hard links of every file plus a generation_config.json with repetition_penalty 1 and no n-gram ban (B7)."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for f in model_dir.iterdir():
        if f.is_file() and f.name != "generation_config.json":
            os.link(f, dest / f.name)
    gc_path = model_dir / "generation_config.json"
    gc = json.loads(gc_path.read_text()) if gc_path.exists() else {}
    for k in ("repetition_penalty", "no_repeat_ngram_size", "top_p", "top_k", "temperature"):
        gc.pop(k, None)
    gc["do_sample"] = False
    (dest / "generation_config.json").write_text(json.dumps(gc, indent=1))
    return dest


def token_batches(lengths: list[int], budget: int) -> list[list[int]]:
    """Group row indices sorted by length so that rows x longest <= budget (budget 0: one row per group)."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    out, cur = [], []
    for i in order:
        if cur and (budget <= 0 or (len(cur) + 1) * lengths[i] > budget):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def row_stats(model, rows: list[dict], device: str, im_end_id: int, budget: int = 8192) -> dict:
    """Per-row target NLL (float64 sums), and log p(im_end) at turn ends and at mid-reply targets."""
    import torch  # noqa: PLC0415

    bench = C.load_module("g10_bench_train", C.TEAM / "sft" / "bench" / "train.py")
    n = len(rows)
    nll = torch.zeros(n, dtype=torch.float64, device=device)
    cnt = torch.zeros(n, dtype=torch.long, device=device)
    end_sum = torch.zeros((), dtype=torch.float64, device=device)
    mid_sum = torch.zeros((), dtype=torch.float64, device=device)
    end_n = torch.zeros((), dtype=torch.long, device=device)
    mid_n = torch.zeros((), dtype=torch.long, device=device)
    with torch.no_grad():
        for idx in token_batches([len(r["input_ids"]) for r in rows], budget):
            b = bench.collate([{"input_ids": rows[i]["input_ids"], "loss_mask": rows[i]["loss_mask"]} for i in idx], 0)
            ids, attn, labels = b.input_ids.to(device), b.attention_mask.to(device), b.labels.to(device)
            out = model.model(input_ids=ids, attention_mask=None if len(idx) == 1 else attn)
            hidden = out.last_hidden_state[:, :-1, :]
            sel = labels != bench.IGNORE
            where = sel.nonzero()[:, 0]
            tgt = labels[sel]
            hs = hidden[sel]
            rowmap = torch.tensor(idx, device=device)[where]
            for c0 in range(0, hs.shape[0], HEAD_CHUNK):
                lp = torch.log_softmax(model.lm_head(hs[c0:c0 + HEAD_CHUNK]).float(), dim=-1)
                t = tgt[c0:c0 + HEAD_CHUNK]
                tok_nll = -lp.gather(-1, t[:, None])[:, 0].double()
                nll.index_add_(0, rowmap[c0:c0 + HEAD_CHUNK], tok_nll)
                cnt.index_add_(0, rowmap[c0:c0 + HEAD_CHUNK], torch.ones_like(t))
                lpe = lp[:, im_end_id].double()
                is_end = t == im_end_id
                end_sum += lpe[is_end].sum()
                mid_sum += lpe[~is_end].sum()
                end_n += is_end.sum()
                mid_n += (~is_end).sum()
    nll_l, cnt_l = nll.cpu().tolist(), cnt.cpu().tolist()  # one host read per tensor
    en, mn = int(end_n), int(mid_n)
    return {"rows": n, "row_nll": nll_l, "row_targets": cnt_l, "nll_sum": float(sum(nll_l)),
            "closure": {"turn_end_positions": en, "mid_reply_positions": mn,
                        "mean_logp_im_end_at_turn_end": float(end_sum) / en if en else None,
                        "mean_logp_im_end_mid_reply": float(mid_sum) / mn if mn else None}}


def limited(path: Path, limit: int | None, tmp: Path) -> Path:
    if not limit:
        return path
    tmp.mkdir(parents=True, exist_ok=True)
    rows = path.read_text(encoding="utf-8").splitlines()[:limit]
    p = tmp / path.name
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--prep", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--private-dir", type=Path, help="generations go here (default out-dir/../_private)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--neutralise", action="store_true", help="G0-4 flagged the decoding config (defect B7)")
    ap.add_argument("--limit", type=int, help="dry run: first N rows of each split file")
    ap.add_argument("--skip-forget", action="store_true")
    ap.add_argument("--skip", default="", help="comma list of parts to skip: test,format,dev,probe")
    ap.add_argument("--probe-budget", type=int, default=8192)
    a = ap.parse_args(argv)
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    priv = a.private_dir or (out.parent / "_private")
    priv.mkdir(parents=True, exist_ok=True)
    skip = set(filter(None, a.skip.split(",")))
    model = a.model
    if a.neutralise:
        model = neutral_copy(a.model, out / "_model_eval")
    tmp = out / "_split"
    test = limited(a.prep / "sft_test.tok.jsonl", a.limit, tmp)
    gen = limited(a.prep / "sft_test_gen.tok.jsonl", a.limit, tmp)
    dev = limited(a.prep / "sft_dev.tok.jsonl", a.limit, tmp)
    log = out / "eval.log"
    base = [C.PY, str(EVAL_PY), "--model", str(model), "--tokenizer", str(model / "tokenizer.json"), "--device", a.device]
    rec = {"model": str(a.model.name), "neutralised": a.neutralise, "limit": a.limit, "calls": {}}
    if "test" not in skip:
        rec["calls"]["test"] = C.run(base + ["--split-file", str(test), "--metrics", "bpb" if a.skip_forget else "bpb,forget",
                                             "--out", str(out / "eval_test.json")], log)
    if "format" not in skip:
        rec["calls"]["format"] = C.run(base + ["--split-file", str(gen), "--metrics", "format", "--gen-limit",
                                               str(C.GEN_LIMIT), "--gen-batch", "32", "--max-total-tokens",
                                               str(C.GEN_TOTAL), "--generations-out", str(priv / f"{out.name}_gens.jsonl"),
                                               "--out", str(out / "eval_format.json")], log)
    if "dev" not in skip:
        rec["calls"]["dev"] = C.run(base + ["--split-file", str(dev), "--metrics", "bpb", "--out",
                                            str(out / "eval_dev.json")], log)
    if "probe" not in skip:
        import torch  # noqa: PLC0415
        ev = C.load_module("g10_bench_evaluate_reh", EVAL_PY)
        retok = ev.retok
        if a.device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        m = ev.load_model(str(model), None, a.device)
        rows = ev.load_eval_rows(test)
        t0 = time.perf_counter()
        st = row_stats(m, rows, a.device, retok.IM_END_ID, a.probe_budget)
        if a.device.startswith("cuda"):
            torch.cuda.synchronize()
        secs = time.perf_counter() - t0
        tb = [retok.target_bytes_of(r["surrogate_text"]) for r in rows]
        C.write_json(out / "rows_nll.json", {"ids": [r["id"] for r in rows], "nll": st["row_nll"],
                                             "targets": st["row_targets"], "target_bytes": tb,
                                             "split_file_sha256": C.sha256_file(test)})
        C.write_json(out / "probe.json", {"closure": st["closure"], "nll_sum": st["nll_sum"], "rows": st["rows"],
                                          "bpb": st["nll_sum"] / math.log(2) / sum(tb), "seconds": round(secs, 2),
                                          "budget": a.probe_budget, "im_end_id": retok.IM_END_ID,
                                          "split_file_sha256": C.sha256_file(test)})
    if a.neutralise:
        shutil.rmtree(out / "_model_eval", ignore_errors=True)
    C.write_json(out / "eval_run.json", rec)
    print(json.dumps({"eval": out.name, "done": True}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
