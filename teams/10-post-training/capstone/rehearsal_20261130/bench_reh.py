"""Matched timings for the rehearsal's evaluation, canary regrowth counter, and router probe."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path


def timed(torch, work, device):
    work()  # warm-up excluded
    result, samples = None, []
    for _ in range(2):
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = work()
        if device == "cuda":
            torch.cuda.synchronize()
        samples.append({"seconds": time.perf_counter() - start,
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None})
    return result, samples


def eval_probe(torch, work, device, limit):
    import eval_arm

    evaluator = eval_arm.C.load_module("g10_bench_evaluate_reh", eval_arm.EVAL_PY)
    model = evaluator.load_model(str(work / "src" / "model"), None, device)
    split = work / "prep" / "sft_test.tok.jsonl"
    rows = evaluator.load_eval_rows(split)[:limit]
    im_end = evaluator.retok.IM_END_ID
    before, t0 = timed(torch, lambda: eval_arm.row_stats(model, rows, device, im_end, budget=0), device)
    after, t1 = timed(torch, lambda: eval_arm.row_stats(model, rows, device, im_end, budget=8192), device)
    rel = max(abs(a - b) / max(abs(a), 1e-12) for a, b in zip(before["row_nll"], after["row_nll"], strict=True))
    same_targets = before["row_targets"] == after["row_targets"]
    return {"before": t0, "after": t1, "rows": len(rows), "targets": sum(after["row_targets"]),
            "max_relative_row_nll_error": rel, "target_counts_equal": same_targets, "tolerance": 1e-4,
            "nll_before": before["nll_sum"], "nll_after": after["nll_sum"], "pass": same_targets and rel <= 1e-4}


def router_probe(torch, root, work, device):
    import moe_chain

    sys.path.insert(0, str(moe_chain.C.TEAM / "rl-loop"))
    import team5_adapter

    bundle = team5_adapter.build(str(work / "partc" / "adapter.yaml"), device=device).require_bundle()
    model = bundle.model
    weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    inputs = json.loads((root / "private" / "inputs.json").read_text())
    heldout = moe_chain.C.read_jsonl(Path(inputs["sft_eval"]))
    rows = [{"input_ids": row["input_ids"][:512], "loss_mask": row["loss_mask"][:512]}
            for row in sorted(heldout, key=lambda row: row["id"])[:8]]
    before, t0 = timed(torch, lambda: moe_chain.wrong_reader_cases(model, weights, rows, device, 0), device)
    after, t1 = timed(torch, lambda: moe_chain.wrong_reader_cases(model, weights, rows, device, 2048), device)
    return {"before": t0, "after": t1, "rows": len(rows), "positions": after["probe_positions"],
            "controls_before": before, "controls_after": after, "pass": before == after}


def canary_counter(torch, work, device):
    import canary

    source = work / "keep_canary" / "dt"
    masks, digests = canary.load_masks(source)
    regrown = work / "rl" / "B4" / "trainable_fp32.pt"
    weights = canary.load_weights(regrown if regrown.is_file() else source / "model.safetensors", list(masks), device)
    before, t0 = timed(torch, lambda: canary.count_loop(masks, weights), device)
    after, t1 = timed(torch, lambda: canary.count(masks, weights)["deleted_nonzero"], device)
    return {"before": t0, "after": t1, "count_before": before, "count_after": after,
            "tensors": len(masks), "mask_sha256": digests["sha256"], "pass": before == after}


def capture_generations(work, finished):
    """Capture only shingle fingerprints while raw generations are still on the VM."""
    captures = {}
    sources = ([work / "partc" / "sft" / arm / "generations.jsonl" for arm in ("full", "lora", "dt")]
               if finished else sorted((work / "_private" / "gens").glob("*_gens.jsonl")))
    while True:
        for path in sources:
            try:
                data = path.read_bytes()
                records = [json.loads(line) for line in data.splitlines() if line.strip()]
                if not records or not data.endswith(b"\n"):
                    continue
            except (FileNotFoundError, ValueError):
                continue
            if (old := captures.get(path)) and old[0] == len(records):
                continue
            fingerprints = set()
            for record in records:
                for key in ("text", "content", "generation", "completion", "prompt"):
                    words = record[key].split() if isinstance(record.get(key), str) else []
                    for i in range(len(words) - 7):
                        fingerprints.add(hashlib.sha256(" ".join(words[i:i + 8]).encode()).hexdigest())
            captures[path] = (len(records), fingerprints)
        if not finished or finished.exists():
            break
        time.sleep(0.5)
    n = "partc" if finished else "eval"
    as_json = {str(p.relative_to(work)): {"records": count, "sha256": sorted(hashes)}
               for p, (count, hashes) in sorted(captures.items())}
    total_records = sum(v["records"] for v in as_json.values())
    tmp = work / f"generation_signatures_{n}.tmp"
    tmp.write_text(json.dumps(as_json, sort_keys=True) + "\n")
    tmp.replace(work / f"generation_signatures_{n}.json")
    print(json.dumps({"generation_signatures": n, "files": len(as_json), "records": total_records}))
    return 0 if as_json and total_records > 0 else 1


def verify_cleanup(work):
    weights = {".safetensors", ".pt", ".bin", ".npz"}
    leftovers = [path for path in work.rglob("*") if path.is_file() and path.suffix in weights]
    for path in leftovers:
        os.chmod(path.parent, 0o700)
        os.chmod(path, 0o600)
        path.unlink()
    private_gens = work / "_private"
    if private_gens.is_dir():
        shutil.rmtree(private_gens)
    gen_files = [path for path in work.rglob("*") if path.is_file() and (path.name == "generations.jsonl" or path.name.endswith("_gens.jsonl"))]
    for path in gen_files:
        os.chmod(path.parent, 0o700)
        os.chmod(path, 0o600)
        path.unlink()
    remaining = sum(path.is_file() and path.suffix in weights for path in work.rglob("*"))
    remaining_gens = sum(path.is_file() and (path.name == "generations.jsonl" or path.name.endswith("_gens.jsonl")) for path in work.rglob("*"))
    result = {"additional_weight_files_removed": len(leftovers), "weight_files_remaining": remaining,
              "private_generation_directory_exists": private_gens.exists(),
              "generation_files_removed": len(gen_files), "generation_files_remaining": remaining_gens}
    (work / "s8_cleanup.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    return 0 if remaining == 0 and not private_gens.exists() and remaining_gens == 0 else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--part", required=True, choices=("eval", "canary", "moe", "signatures", "cleanup"))
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--profile", default="qwen3", choices=("qwen3", "smollm2"))
    parser.add_argument("--rows", type=int, default=None, help="Optional CPU smoke row limit for the eval probe")
    parser.add_argument("--finished", type=Path, help="While watching for Part C files, stop when this marker appears")
    args = parser.parse_args()
    os.environ["G10_SURROGATE_PROFILE"] = args.profile
    root = args.root
    work = root / "work"
    if args.part == "signatures":
        return capture_generations(work, args.finished)
    if args.part == "cleanup":
        return verify_cleanup(work)
    here = Path(__file__).resolve().parent
    harness_dir = root / "lab/teams/10-post-training/capstone/rehearsal_20261130"
    sys.path.insert(0, str(harness_dir if harness_dir.is_dir() else here))
    import torch

    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if args.part == "eval":
        result = eval_probe(torch, work, args.device, args.rows)
    elif args.part == "canary":
        result = canary_counter(torch, work, args.device)
    else:
        result = router_probe(torch, root, work, args.device)
    result.update(device=args.device, dtype="float32", torch=torch.__version__,
                  hardware=torch.cuda.get_device_name() if args.device == "cuda" else os.uname().machine)
    (work / f"timing_{args.part}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
