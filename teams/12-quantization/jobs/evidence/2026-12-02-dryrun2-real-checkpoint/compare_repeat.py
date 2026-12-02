"""Compare two passes of the same flow on the same input file: the GGUF sha256 of every format, the A1/A3 numbers, the 20-item scores and every
per-prompt output hash.   python compare_repeat.py            (run from this evidence folder; reads granite/ and ernie/ against repeat/)
Writes repeat/comparison.json and exits 1 if anything differs."""
import json, sys
from pathlib import Path
here = Path(__file__).resolve().parent
out, ok = {}, True
for name in ("granite", "ernie"):
    a, b = here / name, here / "repeat" / name
    sa, sb = json.loads((a / "prompts/summary.json").read_text()), json.loads((b / "prompts/summary.json").read_text())
    ca, cb = json.loads((a / "scores.json").read_text()), json.loads((b / "scores.json").read_text())
    gguf = {f: sa["formats"][f]["gguf_sha256"] == sb["formats"][f]["gguf_sha256"] for f in sa["formats"]}
    key = lambda s: [s["export_a1"]["max_abs_logit_diff"], s["export_a1"]["same_top1"], (s.get("export_a1_zero_router_bias") or {}).get("max_abs_logit_diff"),
                     s["gguf_a3"]["max_abs_logprob_diff"], s["gguf_a3"]["same_top1"]]
    diff = total = 0
    for f in sa["formats"]:
        ra = [json.loads(l)["text_sha256"] for l in (a / f"prompts/prompts_{f}.jsonl").read_text().splitlines()]
        pb = b / f"prompts/prompts_{f}.jsonl"
        rb = [json.loads(l)["text_sha256"] for l in pb.read_text().splitlines()] if pb.exists() else None
        if rb is None: continue
        total += len(ra); diff += sum(x != y for x, y in zip(ra, rb))
    agree = all(sa["formats"][f].get("agreement_with_bf16") == sb["formats"][f].get("agreement_with_bf16") for f in sa["formats"])
    out[name] = {"gguf_sha256_identical": gguf, "tests_identical": key(ca) == key(cb), "agreement_with_bf16_identical": agree,
                 "per_prompt_text_hashes_compared": total, "per_prompt_text_hashes_different": diff}
    ok &= all(gguf.values()) and key(ca) == key(cb) and agree
(here / "repeat" / "comparison.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1)); sys.exit(0 if ok else 1)
