# D4: a mix carried by a mix file over unchanged shards, applied at read time (30 Nov 2026)

Evidence for `mix/make_mix.py` and `mix/mix_loader.py` (design: `mix/mix_design.md`). Two mixes with different lane
weights over the same shards, the loader applying each at read time, and the shards unchanged. IDs, counts and hashes
only, never text. **The weights are illustrative, not a proposal** (choosing them is D6).

## Input

The 38 train and 38 validation shards of the `smoke-corpus-v1-split-all` run (local, not in the repository): sample
v0's 38 packs, about 100 docs per part, 3,824,661 train tokens; the run of the B4 leak-check evidence
(`2026-11-29-b4-leak-check/`), whose `leak_summary.json` (sha256 `89fcab01…`) is given to `make_mix.py`. Tokenizer:
G3's frozen p1536 (`e6b93a93…`); `dataset_version` `corpus-v1`. A small input for checking the method, not for rates.

## Commands (from the repository root)

```bash
R=out/pipeline/smoke-corpus-v1-split-all/shards; E=teams/01-data-a/jobs/logs/2026-11-30-d4-mix
L=teams/01-data-a/jobs/logs/2026-11-29-b4-leak-check/leak_summary.json
(cd $R && sha256sum *) > <scratch>/before.sha256
for m in a b; do
  python -I teams/01-data-a/mix/make_mix.py --spec $E/spec_$m.json --shards $R --leak-summary $L --out $E/mix_$m.json --print > $E/make_mix_$m.txt
  python -I teams/01-data-a/mix/mix_loader.py --mix $E/mix_$m.json --summary 1464 --batch-rows 64 > $E/summary_$m.json
done
python -I teams/01-data-a/mix/make_mix.py --spec $E/spec_a_4m.json --shards $R --out <scratch>/no.json   # refused, exit 2
python -I - $E $R > $E/loader_check.json <<'EOF'
import json, sys
sys.path[:0] = ["teams/01-data-a/mix", "teams/07-infrastructure/ckpt"]
import mix_loader as ml, loader_contract
E, shards = sys.argv[1], sys.argv[2]
out = {}
for m in "ab":
    path = f"{E}/mix_{m}.json"
    full = ml.MixLoader(path, [shards], verify="full")  # every listed shard against its manifest, every train .bin's sha256
    factory = lambda r, w, path=path: ml.MixLoader(path, [shards], r, w, batch_rows=64)
    x = factory(0, 1).next()
    out[m] = {"manifest": full.manifest, "verify_full": "passed", "batch_shape": list(x.shape), "dtype": str(x.dtype),
              "loader_contract_problems": loader_contract.check(factory)}
a = ml.MixLoader(f"{E}/mix_a.json", [shards], batch_rows=64)
a.next()
try:
    ml.MixLoader(f"{E}/mix_b.json", [shards], batch_rows=64).load_state_dict(a.state_dict())
    out["resume_a_state_on_b"] = "accepted"
except ValueError as e:
    out["resume_a_state_on_b"] = f"refused: {e}"
out["state_after_one_batch"] = a.state_dict()
print(json.dumps(out, indent=1))
EOF
(cd $R && sha256sum *) > <scratch>/after.sha256 && cmp <scratch>/before.sha256 <scratch>/after.sha256
```

Commit `7849548f` (`make_mix.py` sha256 `ceae4761…`, in each mix's `created_by`). AMD Ryzen 7 6800H, Python 3.12.15,
NumPy 2.5.2, PyTorch 2.14.1.

## Results

| Check | Result |
|---|---|
| The two mixes | 1,464 rows of 2,048 tokens each (budget 3,000,000 tokens), seed 20261201, `max_epochs` 4. Mix A: code 0.20, code-adjacent 0.05, english 0.40, indic 0.08, math 0.12, science 0.15. Mix B: code 0.30, english 0.25, science 0.20, the rest as A. Every lane got its weight × 1,464 rows to within one row (Indic: 117 rows for 117.12, in both) |
| Repeats per source | per pack its rows, windows and epochs in `make_mix_{a,b}.txt`; at most 3.57 epochs in A (the four English packs), 2.23 in B. Packs of one lane are read the same number of times (code in B: 1.28 to 1.30) |
| Above `max_epochs` | `spec_a_4m.json` (A's weights, 4,000,000 tokens) is refused, nothing written: the four English packs would need 4.71 to 4.74 epochs; the message gives each pack's unique tokens short (en-dclm 32,256): `make_mix_a_4m_refused.txt` |
| Validation shards | all 38 listed in each mix (2,974,658 tokens), none in a train batch. Each mix's two shard-list hashes are the leak check's (`train` `e38ac6e3…`, `validation` `755d252a…`), and the leak summary covers every shard: `leak_check.passed` true in both |
| Read time, over all 1,464 rows (`summary_{a,b}.json`) | every pack got exactly its planned rows; no window was read more than the ceiling of its pack's epochs; in every 64-row batch each lane was within 1.4 rows of 64 × its share (A: at most 1.38, English; B: 1.19, code) |
| The loader (`loader_check.json`) | `verify="full"` passed for both (every listed shard is its manifest's, every train `.bin` its sha256); a batch is (64, 2,049) int64; G7's `loader_contract.check` returns no problem for either mix (resume, skip, `manifest` refusal, world size 2 → 1); a's state loaded on mix B is refused (another `manifest`) |
| No rewrite | the 458 files of the shard folder are byte-identical before and after both mixes and all reads (one `sha256sum` listing, `3cd571b1…` both times); only the two mix files differ (`3edd4537…`, `b4d6374e…`) |

## Files

- `spec_a.json`, `spec_b.json`, `spec_a_4m.json`: the specs
- `mix_a.json`, `mix_b.json`: the mix files (mix-v1); their sha256 is the loader's `manifest`
- `make_mix_a.txt`, `make_mix_b.txt`: the resolved tables; `make_mix_a_4m_refused.txt`: the refusal
- `summary_a.json`, `summary_b.json`: planned against realized over all rows, 64-row batches
- `loader_check.json`: the loader checks and the contract result

## Not in this run

- Corpus-v1: its shards are not written yet. A mix for it is the same two commands on its shard folder and its
  `leak_summary.json`, with the weights D6 finds.
- G6's fast loader: this is `MixLoader`, the plain one (`mix_design.md`, "Who reads what").
