# Patch: make a decontamination report say what its set could not have found

Team 09, `tanmays369`, 29 Nov 2026. For the owners of `teams/10-post-training/sft/decontam_report.py` and
`teams/01-data-a/spec_v1/run_f2.py`.

Companion to [`f2_leak_mechanisms.md`](f2_leak_mechanisms.md), which argues the point. This file is the change.

---

## The problem, in one line

A decontamination report prints `flagged 0` for two situations that are not the same: **the documents are clean**
and **the set has no benchmark to check them against**. A reader cannot tell which.

Measured cost of that ambiguity: on 400 real math rows, v2 flags **1.25 %** and v3 flags **7.75 %**, with 26
documents only v3 finds and several at **0.62 coverage** (`g10_sft_v3_delta.md` §1). Nothing in a v2 report would
have hinted that MATH was unlooked-at.

## Two categories, not one list

This matters, and getting it wrong would make the patch worse than useless. Benchmarks missing from a set fall into
two groups that mean opposite things:

| Category | Meaning | What a reader should do |
|---|---|---|
| **Hole** — `status = "active"` in `benchmarks.toml`, absent from the set | The set is supposed to cover it and does not. **This is the failure.** | Treat every zero on that benchmark as unverified |
| **By rule** — `status = "skip"` or `"planned"` | Deliberately not in any set, with a recorded reason (DMCA, private, synthetic, needs a reader) | Nothing. The reason is in the registry |

Verified against the shipped sets on 29 Nov:

| Set | `active` in registry | In the set | **Hole** | By rule |
|---|---:|---:|---:|---:|
| v2 (`2826a3b8…`) | 32 | 20 | **12** | 12 |
| v3 (`3f14c40a…`) | 32 | 32 | **0** | 12 |

v2's hole is exactly the twelve: `arc_challenge, arc_easy, bbh, belebele, humaneval, humanevalplus, math, mbpp,
mbppplus, mmlu_pro, musr, truthfulqa`. **v3's hole is zero.** The twelve "by rule" are the same for both, so v3 is
not hiding them — they are decisions, recorded.

So the report should print the **hole**, and may summarise the rest in one clause. A flat list of 16 would be
alarming and wrong; a list of 12 is the true statement.

## The change: one helper, one line

The record already carries which set was used (`fingerprints`, `set_sha256`). The set's own `MANIFEST.json` carries
`benchmarks`. `benchmarks.toml` carries the status of each. No new input is needed.

### `sft/decontam_report.py` — helper

```python
def coverage_gap(set_name):
    """(hole, by_rule) for a shipped set.

    hole:    benchmarks the registry marks active that this set does not contain - a real blind spot.
    by_rule: benchmarks the registry marks skip or planned - deliberately absent, with a reason on record.
    """
    import tomllib
    root = HERE.parents[2] / "09-evaluation"
    rows = tomllib.loads((root / "decontam" / "benchmarks.toml").read_text(encoding="utf-8"))
    have = set(json.loads(
        (root / "fingerprints" / set_name / "MANIFEST.json").read_text(encoding="utf-8")
    )["benchmarks"])
    hole = sorted(k for k, v in rows.items() if v.get("status") == "active" and k not in have)
    by_rule = sorted(k for k, v in rows.items() if v.get("status") in ("skip", "planned") and k not in have)
    return hole, by_rule
```

### `build_report` — emit it immediately after the `set_sha256` line

```python
    hole, by_rule = coverage_gap(recs[0]["fingerprints"])
    a(f"- **set_sha256:** `{sha}`")
    if hole:
        a(f"- **NOT checked by this set ({len(hole)}):** {', '.join('`' + b + '`' for b in hole)}. "
          "These are benchmarks the registry marks active that this set does not contain. "
          "A `flagged 0` below means *not found by this set*, not *absent from the data*.")
    else:
        a("- **NOT checked by this set:** none. Every active benchmark in the registry is in this set.")
    if by_rule:
        a(f"- Not in any set by rule ({len(by_rule)}): {', '.join('`' + b + '`' for b in by_rule)}. "
          "Each reason is in `decontam/benchmarks.toml`.")
```

Built at run time from the registry, so it cannot go stale when the next set lands.

### Team 1's `run_f2.py`

Same helper, emitted into `results/spec_v1/f2/*.json` beside `set_sha256`, so a shard manifest can be read the same
way. `shard_writer.py` already records `decontam_set_sha256` per shard; adding `decontam_hole` next to it makes each
shard self-describing.

---

## Why this and not "move everything to v3"

The two are separate decisions and should not be bundled:

- A rerun removes **more** rows. On Team 10's mix v3 would remove additional math documents, which shifts the shares
  in `sft_mix_proposal.md` and has to be re-agreed.
- Under the waste rules an expensive step runs once when its inputs are frozen. Changing the set mid-week re-runs
  decontamination on 18.4 M rows.
- **The gap line costs nothing and is correct whichever set is pinned.** It is strictly the safer change and it can
  land today.

If the set never changes, the line still earns its place: it tells every future reader which numbers were checked and
which were merely not contradicted.

## Verification

The numbers in the table above were computed on this branch, not asserted:

```bash
cd teams/09-evaluation
python - <<'PY'
import json, tomllib, pathlib
root = pathlib.Path('.').resolve()
rows = tomllib.loads((root/'decontam'/'benchmarks.toml').read_text())
for v in ('v2', 'v3'):
    have = set(json.loads((root/'fingerprints'/v/'MANIFEST.json').read_text())['benchmarks'])
    hole = sorted(k for k, r in rows.items() if r.get('status') == 'active' and k not in have)
    print(v, len(have), 'sets, hole', len(hole), hole)
PY
```

Output: `v2 20 sets, hole 12 [...]` and `v3 32 sets, hole 0 []`.
