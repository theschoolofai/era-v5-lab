# PRD-3 item 4: gold and harm workflow for B2

No B2 pack has gold. Every one of the 167 B2 packs records `gold_harm_status` NOT_TESTABLE, and so do the eight
addition packs. `harm_test.py` reports an empty gold set as NOT TESTABLE, and the production stage of the readiness
gate (`contracts/readiness-gate.md`) needs a `gold_harm` PASS for every pack, with no waivers. This folder plans how B2
gold gets made and tested. Nothing is decided here: every tier, total and option is a proposal.

## Part A: which groups need gold first, and what it costs

```bash
python3 -I -B teams/01-data-a/onboarding/results/prd3-gold-harm-v1/build_gold_plan.py
```

Speed and tests: 0.10 s wall time on one laptop, CPU only; the tools' 12 tests pass, and the onboarding suite passes
461. The run log, pins and output hash are in
[jobs/logs/2026-12-03-prd3-item4](../../../jobs/logs/2026-12-03-prd3-item4/README.md).

`gold_plan.csv` has one row per source group: a hub ID, the route item 3 records for its packs
(`../prd3-transfers-v1/rule_transfers.csv`) and that route's reference packs. 42 groups cover all 175 packs. For each
group it gives:
- the sampled documents its route changed, from the 138-pack privacy replay (`privacy-v2-final`) or the historical
  execution where that used the same profile;
- the reference packs' gold and yield (gold documents per document read twice in full, from `gold/gold_coverage.csv`;
  `cadj-commits` from Data B's gold file, whose coverage file records no yield for it);
- the documents two readers would read to reach 200 gold at those yields: for each pack, for all the group's packs
  with their own gold, and for one pooled set;
- B1's access (`open`, `gated-auto`, `gated-manual`), the metadata status and the blockers.

| Tier | Meaning | Groups | Packs | Reads, own gold per pack (at least) | Reads, one pooled set (at least) | Packs with no reference yield |
|---|---|---:|---:|---:|---:|---:|
| 1 | a route, a sample that can be rebuilt, and changes seen on it: read first | 17 | 104 | 17,805 | 11,048 | 81 |
| 2 | a route and a rebuildable sample, but no change seen or no sample on the current route | 16 | 54 | 16,344 | 6,666 | 28 |
| 3 | blocked: no route, incomplete metadata, or manual-gated access | 9 | 17 | 3,798 | 633 | 0 |

The totals count only groups with a reference yield, at the higher yield of their references; each read is one
document read by two people.

## Findings

- **Tier 1 is most of the volume:** starcoderdata's 66 email-only packs (13 of 4,224 sampled documents changed),
  proof-pile-2's algebraic stack (14 packs), commitpack, the math sources (FineMath, Nemotron-CC-Math, MegaMath,
  OpenWebMath, OpenCoder's math corpus), the English ones (Cosmopedia, FineWeb, Wikipedia) and the science papers.
- **Gold yield sets the cost.** Data A's gold yields run from 5% (`math-megamath`) to 47% (`code-rust`). At the
  math references' better yield (17%), each math pack needs about 1,163 documents read twice for 200 gold.
- **109 packs have no yield estimate:** every group whose reference is `cadj-commits`. Data B's gold for it has 413
  documents but no recorded yield.
- **Pooling halves the reading or better:** in tier 1, one gold set per group needs at least 11,048 reads, against
  17,805 for each pack's own gold, before the 81 packs with no yield estimate.
- **Tier 2's routes changed nothing on their samples,** or have no sample on the current route: the 26 packs on the
  markup and email experiments (their replay ran on `preserve-f1-v2`; the experiments' own samples in
  `integration-proposal-v1/validation.json`, for the markup, OPC web code, notebook and issue packs, were also
  unchanged, and the eight shell and build packs have none), OpenCoder annealing (19 packs), compiler IR and
  documentation, Nemotron-SFT-Math-v4 (its 24-row sample kept all 24 without DA-C8-002), Dolma and SmolLM.
- **Tier 3 waits on other items:** 11 packs have no route (item 1's metadata gaps and the blocked additions), and the
  NVIDIA Nemotron-CC-v2, Nemotron-Pretraining-SFT and Nemotron code sets need manual access before a sample exists.

## Part B: the workflow

[workflow.md](workflow.md) sets out the roles (authors, two blind readers, two reviewers), the eight steps from a fresh
sample to the gate check, where B2 labels and gold go, and the acceptance criteria per pack. It uses Data A's gold
and harm rules unchanged.

## Part C: the tools

- `onboarding/b2_gold.py` builds `<pack_id>_gold.csv` and a coverage file from the B2 label files by calling
  `tools/build_gold.py`'s `build_gold` unchanged.
- `onboarding/b2_harm.py` builds a pack's route as item 3 records it, runs each rule alone and the whole route on the
  pack's gold documents through `harmtest/harm_test.py`'s `run_rule`, `_result` and limit, unchanged, and writes the
  gate's `gold_harm` report (counts, IDs and hashes only).
- Tests on synthetic fixtures: `tests/test_b2_gold.py` (5) and `tests/test_b2_harm.py` (7). With them the onboarding
  suite passes 461 tests. No B2 gold exists yet, so neither tool has run on real data.

## Decisions this needs

| Question | Who |
|---|---|
| Can one gold set, sampled across a group's packs, stand for each pack in the harm test and the `gold_harm` gate? Today both count a rule against its own pack's gold. | patilvijay23 and TSAI |
| Is 200 gold the target for B2 too, or can low-change routes use fewer, given the harm limit is max(1, 1%) of the gold set? | patilvijay23 and TSAI |
| What is `cadj-commits`' gold yield? | Data B, who own its gold |
| Who reads? Readers must not have written the route's rules or profile. | patilvijay23 |

## Not covered

- Sample evidence is from bounded historical pilots (64 rows per pack in most cases), not representative samples.
- No B2 sample is on this machine apart from the OpenWebMath pilot; each sample has to be rebuilt from the Hub with the
  command its evidence records, and `gated-auto` sources need their terms accepted first.
