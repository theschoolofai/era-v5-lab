# B2 gold strategy: proposal for TSAI's approval

Prepared for patilvijay23, who coordinates the gold strategy, reviewer allocation and TSAI's approval. Nothing here
is approved, and no volunteer is asked to read until TSAI approves it.

## The problem

No B2 pack has gold, and the readiness gate's production stage needs a `gold_harm` PASS for every pack, with no
waivers. Building new gold for all 175 packs the Week 1 way would take at least 18,347 documents read twice even with
one pooled set per source group, and at least 37,947 with each pack's own gold (`gold_plan.csv`, the upper bound).

## What already exists

- **Gold:** Data A holds 13 in-mix gold sets with 1,969 documents (`gold/`); Data B holds 28 files, `cadj-commits`
  among them with 413 documents (`teams/02-data-b/gold/`).
- **Harm results on that gold:** main's run for the spec v1.1 cleaner tested every applicable rule alone, and the
  full pipeline, on 4,768 gold documents across 33 testable packs: 28 of 32 supported packs PASS, four FAIL, five are
  NOT TESTABLE (`spec_v1_1/results/cleaner/harm_tests.md`). Those results are for cleaner `d275556e`; the current pin
  `b9e78f73` (#948) changed DA-A5-002 and a B4 rule, so the R reruns below are on the current pin.
- **Coverage of B2 (`gold_coverage.csv`):** 137 packs are unchanged transfers: their routes apply pinned rules as they
  are, and every one of those rules passes alone on its reference pack's gold. 26 packs are on new profiles (the
  markup and email experiments), one has modified rules (Nemotron-SFT-Math-v4, without DA-C8-002), and 11 have no route.

## Proposed: existing gold first, new gold last

| Tier | Packs | What is read | Documents | Reviews | Reviewers (at most 100 each) |
|---|---:|---|---:|---:|---:|
| R: rerun every route on its reference gold | 158 | nothing | 0 | 0 | 0 |
| T: targeted, for unchanged transfers | 131 | what the route changes in a fresh 500-document sample (50 at most per pack), plus 20 unchanged controls per source group, blind | 1,621 | 3,242 | 33 |
| N: new gold, for new or modified behaviour | 27 | a fresh sample per route, read in full to 200 gold: email-login (17 packs, 710 documents at Data A's median yield), markup (9, 451), Nemotron (1, 1,163) | 2,324 | 4,648 | 47 |
| Blocked | 17 | nothing until no route, metadata or manual access is resolved | | | |
| **Total** | 175 | | **3,945** | **7,890** | **79** |

The workflow, acceptance criteria and commands are in [workflow.md](workflow.md); the tools are `b2_harm.py` (R and
the harm test), `b2_reading_list.py` (T) and `b2_gold.py` (gold, with `build_gold.py`'s rules). Two readers read each
document, blind; authors never read or review their own route; each pack's report names the final candidate hash and
two reviewers who are not authors.

## Decisions requested

1. Approve existing-gold-first: R for every route, T for unchanged transfers, N only for new or modified behaviour.
2. Approve T's design: the changed documents of a fresh sample (50 at most) mixed with controls, read blind, at
   `harm_test.py`'s limit.
3. Approve N's target (200 gold, Data A's) and one pooled set per route, drawn evenly from its packs.
4. Nemotron-SFT-Math-v4: N (1,163 documents at the math references' yield) or a targeted read of DA-C8-002's
   triggers, as the exception request proposes.
5. The 30 unchanged-transfer packs of model-made text (Cosmopedia, SmolLM, Nemotron-CC-Math, OpenCoder annealing):
   T as proposed, or N because their text differs from the human-written reference gold.
6. The reader plan: 79 volunteers at up to 100 reviews each, none an author of the route they read, recruited across
   teams only after approval.

## Open inputs

- Data B: `cadj-commits`' gold yield. The email-login estimate uses Data A's median (28%) until it is known.
- Three of the B2 routes' reference packs fail main's full pipeline on their own gold (`en-nemotroncc`,
  `math-finemath`, `sci-finepdfs`). Every rule the B2 routes carry passes alone on that gold, so R can still pass;
  R reports which.
