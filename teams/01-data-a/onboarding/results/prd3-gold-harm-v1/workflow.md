# B2 gold and harm workflow (PRD-3 item 4, part B)

A proposed workflow for making gold for B2 packs and harm-testing their cleaning routes, so that each pack can show the
readiness gate a `gold_harm` PASS. It follows Data A's existing gold rules (`tools/build_gold.py`) and harm rule
(`harmtest/harm_test.py`), changes neither, and leaves the open decisions in [README.md](README.md) to their owners.

## Roles

| Role | Who | Rule |
|---|---|---|
| Author | whoever wrote the route's rules or profile: the B2 profiles and experiments (patilvijay23), the ten routes TEJASKUMAR-REDDY-J authored (his review of `218737cf` records the conflict), and each transferred DA rule's medicine author | never reads or reviews a pack on their own route |
| Reader | two per document | reads the whole document, blind: never sees the other reader's labels or the cleaner's output |
| Reviewer | at least two per pack | re-runs the harm test on the final candidate and signs the report; disjoint from the authors (the gate checks this), and preferably not the pack's readers |
| Owner | patilvijay23 and TSAI | set the unit (per pack or pooled), the gold target and the readers |

## Steps

1. **Unit and target.** The owners choose per-pack gold or one pooled set per source group (part A's groups), and the
   gold target (Data A uses 200). Part A gives the reading each choice costs.
2. **Sample.** For each pack, rebuild a fresh sample from the Hub with the catalog its evidence records and a seed no
   pilot used (the recent pilots used 974), and leave out any document ID already in a pilot's evidence: those rows
   shaped the rules. Size it from part A's reads per pack. For a pooled set, draw the same number from each pack. The
   text stays in the ignored `out/`; only IDs and hashes are committed.

   ```bash
   B2=teams/01-data-a/onboarding
   python3 -B "$B2/stratified_sampling.py" --catalog "$CATALOG" --pack "$PACK" --seed "$SEED" \
     --assets "$ASSETS" --groups "$GROUPS" --rows "$ROWS" --asset-mib "$ASSET_MIB" --total-mib "$TOTAL_MIB" \
     --out "out/b2-gold-sample/$PACK" --evidence "out/b2-gold-sample/$PACK.evidence.json"
   ```

   `gated-auto` sources need their terms accepted on the Hub first; `gated-manual` sources wait for access.
3. **Read.** Each reader reads every sampled document in full and writes Data A's label format:
   `doc_id,read,verdict,diseases,evidence,hex,note`, with `read` full or partial and `verdict` clean, fix or drop. Only
   `doc_id`, `read`, `verdict` and `diseases` are committed: `evidence` and `note` can quote the text, so they stay
   local. pr-guard accepts `diagnosis/submissions/` only for its fixed list of in-mix pack IDs, so B2 labels go to
   `teams/01-data-a/onboarding/gold/labels/<pack_id>/<handle>.csv`.
4. **Build gold** with `build_gold.py`'s rules: a document is gold when two different readers each read it in full and
   marked it clean, with no disease label other than D3. A document either reader marks fix or drop, or that one reader
   labels twice in different ways, is disputed and left out. Output: `onboarding/gold/<pack_id>_gold.csv`
   (`doc_id,reader_1,reader_2`) and a coverage row in the columns of `gold/gold_coverage.csv`. `build_gold.py` reads
   only `diagnosis/submissions/`, so `b2_gold.py` hands it the B2 label files instead.
5. **Freeze the candidate.** Record the final candidate cleaner and route by sha256. Any change to either sends the
   pack back to step 6.
6. **Harm test.** On the pack's gold documents, run each rule of its route alone, then the whole route. A rule or the
   route passes when the documents it changes or drops number at most max(1, floor(1% of the gold set)) and it raises no
   error: `harm_test.py`'s rule, used unchanged through `b2_harm.py`. Also proposed: the route, run a second
   time on its own output, changes no gold document (item 3 part D found two production math rules that do).
7. **Report** one JSON per pack, metadata only, in the gate's shape: `result`, `gate: gold_harm`, `pack_id`,
   `implementation_revision`, `cleaner_sha256`, `execution_request_sha256`, `authors`, `reviewers`, plus the gold size,
   each rule's changed and dropped counts, the limit, and the sha256 of the gold file and of the sample manifest.
8. **Independent review.** Two reviewers re-run step 6 against the same hashes and confirm the report; their handles go
   in `reviewers`. The gate then checks the bindings:

   ```bash
   B2=teams/01-data-a/onboarding
   python3 "$B2/readiness_gate.py" --request "$REQUEST" --assessment "$ASSESSMENT" --decisions "$DECISIONS" \
     --decisions-sha256 "$DECISIONS_SHA256" --evidence-root "$REPORTS" --stage production
   ```

## Acceptance criteria, per pack (proposed)

| Criterion | Passes when |
|---|---|
| Gold size | at least the owners' target (Data A: 200); an empty set is NOT TESTABLE |
| Reading | every gold document read in full by two readers, blind, neither an author of the route |
| Harm, each rule | changed plus dropped at most max(1, floor(1% of n)), no error |
| Harm, whole route | the same limit |
| Second pass | the route changes no gold document a second time (proposed) |
| Binding | the report names the final cleaner sha256, implementation revision and execution request; any change re-runs it |
| Review | at least two reviewers, none an author |
| Privacy | no document text, evidence or note in any committed file |

## Order

Tier 1 first, in `gold_plan.csv`'s order; tier 2 next; tier 3 once its blocker clears. Within a pooled group, the same
number of documents from each pack.

## Tools

| Step | Tool |
|---|---|
| Sample | `onboarding/stratified_sampling.py` |
| Labels | Data A's label format, in `onboarding/gold/labels/<pack_id>/<handle>.csv` |
| Gold build | `onboarding/b2_gold.py`: calls `build_gold.build_gold` unchanged |
| Harm test and report | `onboarding/b2_harm.py`: `harm_test.py`'s `run_rule`, `_result` and limit, unchanged |
| Gate check | `onboarding/readiness_gate.py` |

Steps 4, 6 and 7:

```bash
B2=teams/01-data-a/onboarding
python3 -I -B "$B2/b2_gold.py" --pack "$PACK" --target 200
python3 -I -B "$B2/b2_harm.py" --pack "$PACK" --sample "out/b2-gold-sample/$PACK" \
  --gold "$B2/gold/${PACK}_gold.csv" --implementation-revision "$REV" --execution-request-sha256 "$REQUEST_SHA256" \
  --authors "$AUTHORS" --reviewers "$REVIEWERS" --out "$REPORTS/$PACK.gold_harm.json"
```

`b2_harm.py` exits 0 on PASS, 1 on FAIL and 2 when the gold set is empty, a rule errors, or the input is wrong. It refuses
fewer than two reviewers, or a reviewer who is also an author. An experiment route (markup or email) is one function,
so it is tested whole, not rule by rule.
