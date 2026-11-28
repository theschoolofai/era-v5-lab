# KE2 plan: spelling, new words and rare words (Lab 5, design task 00)

Status: draft, 28 Nov 2026. Owner: Team 4 (task 00 and task 3). Due: Wed 2 Dec, 07:00 IST.
Data request: [data_request_teams_1_2.md](data_request_teams_1_2.md) (sent 28 Nov; reply wanted Mon 30 Nov).

## 1. What we want

The main run will use longer units (Team 3, task 00: units of up to 32 bytes, or more, that join words). Longer
units mean a larger dictionary, more units seen rarely, and more units never seen in training. The model must still:

1. learn a new unit from a few examples in context, with no retraining;
2. spell words it never saw (and copy them letter by letter);
3. handle code identifiers (`x_velocity`, `getUserName`) and names (people, places), in Latin and Indic scripts;
4. keep its loss fair on rare units.

KE2 is built for this: every unit's input row and output score come from its bytes, so a new unit is never a hole.
This plan says how we test it, which data we need, and which training tricks we use.

## 2. Tests

All tests run on the 49M model (6 layers, d_model 768, rank-64 KE2 head) with a fixed seed list (0 and 1), and
report bits per byte, tokens/s and peak GPU memory next to the test score. Ranks are tie-aware (a unit that shares
its code with another cannot rank first by a tie).

| # | Test | Units | Measure | Data | Status |
|---|---|---|---|---|---|
| T1 | New unit from context: add the unit as one new token (row and score from bytes only, no gradient step), show it N = 0, 1, 2, 5, 10 times, then predict it | 120 English two-piece words; 120 long phrases of 33-64 bytes | top-1, top-10, top-100, median rank, beats its first piece | validation text | seed 0 done; seed 1 in the TSAI job |
| T2 | Spelling after a short fine-tune (1M tokens of "word = w o r d"), KAS head vs dense head | 500 unseen English words | exact, letters | built from validation text | seed 0 done; seed 1 in the TSAI job |
| T3 | Identifiers: T1 and T2 on code identifiers | snake_case and camelCase names from held-out code | as T1, T2 | R3 | waits for R3 |
| T4 | Names: T1 on names; copy a name written in Latin into a sentence and back | names with Indic and Latin spellings | as T1; copy letters | R4 | waits for R4 |
| T5 | Rare units: loss per frequency bucket (count 0, 1-10, 11-100, ...) | all units of held-out text | bits per byte per bucket | R1 + R2 | waits for R1/R2 |
| T6 | Unseen share: share of held-out positions whose unit never appeared in training, per lane | held-out text | share per lane | R1 + R2 | waits for R1/R2; feeds task 1 and Team 3 |
| T7 | Long units: collisions at the 32-byte limit, and the 64-byte limit's cost (params, tokens/s, memory, bpb) and gain on 33-64-byte units | long phrases; Indic long words (R5) | collision groups; T1 scores at 32 and 64 | validation text, R5 | short-run cost measured; full run in the TSAI job |
| T8 | Typos (optional): rank of the right word after a misspelled one | typo pairs | top-10 | R6 | only if R6 arrives |

Commands (scripts in the private KE2 repository, `jobs/ke2-task3/`; the job request is there too):

```
python jobs/ke2-task3/run_job.py --config jobs/ke2-task3/k64_s1.json      # T1, T2, T7 at 32 bytes
python jobs/ke2-task3/run_job.py --config jobs/ke2-task3/k64d10_s1.json   # T1, T2 with 10% vocabulary dropout
python jobs/ke2-task3/run_job.py --config jobs/ke2-task3/dense_s1.json    # T2 baseline
python jobs/ke2-task3/run_job.py --config jobs/ke2-task3/k64L64_s1.json   # T7 at 64 bytes
```

## 3. Data

From the data teams (request sent 28 Nov): R1 word frequency table, R2 held-out text with verified language,
R3 code with identifiers, R4 names, R5 rare and long Indic words, R6 typo pairs (optional). Only word lists with
counts leave the shards; R2/R3 go through the F2 benchmark check.

From us (no request needed): the 120 English words and the long phrases are picked from the validation text by a
fixed rule; the spelling words are split with seed 0.

## 4. Training tricks

| Trick | What it does | Evidence so far | Decision |
|---|---|---|---|
| Byte-built input and output (KE2/KAS head) | a new unit has a row and a score from its bytes | TSAI 21 Nov: 97% of newly added words in the top 10; 79% vs 32% spelling (KAS vs dense) | in use (decided 21 Nov) |
| Vocabulary dropout | hides some units' own learned rows in training, so the model learns to use bytes | the chosen arm uses 5%; our seed-0 runs compare 0%, 5% and 10% | keep; the 0% vs 10% second seed decides the size of the effect |
| 64-byte limit | units of 33-64 bytes keep all their bytes instead of the first 32 | 300k-token run on one small GPU: +3.1M parameters (49.1M to 52.3M), about 2.5% fewer tokens/s, about 1% more peak memory | decide after T7: only worth it if Team 3's units go past 32 bytes |
| Spelling text in the mix | a small share of text that spells words out | none yet | propose after T2 on identifiers and names |
| n-gram input memory | adds memory of the last n units at the input | none (design task 4, not ours) | listed for task 4 |

## 5. What the small test cannot tell us

The tests use a 49M model, 100M tokens and GPT-2 units on English web text, trained with AdamW (kept so the second
seed is comparable with the first; Lab 5 trains every 2D matrix with Muon). They cannot show how the results scale
with model size or depth, how they change with Team 3's longer units and the frozen tokenizer, how they hold on
Indic text until R2/R4/R5 arrive, or the effect of Muon. GPT-2 has only 14 units over 32 bytes, so training cannot
show a 64-byte gain on trained units; only the new-unit test can. The 64-byte model has one seed; we ask for a
second only if Team 3's units go past 32 bytes and the first seed differs by more than the seed spread at 32 bytes.

## 6. Compute rules (Lab 5)

Inputs are frozen before the job (data sha256, configs, the new-unit lists with their sha256) and proven on a
500k-token sample of every run, including a restart test. Seed 0 is reused from an earlier job (code unchanged).
Each run restarts from its last checkpoint (every 2M tokens), skips finished steps, and keeps its checkpoint when a
step fails, so only that step re-runs. Every run reports tokens/s, peak GPU memory, and the time spent outside
training steps (evaluation, samples, checkpoint saves). Negative results are reported with the positive ones.

## 7. Open

- Replies from Teams 1 and 2 (due Mon 30 Nov); this plan names the data once they reply.
- The TSAI job for the second seed and the 64-byte model (request in the private KE2 repository).
