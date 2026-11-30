# KE2 (Team 4), Lab 5: evidence list

TSAI's Lab 5 brief for Team 4 (G4, Sat 28 Nov 2026). Due Wed 2 Dec, 7:00 AM IST; 70% of the work by day 3 (Mon 30 Nov).
Evidence owner: Swati (`swatibansal`). This file (#1113) is updated as each pull request lands; every number in it is in the
file or PR named next to it.

**Status:** *done* = merged on main · *in review* = PR open · *working* = no PR yet · *blocked* = waits for an input.
Status as of 30 Nov 2026, late evening IST.

## Tasks from the brief

| # | Task | Owner | PR or file | Command, log or hash | TSAI's check | Status |
|---|---|---|---|---|---|---|
| T1 | Give Team 6 the KAS v2 head and the model that goes with it (#856); post the config hash both teams run | Yasir (`yasirreshi`) | #1007, #1059 (merged 30 Nov); `handoff/kas_v2_team6/` | `check_team6_kas_head.py` and `pin_1b/crosscheck_pin_1b.py`: PASS on CPU and CUDA, all 131,072 p1536 ids; Team 6's 1(b) pin: commit `4c65fc06`, config sha256 `d3e97dc2…`; cross-check posted on #856 (comment 7270624010, 30 Nov) | config hash on #856 | done. Differences recorded on #856: one dropout mask per forward (Team 6 proposes, Team 4 agreed, Team 5 to OK); head shared with MTP (V4's design); 1(b) trains the head on AdamW (see Muon rule below) |
| T2 | Support the restart test with Team 7 | Dattatreya (asked 30 Nov); Swati if no reply | | Team 7's `jobs/restart_test/restart_test.py` (SIGKILL, bit-equal loss, `--optim muon`) trains Team 5's week-1 tiny MoE, which has no KAS head. Team 5's `tests/test_week2_kas_v2.py::test_team7_step_zero_and_committed_resume_with_real_kas_head` covers a committed resume of the real KAS head with its Muon buffers | restart test PASS with the KAS head's state (unigram, beta, tok_u, Muon buffers) restored | working. Gap: no SIGKILL restart run of the `kas_v2` trainer yet (`configs/arms/kas_v2_smoke.yaml` is the config to run it with) |
| 00 | Plan for spelling, new words and rare words; data request to Teams 1 and 2 | Subramanya (`SubramanyaNaik`) | Teams' answers: G1 #947, #961, #972; G2 #923, #969, #978, #1013, #1042 (Team 2's `lab5_evidence.md`, "For Team 4") | two tests ported to Team 5's model: new word from bytes after 0/1/2/5/10 examples (no training), spelling fine-tune (Team 5's optimizer, Muon on 2D) | the plan, the written request, Teams 1 and 2's answer, what was decided | working. No PR yet. The 64-byte cap is skipped: Team 3's 262k list is capped at 32 bytes; its cost is reported from the short runs |
| 000 | Token merging with Team 3 at 49M: bits per byte, tokens/s, loss as positions per text fall | Mukund (`mukund-23`) with Rajiv (`rjvim`, Team 3) | Team 3: #924 (merged 29 Nov), #1103 (evidence row, open). Team 4: #1098 (open) | 262k cap-32 list `superbpe262k_cap32_stage2.tokenizer.json` sha256 `db9592ee…a0fb`, `units262k_cap32.tsv` `31dc1c19…32e1`; held-out text C `task00_textC_heldout.jsonl` `a77bcc1a…03f8`; our encoder reproduces Team 3's count on C: 1,078,500 tokens, 0 ids differ (`jobs/evidence/2026-11-30-units-49m/textC_check.log`) | Team 4 columns of #924's shared table | in review. Runs follow TSAI's queue; Team 4 columns after the runs |

## Design tasks from TSAI

| # | Task | Owner | PR or file | Command, log or hash | TSAI's check | Status |
|---|---|---|---|---|---|---|
| 1 | Unknown units: training (embedding from bytes, target score, fair loss) and inference; test at 49M on a held-out set with a known unseen share | Mukund | #1098: `src/units/`, `tests/test_units.py`, `jobs/2026-11-30-units-49m.md`, configs `teams/05-architecture/configs/arms/ke2_units/` | 12 tests pass; CPU smoke of A0, A2, A0d (`jobs/evidence/2026-11-30-units-49m/smoke.log`); 8 runs, A0 (p1536) and A1 (262k plain) first, then A0d (dense twin) and A2 (bytes-only); A3 (backoff) is A1 re-scored; 10% of new units held out by design (1.55% of heldout_v1 positions); about 17 to 25 GPU h, step 0 measures the rate | bits per byte, top-10 on unseen units, speed cost; 2 seeds | in review. TSAI (30 Nov): add a parity test for the copied head (`keep` all ones, `torch.equal` on logits and grads vs Team 5's `KASHead`); open an issue for the red tests on main; note one process per arm in `run_units.py`. Lead approval of the job request posted; formal approval after those land |
| 2 | Can the head score a very large dictionary: full chunked, sampled softmax with bias correction, retrieval shortlist then exact; 131k to 10M | Avnish (`avnishbm`) | draft in the team's private repository; no lab PR yet | exact chunked scoring passes full-head parity at 131k; sampled softmax with the (V-1)/K factor; byte-prefix shortlist then exact; synthetic rows to 10M for speed and memory only; no bits per byte claimed; no CUDA job queued | time, memory, bits per byte per method | working. Quality numbers wait for the trained 49M checkpoints of #1098 |
| 3 | New units from bytes: examples before a new unit ranks first (0, 2, 10); vocabulary dropout; spelling after a short fine-tune vs a dense head; 64-byte cap vs 32 | Subramanya | | tests ready (see 00); need A0 and its dense twin A0d from #1098. A0 vs A0d changes head and input together: Team 5's harness pairs the dense head with the V1 input | the three measurements, 2 seeds | blocked on checkpoints (Tue evening or Wed). Fallback: a small job on Team 5's trainer (KE2 and dense, 2 seeds) if nothing by Tue 1 Dec noon |
| 4 | Architecture discovery at 49M: n-gram memory (n = 2, 3, 4), attention across earlier layers, shared MTP block, vocabulary dropout rates | Dattatreya (asked 30 Nov) | | | 2 seeds, one change at a time, bits per byte on the same held-out bytes, tokens/s, peak memory | no owner reply yet. Scoped down to what fits the queue if none by 30 Nov evening; Subramanya's dropout question then goes into his fallback job (0, 5, 10%) |
| 5 | Speed: the head's share of the step; fused vs chunked loss at batch 1 and 2 | Yasir; timing with Sunil (`SunilJakkaraju`, Team 6) | #1069, #1070 (merged 30 Nov); `handoff/kas_v2_fold/` | `check_fold.py`: the fold is exact vs Team 6's head and the fixture, CPU and CUDA (`results/fold_exactness_{cpu,cuda}.json`); both mask paths; after optimizer steps; strict `state_dict` | fused vs chunked at batch 1 and 2 | step 1 done. Step 2 is superseded by the joint task below |
| 5J | TSAI joint task (30 Nov, 10 pm IST), Team 4 + Team 6: maximum speed-up of the KAS v2 head | exactness: Yasir, Swati; timing: Team 6 (`RajH`, `SunilJakkaraju`, `VaibhavLohar`) | | TSAI's head-alone measurement (N 8,192, V 131,072): today's head 601 / 665 ms, fold + Team 6 cached-gradient CE 124 / 516 ms, dense floor 107 / 426 ms at d 768 / 4096. Fold is now the production default: 3.1x on the full step at d 768, 2.7 GiB more memory. Target: within 1.05x of dense at both widths, memory no higher than dense, CE and grads within `check_fold.py` tolerances | timing table (impl, d, ms fwd+bwd, peak GiB, max CE diff, grad rel, 2 runs) with `check_fold.py` exactness; first table Tue 1 Dec 6 PM IST; PR Tue 1 Dec midnight IST | working. Split agreed in the channel 30 Nov |

## Muon rule (TSAI, 28 Nov) in Team 4's code

| Requirement | Where | Status |
|---|---|---|
| (a) no hard-coded AdamW; the optimizer is picked by shape | Team 5's trainer, which #1098 runs unchanged (`week2/OPTIMIZER_GROUPING.md`; the arms record `all_2d_muon_0d_1d_adamw`: `tok_u`, `W_out`, `tok_c` on Muon, `unigram`, `beta` on AdamW). The folded head (#1070) is checked after optimizer steps | done for Team 4 code. Gap, Team 6: `teams/06-performance/models/optim.py` on main (last changed 13 Nov) puts head and embedding matrices on AdamW and rejects the alternative; the 1(b) pin inherits it (recorded on #856, 30 Nov; Team 6 asked for the PR in the 30 Nov comment). Team 6's shape-rule version is not on main |
| (b) Muon momentum buffers saved and restored | Team 5's `test_week2_kas_v2.py` (resume with the real KAS head, `buf` on `W_out`) | done in Team 5's trainer; the SIGKILL restart run with the KAS head is open (T2) |
| (c) optimizer share of the step time | #1098 step 0 reports it before the full runs | in review |

## Lead additions

| # | Item | Owner | PR or file | Status |
|---|---|---|---|---|
| L1 | A second vocabulary-dropout mask for the KAS v2 fixture, one that drops rows (the pinned mask drops none, noted by Yasir 29 Nov) | Swati | #1112: `fixtures/kas_v2/kas_v2_dropmask.npz` (sha256 `38952f45…`), `make_dropmask.py`; checker, README and test extended; pinned fixture unchanged | in review |
| L2 | `tests/test_every_id.py`: 2 input-path tests red on main | Swati | issue #1111; fix #1115: the Team 5 pair runs under `torch.use_deterministic_algorithms(True)`, as `train_week2.py` does; cause: `KE2.projected`'s gather backward sums in thread order on CPU with more than one thread (bit-equal with one thread or with the switch on) | in review |
| L3 | Team 4 columns of Team 3's shared table (#924, #1103) | Mukund, Swati | from the #1098 runs; interim head cost per list in the #1098 job request (262k vs p1536: 2.16x time, 1.99x memory per position on one consumer GPU, fp32; 1.81x / 1.67x per byte of heldout_v1) | blocked on the runs |

## What this week's tests cannot tell

One model size (49M), one token budget, two seeds, one training text (TSAI's staged bundle, `train.jsonl` sha256
`267c33bf…`), one held-out set (heldout_v1, 1,059 documents, 3,775,551 bytes) plus Team 3's held-out text C. The unseen
share at a 10T-token corpus is lower than in the 49M test; held-out-by-design units are a random 10% of new units, not
the rarest. The 262k list was learned on Team 3's public text, not on the training text. Head timings on consumer GPUs
are ratios, not the lab GPU's numbers; TSAI's table above is the reference.
