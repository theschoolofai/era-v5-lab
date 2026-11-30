# Open PRs directly relevant to G5 / DT3

Snapshot: 30 November 2026, public GitHub API. Status is a snapshot, not merge authority. No PR was changed.

| PR | Revision | DT3 consequence |
|---|---|---|
| [#1084](https://github.com/theschoolofai/era-v5-lab/pull/1084) ; merged | `16c5768a68a1` | Router tests after #919/#892; A6 equals current main. Consume test corrections; do not rewrite historical baselines. |
| [#991](https://github.com/theschoolofai/era-v5-lab/pull/991) ; merged | `f25bac61f0b2` | Mixture loader and resume contract. Consume G6 implementation; no duplicate shard exporter. |
| [#1006](https://github.com/theschoolofai/era-v5-lab/pull/1006) ; merged | `a4936c1b4b14` | G5 trainer batch source/checkpoint wiring over #991. Consume merged wiring and its mandatory leak report; do not publish a competing copy. |
| [#1078](https://github.com/theschoolofai/era-v5-lab/pull/1078) ; open | `c20f9dafec27` | Independent BPB scorer proof. Use integer token/byte agreement before tolerance; not a replay of our checkpoints. |
| [#1080](https://github.com/theschoolofai/era-v5-lab/pull/1080) ; open | `e9bd14dc7825` | G7 one-GPU hang/watchdog proof; CPU rehearsal recorded, requested GPU evidence remains separate. Not our per-growth-stage kill proof. |
| [#906](https://github.com/theschoolofai/era-v5-lab/pull/906) ; merged | `407d373790ec` | DT1/2 reference shapes; B3 KV correction is included in merged reference. Our shared variants counted independently. |
| [#893](https://github.com/theschoolofai/era-v5-lab/pull/893) ; merged | `6c8e4b12fbf0` | Recipe experiments; our LR reset handoff remains separate and mixed. No borrowed mismatched control. |
| [#1048](https://github.com/theschoolofai/era-v5-lab/pull/1048) ; open | `4d05d7e3e863` | Production-size proposal, not selected config. Does not replace the two DT3 target-scale examples. |
| [#1056](https://github.com/theschoolofai/era-v5-lab/pull/1056) ; open | `acf2e4f3402f` | Speed profile/fusion evidence; synthetic short workload, not a demonstrated speedup for our packed run. |
| [#1015](https://github.com/theschoolofai/era-v5-lab/pull/1015) ; open, draft | `e396bdde5251` | FP8 expert kernels. Do not change FP32 T4 study or claim target BF16/FP8 fit from kernel tests. |
| [#953](https://github.com/theschoolofai/era-v5-lab/pull/953) ; open, draft | `c057a9a32321` | Gradient coverage checks for kernel/speed work; useful acceptance helper, not growth-quality evidence. |
| [#1003](https://github.com/theschoolofai/era-v5-lab/pull/1003) ; open, draft | `cf8274406117` | Long-context work owned separately; no DroPE or context claims added to DT3. |
| [#946](https://github.com/theschoolofai/era-v5-lab/pull/946) ; open, draft | `056840ef5050` | Residual-stream study and discovery/DroPE gaps; retain separate ownership. |
| [#891](https://github.com/theschoolofai/era-v5-lab/pull/891) ; open, draft | `65411178541b` | Sequence length/speed-up proposal; target schedule coordination, not our tested 2048-context result. |
| [#875](https://github.com/theschoolofai/era-v5-lab/pull/875) ; open | `59d71beaf393` | Historical idle-expert regression test; #919 already merged. Do not reimplement guard here. |
| [#847](https://github.com/theschoolofai/era-v5-lab/pull/847) ; open, draft | `bfc8d7ca4b93` | Explicit rollback proposal; separate from ordinary growth resume, stays draft. |
| [#826](https://github.com/theschoolofai/era-v5-lab/pull/826) ; open | `df9fc765df6b` | Pre-first-checkpoint recovery proposal; separate from trained-stage interruption. |
| [#1073](https://github.com/theschoolofai/era-v5-lab/pull/1073) ; open | `b75974616280` | Optimizer evidence PR has only contributor identification in body; insufficient detail to treat as an implementation dependency. |

Priority: track #991 → #1006, #1084 and #906. Keep #893 coordinated. Other studies are interfaces or context, not additional DT3 assignments. All claims about external evidence above are PR-author reports, not independently rerun checks.
