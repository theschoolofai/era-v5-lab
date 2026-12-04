# Second-member run of the four OLMoE claims (3 Dec 2026)

Run by `RaviNaik` (Team 10, named on the access list by lab #1230). Same toolkit as the parent folder, one run for all four claims.

## Run

| Field | Value |
|---|---|
| Command | `python teams/10-post-training/results/olmoe_study7_repro/reproduce_study7_claims.py --tier L --claims 1,2,3,4 --seed 1234` |
| Commit | `0b06fbfb538ea6d22982c8fa44bad48e7d049fd4`, repo clean (`source_dirty` false) |
| Script | `reproduce_study7_claims.py` has git blob `5808f4d93905baeeb003c6352965fca56afbc5c6`, the same blob as at the re-landed gate commit `34011768`; only the parent README differs (5 lines) |
| Seed, tier | 1234, L (`micro_rows` 4, `q_proj` and `v_proj` trainable, decode chunk 16) |
| Hardware class | compute capability 8.9, 47.5 GiB; torch 2.10.0+cu128, transformers 5.22.1, bf16; peak reserved 18.383 GiB |
| Model, data | OLMoE-1B-7B-0125-Instruct `b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e`; MBPP full `4bb6404fdc6cacfda99d4ac4205087b89d32030c`; 3 weight shards verified |
| Timing | real 428 min 57 s (user 489 min 47 s, sys 78 min 24 s) |

Last output lines:

```
Arm D lr=5e-05 update 8/8: 6 mixed groups
Completed tier L, seed 1234, claims 1,2,3,4.
Wrote claims_summary.json and claims_summary.md.
```

Output hashes (sha256):

```
98ea67fa1ee85a4630e9e864130c6f8a7db57b64550bfd58847b1a3c5b60b296  claims_summary.json
aa2b334230e6e90d1d6b4a10e61b287228d62cc907042c7863edb700b06678b9  claims_summary.md
```

## Results against the parent README

The parent README gives no tolerance, so the verdicts below are the second member's reading for the Team 10 lead and TSAI to confirm.

| Claim | Reference | This run | Verdict |
|---|---|---|---|
| 1. Hard mask vs bounded TIS | 1.0538% masked (159 of 15,088 tokens); cos(V_mask, V_all) 0.874724; cos(D_tis, D_none) 0.978866; rESS 0.997968; 10 mixed groups | 1.2230% masked (200 of 16,353); 0.900245; 0.980216; 0.997629; 11 mixed groups | Partly reproduced: about 1% masked and the mask rotates the gradient more than TIS, but cos(V_mask, V_all) differs by 0.026 |
| 2. Decode vs teacher-forced gap | reversed rows and half micro-batch give 98.2269% of the gap; top-1 flips 0.4108% (layer 0) to 2.0759% (layer 15); identical repeat 0 | 98.8654%; 0.4426% to 1.9086%; identical repeat 0 | Reproduced |
| 3. GSPO at clip_eps 4e-4, lr 5e-6 | clip binds on 75.5208% of 384 sequences; engine noise above 4e-4 on 90.1042%; g2/g1 0.251246 | binds on 73.4694% of 392; 90.5612%; g2/g1 0.202752 | Partly reproduced: both headline shares are within 2.1 points, g2/g1 is lower |
| 4. Held-out truncation at lr 5e-5 | base 468/512 (91.4063%); objective_v1 504/512 (98.4375%); dr_grpo 507/512 (99.0234%); GSPO 122/512 (23.8281%) | base 471/512 (91.9922%); objective_v1 256/512 (50.0000%); dr_grpo 512/512 (100%); GSPO 511/512 (99.8047%) | Not reproduced: GSPO did not lower truncation and objective_v1 did not reach 98.4% |

Claim 4 detail (reference in brackets): mean completion tokens base 188.6 (187.4), objective_v1 164.8 (190.8), dr_grpo 192.0 (191.6), GSPO 192.0 (119.2); strict pass@1 23.05% (24.61%), 17.97% (21.88%), 24.41% (24.41%), 19.34% (23.24%).

## Notes

- Claims 1 and 2 gave identical numbers in an earlier run of the same commit on the same card (200 of 16,353 masked tokens, cos 0.900245), so the card is deterministic for those claims.
- Rollouts differ from the reference (16,353 vs 15,088 tokens in claim 1, 36,152 vs 36,274 in claim 2). The GPU-architecture effect described in the parent README may apply to claim 4. It was not tested here.
- Not tested: other GPU architectures, `--tier A`.
- A rerun at the re-landed commit `34011768` is in progress and will be added here when it finishes.
