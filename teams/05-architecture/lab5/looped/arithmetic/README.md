Sourav Dhar · GitHub @sourav-dhar · Team 12 rotation, for Team 5

# Cost arithmetic for a protocol-size test (not proposed, not requested)

**Proxy results, not a production claim. Not a recommendation for our model's design.**

Arithmetic only, kept so the cost is on record. The Team 5 lead has ruled that this work is not taken into the trainer; nothing here is a proposal or a request, and the shape below is an example used for the arithmetic, not a choice. No job is filed, and TSAI sets whether anything is run. Protocol terms, from the brief: 49M to 100M parameters, 100M to 500M tokens, at least 2 seeds, one change at a time.

## Example shape

Example shape for the arithmetic only: dry run 2's shape with `moe.num_experts: 7` (about 91.4M total parameters, inside the protocol range; 8 experts would be 100.9M, just over), gate rank 16, rows of 2,048, 8 rows per step, 100M real tokens per run, 2 seeds (1234, 1235), computed by `arm_arith.py --experts 7` (`arm_arith_e7_r16.json`; `arm_arith_e16_r16.json` is the dry run 2 shape with 16 experts). Estimated, not measured; nothing was run at this shape. The parameter counts at 16 experts equal the ones in the screen runs' manifests (176,398,881; 176,407,073; 176,939,553).

## The arms and their cost

Setup: as above (7 experts, packed rows of 2,048 x 8, 100M real tokens for the single-length arms, one seed shown); stored parameters and layer applications from `arm_arith_e7_r16.json`; cost = layer applications relative to R (1 for R and AR, 2 for IM and IL, 1.5 for SM, and the controls' step ratio). Estimated, not measured.

| arm | stored parameters | layer applications | training length, steps (packed rows) | real tokens | cost in R-run equivalents |
|---|---|---|---|---|---|
| R | 91,427,361 | 8 | 6,104 | 100M | 1 |
| AR | 91,435,553 | 8 | 6,104 | 100M | 1 |
| IM | 91,968,033 | 16 | 6,104 | 100M | 2 |
| IL | 91,968,033 | 16 | 6,104 | 100M | 2 |
| SM | 91,427,361 | 12 | 6,104 | 100M | 1.5 |
| R2 (control for IM, IL) | 91,427,361 | 8 | 12,208 | 200M | 2 |
| AR2 (control for IM, IL) | 91,435,553 | 8 | 12,208 | 200M | 2 |
| R1.5 (control for SM) | 91,427,361 | 8 | 9,156 | 150M | 1.5 |
| total per seed | | | | | 13 |

## Notes

- **Steps for 100M real tokens:** about 6,100 if rows are packed (16,384 real tokens per step), about 14,600 if not (dry run 2's fill was 41.8%: 8.37M scored tokens in 20.0M positions, `../../router_balance/dryrun2_report.md:36`). Controls train the same model for the ratio times the steps at the same batch, schedule fractions and data order (R2 and AR2 at 2.0, R1.5 at 1.5), so they see 200M and 150M tokens, inside the protocol's 500M.
- **What would be compared, one change at a time:** AR against R (attention residuals); IM against AR (the loop at equal parameters and tokens) and against AR2 (equal compute); IL against IM (loop position); SM against R (equal parameters) and against R1.5 (equal compute).
- **Cost, as arithmetic in R-step equivalents** (layer applications relative to R): 13 R-run equivalents per seed, 26 for two seeds, which is about 79,000 and 159,000 R steps at 6,104 steps per run. Dry run 2's report gives 1.01 h of step time for 1,221 steps (`../../router_balance/dryrun2_report.md`), about 2.98 s per step on average, at 16 experts on its GPU (7 experts not measured). As an upper bound that is about 66 GPU hours per seed and 131 for two seeds. A smaller set (R, AR, IM, AR2) is 6 R-run equivalents per seed, about 30 GPU hours on the same bound.
- **Risks I know of:** the gate opening fast under Muon (a fixed-size step on a zero-initialised matrix), clipping on every step (clipping more often lowers every parameter's learning rate and can hide or fake a loop effect, so the clip fraction should be reported per arm), a learning-rate retune that a one-lr comparison would miss, and noise of the size of the gaps one would hope to see.

## Files

| file | what it is |
|---|---|
| `arm_arith.py` | stored parameters, layer applications and per-token MACs per arm at the dry run 2 shape (CPU; it imports `model.py` from a harness directory only to check its block formula against a real `Block`) |
| `arm_arith_e16_r16.json`, `arm_arith_e7_r16.json` | its output at 16 and at 7 experts, gate rank 16 |
