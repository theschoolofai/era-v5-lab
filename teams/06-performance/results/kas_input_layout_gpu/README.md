# KASInput layout PR: GPU pass (EXPERIMENTAL)

One cloud GPU (24 GB), torch 2.14.1, Python 3.12, at commit `6a223a23aea213d9b10439e3f870cc01e0075971` of
`shank343/era-v5-lab` (branch `g6/w5-kasinput-layout`; checkout of `teams/06-performance` and Team 5's pinned optimizer,
read only). Commands: the first two lines of each log. `SHA256SUMS.txt` first line names the commit.

- `tests_cuda.log`: the PR's tests with CUDA, so the GPU-only cases run: **276 passed, 0 failed, 0 skipped.**
  - item 3, real shape [4096, 8192] (`test_muon_logical_layout.py::test_real_shape_on_a_gpu`): muon loop, polar loop and
    polar batched pass within REAL_SHAPE_REL_TOL = 1e-2 of the update (the test asserts the bound; the value is not printed);
  - `test_optimizer.py::test_batched_polar_muon_matches_loop_on_cuda_bf16`: 3 shapes pass;
  - Team 5's pinned optimizer, test only: `test_table_dw_gets_the_same_group_in_team5_v5_optimizer` and
    `test_pinned_team5_muon_in_out_group_matches_the_default_layout` (2 shapes) pass.
- `layout_fp32.log`, `input_layout_v1288064_w4096_fp32.json`: item 1 at width 4096, V 1,288,064, fp32 weights,
  8,192 / 16,384 / 32,768 tokens per call, bags of 16, seed 0: forward and forward_bags outputs and gradients bit-equal
  (max abs 0.0), `all_pass: true`. Module timings in the JSON are measurements, not a speed claim (not item 5).
