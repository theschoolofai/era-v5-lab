# Team 10 Post-Training Plan: Base Model to Chat Model (Lab 5, v1)

Plan from pre-trained base model to instruction-following chat model released on Hugging Face and Ollama (Team 11 & Team 12). Covers TSAI Lab 5 Task 4 and Design Tasks 0–6 (28 Nov 2026). Public text names teams only.

---

## 1. End-to-End Pipeline Overview

1. **Base checkpoint & frozen tokenizer:** Pre-trained capstone MoE checkpoint (untied KE2/KAS head `a10_kas_tokdrop`, loss-free `router_bias` `gamma=0.001`) + Team 3 frozen `p1536` tokenizer (`tokenizer.json` sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`, confirmed on PR `#873` Option (a): 15 active markers + 2 reserved `130827`/`130828` keeping frozen slot strings).
2. **Stage 1 — Instruction SFT:** Converts approved, decontaminated SFT datasets (`sft/convert.py`) into ChatML `v0` (`chat-format/chat_template.jinja`, byte-identical to Team 3 `release/tokenizer_config.json`), computes loss on **assistant tokens only**, trains with shape-based **Hybrid Muon** (`capstone/hybrid_optim.py`), and enforces frozen router weights and unchanged `router_bias`.
3. **Stage 2 — Verifiable-Reward GRPO / Session 18 RL:** Runs on top of the selected SFT checkpoint using `rl-loop/train.py` (`algo: objective_v1` / `grpo`) or production `verl` (target commit `d577845e`, not yet run by Team 10; versions in §3) with exact-check verifiers (`rl/reward.py`), fast quantized rollouts (Team 12 quantized policy + mismatch correction), and frozen router / `router_bias` invariants.
4. **Stage 3 — Forgetting, Evaluation & Release Handoff:** Team 10 measures held-out bits per byte (`capstone/forget_bpb_kept.py --dtype auto`); Team 9 scores firewalled benchmarks (`ARC-Challenge`, `HellaSwag`, code/math/Indic mini-benchmark) in `bfloat16`; `sft/tests/forgetting.py` enforces the `0.05` bpb gate; Team 12 quantizes (`Q8_0` / `Q6_K`) for Hugging Face & Ollama; Team 11 publishes model card + licence attributions.

---

## 2. Stage 1 — Instruction Tuning (SFT)

| Setting | Specification | Source / Evidence |
|---|---|---|
| **Chat template & special tokens** | ChatML `v0`: `<\|im_start\|>` (`129994`), `<\|im_end\|>` (`130816`), `<\|endoftext\|>` (`130822`), `<\|think\|>`/`<\|/think\|>` (`130823`/`130824`), `<\|tool_call\|>`/`<\|/tool_call\|>` (`130773`/`130825`), `<\|tool_result\|>`/`<\|/tool_result\|>` (`130774`/`130826`). Roles (`system`, `user`, `assistant`, `tool`) and effort (`1k/4k/16k/64k`) stay plain text. No NFKC; keep `ZWJ`/`ZWNJ`. | `chat-format/chat_template.jinja`, `special-tokens/special_tokens_v1.md`, Team 3 `#873` |
| **Data & domain shares** | Code `35%` (`OpenCodeReasoning-2` via `#565`, `Nemotron-SFT-OpenCode-v1`, `OpenCodeInstruct`, `codeforces-cots`, `commitpackft`), Agentic `25%` (`SWE-Zero`, `Nemotron-Cascade-SFT-SWE`, `Nemotron-Terminal-Corpus`, `SWE-rebench-openhands`), Tool Use `15%` (`Nemotron-Agentic-v1`, `Nemotron-SFT-Agentic-v2`; `xlam-60k` gated), Indic `15%` (`CohereLabs/aya_dataset`, `aya_collection` `#399`, `ai4bharat/indic-align` `OpenAssistant_T`, `indic-instruct` Hindi pending rulings; other 9 languages pending Team 2), General/Math `7–10%` (`OpenThoughts3`, `Nemotron-Science-v1`, `dolly-15k`, `Nemotron-SFT-Math-v4`), Safety `3%` (or `0%`). Every dataset logged in `licences/licence_table.md` and decontaminated against Team 9 `fingerprints/v2`. | `sft/sft_mix_proposal.md`, `docs/data_request_teams1_2_v1.md`, `licences/licence_table.md`, Team 1 `#914`, Team 2 `#938` |
| **Loss mask** | Assistant tokens only (`loss_mask = 1` on assistant think/tool_call/content + `<\|im_end\|>`, `0` on system/user/tool turns). | `sft/convert.py`, `chat-format/render.py` |
| **Packing** | Sequence-packed with document-boundary attention masks (never cross-attending across packed dialogues); initial context `2,048` (`4,096` first extension; admission cap `32,768`). Packing remains opt-in until held-out parity is verified against unpacked (`#831`). | `sft/max_sequence_tokens_proposal.md`, Team 5 `#825`/`#831` |
| **Optimizer** | Shape-based **Hybrid Muon** (`capstone/hybrid_optim.py`): 2D trainable weight matrices -> Muon (`wd=0.0`, `momentum=0.95`, Nesterov, NS5, `skip_zero_grad=True` for idle MoE experts); 1D params -> AdamW. Saves/restores Muon `buf` state; logs `optim_step_share`. | TSAI 28 Nov Muon rule, `results/lab5_dt_muon_recompute.md` |
| **LR & Epochs** | Full FT: `muon_lr = 1e-3..6e-3` (scaled from pre-training peak), AdamW `1e-4`, WSD warmup `5%` + cosine/linear decay, `1–2` epochs. LoRA (`r=16, alpha=32`): `1e-3`, marker rows `1e-2`. DT (`g5_gate`): AdamW `5e-4`, `alpha 100 -> 1000`, `eta=1/2048`, `lambda 1e-5 -> 0`, `--dt-unseen keep` when idle experts occur, marker rows `1e-2`. | `jobs/2026-11-26-g10-dryrun2-dt-vs-fft.md`, `results/lab5_dt_muon_recompute.md` |
| **Evaluation** | Instruction following (format validity, closed `<\|im_end\|>`, effort adherence), Code (`HumanEval+`/`MBPP+`/code verifier screen), Math (`GSM8K`/verifiable math), Indic (`MILU`/Belebele + Indic verifier), plus Forgetting (`forgetting.py`). | `sft/eval_v1.md`, Team 9 `eval_schedule.md` |

### Small SFT Run Evidence (Measured Numbers)
- **`SmolLM2-135M` OCR-2 SFT (`results/small_sft.md`, `results/dt_vs_fft.md`):** equal 400 steps; loss falls cleanly across Full FT, LoRA, and DT; `forgetting.py` verdict pipeline verified (`0.05` bpb limit, `0.01` at-limit mark).
- **7.65B MoE public study (`results/dt_phi_moe.md`, non-capstone):** on `Phi-mini-MoE-instruct` (all 1,319 GSM8K chat): base `55.95%` -> DT `67.10%` (`0.6108%` deleted), LoRA `74.98%`, Full FT `54.36%` (`1e-5`) / `21.83%` (`3e-5`).
- **Hybrid Muon + DT + Activation Recompute stand-in (`results/lab5_dt_muon_recompute.md`):** 2-seed routed MoE stand-in (`full_hybrid_muon` loss `-1.0722`/`-0.9420`, optim share `32–50%`; `dt_adamw` `-0.3458`/`-0.3292`, optim share `8.4–8.9%`; `dt_muon_recompute` gradient parity `<= 1e-6`).

---

## 3. Stage 2 — GRPO / Verifiable-Reward RL

| Setting | Specification | Source / Evidence |
|---|---|---|
| **RL framework & version** | Lab harness: `teams/10-post-training/rl-loop/train.py` (`objective_v1` & `grpo`/`dr_grpo`/`rloo`/`gspo`, native `g5_batch` + `vLLM` sampler hooks). **Measured (pinned):** the small GPU RL run ran on `torch 2.13.0+cu130`, `transformers 5.19.0`, `vllm 0.32.0` (A100 80GB, Modal job image); the same three versions are recorded for the other Nov 15 GPU RL runs (`dt_rl_e4_20261115.md`, `moe_trust_region_note_20261115.md`). The CPU `objective_v1` trainer evidence (`results/objective_v1_evidence.json`, no vLLM) used `torch 2.14.1` and `transformers 5.22.1`. **Target, not measured:** at production scale if a measured bottleneck justifies switching off `rl-loop/train.py`, **`verl` @ `d577845e`** (26 Nov 2026, last `verl` commit matching our `torch 2.13.0` + `vllm 0.32.0` pair; source check confirmed `verl v0.4.1` is incompatible with `vllm 0.32.0` via `vllm<=0.8.5` / removed `worker_base`, and `verl main` moved to `vllm 0.34.0` via `start_reload`; `d577845e` pins `transformers 5.16.1` vs our measured `5.19.0`, which must be resolved in a dedicated canary). Until Team 10 runs a `verl` canary, `rl-loop/train.py` on the measured pin above is the only version set with results. | `rl-loop/train.py`, `rl/objective_v1.md`, `results/code_rl_e1_20261115.md` + `results/fable_20261115_evidence/summary_e1a.json` (`versions`), `results/objective_v1_evidence.json` |
| **Reward functions & verifiers** | Single entrypoint `rl/reward.py:reward(env_id, output) -> (score, info)`. Pools: Code (`#564`, `3,251` train / `255` held-out), Math (`rl-math-omr-aops-v1` `#914`: `108,638` AoPS / `40,801` exact-number after leaving out `608` `#909` v3 hits, sha256 `43a7fc0e...`; drop `8,504` `Nemotron-SFT-Math-v4` overlaps if trained in SFT), Indic (`6/6` `train` `#781` + Hindi `F2` `#932` + `HAWP` candidate). Verifiers: Python/stdio (`rl/verifier.py`, `rl-data/stdio_check.py`), JS/TS/Go, Math (`rl/math/`), Indic (`rl/indic/`), Tool (`rl/tool_call_verifier.py`, `rl/toolresult/`), SWE (`rl/agentic/`, `swe-envs/`). | `rl/reward.py`, `results/rl_data_v1_close.md`, Team 1 `#914`, Team 2 `#938` |
| **Rollout engine** | Small/dry-run-2 scale: `g5_batch` KV-cached batched decoder (**12.8x** speedup on T4: `44.3 s -> 3.45 s`/prompt, `results/b5_sampler_2026-11-23.md`). Production scale: colocated quantized rollout engine (Team 12 `Q8_0`/`FP8` policy copy) + mismatch correction (`rl/fast_rollouts_v1.md`). | `rl-loop/g5_decode.py`, `rl/fast_rollouts_v1.md` |
| **Batch, group size & KL** | `prompts_per_step = 16`, group size `k = 8` (`128` rollouts/step), `max_new = 1,536` (scaling with context), `micro_rows = 1`, `objective_v1`: group-centered advantage without std division, drop equal-reward groups, closed trust-region mask `tr_epsilon = 0.2`, `kl_coef = 0` (reference KL logged for monitoring via `kl_to_start`; `tis_clip = 2.0` enabled when rollout engine differs from trainer precision). | `rl/objective_v1.md`, `rl-loop/config/task11_code_canary.yaml` |
| **Small working RL runs** | (1) `Qwen2.5-Coder-7B-Instruct` (`results/small_rl.md`): 60 steps, train reward `0.299 -> 0.944`, held-out pass@1 **`0.151 -> 0.251`**. (2) DT-then-RL 3-seed CPU rehearsal (`results/dt_then_rl.md`): held-out toy reward **`0.4268 -> 0.6383`**, 348,469 deleted weights held at zero. (3) KAS V2 staged wrapper log (`jobs/2026-11-26-dt-then-rl-staged.log`): 3 scripted updates, 283 deleted entries at zero. | `results/small_rl.md`, `results/dt_then_rl.md` |
| **Team 8 RL metrics feed** | Canonical `rl_feed.jsonl` emitted by `rl-loop/metrics_feed.py` (verified against Team 8 ClickHouse loader in `test_lab5_team8_and_muon_resume.py`): Team 8 `metric_list_v1.yaml` names (`train_reward`, `reward_per_env`, `entropy`, `mismatch_k3`, `mismatch_abs_logratio`, `gradient_norm`) + Team 10 fields (`step`, `heldout_reward`, `heldout_reward_quant`, `mixed_group_frac`, `rollout_tok_s`, `idle_s`, `optim_step_s`, `optim_step_share`, `step_s`, `kl`, `peak_vram_gb`, `quant_scheme`, `quant_refresh_s`, `router_checksum_ok`). | `rl-loop/train.py`, `rl-loop/metrics_feed.py` -> **Team 8** |

---

## 4. Forgetting vs Learning Separation (Design Task 5)

To separate genuine task learning from catastrophic forgetting, Team 10 enforces a **two-signal gate** (`sft/tests/forgetting.py`):
1. **Pre-training retention (Team 10):** Held-out bits per byte (`heldout_v1`, 15 slices including English, Code, and 10 Indic languages) measured in Team 9's exact `bfloat16` autocast rule (`capstone/forget_bpb_kept.py --dtype auto`). Failure threshold: `delta_bpb > +0.05` (`±0.01` flagged at limit).
2. **Firewalled general capability (Team 9):** Team 9's watcher scores base vs post-trained checkpoints on `ARC-Challenge` (500) and `HellaSwag` (400) in `bfloat16`, handed through `capstone/watcher_rows_to_report.py` (`primary: true` `acc_norm`, scaled to `[0, 1]`, checkpoint SHA-256 verified). Failure threshold: drop exceeding `max(2 * combined_stderr, 0.01)`.
3. **Task learning signal:** Measured separately on held-out SFT eval NLL, chat-format validity, closed-turn rate, and held-out verifiable RL pass rate (strictly firewalled from training pools).

---

## 5. Waste Elimination & Compute Discipline (Design Task 6 + Lab 5 Rules)

- **Share base weights across arms:** `capstone/dryrun2_dt_compare.py` measures base-model eval/forgetting **once** (`--no-before` on LoRA and DT) and reads one immutable base checkpoint across all three arms.
- **Cache rollouts & never rerun unchanged arms:** `rl-loop/train.py` saves step-level `rl_state/` checkpoints (and preserves `rl_state/` if final weight export fails so a rerun resumes without repeating training or rollouts); SFT/RL arms write independent `out/sft_<arm>/` folders keyed by input SHA-256 manifests and skip lists.
- **Rate, memory, idle & optimizer reporting:** Every run logs `tokens/s`, peak GPU memory, `optim_step_share`, and phase-synced wall times (`rollout`, `reward`, `old_logprobs`, `train`, `idle`).

---

## 6. Cross-Team Connections & What Is Missing

| Interface | Partner | Format / Check | Current Status & Gaps |
|---|---|---|---|
| Data requests -> Candidate SFT/RL data | Teams 1 & 2 | `docs/data_request_teams1_2_v1.md` -> `parquet`, `pack_table`, F2 | Team 1 replied (`#914`: `rl-math-omr-aops-v1` built + 16 SFT/long-context sources pinned); Team 2 replied for Hindi (`#938`, `#932` F2). **Missing:** `OCR-2` `#565` question rebuild, `xlam-60k` gated access, Hindi `F4`/`F5`, and **remaining 8–9 Indic languages (`te, kn, bn, mr, gu, ml, or, pa`)** |
| Special-token confirmation | Team 3 | `release/SPECIAL_TOKENS.md`, `e6b93a93...` | **Merged on `upstream/main` (`#873` Option (a))** and synced in `special-tokens/special_tokens_v1.md` |
| Quantized rollout policy | Team 12 | `vLLM W8A16` / `Q8_0` copy + agreement & KL report (`#894`, `#908`, `#965`, `#889`) | **`#908` merged; `#965` TSAI-approved; `#190`, `#192`, & `#193` (`results/dt_quantized_base.md`) landed:** **`vLLM W8A16` (`k3=0.0012`, `0.80%` outside, `0%` steps `> 0.05`) locked for batched GPU and `llama.cpp Q8_0` (`0.0071`/`0.0018`, `0%` steps `> 0.05`) for single-stream GGUF**; `vLLM W4A16` (`0.1186`, `100%` steps `> 0.05`) rejected and `llama.cpp Q4_K_M` conditioned as model/domain-dependent (`0.0734` balanced / `0.0739` first-48 on `sarvam-1`; borderline `0.0468` with `35.7%` steps `> 0.05` on `Qwen2.5-Coder-1.5B`). **Missing:** externally staged `vLLM W8A16` (`1.8 GB` + `sha256` manifest) / quantized copy for live GRPO run |
| Mini-benchmark & held-out sets | Team 9 | `train.rollout_check` (`rl-loop/rollout_check.py`), `eval_mini_v1` | Firewall-safe `train.rollout_check` (`#188`, `#191`) wired (`weights` out / `score.json` in) + watcher/bridge verified (`#861`); **`#929` TSAI-approved** (`ARC-Easy`/`HumanEval`/`MBPP` cleared as label-only diagnostics; `rollout_check.py` reads hashes dynamically and never pins them); `HAWP` passed v2 & v3 decontam (`#909`, `0/2,336`). **Missing:** upstream merge of `#929` and live Tier B rows on `dryrun2-1234` kept arms |
| RL metrics dashboard feed | Team 8 | `rl_feed.jsonl` (`rl-loop/metrics_feed.py`) | Schema locked (`metric_list_v1.yaml` + Team 10 additions, verified by `test_lab5_team8_and_muon_resume.py`). **Missing:** live GPU dry run 2 RL metrics stream |
| Plan & licences for model card | Team 11 | `post_training_plan_v1.md`, `licences/licence_table.md` | Delivered (`#878`, `#179`, `#183`, `#189`); TSAI 28 Nov Rule #1 confirmed NC/ND/unstated licences allowed (record source + generator/licence). **Missing:** remaining 9 Indic language licence rows & final dry run 2 SFT/RL method numbers |
| Dry run 2 GPU execution | TSAI | `jobs/2026-11-28-g10-dryrun2-staging-recipe.md` | **Missing:** TSAI staging of OCR-2 shards `0–3` + RL pools and Docker runner fix on job machine |

---

## 7. Open Cross-Team Dependencies & Action Requests (29 Nov)

| Partner | Open Dependency | Action Requested |
|---|---|---|
| **Team 1 (Data A)** | `OpenCodeReasoning-2` `#565` question rebuild; `Salesforce/xlam-function-calling-60k` Hub gated-access staging; SFT `pack_table` rows (`#914` `sft-oasst2` §3.1 profile & `8,504` `Nemotron-SFT-Math-v4` overlap `doc_id`s `2ae9b359...` delivered) | **TSAI ruled `xLAM-function-calling-60k` allowed for training (29 Nov 2026) — keep in required v1 SFT list** (record `"mixed generators: Mixtral and DeepSeek-V2-Chat, no per-row column"` + Apache-2.0 / DeepSeek Model License); Team 10 freezes final non-Indic SFT subset list Mon 30 Nov; drop the `8,504` overlap `doc_id`s from RL if `Nemotron-SFT-Math-v4` is staged in SFT. |
| **Team 2 (Data B)** | Indic SFT + RL inventories for the remaining **8–9 languages (`te, kn, bn, mr, gu, ml, or, pa`)**; Hindi `F4` & `F5` RL templates; `#932` (`hi_f2_words_to_digits`) second-reader OK; `aya_collection` Hindi count (`#399`) | Deliver language inventories + `pack_table` rows for `te, kn, bn, mr, gu, ml, or, pa` (due Mon 30 Nov), review PR `#932`, and supply human `F4`/`F5` Hindi templates. |
| **Team 8 (Monitoring)** | Live GPU `dryrun2-1234` RL feed confirmation (`rl-loop/metrics_feed.py`) | Confirm ingestion of G10's added fields in `rl_feed.jsonl` (`metric_list_v1.yaml` core fields already verified against `clickhouse/load_jsonl.py`) ahead of the GPU `dryrun2-1234` RL run. |
| **Team 9 (Evaluation)** | Upstream merge of TSAI-approved `#929` (`minibench_v1`); Tier B watcher rows (`HAWP` `#909` already cleared `0/2,336`) | Merge `#929` (so we unskip the live `minibench_compare.py` test in `test_rollout_check.py`) and score `dryrun2-1234` kept SFT/RL arms. |
| **Team 12 (Quantization)** | Live quantized policy copy (`vLLM W8A16` 1.8 GB folder staged outside Git with `sha256` manifest) for Design Task 4 GPU GRPO | Merge TSAI-approved `#965` and hand over the externally staged `vLLM W8A16` checkpoint + `sha256` manifest (and merge `#889`). |
| **TSAI** | Staging 7 dry-run-2 files (`#564`/`#565`); Docker runner fix; `#875` `optim.py:78` fix; licence rulings (`rl-math-stack-overflow`, `HAWP`, `hindichat`, `hindi_instruction_set_187K`, `indic-instruct` `wikihow`/`anudesh`/`hh-rlhf`/`lm_sys`) | Stage inputs + fix Docker runner and rule on the `needs TSAI decision` rows in `licences/licence_table.md`. |
