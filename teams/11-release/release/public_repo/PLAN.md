# Release plan for the combined public repository

**Date:** 9 Dec 2026
**Owner of this file:** Release

This plan says what the public repository holds: its layout, its licence, its README, and what each team folder becomes. The tool `public_repo.py` checks the plan against main and builds the repository. The list of paths is `layout.json`.

## Source

The public repository is built from the lab repository, `era-v5-lab`, branch `main`. Main is the one code base that TSAI maintains and that students see (TSAI, 5 Dec 2026).

- No file comes from another repository.
- TSAI names the commit of main. The tool takes every file from that commit only: `public_repo.py --commit <sha> --out <folder>`.
- The tool takes files only from `teams/`, plus the README in `root_files`. A path outside `teams/` never goes in by accident.

## What is taken and what is left out

The counts are from main `33f1b039`.

| Group | Files | Where the reason is |
|---|---:|---|
| Taken: the paths in `layout.json` | 4,083 | What each team folder becomes, below |
| Left out: a hardware name | 33 | `left_out` in `layout.json`, and What stays out for now, below |
| Left out: held back until TSAI decides | 226 | The same |
| Left out: a person's name | 35 | The same |
| Left out: not needed, as the owner team says | 61 | The same |
| Not on the take list | the rest of the 11,513 files in `teams/` | They stay in the lab repository |

The paths outside `teams/` stay in the lab repository:

| Path on main | Why it stays out |
|---|---|
| `README.md` | It tells students how to work in the lab. `combined_readme_v0.md` becomes the public `README.md` |
| `diagnosis/` | The data diagnosis of the students. Its folder names are their accounts |
| `.github/`, `tools/`, `tests/`, `docs/` | The GitHub settings and pull request checks of the lab, with their tests and examples |
| `JOB_REQUEST.md`, `notebooks/` | How a team asks TSAI for a run, and a smoke test of the lab |
| `.gitignore` | A file of the lab repository |

## Layout

- The public repository has `README.md` and `SHA256SUMS` at the top, and the team folders under `teams/`. It gets `LICENSE` and `NOTICE` when TSAI decides.
- Folder names do not change. Code files on main name their paths as `teams/<NN>-<name>/...`, so a new name would break them.
- Only the listed paths go in. Every other path stays in the lab repository. A new file on main outside the list never becomes public by accident.
- The public repository starts from a fresh export, without the git history of the lab repository ([TSAI review](https://github.com/theschoolofai/era-v5-lab/pull/1285)).

## What each team folder becomes

| Team folder | Becomes | What goes in |
|---|---|---|
| `01-data-a` | Cleaning, duplicate removal and the shard writer | `pipeline`, `spec_v1`, `spec_v1_1`, `spec_v1_3`, `spec_v1_4`, `spec_v1_5`, `dedup`, `shards`, `tests`, `mix`, `supply`, `quality`, `harmtest`, `rules`, `data_kinds`, and five tools |
| `02-data-b` | Indian-language rules and the share of each language | `indic_rules`, `mix`, `romanised`, `filters`, `audit`, `supply`, `quality`, `waste`, `pipeline`, `registry` |
| `03-tokenizer` | The frozen tokenizer and its checks | `release`, `harness`, `train`, `v0`, `v1`, `jobs`, `results`, `counts`, `COMPARE.md` |
| `04-ke2` | The output head with its tests, the converter of .txt sources, the raw-bytes study and the records that the tests check | `src`, `tests`, `fixtures`, `handoff/kas_v2_fold`, `txt_pieces`, `raw_bytes`, `output_shape.md`, `results/bf16`, `results/collisions_summary.csv`, `results/decode_ref/summary.json`, `results/proof_checks.json`, `results/tables` |
| `05-architecture` | The model configuration and the training code | `configs`, `harness`, `tests`, `production/router_mtp.py`, and three run records that kept code reads |
| `06-performance` | The loader and the fast training parts with their tests | `dataio`, `models`, `kernels`, `correctness`, and one job script |
| `07-infrastructure` | Checkpoints, job queue and health checks | `ckpt`, `common`, `queue`, `health`, `launch`, `slurm`, `metrics`, `adr`, `jobs/restore_test` |
| `08-monitoring` | Dashboards and alarms | `alarms`, `clickhouse`, `grafana`, `metrics_logger`, `metrics` |
| `09-evaluation` | The benchmark check of the training text and the checkpoint scorer | `decontam`, `fingerprints`, `harness_lab`, `harness`, `val_bpb` |
| `10-post-training` | Tuning code (SFT, RL, Deletion Tuning), the RL verifiers, the chat format, the post-training benchmark and the licence table | `sft`, `rl-loop`, `rl`, `rl-data`, `dt`, `capstone`, `eval`, `chat-format`, `special-tokens`, `licences`, `tests`. `rl-loop` has no trainer until the held-back files return |
| `11-release` | Style checker and the public texts | `style`, `checks`, `model_card`, `release` |
| `12-quantization` | Quantization, export and the Ollama path | `scripts`, `ollama`, `tokenizer`, `quantize` |

`layout.json` also takes seven single files that the README names, and names the five tools and the job script of Performance. Each team lead confirms the row of the team, or sends a change. Main is the code base that TSAI maintains, so these rows are the build.

## What stays out for now

The checker fails, and builds nothing, when a file that goes in breaks one of these two rules ([TSAI review](https://github.com/theschoolofai/era-v5-lab/pull/1285#pullrequestreview-6171124889)):

| Rule | What the checker looks for | Files left out | They come back when |
|---|---|---|---|
| No hardware names | GPU and CPU model names, laptop names and cloud machine types, in every file | 33 | The owner team writes the hardware type only |
| The KAS head code is held back | The name in a path, and code that defines or uses the parts of the head | 101 | TSAI decides |

The checker also finds a short GPU name without a word such as GPU next to it. 14 files use the same short word for a test or a task. `layout.json` lists them under `short_words`, and the checker still looks for every other hardware name in them.

Three of KE2's `.npz` files in `results/tables` match a hardware name by chance, inside compressed bytes. `layout.json` lists them under `allow_hardware`, each with its sha256. The checker passes such a file only while it is binary and has that sha256, so a changed file fails again.

Two files of KE2 came back on 9 Dec 2026, because KE2 now writes the hardware type only ([#1734](https://github.com/theschoolofai/era-v5-lab/pull/1734)). The third, `src/arch/screen_arch.py`, gives details of the model design, so it is held back until TSAI decides ([TSAI review](https://github.com/theschoolofai/era-v5-lab/pull/1754#issuecomment-7556150607)). The head rule does not catch it. On the same day, [#1746](https://github.com/theschoolofai/era-v5-lab/pull/1746) brought three Post-training files that use the head, so `layout.json` holds them back. KE2's answer on #1700 holds back 16 more files that use code waiting for TSAI's decision ([comment on #1700](https://github.com/theschoolofai/era-v5-lab/pull/1700#issuecomment-7561583082)). So 108 files were held back on 9 Dec 2026.

Four files of Architecture came back on 10 Dec 2026, because Architecture now writes the hardware type only ([#1780](https://github.com/theschoolofai/era-v5-lab/pull/1780)).

Three files of Quantization came back on 15 Dec 2026, because Quantization now writes the hardware type only ([#2029](https://github.com/theschoolofai/era-v5-lab/pull/2029)). They are `ollama/README.md`, `quantize/parts/README.md` and `quantize/parts/results/kl_olmoe.json`, so the public repository has the Ollama instructions again.

`layout.json` lists each file. A new file that breaks a rule makes the checker fail until it is fixed or listed. The second rule also holds back code that only uses the head, such as `train_week2.py`. So the public repository does not train a model before the decision. TSAI may narrow the rule in `layout.json`.

35 more files stay out because they name a person. Public text names teams only. Release found them by hand, so a new one does not make the checker fail. The scrub list finds names from the commit authors of main, so it misses a name that no author has. Each owner team checks its own files for names.

The checker also fails on an access key, a private key, a signed link or an e-mail address.

45 pilot and evidence files of Post-training stay out, as the team asked.

Compiled Python files never go in.

A file over 5 MB also makes the checker fail. One file is allowed by name: `teams/03-tokenizer/release/tokenizer.json`. The checker compares its sha256 with the one in `layout.json`, which is the frozen p1536 ([TSAI comment](https://github.com/theschoolofai/era-v5-lab/pull/1285#issuecomment-7381852156)).

## Licence

TSAI decides the licence of the code. Main has no `LICENSE` file today. Five files hold code of others, and their notices must stay:

| File | Notice in the file |
|---|---|
| `teams/06-performance/kernels/triton_cce.py` | Apple, with its own licence text |
| `teams/06-performance/kernels/triton_liger.py` | LinkedIn, BSD 2-Clause |
| `teams/05-architecture/harness/week2/optim.py` | Its plain Muon loop comes from Performance's `models/optim.py`, so nanochat, MIT ([comment](https://github.com/theschoolofai/era-v5-lab/pull/1285#issuecomment-7576466043)) |
| `teams/06-performance/models/optim.py` | nanochat, MIT |
| `teams/10-post-training/dt/mask.py` | agentic learning ai lab, MIT. The licence text is in `dt/LICENSE.upstream` |

Release found the other four by a search for licence words. Each team confirms that its folder has no other code of others. `NOTICE` then lists them. The licences of the data are in `teams/10-post-training/licences/licence_table.md`, and those of the model are TSAI's decision. Architecture's `tests/r3_pin/` holds model files built from the course's V4 model code, so their licence goes with that decision.

## README

`combined_readme_v0.md` becomes `README.md`. The tool checks that every path it names is in the public repository.

## Before TSAI publishes

| What is left | Owner |
|---|---|
| The licence of the code, and where the repository is published | TSAI |
| Confirm the row of the team folder. Data B ([comment](https://github.com/theschoolofai/era-v5-lab/pull/1285#issuecomment-7382599146)) and Data A ([comment](https://github.com/theschoolofai/era-v5-lab/pull/1285#issuecomment-7383779609)) confirmed theirs. So did Tokenizer, Post-training ([comment](https://github.com/theschoolofai/era-v5-lab/pull/1285#issuecomment-7385581815)), Evaluation ([comment](https://github.com/theschoolofai/era-v5-lab/pull/1285#issuecomment-7404736115)) and Architecture ([comment](https://github.com/theschoolofai/era-v5-lab/pull/1285#issuecomment-7576466043)) | Each other team lead |
| Names of people: remove them, or leave the files out | The owner teams in `layout.json` |
| Hardware names: write the type only | The owner teams in `layout.json` |
| The held-back head: which files come in | TSAI, KE2 |
| Data A's data card, when it is approved, and `onboarding`, after #974 | Data A, Release |
| Tests that fail in the built folder: see below | Data B, Monitoring, Evaluation, Post-training, Release |
| Paths that kept code names and the list leaves out: take them in, or say that they are not needed | Each owner team |
| Kept code that imports a module that stays out: bring the module in, or leave the file out. See below | Each owner team |
| The placeholders of the README | The teams that the README names |
| The README names the `manifest.json` of `jobs/evidence/2026-11-15-dryrun1-full`, which has a hardware name. Architecture writes the type there, or the README drops the path | TSAI, Architecture |

Run `public_repo.py --list` for the file names. The tool does not judge the text of a file.

The scrub list, `teams/11-release/records/public_repo_scrub_list.md`, names each file to clean, what to clean, its line and its owner team. It covers hardware names, names of people, machine names, account ids and ARNs, IST time stamps and home folder names. It gives a rule and a count for run results. `public_repo.py --scrub <file>` writes it, with the patterns in `scrub_patterns.json`. Both stay in the lab repository, because they name people and machines.

## How it is built and tested

- Every file comes from one commit, so a change that is not committed never goes in. `SOURCE_COMMIT` records the commit and the sha256 of the list.
- `public_repo.py --list` checks main and writes nothing. It fails unless these are 0: layout problems, hardware names, held-back files, large files, and keys, signed links and e-mail addresses.
- `--list` also lists each kept Python file that imports a module that stays out. Such a file stops with an import error in the public repository. This list does not make the checker fail, because the owner team decides each file.
- `--out` builds only when the check passes. Otherwise it prints "not built".
- `--smoke` runs on a copy of the built folder. Every Python file must compile, and the commands in `layout.json` must pass.
- Release also ran tests of four other folders in the built folder on 3 Dec 2026. Some fail there:

| Tests in the built folder | Passed | Failed |
|---|---|---|
| `02-data-b/quality` | 102 | 1 |
| `08-monitoring/alarms` | 258 | 4 |
| `09-evaluation/decontam` | 188 | 4 |
| `10-post-training/tests`, two files | 10 | 5 |

The first three pass in full on main, so they need files that stay out. They join the smoke tests when those files come in.

On main `33f1b039`, 168 kept Python files import a module that stays out:

| Team folder | Files |
|---|---:|
| `10-post-training` | 111 |
| `06-performance` | 31 |
| `09-evaluation` | 8 |
| `02-data-b` | 4 |
| `04-ke2` | 4 |
| `08-monitoring` | 3 |
| `12-quantization` | 3 |
| `01-data-a` | 2 |
| `07-infrastructure` | 2 |

Most of them import held-back code, such as `train_week2.py`, `week2/model.py`, Performance's `models/gpt.py` or Post-training's `sft/bench/train.py`. Others import a folder that the take list leaves out, such as most of Performance's `perfkit`. The check matches the names of modules, so the owner team confirms each file. It skips an import in a try block that goes on without the module. Since 12 Dec 2026 it also knows a folder without `__init__.py` as a module, as Python does, so it finds an import such as `from timing import ...` ([#1868](https://github.com/theschoolofai/era-v5-lab/pull/1868)).

When a kept package is there, the check also looks for each module under it that the import names, such as `models.gpt`. Before 9 Dec 2026 it looked only at the package, so the old count of 159 left out such files.

Performance keeps three files of `perfkit`: `__init__.py`, `regions.py` and `timer.py`. Nine runtime files in `models` and `kernels` import `perfkit`. The eight that go in need only these ([#1700](https://github.com/theschoolofai/era-v5-lab/pull/1700#issuecomment-7544146852)). The ninth, `models/gpt.py`, is held back until TSAI decides. TSAI decides whether the rest of `perfkit`, the benchmark harness, goes in.

KE2 answered for each of its files ([comment on #1700](https://github.com/theschoolofai/era-v5-lab/pull/1700#issuecomment-7561583082)). `src/bench_arch_step.py` goes in as it is, because its `v5` is the review checkout given with `--review-root`, not a lab module. `results/tables`, the frozen byte table that the kept tests read, goes in too.

Architecture answered for each of its files ([comment on #1700](https://github.com/theschoolofai/era-v5-lab/pull/1700#issuecomment-7576466365)). 55 files wait for TSAI, with the held-back modules that they import. 13 files are not needed, so they stay out. `production/router_mtp.py` goes in for its test. So do three run records that Monitoring's kept code reads: `experiments/evidence/run_b/metrics.jsonl`, and the `metrics.jsonl` and `commits.jsonl` of `results/dryrun2-1234`.

23 more files of Architecture import one of these files, directly or through another of the 23. They wait for TSAI too, as Architecture answered ([comment on #1794](https://github.com/theschoolofai/era-v5-lab/pull/1794#issuecomment-7584348869)). So 186 files were held back on 10 Dec 2026.

On 11 Dec 2026, KE2 answered for five more files ([comment on #1700](https://github.com/theschoolofai/era-v5-lab/pull/1700#issuecomment-7615536899)). Each one imports code that stays out, so all five are held back until TSAI decides. Architecture says that two more tests are not needed. They are `tests/test_fp8_expert_matmuls.py` from #1015 ([comment on #1794](https://github.com/theschoolofai/era-v5-lab/pull/1794#issuecomment-7613227925)) and `tests/test_lab6_tst_contract.py` ([comment on #1700](https://github.com/theschoolofai/era-v5-lab/pull/1700#issuecomment-7616215382)). So 191 files were held back on 11 Dec 2026.

On 12 Dec 2026, two new tests use held-back code, so they are held back until TSAI decides. Performance's `correctness/test_head_sampled_sparse_ignore.py` ([#1840](https://github.com/theschoolofai/era-v5-lab/pull/1840)) uses the parts of the head. Architecture's `tests/test_week2_exposure_async_failure.py` ([#1831](https://github.com/theschoolofai/era-v5-lab/pull/1831)) imports two held-back tests, as in Architecture's answer on #1794. So 193 files were held back on 12 Dec 2026.

On 14 Dec 2026, 24 more files are held back until TSAI decides. Architecture asked for 21 of its tests ([comment on #1822](https://github.com/theschoolofai/era-v5-lab/pull/1822#issuecomment-7693653678)). 20 of them import held-back code, such as `train_week2` or `week2.model`, and `tests/test_head_mode_vocab_limit.py` names the head. KE2's `correctness/test_head_sampled_candidate_reuse.py` in Performance's folder ([#1841](https://github.com/theschoolofai/era-v5-lab/pull/1841)) uses the parts of the head ([comment on #1822](https://github.com/theschoolofai/era-v5-lab/pull/1822#issuecomment-7688680439)). Quantization's `scripts/kas_dense_head.py` and `scripts/test_kas_dense_head.py` ([#1890](https://github.com/theschoolofai/era-v5-lab/pull/1890)) have the name of the head in their paths. So 217 files were held back on 14 Dec 2026.

On 15 Dec 2026, nine more files are held back until TSAI decides. KE2's `tests/test_kas_every_id.py` ([#1998](https://github.com/theschoolofai/era-v5-lab/pull/1998)) has the name of the head in its path, and KE2 held it back itself. Performance held back the two new tests of [#1899](https://github.com/theschoolofai/era-v5-lab/pull/1899) itself, as #1799 does. Five new Architecture tests import `train_week2`, so they follow Architecture's rule ([comment on #1822](https://github.com/theschoolofai/era-v5-lab/pull/1822#issuecomment-7693653678)). They are `test_week2_dictionary_table_inputs.py`, `test_week2_final_checkpoint_watchdog.py`, `test_week2_metrics_flush_time.py`, `test_week2_time_cap_hold.py` and `test_week2_validation_start_token.py`. Quantization's `scripts/test_check_head_runtime.py` imports the held-back `check_head_runtime.py`, so it is held back with it ([comment on #1822](https://github.com/theschoolofai/era-v5-lab/pull/1822#issuecomment-7730624668)). So 226 files are held back in all.
