# Role environments

Each role in preflight.py has its own requirements file here. The file names every package the role imports at module level, found by the same scan the preflight uses. A test fails when a role imports a package its file does not name, and the preflight refuses a role that has no file.

| Role | Starts | Packages |
|---|---|---|
| cpu-worker | pipeline workers, no torch | numpy, pyarrow, tokenizers |
| sft | render, splice encode, convert, and the learners sft_job_v1.py and sft_g5.py | numpy, torch |
| rl | rl-loop/train.py | torch, pyyaml |
| trainer | mixture loader | numpy, torch |

`python3 preflight.py --role sft` now fails when torch is missing, because the learner is part of the role.

Not done here: these files are names only. They are not a lock, and no image digest, Python, Torch or CUDA version, or native asset hash is recorded. A role is qualified only after its environment is built once on the target machine from its file, `preflight.py --role <role>` passes there, and one tiny entry-point run (a small SFT step for sft) succeeds. That receipt is a residual until the machine runs it. Backends no role selects (for example vLLM) stay out of every file.

One bound, not a pin: every file that names `tokenizers` writes `tokenizers<1` (#2242). tokenizers 1.0 makes `Tokenizer` a builder with no `encode`, `token_to_id` or `get_vocab_size`, which the lab's callers use, so a machine built from these files must stay below 1.0 until someone ports the callers. The preflight still reads the name as `tokenizers`. `test_preflight_roles.py` checks the bound.
