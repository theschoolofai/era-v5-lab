# G12 Ollama path: the lab model in Ollama, straight from Hugging Face

TSAI's ask (26 Nov 2026): people should download the lab model from Hugging Face and run it in Ollama, which has no
Kronecker (KE2/KAS) embedding. No Ollama change is needed: `../scripts/export_hf.py` folds the Kronecker embedding and
the KAS head **exactly** into a standard Granite MoE Shared model, and Ollama and llama.cpp run that as arch
`granitemoe`.

```
G5 checkpoint --export_hf.py--> HF Granite MoE Shared --package_ollama.py--> <name>-BF16.gguf, <name>-Q8_0.gguf,
                                                                            Modelfiles, README.md (the approved card, `--card`)
                                    ollama run hf.co/<TSAI org>/<repo>:Q8_0
```

| File | What |
|---|---|
| [`package_ollama.py`](package_ollama.py) | HF export -> BF16 + Q8_0 GGUF (frozen tokenizer, forced pre-tokenizer, Gurmukhi vocabulary remap), Modelfiles, `release.json`, and README.md: the approved model card with `--card` (below); `--smoke` runs each file in Ollama and in llama.cpp and requires the same greedy text |
| [`test_package_ollama.py`](test_package_ollama.py) | tests of `--card` and `--ship-rows` (CPU, no model, no network): `python -m pytest teams/12-quantization/ollama/test_package_ollama.py -q` |
| [`remap_vocab.py`](remap_vocab.py) | rewrites token strings so llama.cpp's NFC-only normalization gives the training ids for Gurmukhi; ids never change |
| [`measure_export_gaps.py`](measure_export_gaps.py) | on real text: bits per byte of the checkpoint against the checkpoint without each part Granite cannot carry, and the cost of llama.cpp's tokenization |
| [`stage_texts.py`](stage_texts.py) | stages Wikipedia text (10 languages) for the measurement, once, with network |
| [`run_ollama_job.py`](run_ollama_job.py) | export + measurement + packaging in one command, offline (for the dry run 2 job, once that checkpoint exists) |
| [`smoke_standin.md`](smoke_standin.md) | the whole path on a random checkpoint in dry run 2's shape: Ollama == llama.cpp, remap, fold |

## The model card (`--card`)

Release and Quantization give one card to the public model page (`teams/11-release/release/publish_plan.md`, "One model
card for Hugging Face and Ollama"). With `--card <file>` the packager writes that card as the README.md of the release
folder. From the repository root:

```
python teams/12-quantization/ollama/package_ollama.py ... --out release --model-id <results' model name> \
    --card teams/11-release/model_card/model_card_v0.md --ship-rows ship_rows.json
```

A run with `--card` and a finished card is a real release (the final card run of `publish_plan.md`): `--card` without `--draft-card`, or
`--draft-card` on a card with no placeholder, no TBD/TODO and a complete header (`--draft-card` does not make a finished card a draft). It cannot skip the
release check, needs `--model-id`, and needs ship rows tied to the packaged bytes and to the model (next section). `release.json` records `"release": true`.

- It removes the review record: the `## Review record` heading to the end of the file, and the `---` rule before it
  (a rule line counts only when the line before it is blank). The review record must be the last section, and no heading
  that starts with "Review record" may be left: otherwise the packager refuses.
- It adds the file table (file, format, size in GB, full sha256) at the end of the "What is released" section: before
  the next heading of level 1 or 2, and before a closing `---` rule of that section if it has one (again: a rule line
  after a blank line). Headings are ATX (`## Title`, up to 3 leading spaces), outside code fences and `<!-- -->`
  comments; **setext headings** (a text line over `---` or `===`) **are not recognised**: the card uses ATX headings.
  It changes no other text. It applies no Unicode normalization (not NFC, not NFKC), so Indic
  text stays as TSAI approved it; only a byte order mark and line ends are changed (CRLF and a lone CR become LF; the
  README is written with LF).
- The metadata header (license, language, pipeline_tag, tags) is the card's own. The packager adds nothing to it: the
  licence is TSAI's decision. The header must open and close with exactly `---` (no trailing space, as Hugging Face
  reads it), and each of the four keys needs a value (`license:` with nothing after it, or `""`, `~`, `null`, `[]`, `{}`, is refused).
- It refuses, with exit 1, before it creates `--out` or converts anything: a card that is missing, empty or not UTF-8;
  that has none, or more than one, "## What is released" heading; whose review record is not the last section or leaves
  a heading that starts with "Review record"; that has no metadata header with those four keys and a value for each; or that still has a
  `[... waiting for ...]` placeholder, with any label (`[sha256: waiting for TSAI]`, `[text: still waiting for X]`), also
  when it wraps over lines (the count and the first one are in the message). The check ignores the review record, which
  quotes one.
- A second placeholder check (TSAI, #1014): a whole-word, upper-case `TBD` or `TODO` (also `[TBD]`, `TBD:`; not `tbd`,
  `to do` or `TODOS`) outside code fences and comments, in the published part (the metadata header too, so `license: TBD`
  counts). Strict mode refuses and names the token and the first line numbers; `--draft-card` warns.
- `--draft-card` (only with `--card`) turns the header, placeholder and TBD/TODO refusals into warnings and prints the
  number of placeholders left, to try a draft of the card. The README.md of such a run is not for upload.
- `release.json` has a `card` entry (`source`, `sha256` of the file, `draft`, `placeholders` (`waiting for`),
  `other_placeholders` (TBD/TODO), `review_record_removed`); it is `null` without `--card`. `source` is the card's file name, or its path inside this repository (for example
  `teams/11-release/model_card/model_card_v0.md`), never a path outside it: `release.json` is uploaded.
- Without `--card` the packager writes its own draft card, as before, and prints a note that it is not for upload. It
  has text and numbers TSAI has not approved for the model card. The note is printed again as the last line of the run
  and on stderr, so a long `--smoke` output does not bury it; `"card": null` in `release.json` marks it for machines.
- `run_ollama_job.py` does not pass `--card`: its release folder has the packager's own README. The release README comes
  from running `package_ollama.py` again on the job's folder, with `--card`: the same `--hf-dir` (`<work>/hf_export`),
  `--tokenizer`, `--name`, `--repo` and `--out` (`<work>/release`). The GGUF files are then reused, not converted again
  (`_sources.json` holds the sha256 of the export and of the tokenizer used; the files are kept only if both are
  unchanged, and a different `--name` makes new files); only `README.md`, `release.json` and the Modelfiles are
  written again, and the copies in the job's `--out` folder stay as they were until copied over.
  The rerun needs the same release-check option as the job (`--ship-rows` or `--skip-ship-check`, below); `release.json` is
  rewritten with that run's `ship_check` record (`{"checked": true, "ship_rows", "ship_rows_sha256", "results", "rule_version",
  "formats", "model_id", "model_revision", "model_identity", "model_identity_checked", "bytes"}`, or `{"checked": false, "skipped": true, "reason"}`) and `"release"`.
  The rerun with a finished `--card` is a real release, so the job's `--skip-ship-check` cannot be repeated there (see "The order for the real checkpoint" below).
  A rerun with a `--formats` list without `BF16` deletes `<name>-BF16.gguf` and `Modelfile.BF16` from the folder at its
  end, also ones the job made (`if "BF16" not in a.formats: bf16.unlink()`); asking for `BF16` again converts the export
  again. Use the job's own list (the default, `BF16 Q8_0`) to keep both files. A `.gguf` or `Modelfile.<format>` of another
  format left in the folder by an earlier run makes the packager refuse (exit 1, nothing changed), because it would sit next
  to a `release.json` that neither checks nor lists it: remove it or add its format to `--formats`.

## The release check (`--ship-rows`, on by default)

TSAI's follow-up on #1104 and #1140: do not package a format whose ship-table row does not pass, and do not let a run skip
the check by leaving a flag out. [`../eval_wide/ship_check.py`](../eval_wide/ship_check.py) recomputes every row of a results
folder from the per-item files and writes `ship_rows.json`. `package_ollama.py` needs either `--ship-rows` or an explicit
`--skip-ship-check "<reason>"`; with neither it refuses (exit 1, nothing created) and says how to produce the file.

With `--ship-rows` it refuses (exit 1, before anything is created) a requested format that has no row, whose row is `fail` or
`not-eligible` (check 4 in warn mode or another check-3 limit in the guard, no guard record, or a task not on its full split),
whose per-item files no longer have the recorded sha256, or whose verdict a recomputation does not reproduce. BF16 is checked
as the base. `release.json` records `"ship_check": {"checked": true, "ship_rows" (file name), "ship_rows_sha256", "results" (the
results folder from the repository root, else its name), "rule_version", "formats", "model_id", "model_revision", "model_identity", "model_identity_checked",
"bytes"}` and, at the top level, `"release"` (below).

```
python teams/12-quantization/eval_wide/ship_check.py <results folder> --base bf16 --out ship_rows.json   # --out: leaves a committed results folder unchanged
python teams/12-quantization/ollama/package_ollama.py ... --formats BF16 Q8_0 --ship-rows ship_rows.json
```

`<results folder>` is one model's folder of per-format folders (`eval_wide/results/raw/<model>/`, `e2e/results/<model>/`).
The file records the folder relative to itself or to the repository root; for a folder outside the repository, or one that moved, pass `--ship-results-dir <folder>` to the packager.
The rule is `../docs/bitwidth_proposal.md` (limits are pinned to it by `eval_wide/test_ship_check.py`).

**The order for the real checkpoint** (the rows must describe the very files that are packaged):

1. *Pre-score build.* Run the packager on the final export with `--skip-ship-check "pre-score build"` and no final card (a draft card with placeholders and `--draft-card` is fine) to
   make the GGUFs (BF16, Q8_0, and Q6_K if it ships). It records `"release": false`.
2. *Score exactly those files* with `eval_wide/` (guard checks at their defaults, full splits), recording each GGUF's sha256 and the model name and revision in an e2e `chain.json`
   (the e2e notebook does this). `run_wide_gguf.py` itself writes only `gguf_bytes` today, so **today only an e2e `chain.json` can give a scored sha256, and so only an e2e chain can
   pass a real release.** (Recording `gguf_sha256` in `run_meta` is planned, not built.)
3. Run `ship_check.py <results folder> --out ship_rows.json` (it reads the chain from the folder).
4. *Final run:* the same `--hf-dir`, `--tokenizer`, `--name` and `--out` (the pre-score GGUFs are reused), with
   `--card <final card> --ship-rows ship_rows.json --model-id <the model name in the results> [--model-revision <revision>]` and no skip. A GGUF whose sha256 is not the scored one is
   refused (and deleted), so a rebuild that is not byte-identical to what was scored cannot be released.

**`--skip-ship-check "<reason>"`** is for a stand-in or draft run that has no per-item scores: a stand-in with random weights, a dry run before
the checkpoint is scored (for example the pre-score build), or a rehearsal with a draft card that still has placeholders (`--draft-card`). The reason must be one printable line of 1 to 200 characters (else exit 2, nothing created); it is printed at the start (stdout and stderr) and again at the end (stderr), and recorded as `"ship_check": {"checked": false, "skipped": true, "reason": ...}` in `release.json`.

**A real release cannot skip (TSAI's follow-up on #1140).** A run is a real release when it has `--card` and a finished card: `--card` without `--draft-card`, or `--draft-card` on a card with nothing left to warn about.
Then `--skip-ship-check` is refused (exit 2, nothing created) and `--model-id` is required (exit 2); `--name` stays the file and Ollama name. `--ship-rows` must also tie the check to the
bytes and the model:

- **Bytes.** `ship_check.py` records per format the sha256 of the GGUF that was *scored* (`scored_gguf`), read from the e2e
  `chain.json` in the results folder (or `--gguf-sha256-from <chain.json>`, a file inside the folder) or from `run_meta.gguf_sha256` in a format's
  `summary.json` (no run writes that field yet). The packager hashes every GGUF it builds or finds in `--out` and refuses (exit 1) a format whose sha256 differs from the
  scored one: same format name, other bytes. The refused GGUF and its Modelfile are deleted, and every run first deletes an earlier run's `release.json`, `README.md` and `smoke.json`
  from `--out`, so a refused run leaves no record of another run next to the files. `release.json` records per format `"bytes": {"scored_gguf_sha256", "bytes_checked"}`.
  A format with no scored sha256 in the file is refused in a real release ("the check ties to the format name only"); in any other run it is
  allowed and recorded with `"bytes_checked": false`. `run_wide_gguf.py` writes only `gguf_bytes`, so older runs and any run outside an e2e chain have no scored sha256; nothing is invented for them.
- **Model.** The file's `model_identity` (`name`, `revision`, from the chain and from every `run_meta.model` / `model_revision`) is compared with
  `--model-id` (outside a real release the default is `--name`; the Hugging Face name or its last path part, any case) and with `--model-revision` when both sides have a
  revision; a mismatch is refused, so another model's rows cannot admit this model's formats. A file that names no model is refused in a real
  release, and when the file has a revision a real release needs `--model-revision`. `release.json` records the compared `model_id` and `model_revision`. The identity and the chain are re-read when the packager recomputes the rows, so editing them in `ship_rows.json` is refused too.

`ship_rows.json` is schema `ship_rows/2`; a `/1` file is refused (run `ship_check.py` again). The packager also prints each `notes` entry of a
passing row (for example "mmlu: interval excludes zero ..."; the verdict is unchanged).

`run_ollama_job.py` takes the same options, applies the same checks before its long steps (also `--ship-results-dir` needs
`--ship-rows`; `--skip-ship-check` is refused and `--model-id` required with a finished card, also with `--draft-card`), prints the skip warning to stderr at the start,
passes them on (with `--card`, `--draft-card`, `--model-id`, `--model-revision`), and adds `release` and `ship_check` to its final JSON; it
needs one of the two options. Without `--card` the job writes the packager's own draft card and is never a release.

## What the GGUF version cannot carry

| Part | In Granite / Ollama | Handling |
|---|---|---|
| KE2/KAS input embedding, KAS head (W_out, beta, rank-64 correction) | folded exactly | test A1 |
| KAS head bias (`head.unigram`) | no output bias | dropped, or approximated by the fold below; both measured (`no_head`, `granite_fold`) |
| Router selection bias (loss-free balancer, `bias_gamma` > 0) | no selection bias | dropped, or approximated by the fold below; both measured (`no_router`, `granite_fold`) |
| p1536 normalizer (NFC + 15 replacements) | GGUF carries NFC only | Gurmukhi: vocabulary remap; Bengali, Malayalam: measured limit (below) |

**Stock Ollama only.** Ollama ships its own llama.cpp, so a patched llama.cpp (the route to exact bias parity, which
#780's follow-up takes for vLLM) cannot run there until it lands upstream in llama.cpp and then in Ollama. In llama.cpp
b11669, 33 architectures have a selection-only router bias (`exp_probs_b`) and 8 an output bias (`output_b`); none has
both, and none matches our block otherwise. The Ollama release is therefore the Granite export.

**The fold (`granite_fold`).** Still stock Granite weights: fit one vector v with h.v ~= 1 over the final normalized
hidden states h of calibration text, and add unigram (x) v to `lm_head`, so logits ~= W h + unigram. For the router,
G5 selects `topk(softmax(Rx) + beta)` (the bias is on probabilities), so each layer gets a logit shift
d = log(1 + beta / p_k) (p_k: the probability at the top-k boundary on calibration text) folded the same way through
that layer's input. On the random stand-in (no trained structure), the fold halves the gap: mean KL against the
checkpoint 1.35 -> 0.64 (Bengali) and 1.16 -> 0.54 (Punjabi); the folded routers pick the same experts as the checkpoint
93% of the time, against 89% with the bias dropped. The trained checkpoint decides whether it is good enough.

## Tokenizer: the normalizer in llama.cpp

p1536 normalizes NFC, then recomposes Bengali ড় ঢ় য় and six Gurmukhi letters that NFC splits (Unicode composition
exclusions), and joins six Malayalam chillu sequences. A GGUF carries at most the NFC flag (`normalizer.nfc`, applied by
llama.cpp b11669), and **Ollama 0.40.18 and llama.cpp 10050 apply no normalization at all** (measured: their token ids
equal a no-normalizer tokenizer's on every test prompt). So what a user gets depends on how the text is typed:

| Input | Ollama today, remapped GGUF (default) | Ollama today, stock vocabulary | A runtime that applies NFC (b11669+) |
|---|---|---|---|
| Gurmukhi, split letter + nukta (web text, NFC form) | training ids | other ids | training ids (remapped) |
| Gurmukhi, precomposed letter | other ids | training ids | training ids (remapped) |
| Bengali, precomposed য় | training ids | training ids | other ids |
| Bengali, split য + nukta (web text, NFC form) | other ids | other ids | other ids |

The remap is on by default because web and NFC-normalized text (the usual source of pasted prompts, and Wikipedia)
stores these Gurmukhi letters split. Earlier measurement on Wikipedia text with llama.cpp's own tokenizer:

| Text | Lines whose ids differ from training: stock GGUF | With `remap_vocab.py` (Gurmukhi) |
|---|---:|---:|
| Punjabi (28 lines) | 57.1% | **10.7%** |
| Bengali (60 lines) | 86.7% | 86.7% (unchanged; not remapped) |

Bengali cannot be fixed this way: byte-level merges join a vowel sign with the lead bytes of the next letter before
য is complete, so a split য় never reaches a new (য, ়) merge, and reordering merges would change the training ids of
every plain য. Malayalam is not remapped because renaming chillu tokens would break users who type the atomic chillu.
The cost of what remains is measured per language by `measure_export_gaps.py` (`tokenizer_cost_bpb`).

## Rerun on a stand-in

```
python ../scripts/make_random_checkpoint.py --tokenizer tokenizer.json --out standin --d-model 512 --n-layer 8 \
    --n-head 8 --n-kv-head 2 --d-ff 768 --n-expert 16 --n-shared 1 --top-k 2 --seq-len 2048 \
    --head-mode kas_v2 --bias-gamma 0.001 --router-bias-std 0.01
python run_ollama_job.py --checkpoint standin --tokenizer tokenizer.json --texts texts --llama-cpp llama.cpp-b11669 \
    --work work --out out --name era-v5-standin --skip-ship-check "stand-in with random weights: no scores"
python package_ollama.py --hf-dir work/hf_export ... --out work/release --smoke \
    --skip-ship-check "stand-in with random weights: no scores"     # needs Ollama running
```

Python: the venv of llama.cpp b11669's `requirements/requirements-convert_hf_to_gguf.txt` (torch 2.11.0,
transformers 4.57.6) runs all of it; `export_hf.py` needs transformers 4.57.x (5.x renamed the MoE weights).

## A small-sample run (for the combined repository)

A small random model with the head and router bias of dry run 2, through `run_flow.py` (bf16 and Q8_0), then the
packager with the card. It runs the same commands as the real model and needs no trained checkpoint.

Run on 29 Nov 2026 (Team 12): the first two commands with a venv that has torch and transformers 4.57.6; `export_hf.py`
and the packager's conversion with the converter venv of the section above (`.venv-convert` below); the packager itself
with the repository's Python 3.13 venv. Paths are relative to one working folder (the repository root) that holds `q-sample/`. `q-sample/work/` has links to
`llama.cpp-b11669` and `.venv-convert`, as `quantize_eval.py` expects; `<llama bin>` is a directory with
`llama-quantize` and `llama-server` (`--llama-bin` needs both).

```
TOK=<frozen p1536 tokenizer.json>        # sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b
python teams/12-quantization/scripts/make_random_checkpoint.py --tokenizer $TOK --out q-sample/standin \
    --d-model 128 --head-mode kas_v2 --bias-gamma 0.001 --router-bias-std 0.01
python teams/12-quantization/scripts/run_flow.py --checkpoint q-sample/standin --tokenizer $TOK \
    --eval teams/12-quantization/prompts/eval_own_20.json --work q-sample/work --out q-sample/out \
    --formats bf16,Q8_0 --qe-args --verify 4 --drop-router-bias --drop-head-bias --llama-bin <llama bin>
q-sample/work/.venv-convert/bin/python teams/12-quantization/scripts/export_hf.py --checkpoint q-sample/standin \
    --out q-sample/hf --tokenizer $TOK --drop-router-bias --drop-head-bias
python teams/12-quantization/ollama/package_ollama.py --hf-dir q-sample/hf --tokenizer $TOK \
    --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b \
    --llama-cpp q-sample/work/llama.cpp-b11669 --convert-python q-sample/work/.venv-convert/bin/python \
    --quantize <llama bin>/llama-quantize --out q-sample/release --name era-v5-sample \
    --card teams/11-release/model_card/model_card_v0.md --draft-card \
    --skip-ship-check "stand-in with random weights: no scores"
```

`--draft-card` is there because the card still has `waiting for` placeholders and no metadata header; without it the
last command refuses (exit 1, 36 placeholders on main of 29 Nov, nothing created).

What to check (measured on 29 Nov 2026, a laptop GPU with 32 GB of unified memory, llama.cpp b11669; every command exits 0 except
the refusal just named):

| Step | Check | Measured |
|---|---|---|
| `make_random_checkpoint.py` | writes `standin/checkpoint.pt` and `manifest.json` | 0.8 s |
| `run_flow.py` | A1 with router_bias zeroed PASS (A1 against G5 as trained FAILs, as expected with the bias dropped); A3 over its 0.05 limit with random weights (16 of 16 same top-1); `out/runs.csv` has a bf16 and a Q8_0 row; 100 prompts x 2 formats | 45 s; A1 max 1.8e-05 (256 of 256 positions), A3 max 0.68 |
| `export_hf.py` | exit 0, two warnings (the dropped biases) | 3 s |
| `package_ollama.py` | `release/` has the two GGUF files, two Modelfiles, `release.json` and `README.md`; the README has no `Review record`; `release.json` has `card` with `draft: true`, `placeholders: 36`, `review_record_removed: true` (this run predates the TBD/TODO check; the smoke run in `smoke_standin.md` shows `other_placeholders: 0` on the same card) | 3 s; 76.6 MB and 43.5 MB |

Since #1140 a run like this also prints the skip warning (stdout and stderr, again at the end on stderr) and records
`"ship_check": {"checked": false, "skipped": true, "reason": ...}` in `release.json`; the measurements here predate it.

In all, about 52 s from the first command to the last. The model has random weights, so the scores (0.0 on the 20 own
items) say only that the files run.
