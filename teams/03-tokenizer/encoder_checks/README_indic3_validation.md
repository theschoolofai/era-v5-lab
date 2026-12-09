# Validating the indic3 release (dictionary, plain byte table, encoder v2)

`run_indic3_validation.sh` runs Team 3's existing checks on a released `indic3_share/` in the release order. It
prints one PASS, FAIL or BLOCKED line per step. A step that cannot run is BLOCKED, never PASS. The latest results
are in [results_indic3_release_validation.md](results_indic3_release_validation.md).

## Pins (source of truth: #1510)

| item | pin |
|---|---|
| dictionary version | `v5p-top1m-indic3-forced6-2026-12-06` |
| dictionary_sha256 (MANIFEST digest) | `12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584` |
| V / head-padded / EOS | 1,287,967 / 1,288,064 / 130,822 |
| forced rows | 1,131,072..1,131,083 |
| encoder v2 binary | `f88045b11fb765172cebb7c0cab4eb6e5d8eb6fd4eb9b3b952010834359b1b44` |
| plain byte table | #1510 `docs/byte_table.sha256` |
| sample-1pct zip | `59fa869f4faade1ada4f6e119d62fb08cf53bc6a871e8f6127ec69385666b928` |

The pins live in `dict_checks.py`. The runner never changes them.

## Inputs

1. **`indic3_share/`**: `dictionary/`, `byte_table/`, `supertok_enc_v2_linux_x86_64`, `BUNDLE_SHA256SUMS.txt`.
2. **#1510's recipe folder**, which supplies `docs/duplicate_rows.tsv`, `docs/byte_table.sha256` and the serve-check
   golden files that are not in the share. Until #1510 merges, take it from the PR:
   ```bash
   git fetch upstream pull/1510/head:refs/remotes/upstream/pr-1510
   mkdir -p ~/r1510 && git archive upstream/pr-1510 teams/04-ke2/dictionary_recipe | tar -x -C ~/r1510
   ```
   The recipe folder is then `~/r1510/teams/04-ke2/dictionary_recipe`.
3. **sample-1pct** (optional, needed for step 5):
   ```bash
   shasum -a 256 sample-1pct-p1536-v1.zip    # must be 59fa869f…b928
   mkdir -p ~/sample1pct && unzip -q sample-1pct-p1536-v1.zip -d ~/sample1pct
   ```

## Environment

```bash
python3 -m venv ~/t03venv && ~/t03venv/bin/pip install tokenizers numpy pyarrow pytest
```

Encoder v2 is a Linux x86_64 binary. On a Linux x86_64 host it runs directly. Anywhere else (for example a Mac),
start Docker Desktop and the runner uses `docker run --platform linux/amd64` with the share mounted read-only. Set
`ENCODER_IMAGE` to choose the image; the default is `debian:bookworm-slim`. If neither is available, steps 4b and
5b are BLOCKED.

## Run

```bash
PYTHON=~/t03venv/bin/python bash teams/03-tokenizer/encoder_checks/run_indic3_validation.sh \
    <indic3_share> ~/r1510/teams/04-ke2/dictionary_recipe ~/sample1pct <out dir>
```

Exit code: 0 if everything passed, 1 if any check failed, 2 if nothing failed but something was blocked. Each
step's log and the `results_*.json` / `.md` files of `dict_checks.py` and `corpus_checks.py` are written to
`<out dir>`.

| step | what | how |
|---|---|---|
| 1 | every expected file is present | share + recipe |
| 2 | bundle | `shasum -c BUNDLE_SHA256SUMS.txt` |
| 3a–3c | dictionary files, MANIFEST digest pin, byte table vs #1510 | `shasum -c`, MANIFEST, #1510 list |
| 3d | dictionary checks D1–D10 | `dict_checks.py` without an encoder (E1/E3/E4 on the reference encoder) |
| 4a | encoder binary sha256 | pin |
| 4b | encoder v2 E1/E3/E4/E5/E6 | `dict_checks.py --encoder-cmd "… serve unit … 130822 text check" --eos 130822` |
| 4c | p1536 base layer | `encoder_checks.py` |
| 5a | sample-1pct shards reproduce (p1536) | `corpus_checks.py --sample-1pct` |
| 5b | encoder v2 per pack on sample-1pct | `dict_checks.py --encoder-cmd … --sample-1pct` |

Unit tests, which need no data:

```bash
~/t03venv/bin/python -m pytest -q teams/03-tokenizer/encoder_checks/
```
