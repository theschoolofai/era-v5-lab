# Data A: code of others in `teams/01-data-a` (review for the run report, 9 Dec 2026)

Release's plan for the public repository is in [PLAN.md, Licence](../../11-release/release/public_repo/PLAN.md). It asks
each team to confirm that its folder holds no code of others, other than the four files it lists. Release found those four
by a search for licence words. This review repeats that search for Data A's folder and adds four more checks.

**Result: `teams/01-data-a` holds no code of other projects.** No file keeps another project's notice, so Data A adds
nothing to `NOTICE`. Data A uses outside libraries as installed dependencies only. Two kinds of other people's
material sit in the folder: short quotes from source documents (data, not code) and code from other lab teams.

Reviewed at commit `c31ad8b7` (the `data-a-run-report` branch, from main): 2,535 files, 578 of them Python.

## Checks

| # | Check | How | Found |
|---|---|---|---|
| 1 | Licence and notice words in code | `git grep` in `*.py`, `*.sh`, `*.js` for "licensed under", "SPDX-License", "Copyright (c)", "MIT License", "Apache License", "BSD", "adapted from", "copied from", "ported from" | No notice of another project. Some hits are the cleaner's own patterns that find licence text inside documents (`spec_v1*/clean.py`). Others are comments about data copied between Data A's own files. The rest are the note "added by Data B, copied from Data A" on cleaner rules. |
| 2 | Links to other code projects | `git grep` outside `*.md`, `*.csv`, `*.json`, `*.jsonl` and `*.tsv` for links to GitHub, GitLab, Bitbucket, gists and Stack Overflow | Only this repository, forks of it, and made-up values in tests. No link to the code of another project. |
| 3 | Code of well-known data pipelines | `git grep` in code for datatrove, Dolma, Gopher, C4, CCNet, RedPajama, NeMo Curator, datasketch, text-dedup, fastText, KenLM, gitleaks, trufflehog, detect-secrets, Presidio and LDNOOBW | Names of datasets, for example `allenai/dolma` in the source catalogue. Data A's own rule codes: `C4` is a rule family, not the C4 dataset. One comment says that a scanner such as gitleaks or trufflehog would catch more. The MinHash code ([part_signature.py](../dedup/part_signature.py), [minhash_overlap.py](../dedup/minhash_overlap.py)) is Data A's own, on numpy. The secret patterns of the cleaner and the shard writer are Data A's own regular expressions. |
| 4 | Bundled or generated files | The file types of the folder (`json` 853, `py` 578, `txt` 324, `md` 296, `log` 215, `csv` 189, `sh` 21, `yaml` 15, `sha256` 14, `svg` 13, `jsonl` 7, `gitattributes` 4, `gitignore` 3, `npy` 1, `ipynb` 1, `html` 1) | No vendored library, binary or font. The `svg` files are Data A's own diagrams. The `npy` file is a shard index of offsets only. The shard sample holds no `.bin` or `.parquet`, and its dump lists ids and counts, never text ([shards/sample](../shards/sample/README.md)). |
| 5 | Text from source documents | Columns named `evidence`, `quote`, `text`, `excerpt`, `snippet` or `sample` in every CSV | 229 cells in 7 files hold short quotes from source documents, as evidence for audit and reading findings. The longest is 169 characters. They are data, under the licences of their sources ([Licence and Attribution](../../11-release/report/licence_and_attribution.md)), not code. The two JSONL examples hold made-up text. |

## Code from other lab teams

Some files in `teams/01-data-a` hold code that another team of the lab wrote, for example Data B's cleaning rules in
`spec_v1*/clean.py` (marked "added by Data B"). This is code of the lab, not of another project, so it needs no notice.
The run report's Contributors section credits each team.

## Outside libraries (installed, not copied)

Data A's code imports these libraries. None is copied into the folder. The licence is the one in the package's own
metadata.

| Library | Licence | Used for |
|---|---|---|
| numpy | BSD-3-Clause (with 0BSD, MIT, Zlib and CC0-1.0 parts) | arrays, MinHash signatures, shard payloads |
| pyarrow | Apache-2.0 | Parquet reading and writing |
| pandas | BSD-3-Clause | tables in the dedup and mix analyses |
| scipy | BSD-3-Clause | sparse matrices and statistics in the dedup analyses |
| tokenizers | Apache-2.0 | encoding in the shard writer and verifier |
| regex | Apache-2.0 (with a CNRI-Python part) | Unicode patterns in the held-out text and code checks |
| ftfy | Apache-2.0 | text repair in the cleaner |
| Pygments | BSD-2-Clause | code tokens for the overlap and deduplication of code |
| tree-sitter-language-pack | MIT | code parsing checks |
| PyYAML | MIT | configuration files of the mix experiments |
| jsonschema | MIT | record checks in onboarding |
| psutil | BSD-3-Clause | memory measurements |
| requests, huggingface_hub | Apache-2.0 | reading source samples and metadata from the Hub in onboarding |
| boto3, botocore | Apache-2.0 | object storage read-back |
| certifi | MPL-2.0 | certificates in one script that lists review pull requests |
| torch, transformers, sentence-transformers, datasets | Apache-2.0 (torch also has BSD-2-Clause and LLVM-exception parts) | the H3 checks, the mix proxy runs and the quality scoring; not in the streamed stages |
| modal | Apache-2.0 | one proxy job runner in the mix experiments |
| pytest | MIT | tests |

## How to repeat

```bash
git grep -n -i -E "licensed under|SPDX-License|Copyright \(c\)|MIT License|Apache License|adapted from|copied from|ported from" -- 'teams/01-data-a/*.py' 'teams/01-data-a/*.sh' 'teams/01-data-a/*.js'
git grep -n -o -E "https?://(github\.com|gist\.github\.com|gitlab\.com|stackoverflow\.com|raw\.githubusercontent\.com|bitbucket\.org)/[^ \"')>]+" -- 'teams/01-data-a/*' ':!*.md' ':!*.csv' ':!*.json' ':!*.jsonl' ':!*.tsv'
git ls-files teams/01-data-a | sed -E 's/.*\.([A-Za-z0-9]+)$/\1/' | sort | uniq -c | sort -rn
```

What this review does not cover: a file whose author copied code with no notice and no sign of it. The checks above
look for notices, links, names, bundled files and quoted text; they cannot prove that every line was written in the lab.
