# T02 R2: source list per lane (Indic, code-adjacent)

TSAI's production-readiness task 2 for Team 2 (3 Dec): "Source list per lane: dataset, pinned revision, files, size in
GB, licence, gated or not. One table."

The table below has one row per source: every corpus-v1 pack of Team 2's two lanes, and the new Indic sources of
#1223 with their approval group. `source_list_v1_files.csv` names every file: 1,176 files, each with its bytes and its
sha256 at the pinned revision. That file is the part list a downloader works from (T02 R1), and every downloaded file
can be checked against it. Nothing was downloaded to make this list.

## Totals

| Lane | Status | Sources | Files | GB |
|---|---|---:|---:|---:|
| code-adjacent | corpus v1 | 3 | 306 | 20.8 |
| indic | corpus v1 | 21 | 609 | 366.6 |
| indic | proposed, #1223 groups 1 to 4 (awaiting TSAI's approval by name and size) | 21 | 248 | 107.9 |
| indic | on hold, #1223 (Latin share, or Sangraha unverified) | 8 | 13 | 2.5 |
| indic | `ind-hi-hplt`: in the 38, not staged for corpus v1, not on the Hub | 1 | not listed | |

- **Gated:** none of the 54. All the Hub datasets have `gated: false`.
- **Pins:** every pin is a full commit sha, and every pin is still the dataset's `main` today (`pin_is_main`).
- **Pins of the corpus-v1 packs:** Team 1's dataset list (`teams/01-data-a/supply/dataset_list.csv`, #959). The new
  sources pin the revision #1223 read. The revisions are FineWeb-2 `af9c1333`, Sangraha `8b813c3f`, IndicCorpV2
  `2d7285e6`, commitpackft `fc56fe33`, issues-kaggle-notebooks `ef882ad1` and starcoder2data-extras `1ba0d4f3`.

## The table

| Lane | Pack | Status | Dataset | Pinned revision | Files (path) | GB | Licence | Gated |
|---|---|---|---|---|---|---:|---|---|
| indic | `ind-bn-fw2` | corpus v1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 5 (`data/ben_Beng/train`) | 23.895 | ODC-By v1.0 | no |
| indic | `ind-gu-fw2` | corpus v1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/guj_Gujr/train`) | 3.339 | ODC-By v1.0 | no |
| indic | `ind-hi-fw2` | corpus v1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 8 (`data/hin_Deva/train`) | 34.273 | ODC-By v1.0 | no |
| indic | `ind-kn-fw2` | corpus v1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/kan_Knda/train`) | 3.526 | ODC-By v1.0 | no |
| indic | `ind-ml-fw2` | corpus v1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 2 (`data/mal_Mlym/train`) | 5.915 | ODC-By v1.0 | no |
| indic | `ind-mr-fw2` | corpus v1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 2 (`data/mar_Deva/train`) | 6.279 | ODC-By v1.0 | no |
| indic | `ind-or-fw2` | corpus v1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/ory_Orya/train`) | 1.373 | ODC-By v1.0 | no |
| indic | `ind-sa-fw2` | corpus v1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/san_Deva/train`) | 0.088 | ODC-By v1.0 | no |
| indic | `ind-ta-fw2` | corpus v1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 2 (`data/tam_Taml/train`) | 9.438 | ODC-By v1.0 | no |
| indic | `ind-te-fw2` | corpus v1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/tel_Telu/train`) | 3.950 | ODC-By v1.0 | no |
| indic | `ind-bn-sangraha-v` | corpus v1 | `ai4bharat/sangraha` | `8b813c3f` | 77 (`verified/ben`) | 29.900 | CC-BY-4.0 | no |
| indic | `ind-hi-sangraha-v` | corpus v1 | `ai4bharat/sangraha` | `8b813c3f` | 100 (`verified/hin`) | 37.341 | CC-BY-4.0 | no |
| indic | `ind-kn-sangraha-v` | corpus v1 | `ai4bharat/sangraha` | `8b813c3f` | 21 (`verified/kan`) | 7.650 | CC-BY-4.0 | no |
| indic | `ind-mr-sangraha-v` | corpus v1 | `ai4bharat/sangraha` | `8b813c3f` | 34 (`verified/mar`) | 12.782 | CC-BY-4.0 | no |
| indic | `ind-ta-sangraha-v` | corpus v1 | `ai4bharat/sangraha` | `8b813c3f` | 53 (`verified/tam`) | 18.708 | CC-BY-4.0 | no |
| indic | `ind-te-sangraha-v` | corpus v1 | `ai4bharat/sangraha` | `8b813c3f` | 41 (`verified/tel`) | 15.104 | CC-BY-4.0 | no |
| indic | `ind-hi-sangraha-s` | corpus v1 (translated) | `ai4bharat/sangraha` | `8b813c3f` | 64 (`synthetic/hin_Deva`) | 17.186 | CC-BY-4.0 | no |
| indic | `ind-kn-sangraha-s` | corpus v1 (translated) | `ai4bharat/sangraha` | `8b813c3f` | 64 (`synthetic/kan_Knda`) | 18.526 | CC-BY-4.0 | no |
| indic | `ind-ta-sangraha-s` | corpus v1 (translated) | `ai4bharat/sangraha` | `8b813c3f` | 64 (`synthetic/tam_Taml`) | 19.270 | CC-BY-4.0 | no |
| indic | `ind-te-sangraha-s` | corpus v1 (translated) | `ai4bharat/sangraha` | `8b813c3f` | 64 (`synthetic/tel_Telu`) | 18.122 | CC-BY-4.0 | no |
| indic | `ind-hi-indiccorp` | corpus v1 | `ai4bharat/IndicCorpV2` | `2d7285e6` | 3 (`data/hi-1.txt, data/hi-2.txt, data/hi-3.txt`) | 79.983 | CC-BY-4.0 | no |
| indic | `ind-hi-hplt` | in the 38, not staged | `data.hplt-project.org/three/sorted` | `HPLT 3.0` | not listed (`hin_Deva`) | n/a | CC0-1.0 (packaging) / Web terms | no (not on the Hub) |
| indic | `ind-pa-fw2` | proposed #1223 g 1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/pan_Guru/train`) | 1.578 | ODC-By v1.0 | no |
| indic | `ind-pa-sangraha-v` | proposed #1223 g 1 | `ai4bharat/sangraha` | `8b813c3f` | 12 (`verified/pan`) | 4.145 | CC-BY-4.0 | no |
| indic | `ind-pa-indiccorp` | proposed #1223 g 1 | `ai4bharat/IndicCorpV2` | `2d7285e6` | 1 (`data/pa.txt`) | 9.481 | CC-BY-4.0 | no |
| indic | `ind-as-fw2` | proposed #1223 g 1 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/asm_Beng/train`) | 0.385 | ODC-By v1.0 | no |
| indic | `ind-as-sangraha-v` | proposed #1223 g 1 | `ai4bharat/sangraha` | `8b813c3f` | 3 (`verified/asm`) | 0.979 | CC-BY-4.0 | no |
| indic | `ind-as-indiccorp` | proposed #1223 g 1 | `ai4bharat/IndicCorpV2` | `2d7285e6` | 1 (`data/as.txt`) | 1.183 | CC-BY-4.0 | no |
| indic | `ind-ne-fw2` | proposed #1223 g 2 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 2 (`data/npi_Deva/train`) | 6.683 | ODC-By v1.0 | no |
| indic | `ind-ne-sangraha-v` | proposed #1223 g 2 | `ai4bharat/sangraha` | `8b813c3f` | 25 (`verified/nep`) | 16.864 | CC-BY-4.0 | no |
| indic | `ind-ne-indiccorp` | proposed #1223 g 2 | `ai4bharat/IndicCorpV2` | `2d7285e6` | 1 (`data/ne.txt`) | 14.773 | CC-BY-4.0 | no |
| indic | `ind-mai-fw2` | proposed #1223 g 3 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/mai_Deva/train`) | 0.047 | ODC-By v1.0 | no |
| indic | `ind-mai-indiccorp` | proposed #1223 g 3 | `ai4bharat/IndicCorpV2` | `2d7285e6` | 1 (`data/mai.txt`) | 0.198 | CC-BY-4.0 | no |
| indic | `ind-gom-fw2` | proposed #1223 g 3 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/gom_Deva/train`) | 0.011 | ODC-By v1.0 | no |
| indic | `ind-gom-indiccorp` | proposed #1223 g 3 | `ai4bharat/IndicCorpV2` | `2d7285e6` | 1 (`data/gom.txt`) | 0.533 | CC-BY-4.0 | no |
| indic | `ind-doi-fw2` | proposed #1223 g 3 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/doi_Deva/train`) | 0.002 | ODC-By v1.0 | no |
| indic | `ind-doi-indiccorp` | proposed #1223 g 3 | `ai4bharat/IndicCorpV2` | `2d7285e6` | 1 (`data/dg.txt`) | 0.001 | CC-BY-4.0 | no |
| indic | `ind-brx-fw2` | proposed #1223 g 3 | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/brx_Deva/train`) | 0.003 | ODC-By v1.0 | no |
| indic | `ind-brx-sangraha-v` | proposed #1223 g 3 | `ai4bharat/sangraha` | `8b813c3f` | 1 (`verified/brx`) | 0.005 | CC-BY-4.0 | no |
| indic | `ind-brx-indiccorp` | proposed #1223 g 3 | `ai4bharat/IndicCorpV2` | `2d7285e6` | 1 (`data/bd.txt`) | 0.045 | CC-BY-4.0 | no |
| indic | `ind-pa-sangraha-s` | proposed #1223 g 4 (translated) | `ai4bharat/sangraha` | `8b813c3f` | 64 (`synthetic/pan_Guru`) | 17.373 | CC-BY-4.0 | no |
| indic | `ind-as-sangraha-s` | proposed #1223 g 4 (translated) | `ai4bharat/sangraha` | `8b813c3f` | 64 (`synthetic/asm_Beng`) | 17.960 | CC-BY-4.0 | no |
| indic | `ind-ne-sangraha-s` | proposed #1223 g 4 (translated) | `ai4bharat/sangraha` | `8b813c3f` | 64 (`synthetic/npi_Deva`) | 15.696 | CC-BY-4.0 | no |
| indic | `ind-mai-sangraha-v` | hold #1223 (Latin share) | `ai4bharat/sangraha` | `8b813c3f` | 1 (`verified/mai`) | 0.047 | CC-BY-4.0 | no |
| indic | `ind-gom-sangraha-v` | hold #1223 (Latin share) | `ai4bharat/sangraha` | `8b813c3f` | 1 (`verified/gom`) | 0.032 | CC-BY-4.0 | no |
| indic | `ind-doi-sangraha-v` | hold #1223 (Latin share) | `ai4bharat/sangraha` | `8b813c3f` | 1 (`verified/doi`) | 0.000 | CC-BY-4.0 | no |
| indic | `ind-mni-fw2` | hold #1223 (Latin share) | `HuggingFaceFW/fineweb-2` | `af9c1333` | 1 (`data/mni_Beng/train`) | 0.010 | ODC-By v1.0 | no |
| indic | `ind-mni-sangraha-v` | hold #1223 (Latin share) | `ai4bharat/sangraha` | `8b813c3f` | 1 (`verified/mni`) | 0.005 | CC-BY-4.0 | no |
| indic | `ind-pa-sangraha-u` | hold #1223 (unverified) | `ai4bharat/sangraha` | `8b813c3f` | 2 (`unverified/pan`) | 0.456 | CC-BY-4.0 | no |
| indic | `ind-as-sangraha-u` | hold #1223 (unverified) | `ai4bharat/sangraha` | `8b813c3f` | 1 (`unverified/asm`) | 0.055 | CC-BY-4.0 | no |
| indic | `ind-ne-sangraha-u` | hold #1223 (unverified) | `ai4bharat/sangraha` | `8b813c3f` | 5 (`unverified/nep`) | 1.881 | CC-BY-4.0 | no |
| code-adjacent | `cadj-commits` | corpus v1 | `bigcode/commitpackft` | `fc56fe33` | 277 (`data`) | 1.580 | mit (per-file upstream repository licences; attribution required) | no |
| code-adjacent | `cadj-notebooks` | corpus v1 | `HuggingFaceTB/issues-kaggle-notebooks` | `ef882ad1` | 11 (`kaggle`) | 2.223 | apache-2.0 | no |
| code-adjacent | `cadj-stackexchange` | corpus v1 | `bigcode/starcoder2data-extras` | `1ba0d4f3` | 18 (`stackoverflow`) | 17.009 | cc-by-sa-4.0 (attribution) | no |

Licence: the string of Team 10's `licence_table.md` (Stage 0) for the corpus-v1 packs, and for the new sources the same
dataset's string. The CSV also gives each dataset's card licence. The card has none for IndicCorpV2 (its README says
CC-0; the table's CC-BY-4.0 is kept, see #1223), issues-kaggle-notebooks or starcoder2data-extras. For those, the
licence comes from the table only.

## Notes

- **FineWeb-2: the `train` split only.** Team 1's list pins the whole language folder, which also holds a `test`
  split. That split is FineWeb-2's held-out text, so it is left out here: for example, `ind-bn-fw2` has 5 train files
  (23.9 GB), and the folder has 6.
- **IndicCorpV2 Hindi** is three files of exactly 26,661,096,882 bytes each (`hi-1/2/3.txt`). Their sha256 values
  differ, so they are not copies: the text was split by bytes, which cuts one line at each of the two boundaries.
- **The approval groups of #1223.** Groups 1 to 3 are native text; group 4 is translated text, which counts inside the
  8%. The on-hold rows wait for a reader (Latin share of 10% or more in the sample), or are Sangraha's unverified split.
  No file of them is downloaded before TSAI approves it.
- **`file_list_sha256`** (CSV) is the sha256 of the source's sorted `path bytes sha256` lines. It pins the set of files
  as well as the revision: if a file is added or replaced, the value changes.
- **What this list does not settle:**
  - overlap between sources (the same page in FineWeb-2 and Sangraha, for example), which Data A's dedup finds after
    download;
  - the files' content, beyond their bytes and sha256.

## Command

```bash
python3 -I teams/02-data-b/supply/source_list_v1.py --sources teams/02-data-b/supply/source_list_v1_sources.csv \
    --out-dir teams/02-data-b/supply
```

Run on 3 Dec 2026: 85.1 s wall time (one request per second to the Hub API), 0.24 s CPU. Output:

```
code-adjacent: 3 sources, 306 files, 20.8 GB
indic: 51 sources, 870 files, 477.1 GB
wrote source_list_v1.csv (54 rows) and source_list_v1_files.csv (1176 rows)
```

`python3 test_source_list_v1.py`: 9 tests, with the Hub replaced by stubs (no network). All pass.

## Files

| File | What |
|---|---|
| `source_list_v1_sources.csv` | the input: one row per source with its pin, paths, licence and status |
| `source_list_v1.py` | reads the Hub API and writes the two CSVs (standard library only) |
| `test_source_list_v1.py` | 9 tests |
| `source_list_v1.csv` | the table above, with bytes, card licence, `pin_is_main` and `file_list_sha256` |
| `source_list_v1_files.csv` | one row per file: lane, pack, dataset, revision, path, bytes, sha256 |
