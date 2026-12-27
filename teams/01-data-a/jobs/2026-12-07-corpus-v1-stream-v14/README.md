# Corpus v1, streamed parts: the run of record

Set up on 7 Dec 2026 for cleaner v1.4; the folder keeps that name. The run now uses cleaner v1.5 with MinHash off (see the
history below).

`run_of_record/` is what a stream run names as `<RUN>` (`teams/02-data-b/pipeline/stages_top1m_v14.json`, `start_workers.sh` default):

- `cfg/clean.json`: the clean stage's settings. The cleaner is `teams/01-data-a/spec_v1_5/clean.py` (`clean`), and `clean_sha256` is its pin, the same as `cleaner_sha256` in `teams/02-data-b/pipeline/pins_v1.json`. MinHash is off (`"minhash": false`, since #1582; `_minhash` gives the reason), so the clean stage writes no signature files and there is no MinHash drop list. The other settings are the v1.3 run of record's (`2026-12-04-corpus-v1-stream-v13`).
- `pipeline_manifest.json`: the record `run_shards.py --no-f2` reads for streamed parts (`provenance.load_streamed`: the tool, no failed check, no overlap, dedup or apply stage). It is not a run of documents: `stages` and `checks` are empty and nothing was cleaned to make it. It names the pins of the run: the cleaner (`cleaner_sha256`, the same as in `cfg/clean.json`), tokenizer (p1536) `e6b93a93`, dictionary `12940dda`, encoder `f88045b1`.

The shards stage reads `teams/01-data-a/shards/pack_table.json` (83 packs on 15 Dec), not the v1.3 inputs' 38. A store holds one pinned configuration: a run under another cleaner pin needs a new store. `test_pack_stages.py` checks that the cleaner pin, `cfg/clean.json`, the manifest and `pins_v1.json` agree, that MinHash is off, and that `provenance.streaming_record` accepts the config.

## History

| Date | Change |
|---|---|
| 7 Dec | set up under cleaner v1.4 (`spec_v1_4/clean.py`, `5589d8f4`), MinHash on |
| 7 Dec | MinHash off (#1582) |
| 7 Dec | cleaner v1.5 (`spec_v1_5/clean.py`): five rules switched off by the audit (#1590) |
| since then | the pin moves with each change to `spec_v1_5/clean.py`; `cfg/clean.json`, the manifest and `pins_v1.json` move together |

The `_comment` of `cfg/clean.json` and the `_note` of `pipeline_manifest.json` still describe the 7 Dec setup (cleaner v1.4).
They are left as they are. The clean job records the sha256 of `cfg/clean.json`, and the shards stage stops a part whose clean
job ran with another one (`provenance.py`); the shards also record the manifest's sha256. Editing either file outside a pin
move would split one store between two versions of the same configuration.
