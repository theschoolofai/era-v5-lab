# Corpus v1, streamed parts: the run of record (7 Dec 2026, made for cleaner v1.4; it now pins cleaner v1.5)

`run_of_record/` is what a stream run names as `<RUN>` (`teams/02-data-b/pipeline/stages_top1m_v14.json`, `start_workers.sh` default):

- `cfg/clean.json`: the clean stage's settings, the v1.3 run of record's (`2026-12-04-corpus-v1-stream-v13`) with the cleaner moved to `teams/01-data-a/spec_v1_5/clean.py`, at the pin of `pins_v1.json` (`cleaner_sha256`; the pin moves with each cleaner change, so it is not copied here). MinHash is off (`"minhash": false`, by decision on 7 Dec 2026; `_minhash` in the file gives the reason).
- `pipeline_manifest.json`: the record `run_shards.py --no-f2` reads for streamed parts (`provenance.load_streamed`: the tool, no failed check, no overlap, dedup or apply stage). It is not a run of documents: `stages` and `checks` are empty and nothing was cleaned to make it. It names the pins of the run: the cleaner (`cleaner_sha256`, the same pin as `cfg/clean.json`), tokenizer (p1536) `e6b93a93`, dictionary `12940dda`, encoder `f88045b1`.

The shards stage reads `teams/01-data-a/shards/pack_table.json` (76 packs), not the v1.3 inputs' 38. A store holds one pinned configuration: a v1.4 run needs a new store (v1.3 parts are another store). `test_pack_stages.py` checks that the cleaner pin, `cfg/clean.json`, the manifest and `pins_v1.json` agree and that `provenance.streaming_record` accepts the config.
