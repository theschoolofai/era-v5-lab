# Mix carried by the shard manifests, applied at read time (D4)

D4 (Lab 5, design task 4): "Show how a mix (lane weights, repeats per source, held-out parts becoming validation
shards) is carried by the shard manifest, so that the loader applies the mix at read time and shards never have to be
rewritten." Evidence asked for: the manifest fields.

**In short:** the shard manifests carry the fields a mix selects on and never change; the main run's loader, Team 6's
`dataio.mixture` (#991), applies the weights at read time from a weights file; D6 (#1046) chooses the weights. Data
adds no loader and no mix format: this note maps the brief onto those pieces, and `jobs/logs/2026-11-30-d4-mix/` shows
it on real shards.

## The manifest fields

| Field (shard-v1) | What the loader does with it |
|---|---|
| `split` | reads `train` only (`shards.split: train`); validation shards are left to evaluation |
| `capability_lane` | the lane a shard's tokens count towards (the six lanes of `pack_table.LANES`); an always-on entry selects on it (`select: {lane: indic}`) |
| `pack_id` | groups shards into packs; inside a lane, packs share by tokens; an always-on entry can select packs |
| `language` | an always-on entry can select on it, and Team 2's split CSV divides Indic by it (checked against the manifests) |
| `token_count` | each pack's supply: the share arithmetic and the repeat caps |
| `payload_sha256` | the shard list `<payload_sha256>  <shard_id>`, whose sha256 is the loader state's `manifest`; with `verify: full` every `.bin` is hashed against it |
| `tokenizer_sha256` | must be the config's (one tokenizer for the run) |
| `payload_bytes`, `index_sha256`, `eos_token_id` | checks of the `.bin` and `.idx.npy` before a shard is read |

None of these depends on a mix. A new mix is a new weights file over the same shards: no shard, index or manifest is
written (evidence: 458 shard files byte-identical after three mixes).

## The brief, part by part

| The brief | Where it is |
|---|---|
| Lane weights | a weights file in Team 6's format: `lanes` share the rest of each batch, `always_on` entries hold a share of every batch (Indic, 8%, TSAI). D6 (#1046) writes its choices as `mix/weights/<name>.yaml` (six lane shares); W1, its predicted best mix, is the same six numbers in Team 6's format (`jobs/logs/2026-11-30-d4-mix/weights_w1.yaml`) |
| Repeats per source | the loader's `caps`: `max_source_passes` (3 in a run) and `max_dataset_epochs` (4 over all phases, with `prior_epochs`), per source on its most-read pack; a `total_batches` beyond them is refused at start, and `next()` stops with `CapReached` |
| Held-out parts as validation shards | B4 (#952): held-out parts are sharded as `split: validation` (fraction 1) next to the train shards; the loader reads `split: train` only, evaluation reads the validation shards (G9 picks its slice), and B4's leak check (#994) shows no validation document is in a train shard. The loader's `manifest` is the leak check's train shard-list hash, so a run can be tied to a passed check |
| Applied at read time | the loader builds every batch from the manifests and the weights; its state (`manifest`, `config_sha256`) pins the run to the shard list and the weights, so a resume on other shards or another mix is refused |
| The record of a mix | the loader's header (the first line of its composition log): shard-list hash, `config_sha256`, seed, stages, per-pack weights and supply, sources and caps; per batch, the tokens per pack, lane and language |

## Open (Data's part)

- **3 or 4 reads per source.** The brief: "up to 3 repeats per source in pre-training, up to 4 epochs per dataset".
  Team 6's loader reads it as 3 reads per source in a run (its config cites Admin, 28 Nov) and 4 epochs over all
  phases; D1 (#959) reads it as 4 reads (1 read + 3 repeats). D1's supply numbers depend on it: one answer for the team.
- **Indic packs inside the 8%.** Team 2's `indic_share_v1.csv` lists 15 of the 22 Indic packs; with it, the loader
  leaves out the four `sangraha-s` packs (TSAI: inside the 8%), `ind-ml-fw2`, `ind-or-fw2` and `ind-ta-fw2` (or refuses
  without `missing: renormalise`). Team 2's v2 is due Wed 2 Dec; without a split CSV every Indic pack is read by tokens.
- **Tie the run to a passed leak check.** The loader does not read `leak_summary.json`. Its `manifest` and the summary's
  train hash are the same hash, so an optional config key could refuse shards without a passing summary.
- **Sources.** Manifests have no `source_id`, so the per-source caps take sources from
  `jobs/2026-11-19-first-training/approved_inputs.json` (38 packs, 14 sources): a frozen job file, and a new source (B2)
  is in no table yet. A `source` column in `pack_table.json` would be the place.
- **Admission.** `admission.jsonl` (`shards/shard_format_v1.md`: a shard withdrawn for a licence or a leak) is not
  built, and the loader reads every shard under its roots.

## Not in D4

- The weights themselves: D6 (#1046). The loader: Team 6 (#991); the trainer wiring: Team 5 (#1006).
- Phases (annealing, lead task 7): the loader's `stages` and `prior_epochs`, one weights file per phase.

## History

A first version of this PR had its own mix file (`mix-v1`), `make_mix.py` and a read-time sampler (`mix_loader.py`).
They were removed once Team 6's loader was found to cover the same ground for the main run (with document-aware packed
rows, which the trainer needs), so the pipeline has one loader and one weights format.
