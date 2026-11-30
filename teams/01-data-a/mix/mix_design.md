# Mix carried by the shard manifests, applied at read time (D4)

D4 (Lab 5, design task 4): "Show how a mix (lane weights, repeats per source, held-out parts becoming validation
shards) is carried by the shard manifest, so that the loader applies the mix at read time and shards never have to be
rewritten." Evidence asked for: the manifest fields.

**In short:** the shard manifests carry the fields a mix selects on and never change; the main run's loader, Team 6's
`dataio.mixture` (#991), applies the weights at read time from a weights file; D6 (#1046) chooses the weights. Data
adds no loader and no mix format: this note explains how the loader applies a mix, why that leaves nothing for Data to
build, and maps the brief onto those pieces; `jobs/logs/2026-11-30-d4-mix/` shows it on real shards.

## Who does what

| Part | Owner | Where |
|---|---|---|
| The shards and their manifests: one pack and one split per shard, the lane, language and tokens in the manifest, validation shards from the held-out parts, the leak check | Data A | `shards/` (`shard_writer.py`, `pack_table.json`, B4: #952, #994) |
| The weights: lane shares by experiment | D6, Data A | #1046 (`mix/weights/<name>.yaml`) |
| Applying the weights at read time, the repeat caps, the resume state | Team 6 | #991 (`teams/06-performance/dataio/mixture/`) |
| Training on the batches, saving the loader's state | Team 5, Team 7 | #1006, `ckpt/` |

## How Team 6's loader applies a mix

From `teams/06-performance/docs/MIXTURE_LOADER.md` and `dataio/mixture/loader.py` (#991):

1. **Shards.** It finds every shard manifest under its roots, keeps the `train` split, checks each shard (tokenizer,
   sizes, index, EOS at each document's end; with `verify: full` the `.bin` sha256) and groups the shards into packs.
   The shard list (`<payload_sha256>  <shard_id>` lines) gives the state's `manifest`.
2. **Shares.** The weights file gives each lane a weight over the rest of the batch and each always-on entry (Indic) a
   fixed share of every batch; inside a lane, packs share by their tokens; an always-on entry can be split by language
   (Team 2's CSV). The result is a share per pack, recorded in the loader's header.
3. **Batches.** Each pack's documents are read in a seeded order per epoch, cut into pieces of at most `seq_len`
   tokens, and packed into rows (Team 5's packed-row format, #890: BOS at a document start, document masks, positions
   per piece). The packs that are furthest behind their share are taken next; Indic is held at its share of the real
   tokens of every batch.
4. **Repeats.** Per source (from `sources_file`, on its most-read pack): at most `max_source_passes` reads in a run and
   `max_dataset_epochs` over all phases. A run planned past them is refused at start; one that reaches them stops
   (`CapReached`).
5. **State.** One global ledger, the same on every rank: position, skips, `manifest` and `config_sha256` (seed,
   weights, packing). A resume on another shard list or another mix is refused; Team 7 checked resume and a restore at
   fewer ranks.

## Why Data builds nothing more

- **Everything the loader needs from the data is already in the manifests Data writes.** It selects on `split`,
  `capability_lane`, `pack_id`, `language` and `token_count`, checks against the hashes, and needs one pack and one split
  per shard: all of it shard-v1 as written today (table below). The evidence ran it on Data A's shards with no change
  and no lane fix.
- **Each part of the brief is covered** by the loader or by Data's existing B4 work (the brief part by part, below).
- **A second loader or mix format would fork the pipeline.** Data A's first version of this PR had its own mix file and
  read-time sampler (History, below). The trainer reads Team 6's packed rows (#1006), Team 7 accepted that loader's
  resume, and D6's proxy runs also train on document pieces with document masks, so a Data-side sampler would be a
  second one that no run uses and that would have to agree with the first. A Data-side mix file would repeat what the loader
  already records (its header: shard-list hash, `config_sha256`, per-pack weights and supply, sources, caps) and checks
  (the caps, at start).
- **What would need a change on the data side** is in Open: an answer on 3 or 4 reads, the Indic packs in Team 2's
  split, sources for new packs, and admission. Each is a setting, a table or a check, not a loader.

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
Compared with Team 6's loader:

| | Data A's first version (removed) | Team 6's loader (#991) |
|---|---|---|
| Rows | plain windows of `seq_len + 1` tokens, across document boundaries | document pieces packed into rows, BOS and document masks (#890), as the trainer reads them |
| Lane weights | per lane, packs by tokens; a lane's share within about 2 rows per batch | per lane, packs by tokens; Indic always on |
| Indic 8% | floor or ceiling of 8% of every batch's rows | 8% of every batch's real tokens (7.8% to 8.2% measured) |
| Repeats | refused above `max_epochs` (4) per pack, before the run | refused at start and stopped while running, 3 reads per source |
| Resume | G7's `loader_contract.check` passed | the same, and Team 7's restart and 2 → 1 restore tests through the real Checkpointer |
| Used by | nothing | Team 5's trainer (#1006) |

They were removed, so the pipeline has one loader and one weights format. What they showed is kept: the shard-list hash
format shared by the leak check and the loader, the per-lane caps (the loader computes the same per source), and the
open items below.
