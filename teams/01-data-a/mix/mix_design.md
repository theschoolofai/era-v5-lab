# Mix carried by the shard manifests, applied at read time (D4)

D4 (Lab 5, design task 4): "Show how a mix (lane weights, repeats per source, held-out parts becoming validation
shards) is carried by the shard manifest, so that the loader applies the mix at read time and shards never have to be
rewritten." Evidence asked for: the manifest fields.

## Where the mix lives

A shard manifest never changes after it is written (`shards/shard_format_v1.md`), and it already says everything a mix
selects on: `shard_id`, `pack_id`, `capability_lane`, `split`, `token_count`, `payload_sha256`, `tokenizer_sha256`,
`dataset_version`. Writing weights into it would mean rewriting every manifest for every new mix, which is what D4 rules
out. So:

- **The shard manifest carries the selectors** (unchanged, no new field).
- **A mix file (`mix-v1`) carries the mix**: the dataset-level manifest of one training run. It names every shard it
  uses by `shard_id` and `payload_sha256`, gives the lane weights, and records the repeats per pack that follow from
  them. It sits beside the release ("Dataset level" in `shard_format_v1.md`), not in it: a new mix does not change the
  release's `SHA256SUMS`.
- **The loader reads the mix file and the manifests it names**, checks each named shard against its manifest, and
  samples at read time. A new mix is a new mix file; no shard, index or manifest is touched.

`shard_format_v1.md` lists "mixture weights" under "Kept outside the manifest: training config". The mix file is that
place, made explicit and hashed, so the run (and its resume) is pinned to it.

## The mix file

Written by `mix/make_mix.py` from a short spec (lane weights and a budget) and the shard folders; the loader reads only
the result. Every derived number is in it, so a reviewer reads the mix without running anything. The example below has
the smoke run's numbers for `en-dclm` and a 20T budget's for the totals.

**Two kinds of file in `mix/`.** D6 (#1046) writes **weights files**, `mix/weights/<name>.yaml`: a name and the six lane
shares (and optionally packs to leave out), which its proxy runs train on. A **mix file** (`mix-v1`, this design) is
what a training run reads: one weights choice worked out over a given set of shards, for a budget, `seq_len` and seed.
`make_mix.py --weights mix/weights/W1.yaml` makes a mix file from a weights file, and records its name and sha256.

```jsonc
{ "schema_version": "mix-v1",
  "mix_id": "corpus-v1-example",                 // a name; the file's sha256 is its identity
  "dataset_versions": ["corpus-v1"],
  "tokenizer_sha256": "e6b93a93…",               // one tokenizer for every shard, as in the leak check
  "seq_len": 2048,                                // tokens per training row (G5: main run at 2,048); a window is seq_len + 1
  "seed": 20261201,                               // the sampler's order; another seed is another mix
  "train": {
    "tokens": 20000000000000,                     // the budget this mix is for (Stage 1: 20T)
    "rows": 9765625000,                           // tokens // seq_len
    "max_epochs": 4,                              // the repeat rule, from the spec (default 4): refused above it
    "lanes": { "code": 0.20, "code-adjacent": 0.05, "english": 0.40, "indic": 0.08, "math": 0.12, "science": 0.15 },
    "packs": { "ind-hi-indiccorp": 2.0 },         // optional: a pack's weight inside its lane, relative (default 1)
    "weights_file": { "name": "W1", "sha256": "…" },  // with --weights only: where the lane weights came from
    "exact_lane": "indic",                        // from the spec (default indic, null for none): floor or ceil of
                                                  // its share in every batch
    "lane_rows": { "code": 1953125000, … },       // written by make_mix.py, as is everything below
    "lane_caps": { "code": 0.0168, … },           // per lane, the most weight this budget allows within max_epochs
    "resolved": [                                 // per pack, in lane order then by id
      { "pack_id": "en-dclm", "lane": "english", "weight": 1.0, "share": 0.2084848485, "rows": 305,
        "windows": 86, "epochs": 3.5465, "tokens": 176635, "shards": 1 } ] },
  "validation": { "shards": 38, "tokens": 2974658 }, // every validation shard in the folders; never sampled
  "shards": [ { "shard_id": "en-dclm-train-000000", "split": "train", "pack_id": "en-dclm", "lane": "english",
                "tokens": 176635, "windows": 86, "payload_sha256": "f9f6509e…" } ],
  "shard_list_sha256": { "train": "…", "validation": "…" },  // as the leak check writes them
  "leak_check": { "summary_sha256": "…", "passed": true },   // optional: a leak_summary.json that covers every shard
  "created_by": { "tool": "make_mix.py", "code_sha256": "…" }
}
```

Rules `make_mix.py` and the loader enforce (a mix that breaks one is refused, nothing is written):

- the lane weights are the six lanes of `pack_table.py`, each ≥ 0, summing to 1 (to 1e-9); a lane with weight > 0 has
  at least one train shard; a lane at 0 is left out of the train list;
- one `tokenizer_sha256` over every shard; `split` is `train` or `validation`; a shard id appears once; each listed
  `payload_sha256` is the manifest's (and, in the loader, the `.bin` has G6's header and size; with `verify="full"`, its
  sha256 too);
- every pack's `epochs` ≤ `max_epochs`;
- no validation shard is in the train list: the lists are disjoint by `split`, and no `payload_sha256` is listed twice
  (a validation `.bin` copied in as a train shard is refused); the optional leak check covers the content.

## Lane weights and repeats per source

A lane's weight is its share of the training **rows** (each row is `seq_len` trained tokens). Inside a lane, a pack's
share is in proportion to its windows times its optional relative weight (`packs`), so by default each pack of a lane is
read the same number of times. In two steps, each by largest remainder (exact fractions, no float rounding):

    rows     = train.tokens // seq_len
    rows_l   = lane_weight × rows                                   (Σ rows_l = rows; each lane within 1 row of its weight)
    rows_p   = rows_l × (windows_p × w_p) / Σ_lane (windows_q × w_q) (Σ over the lane = rows_l)
    epochs_p = rows_p / windows_p                                   (windows_p = the pack's whole windows of seq_len + 1)

`epochs_p` is the **repeats per source** the brief names: how often each window of the pack is read. The brief's rule is
"up to 3 repeats per source in pre-training, up to 4 epochs per dataset"; D1 (#959) reads it as at most 4 reads (1 read
+ 3 repeats), so `train.max_epochs` is 4 by default. It is a field of the spec, so a run can set another value, and the
value used is recorded in the mix file. A mix that needs more of a pack than that is refused with the pack, its epochs
and the unique tokens it is short: the supply gap D1 reports, seen from the mix.

**Lane caps.** Since the packs of a lane are filled in proportion to windows × weight, the pack with the largest
relative weight reaches `max_epochs` first, so the most weight a lane can take at this budget is

    cap_l = max_epochs × Σ_lane (windows_q × w_q) / max_q w_q / rows     (at most 1; to within a row of rounding)

`make_mix.py` writes `lane_caps` for all six lanes into the mix file, prints them, and names the lane's cap in a
refusal. These are D6's supply caps (`mix/weights/caps.yaml` in #1046: math ≤ 0.20, english ≤ 0.70, worked out by hand
for 100M-token proxy runs), from the shards for any budget: with all packs at weight 1, `cap_l` is the D1 figure
"the most of the budget the lane can fill at 4 reads".

## Validation shards in the mix

Held-out parts are validation shards (B4, #952: `split: validation`, fraction 1). The mix lists them, by pack, next to
the train shards, and the loader never samples them into training. Evaluation reads them in full, in shard order (G9
picks its slice from them). The mix records both shard-list hashes, and optionally the sha256 of a passing
`leak_summary.json` (B4's leak check, `shards/leak_check.py`). `make_mix.py` checks the summary as data: `passed` is
true, and every shard of the mix is in the summary's `shards`, in its set, with the same `payload_sha256`. So a mix that
leaves a lane out can still use the leak check run over all shards.

## The sampler: from a global offset to a window

G7's loader contract (`teams/07-infrastructure/ckpt/loader_contract.py`) needs one global offset, a skip list and a
`manifest` hash, the same on every rank, and the same global batch after a resume at another world size. So every row
is a pure function of its global row number `i`, and of nothing a rank keeps:

1. **Which lane: due order.** Lane `l` has `rows_l` rows to place in a run of `rows`. Its `k`-th row is *due* at
   `(k + ½) / rows_l` of the way through the run (on a clock of one tick per row: tick `⌊(k + ½) × rows / rows_l⌋`),
   and the rows are taken in the order they fall due, ties in lane order. So each lane gets exactly `rows_l` rows,
   spread evenly through the run: a lane at 8% has a row due every 12.5 rows. Any run of consecutive rows (a batch)
   holds each lane's share to within about 2 rows (measured: under 2 in the tests, at most 1.4 on the smoke mixes with
   64-row batches).
   **The exact lane** (`train.exact_lane`, default `indic`: TSAI's "Indic = 8% of every batch"): the order is made in
   two steps, first that lane against all the other lanes together, then the others among themselves. With two items
   the due order is as even as it can be: any `n` consecutive rows hold `⌊n × share⌋` or `⌈n × share⌉` rows of the
   exact lane, whatever the batch size (8% of a 512-row batch: 40 or 41 rows; tested on batches of 7 to 1,000 rows
   at every start or a spread of starts). The other lanes keep the bound above.
2. **Which pack: due order again,** inside the lane: the lane's rows are shared out between its packs the same way.
3. **Which window of the pack.** Row `i` is the pack's `k`-th row. Epoch `e = k // windows_p`, and the window is
   `perm(seed, p, e)[k % windows_p]`: every window once per epoch, in another order each epoch; the last epoch is a part
   of one. So every window is read `floor(epochs_p)` or `ceil(epochs_p)` times over the whole mix.
4. **Where.** Window `w` of a pack is `seq_len + 1` tokens at `w × seq_len` inside one shard (windows do not cross
   shards; a shard's last tokens short of a window are not read: fewer than `seq_len` per shard).

To find row `i` without going through rows `0 … i − 1`: the number of an item's rows due before tick `t` is a closed
formula, so one binary search over the ticks finds where row `i` is, and the rows after it come from a heap of each
item's next due tick. The permutations are keyed bijections on `[0, n)` (a 4-round Feistel network over blake2b, with
cycle walking), so nothing is stored. Global batch `g` is rows `g·B … g·B + B − 1`; rank `r` of `world` reads its slice
of them. The loader state is `{"offset": <global row of the next batch>, "skip": [[start, end], ...], "manifest":
<sha256 of the mix file>}`.

**Proposal for G7: `manifest` is the mix file's sha256, not only the shard list's.** The same shards with other weights,
seed or `seq_len` give other batches, so a resume on another mix must be refused too; the mix file pins the shard list
(its two hashes) and everything else that decides a row. This changes what `shard_format_v1.md` says `manifest` hashes
(G7 open item 3), so it needs G7's sign-off.

## Files

| File | What |
|---|---|
| `mix/mix_design.md` | this design; then the format reference |
| `mix/make_mix.py` | spec (or spec + `--weights`, a D6 weights file) + shard folders → `mix.json` (refuses a mix that breaks a rule); `--print` shows the lane weights, rows and caps and the per-pack table; `check_mix()` is the rules, run again by the loader |
| `mix/mix_loader.py` | the read-time sampler: `due_order()`, `permute()`, `Plan(mix).rows(start, n)` → the rows' lane, pack, epoch, window, shard and offset (no file read); `MixLoader(mix, folders, rank, world, batch_rows)` with the loader-contract methods; `--rows` and `--summary` (planned against realized) from the command line |
| `mix/tests/test_mix.py` | the tests below (39) |

## Tests

- the rules: each refusal (weights not summing to 1, a missing or unknown lane, a negative weight, an unknown field or
  pack, a lane with weight and no shard, two tokenizers, a validation `.bin` copied in as a train shard, a pack above
  `max_epochs`, a leak summary that failed or does not cover the mix, an edited mix file);
- `max_epochs` from the spec: the same shards refused at 1 and accepted at the default 4;
- the arithmetic: Σ rows = train rows, each lane within one row of its weight and each pack within one row of its part
  of the lane, each window read `floor(epochs)` or `ceil(epochs)` times over the whole mix;
- lane caps: the cap of a lane from its windows, a weight above it refused with the cap named, the cap with a weighted
  pack; a weights file: its lanes and `exclude_packs` used, its name and sha256 recorded, refused together with
  `train.lanes` or with `indic_split`;
- the order: due order gives each item exactly its rows from any start; every batch (64, 512 and 1,000 rows) holds each
  lane's share to within 2 rows; two items are floor or ceil in every window, so the exact lane is floor or ceil of
  its share in every batch (8 to 100 rows, every start) and every lane still gets exactly its rows; the permutations
  are bijections;
- read time: each row is the tokens at its shard and offset; no validation shard in any train batch;
- the loader contract (`check(factory)` from `loader_contract.py`): resume, skip, `manifest` refusal, world size 2 → 1;
  a resume on another mix is refused; a changed `.bin` or manifest is refused;
- no rewrite: two mixes over the same shards, different weights: every shard file byte-identical before and after, and
  only the mix files and the batches differ.

## Evidence (smoke shards)

`jobs/logs/2026-11-30-d4-mix/`: on the 38 + 38 smoke shards of the `split: all` run, two mixes with illustrative weights
(not a proposal), the resolved tables, a mix refused above `max_epochs`, the realized lane shares and reads over all rows
against the planned ones, the loader contract passing for both, a resume on the other mix refused, and the 458 shard
files byte-identical before and after.

## Who reads what (Data and G6)

The mix decides every row: which pack, which window, in which epoch, and the randomness (the window order) comes from
the mix's `seed`. A loader that applies the mix does no random sampling of its own. G6's loader today picks a shard in
proportion to its size and a random start, with replacement: that ignores the lane weights and the repeat rule. The
split proposed (`shard_format_v1.md`, G7 open item 5, "who owns the sampler"): Data owns the sampler (`Plan.rows`: global
row → shard and offset, and the mix checks), and G6 owns the fast read (memory maps, prefetch, pinned memory, the copy to
the GPU), calling `Plan.rows` for each batch's rows. `MixLoader` is the plain version of both, and what the contract
test runs on.

## Not in D4

- The weights themselves: D6, Sourav Dhar's #1046 (draft). Its predicted best mix, W1 (english 0.335, code 0.292,
  code-adjacent 0.100, math 0.148, science 0.045, Indic 0.08), is waiting on its check runs. The example specs here are
  not a proposal.
- Phases (annealing, lead task 7) and curriculum: a later mix can list phases, each with its own lanes and token count.
- Documents across shard boundaries and document-aware windows (attention masks at EOS): the windows here are plain
  `seq_len + 1` token spans, as G6's loader reads today. **D6's proxy runs read differently:** #1046's sampler cuts
  each document into pieces from its start (the first after BOS) and masks attention at document boundaries, at
  `seq_len` 1,024. Whether the main run masks at documents is G5's and G6's call; if it does, the rows here become
  windows with document starts and a mask, and the mix file (rows per pack) does not change.

## Decided (30 Nov)

1. The mix is its own file; the shard manifests are unchanged. The brief says "carried by the shard manifest"; adding
   fields would mean rewriting the manifests for each mix.
2. `manifest` = the sha256 of the mix file: a proposal, to be signed off by G7.
3. `max_epochs` is 4 by default (D1's reading of the rule) and set in the spec.
4. Exact quotas (due order and a permutation per epoch), not sampling with replacement: with replacement, some windows
   would be read more than `max_epochs` times by chance.

## Open

- G7: the `manifest` proposal (above), and who owns the sampler (G7 open item 5).
- G6: whether their loader calls `Plan.rows`, or reads through `MixLoader`.
- Data B's split of the Indic share by language (`teams/02-data-b/mix/indic_share_v1.md`) can be given as `packs`
  weights inside the Indic lane; a spec field that takes a share per pack directly is not built, and a weights file's
  `indic_split` (#1046) is refused rather than read.
- Inside a lane, D6's sampler shares by tokens and this one by windows (tokens less each shard's tail short of a
  window, under `seq_len` per shard): the same to within a shard's tail.
