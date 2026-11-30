Sourav Dhar · GitHub @sourav-dhar · Team 12 rotation (G12 lead item 8)

# Inkling 2 Mini's DSpark draft on a Mac: speed at 3 and 7 drafted tokens, and a near-tie check (proxy results, not a production claim)

A follow-up to [`../README.md`](../README.md) (a small draft model and n-gram drafting on Llama targets) and
[`../mtp_heads/`](../mtp_heads/README.md) (MTP heads on a frozen 1B model), for G12 lead item 8. This one measures a
draft that ships with a public model: the DSpark block drafter of Inkling 2 Mini (Thinking Machines), run in llama.cpp.

**Proxy results, not a production claim.** It is a public model with its own draft, run on one Mac. Our model has no
DSpark drafter, and no checkpoint with an MTP head (dry run 2: `mtp: false`), so none of this is a measurement of our model
and it is not a recommendation for our model's design. The loss-per-loop-pass side of the same model (Part A) is in a
separate pull request for Team 5, `teams/05-architecture/lab5/looped/inkling2_mini/`; nothing from there is repeated
here except the setup.

**In one minute** (Apple M6 32 GB, llama.cpp aa631e0 `llama-server`, Metal, greedy, 20 prompts, up to 192 new tokens,
one request at a time, **one server run per mode**; the setup is under every table)

- **At 3 drafted tokens (llama.cpp's default) the draft makes generation 1.27 times faster** (17.62 to 22.42 tokens per
  second; 95% interval over prompts 1.18 to 1.38). 50.7% of drafted tokens are accepted and each verify step produces
  2.52 tokens. The end-to-end wall-clock ratio, which includes prompt processing, is 1.25.
- **At 7 drafted tokens there is no clear speed-up: 1.05 times** (18.57 tokens per second; interval 0.96 to 1.17, which
  includes 1, and that is before any run-to-run noise). Chat prompts are slower than the model alone (0.93 times; 10
  prompts, one run, no interval);
  reasoning prompts are 1.26 times faster. Acceptance per drafted token falls from 50.7% to 28.3% as more tokens are
  drafted, which is by construction (the later positions of a block are accepted less often), while the tokens per
  verify step rise only from 2.52 to 2.97. The wall-clock ratio is 1.05.
- **The text equals the model alone's on 18 of 20 prompts at 3 drafted tokens and 17 of 20 at 7.** A second check (D1,
  below) repeats the model alone and logs the top-2 logits: the model alone is exactly repeatable, and the two
  prompts that differ at 3 drafted tokens split at near-ties between the top two tokens (gaps of 0.004 to 0.014 nats,
  against a median gap of 5.4). That is **consistent with lossless up to numerics, not proved.** (D1 checked the
  3-drafted mode only; the third difference at 7 drafted, `chat-03`, was not examined.)

## Setup

- **Target:** `Inkling-2-Mini-IQ4_NL.gguf` (`ggml-org/Inkling-2-Mini-GGUF` @ `0bdc5806`, sha256 `cbdf3fa9...`), a
  looped mixture-of-experts model: 24 layers, layers 6 to 17 run 3 times per token. **Draft:**
  `dspark-Inkling-2-Mini-Q8_0.gguf` (`unsloth/Inkling-2-Mini-GGUF` @ `8078d149`, 503,889,952 bytes, sha256
  `3da00cf7...`): architecture `dflash`, 3 layers, block size 8, a Markov context, no confidence head, features taken
  from 4 layer visits of the target (`results/meta_dspark.json`). Both sha256 are in `results/files.json`.
- **Server:** llama.cpp aa631e031e8043809cc9e79ad0a1488dcd80c4db (https://github.com/ggml-org/llama.cpp, clean tree,
  Metal), `llama-server -m <target> --offline -ngl 99 -c 4096 -fa on --jinja --parallel 1 --no-warmup -t 8`, and for the
  draft modes `-md <draft> --spec-type draft-dspark`, with `--spec-draft-n-max 7` for the 7 mode and no such flag for the
  default mode, which is 3 in this build (Unsloth's page, https://huggingface.co/unsloth/Inkling-2-Mini-GGUF at revision
  `8078d149`, says the value is clamped to 7, the trained block size being 8).
  `--offline` was passed so no sidecar could be downloaded; the server log shows the explicit draft being loaded.
- **Prompts (20):** the first 10 `chat` and first 10 `reason` rows of `serving/prompts_v1.jsonl` (sha256
  `1a7ab0dd...`), English only, rendered with the model's own chat template (`/v1/chat/completions`). The `effort` field
  of those rows is for another model's template and was not passed, so Inkling's template runs at its default thinking
  effort (0.9): most of the 192 tokens are reasoning, and tokens are counted from `usage.completion_tokens`, reasoning
  included. Temperature 0, seed 1, `max_tokens` 192, prompt cache off.
- **One run per mode, in a fixed order** (alone, then 3, then 7), so speed and order are not separated, and the speed-up
  carries run-to-run noise I did not measure (the per-prompt speed of the alone run ranges from 14.9 to 19.1 tokens per
  second). Speed is the server's `predicted_per_second` summed as total tokens over total decode time; the wall-clock
  ratio is the sum of request wall times (alone over mode). The interval is a paired bootstrap that resamples the 20
  prompts (10,000 resamples, seed 1); it does not include run-to-run noise.

## A3: speed per mode

Setup: as above, 20 prompts, one run per mode, the alone run first. Measured; `results/a3_stats.json`
(`a3_stats.py` reproduces everything except the tokens per verify step, which come from the server logs; for 3 drafted
the committed counts give the same figure, 1 + 1,965 / (3,876 / 3) = 2.52, and for 7 drafted 1 + 2,160 / (7,627 / 7) =
2.98 against 2.97 from the logs, a step near the end of a request being able to draft fewer than 7).

| mode (one run each) | aggregate tokens per second | speed-up [95% prompt bootstrap] | chat | reason | wall-clock ratio | drafted / accepted | accepted per drafted | tokens per verify step | same text as alone |
|---|---|---|---|---|---|---|---|---|---|
| model alone | 17.62 | 1 | 1 | 1 | 1 | | | 1 | 20/20 |
| DSpark, 3 drafted (default) | 22.42 | 1.27 [1.18, 1.38] | 1.17 | 1.42 | 1.25 | 3,876 / 1,965 | 50.7% | 2.52 | 18/20 |
| DSpark, 7 drafted | 18.57 | 1.05 [0.96, 1.17] | 0.93 | 1.26 | 1.05 | 7,627 / 2,160 | 28.3% | 2.97 | 17/20 |

By category, tokens per second against the alone run's 17.5 (chat) and 17.7 (reason): 3 drafted 20.6 (accepted 43.5% of
drafted) and 25.1 (61.3%); 7 drafted 16.3 (22.7%) and 22.3 (37.9%). The speed-up on only the prompts whose text equals
the model alone's is 1.29 (3 drafted, 18 prompts) and 1.09 (7 drafted, 17 prompts), so the differing prompts do not
drive the result. Per prompt, the speed-up at 3 drafted has median 1.27 (0.96 to 1.69); at 7 drafted median 1.10 (0.74
to 1.56). Tokens per verify step = 1 + accepted drafts per step, taken from the server's own `mean len` line per request
(the aggregate over the 20 requests; the mean of the 20 request values is 2.59 and 3.20).

What this does not say: that 3 is the best drafted length (2, 4, 5 and 6 were not run; Unsloth's page says its own app
uses 2 for this model and found it fastest at default sampling, which I did not test; page and revision:
https://huggingface.co/unsloth/Inkling-2-Mini-GGUF at `8078d149`); anything about other prompts
(English, mostly chain of thought, at most 192 tokens), sampling above temperature 0, batches above 1, or other quants
of the target (IQ4_NL only). The draft's memory was not measured here.

## D1: is the speculative text the model's own, up to numerics?

Setup: the same 20 prompts, request and server flags as A3, plus `logprobs: true, top_logprobs: 2` (the token's id and the
top-2 log-probabilities, which are log-softmax of the target's logits, so a log-probability gap equals a logit gap);
three separate server launches: the model alone twice and DSpark at 3 drafted (`--spec-draft-n-max 3`), one run each;
this ran on battery power (63%), A3 on AC, which greedy decoding does not depend on. Raw ids and text stay on the
machine; `results/d1_dspark_divergence.json` has numbers and hashes only (no text, no token ids).

- **The model alone is exactly repeatable:** the two alone runs have identical token ids on 20 of 20 prompts, and the
  top-2 log-probabilities are bit for bit equal at every position of every prompt (prompts with any difference: 0). All
  three D1 runs reproduce A3's text hashes (20/20), and DSpark's drafted and accepted counts equal A3's (3,876 and 1,965).
- **DSpark at 3 drafted differs from the model alone on 2 of 20 prompts** (`chat-02` and `chat-07`, the same two against
  both alone runs). At the first differing token the top-2 gap is small in both paths:

| prompt | first differing token (0-based, reasoning included) | gap in the alone run | gap in DSpark's verification | positions with a smaller gap, of 3,276 alone / 3,284 DSpark positions |
|---|---|---|---|---|
| chat-02 | 154 | 0.0055 nats (probabilities 0.145 and 0.144) | 0.0136 nats (0.146 and 0.144) | 3 / 12 |
| chat-07 | 130 | 0.0108 nats (0.432 and 0.428) | 0.0039 nats (0.431 and 0.429) | 9 / 1 |

In each path the token it chose was its own top-1 and the other path's token was its top-2. For scale, over all 3,276
generated positions of the alone run the gap has median 5.40 nats, 10th percentile 0.51, 1st percentile 0.048; 2.2% of
positions are below 0.1 nats.

- **The two paths do not compute identical numbers:** on the shared prefix before the split, the chosen token's
  log-probability differs between the alone run and DSpark's verification by up to 0.048 nats on these two prompts (up to
  0.13 over all 20), more than the split gaps. So the pattern fits a numerical difference between the two paths (a
  verify step evaluates several tokens in one batch, so the matmul shapes differ on Metal) flipping a near-tie. I did not
  test that cause directly. Unsloth's page for the draft says the same about greedy output with a drafter: it is not
  guaranteed bit-identical because batched verification can flip near-tie tokens (it names CUDA), and that this is not a
  drafter defect.
- **By design it should be lossless:** reading the llama.cpp source at aa631e0 (not tested here), at temperature 0 the
  server accepts a drafted token only if it equals the target's greedy token (`common/sampling.cpp`, around lines
  698 to 730); the probabilistic acceptance applies only above temperature 0 (`tools/server/server-context.cpp`, around
  line 581); and the recurrent (short-convolution) state is rolled back through `n_rs_seq` snapshots
  (`common/common.h`, around lines 418 to 429).
- **Limits:** one run per mode, 20 prompts and 2 differences at 3 drafted tokens; D1 checked the 3-drafted mode only, and
  the third difference at 7 drafted, `chat-03`, was not examined; after the split the texts diverge, so nothing is said
  about later tokens; the check does not show that verification is exact in general, only that these two differences are
  near-ties and that the model alone is repeatable. "Consistent with lossless up to numerics" is the claim, not "lossless".

## The DSpark file: where it comes from, and licences

The draft is not Team 12's and not ours. Unsloth's `dspark/README.md` in `unsloth/Inkling-2-Mini-GGUF` says the drafters
are "converted from Inkling 2 Mini's own 3-layer block drafter (`mtp.safetensors`, block size 8)", i.e. the drafter in
the original Thinking Machines checkpoint, converted to GGUF (Q8_0 for the projections) by Unsloth. The string
`Src_B35740` in the file's `general.name` is a name inside the file, not an author; I could not find more about who
trained it than that. Licences: `thinkingmachines/Inkling-2-Mini` is Apache-2.0; the Unsloth repository is tagged
`apache-2.0`; the ggml-org page of the target declares no licence of its own (only the base model). The prompts are
Team 12's own `prompts_v1.jsonl`. The model files are not in this folder and nothing is redistributed.

## Not measured

- Our own model: nothing of ours was measured; what a draft would cost or gain there is unknown.
- Other drafted lengths than 3 and 7, other prompts, sampling above temperature 0, batches above 1, other quants.
- The cause of the three text differences (`chat-02` and `chat-07` at 3 drafted, `chat-03` also at 7; only hashes, and for D1
  local ids, were kept; D1 covers the 3-drafted mode only), and run-to-run noise of the speeds.
- The draft's memory, and long contexts (4,096 tokens here).

## Files and rerun

| file | what |
|:--|:--|
| [`run_a3.py`](run_a3.py) | A3: one `llama-server` launch per mode, 20 requests each; stores text hashes, counts and speeds |
| [`run_d1_chat.py`](run_d1_chat.py) | D1 raw capture (token ids, text, top-2 log-probabilities) into a local folder, never committed |
| [`analyze_d1.py`](analyze_d1.py) | D1 numbers only (no text, no token ids) from the raw files and the A3 file |
| [`a3_stats.py`](a3_stats.py) | intervals, per category, wall-clock ratio, same-text speed-up, tokens per verify step (from server logs) |
| [`dump_gguf_meta.py`](dump_gguf_meta.py) | GGUF header keys as JSON (used for `results/meta_dspark.json`) |
| [`test_inkling_dspark.py`](test_inkling_dspark.py) | `a3_stats.py` reproduces the committed numbers; the result files hold no paths, text or token ids (CPU) |
| `results/a3_dspark.json` | per mode and prompt: category, generated and prompt tokens, speed, drafted and accepted tokens, wall time, `text_sha256`; the commands (file names only) |
| `results/a3_stats.json` | the statistics of the table above |
| `results/d1_dspark_divergence.json` | D1 numbers: per prompt token counts, hashes, the first differing position, gaps; summary |
| `results/files.json`, `meta_dspark.json`, `environment.json` | pinned files, the draft's GGUF keys, machine and build |

<details>
<summary><b>Rerun</b> (from the repository root; <code>$B</code> = llama.cpp aa631e0's <code>build/bin</code>)</summary>
<br>

```
D=teams/12-quantization/serving/speculative/inkling_dspark
python $D/run_a3.py --llama $B --model <Inkling-2-Mini-IQ4_NL.gguf> --draft <dspark-Inkling-2-Mini-Q8_0.gguf> \
    --out /tmp/a3_dspark.json --logdir /tmp/a3_logs                 # alone, dspark:default, dspark:7 (about 10 min of Metal)
python $D/a3_stats.py --a3 /tmp/a3_dspark.json --logs /tmp/a3_logs --out /tmp/a3_stats.json
python $D/run_d1_chat.py --llama $B --model <...IQ4_NL.gguf> --draft <...Q8_0.gguf> --out /tmp/d1_raw --logdir /tmp/a3_logs
python $D/analyze_d1.py --data /tmp/d1_raw --a3 /tmp/a3_dspark.json --out /tmp/d1_dspark_divergence.json
python -m pytest $D/test_inkling_dspark.py -q
```

Numbers from a new run will differ in the speeds (and may differ in which prompts split); the committed results are the
30 Nov run. Speed runs need a quiet machine.
</details>
