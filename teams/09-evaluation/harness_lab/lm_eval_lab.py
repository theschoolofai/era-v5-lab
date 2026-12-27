"""eval-mini on a Team 5 lab model: the lm-eval model class, the task-group runner, and the scorer that
``run_lab_ckpt.py --scorer lm_eval_lab:team5`` loads (``eval_watcher.py`` runs that on every new checkpoint).

LabLM follows lm_eval's HF model (HFLM) for log-likelihood requests, as teams/12-quantization/eval_mini/llamacpp_lm.py
does for GGUF files: trailing spaces of the context move to the continuation, the continuation tokens are the tail of
the jointly tokenized string, the sequence is left-truncated to the model's context, and the score is the summed
log-probability of the continuation tokens. Like Team 5's training windows (week2/data.py), every sequence starts with
the BOS token <|begin_of_text|>. One change from HFLM (#2156): when the joint tokens do not start with the context's
tokens, the tokenizer merged across the boundary and that tail is not the continuation's bytes, so the continuation's
own tokens are scored and the request is counted ("boundary merges"). With the tokenizer.json, a freeze-set run with
any is not scored. With the production encoder (below) they are counted in guard.json and the run is scored: its
dictionary units span pre-tokens, every checkpoint of a run uses the same encoder, and no freeze-set score was ever
recorded on its ids, so there is no older rule to mix with.

Speed (course rule of 13 Nov: batched operations, no Python loop over tokens, no avoidable host-device syncs):
- each distinct text is tokenized once, in one batched tokenizer (or encoder) call per request list;
- requests with the same input tokens share one forward row (the answer letters of a multiple-choice item);
- rows are sorted by length and batched under --max-batch-tokens, right-padded with the `valid` mask (attention is
  causal and the MoE skips invalid rows, so padding does not change a real position);
- the output head runs only on the continuation positions, in chunks, so a 131,072-way softmax is never built for the
  whole batch, and each batch makes one device-to-host copy;
- lm-eval indexes only the task folders in eval_lab_v1.yaml, and its per-call environment report (pip list, OS queries,
  git) is skipped.

    # what the watcher runs for each checkpoint (Tier A = the freeze set; Tier B = the labelled diagnostics)
    python teams/09-evaluation/harness_lab/run_lab_ckpt.py --run-dir <remote_root>/<run_id> --step <N> --device cuda \\
        --scorer lm_eval_lab:team5 --out <file> --model-config <arm.yaml | manifest.json> --tokenizer <tokenizer.json> \\
        --tokenizer-sha256 <sha256> --byte-table <raw table .npz> --tier A --max-batch-tokens 16384 \\
        --hf-home <HF cache> --offline

The final dictionary (#1510) is a plain byte table folder, read by Team 5's Artifacts (#1528): give
--byte-table <folder> --duplicate-rows <duplicate_rows.tsv> --pos-dim <the model's ke_max_pos> (both required with a
folder, refused with an .npz). Above p1536's 131,072 ids the tokenizer.json does not give the production encoder's
ids, so the scorer stops on such a vocabulary (refuse_text_ids_above_p1536) unless it is given the run's dictionary
and encoder (#2433, production_encoder.py):
        --dictionary <package> --dictionary-sha256 <sha256> --encoder-sha256 <sha256> [--encoder <supertok_enc>]
Every benchmark text is then encoded by KE2's UnitTokenizer (encoder v2, as the shard writer), one batch per call, and a
repeated id is scored as its first id once Team 5 has week2.repeated_ids (#2285). The pins, the dictionary's rows
against the byte table and the encoder's golden ids are checked at setup, before the export; the result records and
guard.json name the dictionary and encoder ("encoder").

--max-batch-tokens has no default (a stage value, TSAI's rule of 6 Dec). 16384 was the fastest of 16384, 32768 and
65536 on a 16 GB GPU, with identical scores; a row longer than the value gets a forward pass of its own.

Before the export, the checkpoint is checked against its run's manifest.json: for --team5-run the folder's own, whose
config.model the model settings must equal; for a store the --model-config file, which must name the store's run_id.
The tokenizer and table, and every Team 5 file this process loaded, must be the ones the run recorded, or nothing is
scored. With no run manifest.json (an arm YAML or a model
map), the scores are written with a note that this was not checked.

Next to the result file, <result>.guard.json (written first) keeps what the log line GUARD prints (pooled freeze-set
accuracy, the floor, complete) and LabLM's counts per task group: encode fallbacks, truncated requests (longer than
the model's block, so cut from the left), and boundary merges (above). The v1 records do not carry them: Team 8's
load_jsonl.py drops unknown fields.

Firewall (firewall/eval_firewall.md, section 3): with --offline it needs no network, reads only its inputs, never logs
samples or prompts, and writes scores only. Token ids are cached in memory for one process and never written.
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import importlib
import json
import logging
import math
import os
import platform
import sys
import tempfile
import time
from contextlib import contextmanager, nullcontext
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lm_eval.api.model import LM  # imports neither datasets nor huggingface_hub, so --hf-home still takes effect

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent                                                # teams/09-evaluation
HARNESS05 = TEAM.parent / "05-architecture" / "harness"           # Team 5's week2 package, used as is
TASKS_DIR = TEAM / "harness_code_indic" / "tasks"                 # MILU task configs
LM_EVAL_TASKS = Path(sys.modules[LM.__module__].__file__).resolve().parents[1] / "tasks"
HEAD_CHUNK_BYTES = 256 << 20         # fp32 logits per output-head chunk (512 positions at a 131,072 vocabulary)
PROBE_SHAPE, PROBE_SEED = (2, 32), 1234
TIER_ROLE = {"A": ("freeze",), "B": ("diagnostic",), "AB": ("freeze", "diagnostic")}
GUARD_SCHEMA = "eval_lab_guard_v1"   # <result>.guard.json, written next to each result (Team5Scorer.write_result)
LM_COUNTERS = ("encode_fallbacks", "truncated_requests", "requests_scored", "rows_scored",   # LabLM's, kept in it
               "boundary_merges")


def split_pair(context: str, continuation: str) -> tuple[str, str]:
    """HFLM's rule: trailing whitespace of the context belongs to the continuation."""
    n = len(context) - len(context.rstrip())
    return (context[:-n], context[-n:] + continuation) if n else (context, continuation)


def joint_tail(context_ids, joint_ids):
    """HFLM's continuation ids, the joint ids after the context's, or None when the joint ids do not start with the
    context ids. Then the boundary fell inside one pre-token (p1536's pre-tokenizer keeps a run of punctuation in one
    piece: ":(" for "Answer:" + "(A)", or a final "." or backslash with the newline that starts a latex_v1_env choice),
    and that tail drops or adds bytes at the boundary (#2156). The callers then score the continuation's own ids, which
    hold exactly its bytes, and count the request."""
    n = len(context_ids)
    if len(joint_ids) >= n and np.array_equal(np.asarray(joint_ids[:n]), np.asarray(context_ids)):
        return joint_ids[n:]
    return None


# The start of every scored sequence (--rule). production (TSAI, G9 3 Dec; the rule of val_bpb.py, #1379): the EOS of the frozen
# p1536 tokenizer, which ends every corpus-v1 document, is the context of the first token; held-out documents also end with it
# as a scored target of 0 bytes. lab: the artifacts' BOS, no final EOS (the rule of #1296 and #1413, kept for old comparisons).
PRODUCTION_EOS = 130822
RULES = ("production", "lab")
# p1536's ids, the same value as in val_bpb.py and verify_bpb_scorer.py (a test keeps the three equal). Kept here, not
# imported: Team 10's tests load this file by its path, without this folder on sys.path.
P1536_VOCAB = 131072


def refuse_text_ids_above_p1536(artifacts, where: str, encoder=None) -> None:
    """Stop on a vocabulary above p1536 unless the text is encoded by the production encoder (`encoder`, opened and
    checked by production_encoder.open_encoder, #2433). Above p1536 the tokenizer.json does not give the production
    encoder's ids: it never reaches a dictionary unit that spans pre-tokens, and it turns a forced placeholder into
    p1536 pieces or into the learned piece with the same bytes. Those ids still rebuild the bytes, so encode_fallbacks
    does not see it. The rule of val_bpb.py and verify_bpb_scorer.py (#1563), applied to the benchmark scorers.
    P1536_VOCAB is read at call time."""
    n = len(artifacts.lengths)
    if n > P1536_VOCAB and encoder is None:
        raise SystemExit(f"{where}: the vocabulary has {n:,} ids, above p1536's {P1536_VOCAB:,}. Without the production "
                         "encoder this scorer encodes benchmark text with the tokenizer.json, which does not give the "
                         "production encoder's ids, so scoring would use a segmentation the model was not trained on. "
                         "Give --dictionary, --dictionary-sha256 and --encoder-sha256 (the run's). Not scored.")


def production_encoder():
    """production_encoder.py beside this file (the encoder flags and checks, #2433), loaded by its path like table_args()."""
    name = "team9_production_encoder"
    if name not in sys.modules:
        import importlib.util

        spec = importlib.util.spec_from_file_location(name, HERE / "production_encoder.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


class StartToken:
    """The artifacts with another start token: Team 5's DocumentWindows puts artifacts.bos_id before each document's first
    window. Everything else is the artifacts' own."""

    def __init__(self, artifacts, start: int):
        self._artifacts, self.bos_id = artifacts, int(start)

    def __getattr__(self, name):
        if name == "_artifacts":  # not set yet (copy, pickle): no recursion
            raise AttributeError(name)
        return getattr(self._artifacts, name)


def start_token(artifacts, rule: str, vocab: int | None = None) -> int:
    """The id that opens every scored sequence under `rule`."""
    if rule == "lab":
        return int(artifacts.bos_id)
    if rule != "production":
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    tokenizer = getattr(artifacts, "tokenizer", None)
    if tokenizer is not None and tokenizer.token_to_id("<|endoftext|>") != PRODUCTION_EOS:
        raise ValueError(f"the tokenizer's <|endoftext|> is not {PRODUCTION_EOS}: the production rule needs this tokenizer's EOS id")
    if vocab is not None and vocab <= PRODUCTION_EOS:
        raise ValueError(f"the model has {vocab} ids and cannot hold the production start token {PRODUCTION_EOS}: use --rule lab")
    return PRODUCTION_EOS


def text_ids(art, texts: list[str], encoder=None, first_ids=None) -> list[np.ndarray]:
    """The ids of `texts` in one call: the tokenizer's, or the production encoder's (one batch, no EOS; it stops when
    its round-trip check says the ids do not rebuild a text's normalized bytes). Each repeated id is then written as its
    first id (first_ids: production_encoder.first_ids, #2285; None without repeated rows or week2.repeated_ids)."""
    if not texts:
        return []
    if encoder is None:
        ids = [np.asarray(e.ids, dtype=np.int64) for e in art.tokenizer.encode_batch(texts, add_special_tokens=False)]
    else:
        docs = encoder.encode_batch(texts)   # the encoder never writes a special id from text (tokenize_stage.py)
        if len(docs) != len(texts):
            raise SystemExit(f"the production encoder gave {len(docs)} results for {len(texts)} texts. Not scored.")
        bad = sum(getattr(doc, "rt_ok", None) is False for doc in docs)
        if bad:
            raise SystemExit(f"the production encoder's ids do not rebuild the normalized text of {bad} of {len(texts)} "
                             "texts (its round-trip check): the encoder and the dictionary disagree. Not scored.")
        ids = [np.asarray(doc.ids, dtype=np.int64) for doc in docs]
    return production_encoder().to_first_ids(ids, first_ids)


def exact_ids(art, texts, encoder=None, first_ids=None) -> list[list[int]]:
    """Ids that must rebuild each text exactly (minibench's code rows and held-out documents), as lists. The tokenizer:
    Team 5's Artifacts.encode per text, which refuses a text its ids do not rebuild. The production encoder: one batch
    (text_ids), its round-trip check passed, repeated ids as first ids."""
    texts = list(texts)
    if encoder is None:
        return [art.encode(text) for text in texts]
    return [ids.tolist() for ids in text_ids(art, texts, encoder, first_ids)]


class LabLM(LM):
    def __init__(self, model, artifacts, block_size: int, device, bf16: bool, max_batch_tokens: int,
                 head_rows: int | None = None, start: int | None = None, encoder=None):
        # max_batch_tokens has no default: a stage value, given at run time (TSAI's rule, 6 Dec)
        super().__init__()
        self.model, self.art, self.block = model, artifacts, int(block_size)
        self._device = torch.device(device)    # lm_eval's LM exposes it as the read-only property `device`
        self.autocast = (lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)) if bf16 else nullcontext
        self.bos, self.pad = (artifacts.bos_id if start is None else int(start)), artifacts.pad_id   # bos: the start token of the rule
        self.max_batch_tokens = int(max_batch_tokens)
        self.head_rows = int(head_rows or max(1, HEAD_CHUNK_BYTES // (4 * model.head.out_features)))
        self.encode_fallbacks = 0      # distinct texts whose ids do not rebuild the exact UTF-8 (Team 5's strict check)
        self.truncated_requests = 0    # requests whose oldest tokens did not fit the block (the left cut below)
        self.boundary_merges = 0       # requests scored with the continuation's own ids (joint_tail, #2156)
        self.requests_scored = 0
        self.rows_scored = 0
        self._ids: dict[str, np.ndarray] = {"": np.zeros(0, dtype=np.int64)}
        # The production encoder (production_encoder.py, #2433), or None: the tokenizer.json's ids.
        self.encoder = encoder
        self.first_ids = production_encoder().first_ids(artifacts)   # #2285: a repeated id is scored as its first id

    # ------------------------------------------------------------------ tokenization
    def _encode_many(self, texts) -> None:
        """Token ids of every text not seen yet: the tokenizer's, as with Team 5's Artifacts.encode, or the production
        encoder's (text_ids, one call). A text whose ids do not rebuild its exact UTF-8 bytes from the byte table is counted:
        Artifacts.encode refuses it, and #387 then took the same tokenizer ids."""
        new = [t for t in dict.fromkeys(texts) if t not in self._ids]
        if not new:
            return
        table, lengths = self.art.bytes, self.art.lengths
        cols = np.arange(table.shape[1])
        # getattr: tests call LabLM._encode_many on a namespace that has only art, _ids and encode_fallbacks
        for text, ids in zip(new, text_ids(self.art, new, getattr(self, "encoder", None), getattr(self, "first_ids", None))):
            if table[ids][cols < lengths[ids][:, None]].tobytes() != text.encode("utf-8"):
                self.encode_fallbacks += 1
            self._ids[text] = ids

    def exact_ids(self, texts) -> list[list[int]]:
        """exact_ids() with this LabLM's artifacts and encoder: not cached and not counted."""
        return exact_ids(self.art, texts, self.encoder, self.first_ids)

    def token_ids(self, texts) -> list[np.ndarray]:
        """The tokenizer's (or the production encoder's) IDs of each text (cached, fallbacks counted as above)."""
        texts = list(texts)
        self._encode_many(texts)
        return [self._ids[text] for text in texts]

    # ------------------------------------------------------------------ scoring
    def loglikelihood(self, requests, disable_tqdm: bool = False):
        pairs = [split_pair(*req.args) for req in requests]
        self._encode_many([c for c, _ in pairs] + [c + x for c, x in pairs])
        tails = [joint_tail(self._ids[c], self._ids[c + x]) for c, x in pairs]
        merged = [x for (_, x), tail in zip(pairs, tails) if tail is None]
        self._encode_many(merged)          # only these continuations are encoded alone (encode_fallbacks as before)
        self.boundary_merges += len(merged)
        return self.loglikelihood_tokens((self._ids[c], self._ids[x] if tail is None else tail)
                                         for (c, x), tail in zip(pairs, tails))

    def loglikelihood_tokens(self, pairs, *, allow_truncation=True):
        """Score explicit context and continuation token IDs with the same batched forward pass."""
        rows, row_of, members, targets = [], {}, [], []
        cut = 0
        for i, (ctx, cont) in enumerate(pairs):
            if not len(cont):
                raise ValueError("a continuation produced no tokens")
            too_long = len(ctx) + len(cont) > self.block       # the slice below then drops the oldest tokens
            if too_long and not allow_truncation:
                raise ValueError("context and continuation exceed the model context window")
            cut += too_long
            toks = np.concatenate(([self.bos], ctx, cont))[-(self.block + 1):]      # left-truncate, as HFLM does
            n = min(len(cont), len(toks) - 1)
            inputs = toks[:-1]
            j = row_of.setdefault(inputs.tobytes(), len(rows))
            if j == len(rows):
                rows.append(inputs)
                members.append([])
            members[j].append(i)
            targets.append(toks[-n:])                     # position p of the row predicts token p + 1
        lens = np.fromiter(map(len, rows), dtype=np.int64, count=len(rows))
        out = [None] * len(targets)
        batch: list[int] = []
        for j in np.argsort(-lens, kind="stable").tolist():
            if batch and (len(batch) + 1) * int(lens[batch[0]]) > self.max_batch_tokens:
                self._score_rows(batch, rows, lens, members, targets, out)
                batch = []
            batch.append(j)
        if batch:
            self._score_rows(batch, rows, lens, members, targets, out)
        self.truncated_requests += cut
        self.requests_scored += len(targets)
        self.rows_scored += len(rows)
        return out

    def _score_rows(self, batch, rows, lens, members, targets, out) -> None:
        dev, width = self._device, int(lens[batch[0]])
        blen = lens[batch]
        ids = np.full((len(batch), width), self.pad, dtype=np.int64)
        for k, j in enumerate(batch):
            ids[k, : blen[k]] = rows[j]
        reqs = [i for j in batch for i in members[j]]
        per_row = np.fromiter((len(members[j]) for j in batch), dtype=np.int64, count=len(batch))
        n = np.fromiter((len(targets[i]) for i in reqs), dtype=np.int64, count=len(reqs))
        starts = np.cumsum(n) - n
        end = np.repeat(np.arange(len(batch)) * width + blen, per_row)            # flat index just past each input row
        pos = np.repeat(end - n - starts, n) + np.arange(int(n.sum()))             # every continuation position
        tgt = torch.from_numpy(np.concatenate([targets[i] for i in reqs])).to(dev)
        ids_t = torch.from_numpy(ids).to(dev)
        valid = torch.arange(width, device=dev)[None, :] < torch.from_numpy(blen).to(dev)[:, None]
        with torch.inference_mode(), self.autocast():
            hidden = self.model.hidden(ids_t, valid)
            picked = hidden.reshape(-1, hidden.shape[-1]).index_select(0, torch.from_numpy(pos).to(dev))
            logp_t, hit = [], []
            for a in range(0, len(pos), self.head_rows):
                logp = torch.log_softmax(self.model.head(picked[a: a + self.head_rows]).float(), dim=-1)
                t = tgt[a: a + self.head_rows]
                logp_t.append(logp.gather(1, t[:, None]).squeeze(1))
                hit.append(logp.argmax(-1).eq(t))
            both = torch.stack((torch.cat(logp_t), torch.cat(hit).float())).cpu().numpy()   # the one copy per batch
        sums = np.add.reduceat(both[0].astype(np.float64), starts)
        greedy = np.logical_and.reduceat(both[1] > 0.5, starts)
        for i, s, g in zip(reqs, sums.tolist(), greedy.tolist()):
            out[i] = (s, g)

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError("eval_lab_v1 has no perplexity tasks")

    def generate_until(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError("eval_lab_v1 scores log-likelihood tasks only (no generation)")


# ---- lm-eval task groups ---------------------------------------------------------------------------------------------

def _n_items(res, task):
    ns = res.get("n-samples", {})
    if task in ns:
        return {"effective": ns[task]["effective"], "original": ns[task]["original"]}
    # A group (mmlu): this call evaluated only that group, so its leaf tasks are all the n-samples entries.
    return {"effective": sum(v["effective"] for v in ns.values()), "original": sum(v["original"] for v in ns.values())}


@contextmanager
def without_env_report():
    """lm-eval's simple_evaluate ends every call with torch's collect_env (pip list and OS queries) and a git lookup,
    for result fields (pretty_env_info, git_hash) this scorer never writes: 16 s on the first call and 5 s on each
    later one on the laptop, 2 calls for Tier A and 4 for Tier B. They are skipped for the calls made here."""
    import lm_eval.evaluator as ev

    saved = ev.add_env_info, ev.get_git_commit_hash
    ev.add_env_info, ev.get_git_commit_hash = (lambda results: None), (lambda: None)
    try:
        yield
    finally:
        ev.add_env_info, ev.get_git_commit_hash = saved


def check_lm_eval_version(cfg: dict) -> None:
    """The task folders, prompts and default seeds of eval_lab_v1.yaml are lm-eval's at one version, the one the
    lm-eval records of results/eval_mini_v1.json used; another version can change the numbers without an error."""
    have, want = metadata.version("lm_eval"), str(cfg["lm_eval_version"])
    if have != want:
        raise SystemExit(f"eval_lab_v1.yaml pins lm-eval {want}; this environment has {have}")


_TASK_MANAGERS = {}


def task_manager(paths, include_defaults: bool = True):
    """One lm-eval TaskManager per process and path set. The default index opens every task YAML (about 14,000 files in
    lm-eval 0.4.13); with include_defaults=False only the listed folders are read."""
    key = (tuple(str(p) for p in paths), include_defaults)
    if key not in _TASK_MANAGERS:
        from lm_eval.tasks import TaskManager

        _TASK_MANAGERS[key] = TaskManager(include_path=[str(p) for p in paths], include_defaults=include_defaults)
    return _TASK_MANAGERS[key]


def evaluate_group(lm, group, spec, tm, limit=None):
    """Yield (task entry, {"results", "n"}) for every task of one config group. Never logs samples or prompts."""
    import lm_eval

    s = group["seed"]
    common = dict(model=lm, task_manager=tm, log_samples=False, write_out=False, apply_chat_template=False,
                  fewshot_as_multiturn=False, random_seed=s["random"], numpy_random_seed=s["numpy"],
                  torch_random_seed=s["torch"], fewshot_random_seed=s["fewshot"])
    if group["items"] == "limit":
        # Same as harness/run_eval_mini.py: one call per task, lm-eval's first-N items, the task's own 0-shot config.
        for e in group["tasks"]:
            n = min(limit, e["limit"]) if limit else e["limit"]
            print(f"  scoring {e['task']} (limit {n})", flush=True)
            with without_env_report():
                res = lm_eval.simple_evaluate(tasks=[e["task"]], num_fewshot=e["num_fewshot"] or None, limit=n,
                                              **common)
            yield e, {"results": res["results"], "n": {e["task"]: _n_items(res, e["task"])}}
    else:
        # Same as harness_code_indic/run_lm_eval.py with the eval-mini spec: the spec's doc ids, grouped by shot count.
        by_shot = {}
        for e in group["tasks"]:
            by_shot.setdefault(e["num_fewshot"], []).append(e)
        for shot, entries in by_shot.items():
            names = [e["task"] for e in entries]
            print(f"  scoring {', '.join(names)} ({shot}-shot, spec items)", flush=True)
            samples = {t: spec["tasks"][t]["doc_ids"][:limit] if limit else spec["tasks"][t]["doc_ids"] for t in names}
            with without_env_report():
                res = lm_eval.simple_evaluate(tasks=names, num_fewshot=shot, samples=samples, **common)
            for e in entries:
                yield e, {"results": res["results"], "n": {e["task"]: _n_items(res, e["task"])}}


def points_or_none(x):
    """lm-eval gives a stderr as a fraction, "N/A", or NaN when it cannot compute one (for example 2 items in a test);
    the v1 schema wants points or null."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(100 * v, 2) if math.isfinite(v) else None


def records_for(entry, res, group, spec_sha, label, limit, test_note, common):
    """The v1 record fields of one task (acc, and acc_norm where lm-eval gives it), as #387's run_team5_runs.py."""
    task, r, n = entry["task"], res["results"][entry["task"]], res["n"][entry["task"]]
    if limit:
        item_set = f"limit:{limit}"
    elif group["items"] == "spec":
        item_set = f"spec:{spec_sha}"
    else:
        item_set = f"limit:{entry['limit']}"
    notes = [label["diagnostic"] if entry["role"] == "diagnostic" else label["freeze"]] + test_note
    return [{**common, "task": task, "metric": m, "filter": "none", "primary": m == entry["primary"],
             "value": round(100 * r[f"{m},none"], 2), "stderr": points_or_none(r.get(f"{m}_stderr,none")),
             "n_items": n["effective"], "n_items_total": n["original"], "item_set": item_set, "profile": group["profile"],
             "num_fewshot": entry["num_fewshot"], "seed": dict(group["seed"]), "notes": notes}
            for m in ("acc", "acc_norm") if f"{m},none" in r]


# ---- the Team 5 model ------------------------------------------------------------------------------------------------

def week2():
    if str(HARNESS05) not in sys.path:
        sys.path.append(str(HARNESS05))
    from week2.artifacts import Artifacts
    from week2.model import LanguageModel

    return Artifacts, LanguageModel


def table_args():
    """table_args.py beside this file (the --duplicate-rows and --pos-dim flags, #1528), loaded by its path when first
    needed: Team 10's tests load this file by its path, without this folder on sys.path."""
    name = "team9_table_args"
    if name not in sys.modules:
        import importlib.util

        spec = importlib.util.spec_from_file_location(name, HERE / "table_args.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def load_model_config(path: Path, runtime: Path | None = None, resolution: Path | None = None) -> dict:
    """Team 5's model map: from a run's manifest.json (``config.model``), a JSON model map, or an arm YAML resolved with
    week2/config.py ``load_runtime`` (plus ``--resolution``, applied as train_week2.py applies it)."""
    week2()
    if path.suffix == ".json":
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc["config"]["model"] if "config" in doc else doc.get("model", doc)
    from week2.config import load, load_runtime

    cfg = load_runtime(path, runtime)
    if resolution:
        from train_week2 import apply_resolution

        cfg = apply_resolution(cfg, load(resolution))
    return cfg["model"]


def read_run_manifest(path: Path) -> dict | None:
    """The run's manifest.json when --model-config is one: a JSON with "config", as load_model_config reads it."""
    if path.suffix != ".json":
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    return doc if "config" in doc else None


class _Missing:
    def __repr__(self) -> str:
        return "missing"


MISSING = _Missing()


def differences(run: dict, here: dict, prefix: str = "", keys=None) -> list[str]:
    """'<key>: run X, here Y' for each key (default: all keys of both) whose values differ; nested maps key by key."""
    out = []
    for k in sorted(set(run) | set(here) if keys is None else keys, key=str):
        r, h = run.get(k, MISSING), here.get(k, MISSING)
        if isinstance(r, dict) and isinstance(h, dict):
            out += differences(r, h, f"{prefix}{k}.")
        elif r != h:
            out.append(f"{prefix}{k}: run {r!r}, here {h!r}")
    return out


def loaded_team5_files() -> dict[str, Path]:
    """The Team 5 files this process has imported: week2/*.py and train_week2.py next to the week2 it imported. The
    names are those of a run manifest's ``sources`` (train_week2.py hashes the same files)."""
    week2_dir = Path(sys.modules["week2"].__file__).resolve().parent
    files = {}
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path:
            path = Path(path).resolve()
            if path.parent == week2_dir or path == week2_dir.parent / "train_week2.py":
                files[path.name] = path
    return files


def code_differences(sources: dict, files: dict[str, Path]) -> list[str]:
    """Each loaded file must be in the run's ``sources`` with its sha256: of the raw bytes (Team 5's
    week2.artifacts.sha256), or with LF line endings (a Linux run scored from a Windows checkout with autocrlf)."""
    out = []
    for name, path in sorted(files.items()):
        lf = hashlib.sha256(text_bytes(path)).hexdigest()
        if name not in sources:
            out.append(f"Team 5 {name}: loaded here, not in the run's sources")
        elif sources[name] not in (lf, hashlib.sha256(path.read_bytes()).hexdigest()):
            out.append(f"Team 5 {name}: run {sources[name][:12]}, here {lf[:12]}")
    return out


def build_model(m: dict, art):
    """A fresh Team 5 LanguageModel on CPU (the checkpoint's weights are loaded into it)."""
    _, LanguageModel = week2()
    torch.manual_seed(0)
    return LanguageModel(m, art.bytes, art.lengths)


def probe_loss(model) -> float:
    """Next-token loss on a fixed seeded batch: the probe a trainer passes to Team 7's Checkpointer.save, which
    export_safetensors compares with the saved bits when they were made on the same device class."""
    vocab = model.head.out_features
    ids = torch.randint(0, vocab, PROBE_SHAPE, generator=torch.Generator().manual_seed(PROBE_SEED))
    ids = ids.to(next(model.parameters()).device)
    model.eval()
    with torch.no_grad():
        logits = model(ids, torch.ones_like(ids, dtype=torch.bool))
    return F.cross_entropy(logits[:, :-1].reshape(-1, vocab).float(), ids[:, 1:].reshape(-1)).item()


def text_bytes(path: Path) -> bytes:
    """A text file's bytes with LF line endings: what git stores, so a Windows checkout with core.autocrlf=true
    gives the same sha256 as Linux."""
    return path.read_bytes().replace(b"\r\n", b"\n")


_UMASK = os.umask(0)  # read once at import, before any thread starts: os.umask can only be read by setting it
os.umask(_UMASK)


def _sync_folder(folder: Path) -> None:
    """fsync the folder, so a rename in it is on disk. Windows cannot open a folder for this, so nothing is done there.
    A filesystem that cannot sync a folder answers EINVAL: the file is already in place, so that is not an error."""
    if os.name == "nt":
        return
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError as error:
        if error.errno != errno.EINVAL:
            raise
    finally:
        os.close(fd)


def atomic_write(path: Path, raw: bytes) -> None:
    """Write through a temporary file in the same folder, then os.replace: a reader finds the old file or the whole new
    one, never a part. minibench_lab imports it from here (minibench_gguf.py and Team 12's minibench_vllm.py import it
    from minibench_lab).

    The bytes are fsynced before the replace and the folder after it, so a machine crash also leaves the old file or
    the whole new one, under the result's name. The file gets the mode a plain write gives (0666 less the umask), not
    the temporary file's 0600, which only the writer can read. A failed write or replace keeps the old file and leaves
    no temporary file. Unlike Path.write_bytes, a rewrite gives the file that mode and the writer's owner (not the old
    file's), and on Windows the replace can fail (PermissionError) while another process has the old file open."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(tmp, 0o666 & ~_UMASK)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    _sync_folder(path.parent)


def lm_counts(lm) -> dict[str, int]:
    return {name: int(getattr(lm, name)) for name in LM_COUNTERS}


def check_boundary_merges(merges: int, tier: str, encoder=None) -> None:
    """Stop a freeze-set run with boundary merges (#2156) when the text was encoded with the tokenizer.json. Freeze-set
    scores are compared across checkpoints, and every one recorded so far used HFLM's joint tail: with p1536 no request
    of the 970 items (nor of Tier B's 1,500) merges across the boundary. One that does means the items, prompts,
    lm-eval or tokenizer changed: stop, don't mix rules. With the production encoder (#2433) the merges are counted and
    the run is scored: its units span pre-tokens, so some boundaries merge, the same ones at every checkpoint of a run,
    and no freeze-set score was ever recorded on its ids."""
    if not merges or "freeze" not in TIER_ROLE[tier]:
        return
    if encoder is not None:
        print(f"boundary merges {merges} in a freeze-set run (tier {tier}): production encoder, scored with the "
              "continuation's own tokens and counted in guard.json, not a stop", flush=True)
        return
    raise SystemExit(f"{merges} requests merged across the context-continuation boundary in a freeze-set run (tier "
                     f"{tier}): they were scored with the continuation's own tokens, not HFLM's joint tail that every "
                     "recorded freeze-set score used. Not scored.")


class Team5Scorer:
    """The scorer contract of run_lab_ckpt.py (see its docstring) for a Team 5 LanguageModel."""

    name = "lm_eval"

    def __init__(self, a: argparse.Namespace):
        # Environment first: datasets and huggingface_hub read these at import time, and nothing above imports them.
        if a.hf_home:
            os.environ["HF_HOME"] = str(a.hf_home.resolve())
        if a.offline:
            os.environ["HF_DATASETS_OFFLINE"] = "1"
            os.environ["HF_HUB_OFFLINE"] = "1"
        # Off, as in #387. On, batched encoding was 4.6x faster at 5-shot sizes (about 8 s a Tier A checkpoint on CPU),
        # but the first CPU log run with it on hung once in hellaswag (stopped by --timeout; 5 reruns did not hang).
        # The cause is not proven, so the setting with no hang in any run stays.
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
        for name in ("lm-eval", "lm_eval", "transformers", "huggingface_hub", "urllib3"):
            logging.getLogger(name).setLevel(logging.WARNING)
        import datasets
        import yaml

        # offline, datasets logs two "using the cached version" lines per dataset config: 244 of 332 lines of a Tier A log
        datasets.utils.logging.set_verbosity_error()

        self.a = a
        t0 = time.perf_counter()
        cfg = yaml.safe_load(a.eval_config.read_text(encoding="utf-8"))
        check_lm_eval_version(cfg)
        self.label = cfg["labels"]
        spec_path = TEAM / cfg["spec"]["path"]
        spec = text_bytes(spec_path)
        self.spec_sha = hashlib.sha256(spec).hexdigest()
        if self.spec_sha != cfg["spec"]["sha256"]:
            raise SystemExit(f"{spec_path}: sha256 {self.spec_sha} differs from the config ({cfg['spec']['sha256']})")
        self.spec = json.loads(spec)
        roles = TIER_ROLE[a.tier]
        groups = [dict(g, tasks=[e for e in g["tasks"] if e["role"] in roles]) for g in cfg["groups"]]
        self.groups = [g for g in groups if g["tasks"]]
        self.guard = cfg["guard"]
        self.task_dirs = [TASKS_DIR] + [LM_EVAL_TASKS / d for d in cfg["lm_eval_task_dirs"]]
        self.m = load_model_config(a.model_config, a.runtime, a.resolution)
        self.run_manifest = read_run_manifest(a.model_config)
        self.unchecked: list[str] = []
        head = self.m.get("head_mode", "dense")
        # Load a head's own Team 5 module before collecting the code fingerprint.
        # The dense head is in model.py, and the architecture still checks which head modes it supports.
        if isinstance(head, str) and head.isidentifier() and (HARNESS05 / "week2" / f"{head}.py").is_file():
            importlib.import_module(f"week2.{head}")
        Artifacts, _ = week2()
        self.art = Artifacts(a.tokenizer, a.byte_table, expected_tokenizer_sha=a.tokenizer_sha256,
                             expected_vocab=self.m["vocab_size"], **table_args().table_kwargs(a))
        if self.art.pos_dim != self.m["ke_max_pos"]:
            raise SystemExit(f"byte table P {self.art.pos_dim} differs from the model's ke_max_pos {self.m['ke_max_pos']}")
        # Both before run_lab_ckpt.py exports the checkpoint: the encoder and its pins (#2433), else the stop above p1536.
        self.encoder = production_encoder().open_encoder(a, self.art, "lm_eval_lab")
        refuse_text_ids_above_p1536(self.art, "lm_eval_lab", self.encoder)
        self.rule = getattr(a, "rule", "production")
        self.script_sha = hashlib.sha256(text_bytes(Path(__file__))).hexdigest()
        self.setup_s = time.perf_counter() - t0

    def check(self, manifest: dict) -> None:
        """The checkpoint must come from the run whose settings, inputs and code this process uses.

        ``manifest`` is the --team5-run folder's manifest.json (it has "config") or a Team 7 MANIFEST.json. For a
        folder, the run's manifest.json is that file, and the model map built from --model-config must equal its
        config.model. For a store, it is the --model-config file, which the model map was read from; it must name the
        store's run_id in team7_checkpoint, or the --derived-from run_id for a store made from that run's weights (Team
        10's post-training folders). In both, shared artifact fields and the sources of every Team 5 file this
        process loaded must match. Run-only artifacts are listed as unchecked. Without a run manifest.json, only Team 7's
        env.tokenizer_sha is checked, and every record says the rest was not."""
        run = manifest if "config" in manifest else self.run_manifest
        env = manifest.get("env") or {}
        saved = env.get("tokenizer_sha", "unknown")
        problems = [] if saved in ("unknown", self.a.tokenizer_sha256) else [
            f"env.tokenizer_sha: checkpoint {saved[:12]}, here {self.a.tokenizer_sha256[:12]}"]
        checked = []
        self.unchecked = []
        if run is None:
            self.unchecked = ["model settings and Team 5 code not checked: --model-config is not the run's manifest.json"]
        else:
            if run is manifest:   # a Team 5 run folder: the model map from --model-config must be the run's
                problems += differences(run["config"]["model"], self.m, "config.model.")
                checked = ["config.model"]
            else:                 # a store: the model map was read from this file, so it must be the store's run
                named = (run.get("team7_checkpoint") or {}).get("run_id", MISSING)
                base = self.a.derived_from          # a store made from that run's weights (Team 10's post-training)
                if named != (base or manifest.get("run_id")):
                    problems.append(f"run_id: --model-config is run {named!r}, " + (
                        f"--derived-from says {base!r}" if base else f"the checkpoint is run {manifest.get('run_id')!r}"))
                checked = [f"run_id {named} (config.model read from this manifest.json"
                           + (f"; checkpoint run {manifest.get('run_id')} derived from it)" if base else ")")]
            recorded, art = run.get("artifacts") or {}, self.art.identity()
            both = set(recorded) & set(art)
            problems += differences(recorded, art, "artifacts.", keys=both)
            checked.append(f"artifacts {', '.join(sorted(both)) or 'none recorded'}")
            extra = sorted(set(recorded) - set(art))
            if extra:
                self.unchecked.append(f"run artifacts without a local identity: {', '.join(extra)}")
            if "duplicate_rows_sha256" in art and "duplicate_rows_sha256" not in recorded:   # a plain byte table (#1528)
                self.unchecked.append("duplicate_rows.tsv not checked: the run's manifest.json records no "
                                      "duplicate_rows_sha256")
            if "sources" in run:
                files = loaded_team5_files()
                problems += code_differences(run["sources"], files)
                checked.append(f"Team 5 {', '.join(sorted(files))}")
            else:
                self.unchecked.append("Team 5 code not checked: the run's manifest.json has no sources")
        encoder = getattr(self, "encoder", None)   # val_bpb_lab calls this check on its own class, without one
        if encoder is not None:
            # The production encoder's dictionary must be the one the run's training shards were written with (#2433).
            pinned, recorded = encoder.identity["dictionary_sha256"], production_encoder().recorded_dictionary(run)
            if recorded is None:
                self.unchecked.append("dictionary pin not checked: the run's manifest.json records no "
                                      "batch_source.byte_table.dictionary_sha256")
            elif recorded != pinned:
                problems.append(f"batch_source.byte_table.dictionary_sha256: run {recorded[:12]}, "
                                f"--dictionary-sha256 {pinned[:12]}")
            else:
                checked.append(f"dictionary {pinned[:12]}")
        if self.a.derived_from and (run is None or run is manifest):
            problems.append("--derived-from: for a Team 7 store, with the base run's manifest.json as --model-config")
        if problems:
            fix = ""
            if any(p.startswith("Team 5 ") for p in problems):
                at = f" (MANIFEST.json env.git_sha {env['git_sha']})" if env.get("git_sha", "none") != "none" else ""
                fix = f"\nScore from the commit the run trained with{at}."
            raise SystemExit("the checkpoint's run differs from what this scorer loaded (run vs here); not scored:\n  "
                             + "\n  ".join(problems) + fix)
        if checked:
            print(f"run manifest check ok: {'; '.join(checked)}", flush=True)
        for note in self.unchecked:
            print(f"NOT CHECKED: {note}", flush=True)

    def factory(self):
        return build_model(self.m, self.art)

    def probe(self, model) -> float:
        return probe_loss(model)

    def score(self, model, device: str) -> list[dict]:
        a, dev = self.a, torch.device(device)
        # lab runs train in bf16 on GPU (Team 5's quality-run rule); a GPU without native bf16, and the CPU, use fp32
        bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        model.to(dev).eval()
        hardware = torch.cuda.get_device_name(dev) if dev.type == "cuda" else (platform.processor() or platform.machine())
        encoder = getattr(self, "encoder", None)   # tests build this class without __init__
        common = {"format": "bf16" if bf16 else "fp32", "dtype": "bfloat16" if bf16 else "float32",
                  "decoding": "loglikelihood", "derived_from": None, "hardware": hardware,
                  "harness": {"name": "lm_eval", "version": metadata.version("lm_eval"),
                              "script_sha256": self.script_sha, "rule": self.rule,
                              **({"encoder": dict(encoder.identity)} if encoder is not None else {})}}
        test_note = ([f"TEST RUN (--limit {a.limit}): not a result"] if a.limit else []) + self.unchecked
        lm = LabLM(model, self.art, block_size=self.m["block_size"], device=dev, bf16=bf16,
                   max_batch_tokens=a.max_batch_tokens, start=start_token(self.art, self.rule, self.m["vocab_size"]),
                   encoder=encoder)
        print(f"stage values: block_size {self.m['block_size']} (model config), at most {a.max_batch_tokens:,} padded tokens "
              "per forward pass (a longer row gets a pass of its own)", flush=True)
        t0 = time.perf_counter()
        tm = task_manager(self.task_dirs, include_defaults=False)
        index_s = time.perf_counter() - t0
        missing = [e["task"] for g in self.groups for e in g["tasks"] if e["task"] not in tm.all_tasks]
        if missing:
            raise SystemExit(f"lm-eval tasks not found under {[str(p) for p in self.task_dirs]}: {missing}")
        records, groups = [], {}
        for g in self.groups:
            before = lm_counts(lm)
            for entry, res in evaluate_group(lm, g, self.spec, tm, a.limit):
                records += records_for(entry, res, g, self.spec_sha, self.label, a.limit, test_note, common)
            after = lm_counts(lm)
            groups[g["name"]] = {name: after[name] - before[name] for name in LM_COUNTERS}
        score_s = time.perf_counter() - t0 - index_s
        print(f"lm-eval ({hardware}, {common['format']}): {lm.requests_scored} requests in {lm.rows_scored} forward "
              f"rows, encode fallbacks {lm.encode_fallbacks}, truncated requests {lm.truncated_requests}, "
              f"boundary merges {lm.boundary_merges}; "
              f"setup {self.setup_s:.1f} s, task index {index_s:.1f} s, scoring {score_s:.1f} s", flush=True)
        check_boundary_merges(lm.boundary_merges, a.tier, encoder)
        # Stored by write_result as <result>.guard.json. Per group, encode_fallbacks counts only texts no earlier group
        # had encoded (LabLM encodes each distinct text once per process).
        self.guard_doc = {"schema_version": GUARD_SCHEMA, "tier": a.tier, "limit": a.limit,
                          "guard": self.print_guard(records), "counts": lm_counts(lm), "groups": groups,
                          **({"encoder": dict(encoder.identity)} if encoder is not None else {})}
        return records

    def print_guard(self, records) -> dict | None:
        """Pooled freeze-set accuracy over the items scored (decision 3 of results/config_freeze_proposal.md): printed,
        and returned for <result>.guard.json. None when no freeze-set task was scored (Tier B)."""
        freeze = {r["task"]: r for r in records if r["primary"] and r["task"] in self.guard["expected_items"]}
        if not freeze:
            return None
        n = sum(r["n_items"] for r in freeze.values())
        pooled = round(sum(r["value"] * r["n_items"] for r in freeze.values()) / n, 2)
        complete = not self.a.limit and all(t in freeze and freeze[t]["n_items"] == k
                                            for t, k in self.guard["expected_items"].items())
        floor = self.guard["pooled_floor"]
        print(f"GUARD pooled freeze-set accuracy {pooled} on {n} items, complete {complete}, "
              f"below the {floor} floor {pooled < floor}", flush=True)
        return {"pooled": pooled, "items": n, "complete": complete, "floor": floor, "below_floor": pooled < floor,
                "chance": self.guard["chance"], "items_per_task": {t: r["n_items"] for t, r in freeze.items()},
                "expected_items": dict(self.guard["expected_items"])}

    def write_result(self, path: Path, raw: bytes, facts: dict) -> None:
        """run_lab_ckpt.py's hook for the result file: <result>.guard.json first, then the result, each written whole.
        So a result on disk always has its guard file, and result_sha256 ties the two together."""
        doc = dict(self.guard_doc, model_revision=facts["model_revision"], checkpoint=facts["checkpoint"],
                   result_sha256=hashlib.sha256(raw).hexdigest())
        atomic_write(path.with_suffix(".guard.json"),
                     (json.dumps(doc, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
        atomic_write(path, raw)


def team5(argv: list[str]) -> Team5Scorer:
    """``run_lab_ckpt.py --scorer lm_eval_lab:team5``: the arguments run_lab_ckpt.py does not know come here."""
    ap = argparse.ArgumentParser(prog="run_lab_ckpt.py --scorer lm_eval_lab:team5", allow_abbrev=False,
                                 description="eval-mini on a Team 5 LanguageModel checkpoint")
    ap.add_argument("--model-config", type=Path, required=True,
                    help="the run's manifest.json, a JSON model map, or the arm YAML it trains (configs/arms/...)")
    ap.add_argument("--derived-from", metavar="RUN_ID",
                    help="the store holds weights made from this run (Team 10's post-training folders): --model-config "
                         "is that run's manifest.json, so its team7_checkpoint.run_id must be RUN_ID, not the store's")
    ap.add_argument("--runtime", type=Path, help="Team 5 runtime.yaml for an arm YAML (default: Team 5's own)")
    ap.add_argument("--resolution", type=Path, help="Team 5 resolution file the run used, for an arm YAML")
    ap.add_argument("--tokenizer", type=Path, required=True, help="the frozen tokenizer.json the run trains with")
    ap.add_argument("--tokenizer-sha256", required=True,
                    help="its sha256 (frozen p1536, Gate 3 notice of 15 Nov: e6b93a93...25a64b; C3 sample-v0, archived: "
                         "15468e66...02ddc3)")
    ap.add_argument("--byte-table", type=Path, required=True, help=table_args().BYTE_TABLE_HELP)
    table_args().add_table_args(ap)
    ap.add_argument("--tier", choices=sorted(TIER_ROLE), default="A",
                    help="A: the freeze set (970 items); B: the labelled diagnostics (1,500 items); AB: both")
    ap.add_argument("--eval-config", type=Path, default=HERE / "eval_lab_v1.yaml", help="task list, items and seeds")
    ap.add_argument("--hf-home", type=Path, help="Hugging Face cache with the datasets (HF_HOME)")
    ap.add_argument("--offline", action="store_true", help="no network: HF_DATASETS_OFFLINE=1 and HF_HUB_OFFLINE=1")
    ap.add_argument("--rule", choices=RULES, default="production",
                    help="start of every scored sequence: production (default; EOS 130822, as val_bpb.py) or lab (BOS, #1296/#1413)")
    ap.add_argument("--max-batch-tokens", type=int, required=True,
                    help="padded tokens per forward pass (no default: a stage value; 16384 was the fastest measured on a "
                         "16 GB GPU, with the same scores as 32768 and 65536)")
    ap.add_argument("--limit", type=int, help="TEST ONLY: first N items per task (N per subject for MMLU)")
    production_encoder().add_encoder_args(ap)
    return Team5Scorer(ap.parse_args(argv))
