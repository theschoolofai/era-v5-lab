"""Natural-routing evaluation. Store sufficient statistics in fixed manifest order."""

import contextlib
import math

import numpy as np
import torch
import torch.nn.functional as F

from data_s73 import check, panels, prefix

no_grad = torch.no_grad


def greedy_many(bundle, prompts, max_new, cache_steps=0):
    """Use Team 10's batched KV decoder with a separate context cap for every row."""
    import g5_decode
    import torch

    model = bundle.model
    g5_decode.check_supported(model)
    device = bundle.device
    limit = bundle.spec["block_size"]
    width = max(map(len, prompts))
    budgets = [min(max_new, limit - len(p)) for p in prompts]
    steps = max(budgets)
    if min(budgets) <= 0:
        raise ValueError("greedy probe prompt has no decode room")
    pad = bundle.special["pad_id"]
    stops = torch.tensor(bundle.special["stop_ids"], device=device)
    lengths = torch.tensor(list(map(len, prompts)), device=device)
    caps = torch.tensor(budgets, device=device)
    offsets = width - lengths
    slots = torch.arange(width + steps, device=device)
    # Terminal rows remain in the batch and cannot affect the remaining rows.
    key_ok = (slots[None] >= offsets[:, None]) & (slots[None] < width + caps[:, None])
    tokens = torch.tensor(
        [[pad] * (width - len(p)) + p for p in prompts], device=device
    )
    position = (slots[:width][None] - offsets[:, None]).clamp_min(0)
    caches = [{"size": width + max(steps, cache_steps)} for _ in model.blocks]
    with torch.no_grad():
        hidden = g5_decode.forward_rows(model, tokens, caches, 0, position, key_ok)[
            :, -1
        ]
        alive = torch.ones(len(prompts), dtype=torch.bool, device=device)
        output = torch.full((len(prompts), steps), pad, dtype=torch.long, device=device)
        emitted = torch.zeros_like(output, dtype=torch.bool)
        for step in range(steps):
            nxt = model.head(hidden).float().argmax(dim=-1)
            emitted[:, step] = alive
            output[:, step] = nxt
            alive = alive & ~torch.isin(nxt, stops) & (step + 1 < caps)
            if step + 1 == steps or ((step + 1) % 16 == 0 and not bool(alive.any())):
                break
            nxt = torch.where(alive, nxt, pad)
            positions = (lengths + step).clamp_max(limit - 1)
            hidden = g5_decode.forward_rows(
                model, nxt[:, None], caches, width + step, positions[:, None], key_ok
            )[:, -1]
    ids, masks = output.cpu().tolist(), emitted.cpu().tolist()
    return [row[: sum(mask)] for row, mask in zip(ids, masks, strict=True)]


MARKER_NAMES = (
    "im_start",
    "tool_call",
    "tool_result",
    "im_end",
    "endoftext",
    "think",
    "think_end",
    "tool_call_end",
    "tool_result_end",
)


def judge(bundle, prompt_ids: list[int], gen_ids: list[int]) -> dict:
    import gen_diagnostics as gen_diag

    render = bundle.render_mod
    """The bench's format judge on native ids: decode through the KE2 raw table, parse with render.py."""
    im_end = bundle.special["tokens"]["end_of_turn"]["id"]
    eos = bundle.special["tokens"]["end_of_sequence"]["id"]
    head = f"{render.T['im_start']}assistant\n"
    prompt_text = bundle.completion_bytes(prompt_ids).decode("utf-8", errors="replace")
    if not prompt_text.endswith(head):
        raise RuntimeError("prompt does not end with the assistant header")
    n_prompt = len(
        render.parse(prompt_text[: -len(head)] + render.T["endoftext"])["messages"]
    )
    stop = next((i for i, t in enumerate(gen_ids) if t in (im_end, eos)), None)
    closed = stop is not None and gen_ids[stop] == im_end
    body = gen_ids[: stop + 1] if stop is not None else gen_ids
    marker_ids = {
        bundle.artifacts.tokenizer.token_to_id(render.T[n]): n for n in MARKER_NAMES
    }
    rec = {
        "gen_tokens": len(body),
        "closed_im_end": closed,
        "stopped_eos_first": stop is not None and gen_ids[stop] == eos,
        "hit_budget": stop is None,
        "markers_emitted": sorted({marker_ids[t] for t in body if t in marker_ids}),
        "valid": False,
        "has_think": False,
        "content": None,
    }
    gen_text = bundle.completion_bytes(body).decode("utf-8", errors="replace")
    if not closed:
        rec["reason"] = "no_im_end" if stop is None else "eos_before_im_end"
    else:
        try:
            msgs = render.parse(prompt_text + gen_text + "\n" + render.T["endoftext"])[
                "messages"
            ]
        except render.RenderError as exc:
            rec["reason"] = "parse_error: " + str(exc).split(" at offset")[0][:60]
        else:
            last = msgs[-1]
            rec["content"] = last.get("content")
            if len(msgs) != n_prompt + 1 or last.get("role") != "assistant":
                rec["reason"] = "wrong_turn_structure"
            elif not visible(rec["content"]):
                rec["reason"] = "empty_visible_reply"
                rec["has_think"] = "think" in last
            else:
                rec.update(valid=True, reason="ok", has_think="think" in last)
    rec["text"] = gen_text
    rec["rep_loop"] = gen_diag.tail_repetition_loop(
        rec["content"] if rec["content"] is not None else gen_text
    )["is_loop"]
    return rec


def visible(text):
    return (text or "").strip() != ""


def flags(bundle, prompt, gen):
    r = judge(bundle, prompt, gen)
    return [
        int(r[k])
        for k in (
            "closed_im_end",
            "rep_loop",
            "valid",
            "stopped_eos_first",
            "hit_budget",
            "gen_tokens",
        )
    ] + [int(r["closed_im_end"] and not visible(r["content"]))]


def chunks(rows, limit=1024):
    batch = []
    width = 0
    for r in rows:
        n = len(r["input_ids"]) - 1
        if batch and max(width, n) * (len(batch) + 1) > limit:
            yield batch
            batch = []
            width = 0
        width = max(width, n)
        batch.append(r)
    if batch:
        yield batch


def sequence(ids, **kw):
    return dict(input_ids=ids, loss_mask=[0] + [1] * (len(ids) - 1), **kw)


def collate(rows, device):
    b = len(rows)
    width = max(len(r["input_ids"]) - 1 for r in rows)
    ids = np.zeros((b, width + 1), dtype=np.int64)
    valid = np.zeros((b, width), dtype=bool)
    mask = valid.copy()
    for i, r in enumerate(rows):
        n = len(r["input_ids"])
        ids[i, :n] = r["input_ids"]
        valid[i, : n - 1] = True
        mask[i, : n - 1] = r["loss_mask"][1:]
    check(mask.any(1).all(), "empty targets")
    causal = np.logical_or.accumulate(mask[:, ::-1], axis=1)[:, ::-1].copy()
    return tuple(
        torch.as_tensor(x, device=device)
        for x in (ids[:, :-1], ids[:, 1:], valid, mask, causal)
    )


@contextlib.contextmanager
def expanded(train):
    saved = [p.data for n, p in train]
    try:
        for _, p in train:
            p.data = p.data.float()
        yield
    finally:
        for (_, p), v in zip(train, saved):
            p.data = v


def losses(lm, x, y, ref=None):
    lp = F.log_softmax(lm.head(x.float()).float(), -1)
    nll = -lp.gather(1, y[:, None]).squeeze(1).double()
    if ref is None:
        return torch.stack((nll, torch.zeros_like(nll)), 1)
    prior = F.log_softmax(lm.head(ref.to(x.device).float()).float(), -1)
    kl = (prior.exp() * (prior - lp)).sum(-1, dtype=torch.float64)
    return torch.stack((nll, kl), 1)


@no_grad()
def score_rows(lm, rows, device, amp=True, ref=None, save=None, limit=2048):
    result = []
    for i, batch in enumerate(chunks(rows, limit)):
        x, y, valid, mask, _ = collate(batch, device)
        with torch.autocast(
            torch.device(device).type, dtype=torch.bfloat16, enabled=amp
        ):
            h = lm.hidden(x, valid)[mask]
        targets = y[mask]
        if save is not None:
            save.append(h.cpu())
        if ref is not None:
            check(ref[i].shape == h.shape, "paired positions")
        vals = torch.cat(
            [
                losses(
                    lm,
                    h[j : j + 256],
                    targets[j : j + 256],
                    None if ref is None else ref[i][j : j + 256],
                )
                for j in range(0, len(h), 256)
            ]
        )
        sizes = [sum(r["loss_mask"][1:]) for r in batch]
        result.extend(torch.stack([v.sum(0) for v in vals.split(sizes)]).cpu().tolist())
    check(np.isfinite(result).all(), "nonfinite scores")
    return result


def doc_rows(docs):
    rows = []
    for idx, (_, _, _, ids) in enumerate(docs):
        for j in range(0, len(ids), 2048):
            rows.append(
                sequence([ids[j - 1] if j else 130725] + ids[j : j + 2048], doc=idx)
            )
    return sorted(rows, key=lambda r: len(r["input_ids"]))


def support(d):
    return {
        "docs": [[sl, b, len(ids)] for _, sl, b, ids in d["docs"]],
        "dev": [[r["user"], sum(r["loss_mask"][1:])] for r in d["dev"]],
        "panels": {k: [r["user"] for r in v] for k, v in panels(d["dev"]).items()},
    }


def metrics(raw, base, meta):
    docs = np.array(raw["docs"])
    slices = np.array([x[0] for x in meta["docs"]])
    sizes = np.array([x[1:] for x in meta["docs"]])
    delta = docs[:, 0] - np.array(base["docs"])[:, 0]

    def bpb(vals, mask):
        return float(vals[mask].sum() / sizes[mask, 0].sum() / math.log(2))

    ds = {s: bpb(delta, slices == s) for s in sorted(set(slices.tolist()))}
    all_rows = np.ones(len(slices), bool)
    out = {
        "bpb": bpb(docs[:, 0], all_rows),
        "delta_bpb_all": bpb(delta, all_rows),
        "slices": ds,
        "max_slice": max(ds.values()),
        "argmax": max(ds, key=ds.get),
        "violations": sum(x > 0.05 for x in ds.values()),
        "eval_nll": sum(raw["dev"]) / sum(x[1] for x in meta["dev"]),
    }
    for key, mask in [("", all_rows), ("_13", ~np.isin(slices, ["code", "math"]))]:
        out["general_nll_free" + key], out["K" + key] = (
            docs[mask].sum(0) / sizes[mask, 1].sum()
        ).tolist()
    out["D"], out["indic_K"] = (np.sum(raw["indic"], 0) / 62123).tolist()
    out["code"] = sum(raw["code"]) / 2499
    out["math"] = sum(raw["math"]) / 697
    out["L"] = (out["code"] + out["math"]) / 2
    for k, rows in raw["panels"].items():
        for name, n in zip(
            ["cl", "rep", "valid", "eos", "cap", "length", "empty"],
            np.sum(rows, axis=0),
        ):
            out[name + k] = int(n)
            out[("mean_length" if name == "length" else name + "_rate") + k] = float(
                n / len(rows)
            )
    return out


class Evaluator:
    def __init__(self, bundle, d):
        self.b = bundle
        self.lm = bundle.model.eval()
        self.dev = bundle.device
        self.d = d
        self.meta = support(d)
        self.windows = doc_rows(d["docs"])
        self.indic = list(map(sequence, d["indic"]))
        self.refs = {}
        self.train = []

    @no_grad()
    def cache_reference(self, name, rows):
        # Resume without scoring Base or W0 again. Preserve the suite's batch boundaries.
        saved = []
        for batch in chunks(rows, 2048):
            x, _, valid, mask, _ = collate(batch, self.dev)
            with torch.autocast(torch.device(self.dev).type, dtype=torch.bfloat16):
                saved.append(self.lm.hidden(x, valid)[mask].cpu())
        self.refs[name] = saved

    def development(self):
        with expanded(self.train):
            return [v[0] for v in score_rows(self.lm, self.d["dev"], self.dev, False)]

    def probe(self):
        return sum(self.development()) / 168892

    def stream(self, name, rows, save):
        if save:
            self.refs[name] = []
        return score_rows(
            self.lm,
            rows,
            self.dev,
            ref=None if save else self.refs.get(name),
            save=self.refs[name] if save else None,
        )

    def suite(self, name, dev=None):
        raw = {"dev": self.development() if dev is None else dev}
        vals = self.stream("docs", self.windows, name == "Base")
        pooled = np.zeros((len(self.d["docs"]), 2))
        np.add.at(pooled, [r["doc"] for r in self.windows], vals)
        raw["docs"] = pooled.tolist()
        check("indic" in self.refs, "W0 reference required")
        raw["indic"] = self.stream("indic", self.indic, False)
        for k in ("code", "math"):
            raw[k] = [v[0] for v in score_rows(self.lm, self.d[k], self.dev)]
        # A single decode for identical prefixes preserves the duplicate panel weights.
        ps = panels(self.d["dev"])
        prompts = sorted(map(prefix, ps["45"]), key=len)
        results = {}
        with expanded(self.train):
            for j in range(0, len(prompts), 8):
                group = prompts[j : j + 8]
                for prompt, gen in zip(
                    group, greedy_many(self.b, group, 1536), strict=True
                ):
                    results[tuple(prompt)] = flags(self.b, prompt, gen)
        raw["panels"] = {
            k: [results[tuple(prefix(r))] for r in rows] for k, rows in ps.items()
        }
        if name == "Base":
            self.base = raw
        return {"raw": raw, "metrics": metrics(raw, self.base, self.meta)}
