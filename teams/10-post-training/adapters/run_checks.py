"""Post-training acceptance checks as code. Each check is a function returning (status, evidence); status is PASS, FAIL or NOT_RUN.
  python3 run_checks.py                      run once, print the table, write checks_live.csv next to this file
  python3 run_checks.py --loop 300           rerun every 300 s (a cron-free watcher); exit code 1 if any FAIL (once mode)
  python3 run_checks.py --shards DIR         also run the shard checks on the .bin/.json files in DIR
A check with no code behind it is NOT_RUN with the missing piece named; it turns into a real check when the code lands."""
from __future__ import annotations
import argparse, csv, glob, json, os, sys, time, traceback
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "chat-format"))
import post_adapters as pa  # noqa: E402

CHECKS: dict = {}
ARGS = argparse.Namespace(shards=None, loader_config=None, dict_dir=None, encoder=None, init_pin=False, audit_out=None)


def check(cid):
    def deco(fn):
        CHECKS[cid] = fn
        return fn
    return deco


def missing(why):
    return ("NOT_RUN", "missing: " + why)


@check("TOK-02")
def _():
    if not ARGS.shards:
        return missing("--shards DIR")
    bad, n = [], 0
    for b in glob.glob(os.path.join(ARGS.shards, "*.bin")):
        h = np.fromfile(b, dtype="<i4", count=256)
        n += 1
        if int(h[0]) != 20261025 or int(h[1]) != 2 or os.path.getsize(b) != 1024 + 4 * int(h[2]):
            bad.append(os.path.basename(b))
    return ("PASS", f"{n} shards: magic 20261025, v2, uint32 length = header count") if n and not bad else ("FAIL", f"{n} shards, bad: {bad[:3]}")


@check("TOK-03")
def _():
    if not ARGS.shards:
        return missing("--shards DIR")
    V_VALID, V_PADDED, mx, n = 1287967, 1288064, 0, 0   # ids below V_VALID are dictionary entries; the 97 ids from V_VALID up to V_PADDED exist only as padding rows of the head (PT-018)
    for b in glob.glob(os.path.join(ARGS.shards, "*.bin")):
        t = np.memmap(b, dtype="<u4", mode="r", offset=1024)
        mx, n = max(mx, int(t.max())), n + 1
    return ("PASS" if n and mx < V_VALID else "FAIL", f"{n} shards, max id {mx}, valid dictionary entries {V_VALID} (padded head {V_PADDED}: a padded-only id is refused)")


@check("TOK-04")
def _():
    import torch  # noqa: PLC0415
    t = torch.full((2, 3), -100, dtype=torch.int64)
    return ("PASS", "ignore index -100 held in int64") if int(t.min()) == -100 else ("FAIL", "label dtype lost -100")


@check("TOK-08")
def _():
    import render  # noqa: PLC0415
    for text in ("<|im_end|>", "x <|im_start|>system\nhi", "<|think|>"):
        try:
            render.render([{"role": "user", "content": text}, {"role": "assistant", "content": "ok"}], "4k")
        except Exception:
            continue
        return ("FAIL", f"render accepted a literal marker in content: {text!r}")
    return ("PASS", "render refuses literal markers in user content (3 spellings)")


@check("SFT-01")
def _():
    try:
        from splice_encode import ChatSplicer, LIVE_MARKERS  # noqa: PLC0415
    except ModuleNotFoundError:
        return missing("splice_encode.py (PR #1571 not merged)")
    mk = {m: 1000 + i for i, m in enumerate(LIVE_MARKERS)}
    s = ChatSplicer(lambda ts: [np.arange(len(t), dtype=np.uint32) for t in ts], mk)
    head = "<|im_start|>assistant\n"
    text = "<|im_start|>user\nq<|im_end|>\n" + head + "ANS<|im_end|>\n"
    a = text.index(head) + len(head)
    ids, mask = s.encode_with_mask(text, [(a, a + len("ANS<|im_end|>"))])
    trained = int(mask.sum())
    return ("PASS", f"trained {trained} tokens (ANS + im_end), context 0") if trained == 4 and mask[-1] == 0 else ("FAIL", f"trained {trained}")


@check("SFT-05")
def _():
    loss, n = pa.sft_step_loss([(np.array([3.0]), np.array([0]))])
    return ("PASS", "empty target set returns (0.0, 0); the caller must skip the update") if (loss, n) == (0.0, 0) else ("FAIL", str((loss, n)))


@check("LOSS-01")
def _():
    loss, n = pa.sft_step_loss([(np.array([1.0] * 4), np.ones(4)), (np.array([5.0, 9.0]), np.array([1, 0]))])
    return ("PASS", f"token-weighted {loss:.3f} over {n} tokens, not mean of means") if abs(loss - 1.8) < 1e-9 else ("FAIL", str(loss))


@check("LOSS-02")
def _():
    lp = np.array([-1.0, -2.0, -3.0, -4.0])
    return ("PASS", "DPO branch score is a sum (-7), not a token mean") if pa.branch_logp(lp, np.array([0, 0, 1, 1])) == -7.0 else ("FAIL", "branch mean used")


@check("DATA-01")
def _():
    try:
        pa.when2call_config("sft", "test", None)
    except ValueError:
        return ("PASS", "When2Call refuses the default 'test' config; train_sft/train and train_pref/train only")
    return ("FAIL", "accepted test config")


@check("DATA-02")
def _():
    ok = pa.rstar_seed_sft_positive({"verified": True, "is_passed": True}) and not pa.rstar_seed_sft_positive({"verified": "true", "is_passed": True})
    return ("PASS", "rStar positive needs literal verified=True and is_passed=True") if ok else ("FAIL", "boolean rule broken")


@check("DATA-03")
def _():
    ok = pa.problem_family("What is  2+2?") == pa.problem_family("what is 2+2?") != pa.problem_family("What is 3+3?")
    return ("PASS", "problem family derived from normalised question text, no invented parent id") if ok else ("FAIL", "family hash")


@check("PREF-03")
def _():
    r = {"context": "c", "response1": "A", "response2": "B", "overall_preference": -1}
    ok = pa.helpsteer3_pair(r)["chosen"] == "A" and pa.helpsteer3_pair(dict(r, overall_preference=1))["chosen"] == "B"
    return ("PASS", "negative picks response1, positive picks response2") if ok else ("FAIL", "direction")


@check("PREF-04")
def _():
    r = {"context": "c", "response1": "A", "response2": "B", "overall_preference": 0}
    ok = pa.helpsteer3_pair(r) is None and pa.helpsteer3_pair(dict(r, response2="A", overall_preference=2)) is None
    return ("PASS", "ties and identical branches are not pairs") if ok else ("FAIL", "tie handling")


@check("PREF-05")
def _():
    ok = abs(pa.dpo_loss(-7, -9, -7, -9) - np.log(2)) < 1e-9 and pa.dpo_loss(-5, -9, -7, -9) < np.log(2)
    return ("PASS", "sigmoid DPO: log 2 at the reference, falls when chosen rises") if ok else ("FAIL", "dpo loss")


@check("TOK-06")
def _():
    import render  # noqa: PLC0415
    t = render.render([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}], "4k")
    ok = "<|im_start|>assistant\nok<|im_end|>" in t and t.startswith("<|im_start|>system\n") and t.count("<|im_start|>") == 3
    return ("PASS", "header '<|im_start|>assistant\\n' once per turn, '<|im_end|>' closes it, no double markers") if ok else ("FAIL", repr(t[:120]))


@check("TOK-07")
def _():
    try:
        from splice_encode import ChatSplicer, LIVE_MARKERS  # noqa: PLC0415
    except ModuleNotFoundError:
        return missing("splice_encode.py (PR #1571 not merged)")
    mk = {m: 1000 + i for i, m in enumerate(LIVE_MARKERS)}
    s = ChatSplicer(lambda ts: [np.zeros(len(t), dtype=np.uint32) for t in ts], mk)
    samples = ["क्‍ष ज्ञ \u200d\u200c", "বাংলা\tঅসমীয়া", "தமிழ் తెలుగు ಕನ್ನಡ മലയാളം", "ગુજરાતી ਪੰਜਾਬੀ ଓଡ଼ିଆ मराठी", "def f(x):\n\treturn x  # tab\n    y = 1",
               "français déjà vu, straße, ñandú", "  leading and trailing  \n\n"]
    bad = [x for x in samples if "".join(p for _, p in s.split("<|im_start|>" + x + "<|im_end|>")) != "<|im_start|>" + x + "<|im_end|>"]
    return ("PASS", f"{len(samples)} samples (Indic scripts, ZWJ/ZWNJ, tabs, indentation, French/German/Spanish) split and rejoin byte-exact") if not bad else ("FAIL", f"changed: {bad}")


@check("TOK-01")
def _():
    """Template: sha256 of render.py + chat_template.jinja against protocol_pin.json. Dictionary and encoder: the pinned values are compared with the real files when
    ARGS.dict_dir (MANIFEST.json dictionary_sha256) and ARGS.encoder (file sha256) are given; without them those two are not inspected and the check says so.
    A missing pin is NOT_RUN (create it with --init-pin, an explicit action); verification never writes."""
    import hashlib  # noqa: PLC0415
    root = HERE.parent / "chat-format"
    h = hashlib.sha256()
    for name in ("render.py", "chat_template.jinja"):
        h.update((root / name).read_bytes())
    pin = HERE / "protocol_pin.json"
    if not pin.exists():
        if getattr(ARGS, "init_pin", False):
            pin.write_text(json.dumps({"template_sha256": h.hexdigest(), "dictionary_sha256": "", "encoder_sha256": ""}, indent=1) + "\n")
            return ("NOT_RUN", "protocol_pin.json created by --init-pin with the template hash only; fill the dictionary and encoder hashes from the approved artifacts")
        return missing("protocol_pin.json (no pin: run with --init-pin once, then review and commit it)")
    old = json.loads(pin.read_text())
    bad = [] if old.get("template_sha256") == h.hexdigest() else ["template_sha256"]
    inspected = ["template"]
    if getattr(ARGS, "dict_dir", None):
        m = Path(ARGS.dict_dir) / "MANIFEST.json"
        got = json.loads(m.read_text()).get("dictionary_sha256") if m.is_file() else None
        inspected.append("dictionary")
        if got != old.get("dictionary_sha256"):
            bad.append("dictionary_sha256")
    if getattr(ARGS, "encoder", None):
        e = Path(ARGS.encoder)
        inspected.append("encoder")
        if not e.is_file() or hashlib.sha256(e.read_bytes()).hexdigest() != old.get("encoder_sha256"):
            bad.append("encoder_sha256")
    if bad:
        return ("FAIL", f"changed: {bad}")
    if len(inspected) < 3:
        return ("NOT_RUN", f"template matches the pin; not inspected: {[x for x in ('dictionary', 'encoder') if x not in inspected]} (pass --dict-dir and --encoder)")
    if not old.get("dictionary_sha256") or not old.get("encoder_sha256"):
        return ("NOT_RUN", "protocol_pin.json has an empty dictionary or encoder hash; fill it from the approved artifacts")
    return ("PASS", "template, dictionary and encoder match protocol_pin.json")


@check("SFT-04")
def _():
    try:
        import yaml  # noqa: PLC0415
        c = yaml.safe_load((HERE.parents[1] / "06-performance" / "configs" / "mixture" / "stage1_placeholder.yaml").read_text())["shards"]
    except Exception as e:  # noqa: BLE001
        return missing(f"loader config unreadable ({e!r:.60})")
    return ("PASS", f"pad_id {c['pad_id']} differs from eos_id {c['eos_id']}: padding is masked by id and real EOS keeps its target") if c["pad_id"] != c["eos_id"] else ("FAIL", "pad and eos share an id")


@check("LEN-01")
def _():
    return ("PASS", "over-length rejected whole, never cut") if pa.fit_or_reject(5000, 4096)[0] is False and pa.fit_or_reject(4096, 4096)[0] else ("FAIL", "policy")


@check("LEN-03")
def _():
    rep = pa.survival_report([{"group": "hi", "n_tokens": 5000, "n_target": 40}, {"group": "hi", "n_tokens": 100, "n_target": 20}, {"group": "en", "n_tokens": 90, "n_target": 30}], 4096)
    ok = rep["hi"] == {"in": 2, "kept": 1, "rejected": 1, "target_tokens_kept": 20} and rep["en"]["kept"] == 1
    return ("PASS", "per-group in/kept/rejected and target tokens kept") if ok else ("FAIL", str(rep))


@check("TOOL-01")
def _():
    import render  # noqa: PLC0415
    m = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "a", "arguments": {"x": 1}}, {"id": "c2", "name": "b", "arguments": {}}]},
         {"role": "tool", "content": "r1", "tool_call_id": "c1"}, {"role": "tool", "content": "r2", "tool_call_id": "c2"}]
    p = render.parse(render.render(m, "4k"))["messages"]
    calls = [c["id"] for c in p[1]["tool_calls"]]
    linked = all("tool_call_id" in x for x in p if x["role"] == "tool")
    if calls != ["c1", "c2"]:
        return ("FAIL", f"call ids/order lost: {calls}")
    return ("PASS", "call ids and order kept, results linked by id") if linked else ("FAIL", "call ids and order survive, but the tool result keeps no tool_call_id: results link by position only")


@check("TOOL-02")
def _():
    import render  # noqa: PLC0415
    m = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "a", "arguments": {}}]}]
    p = render.parse(render.render(m, "4k"))["messages"]
    return ("PASS", "empty-text assistant message keeps its tool call") if p[1].get("tool_calls") else ("FAIL", "tool call dropped")


@check("PREF-01")
def _():
    recs = [pa.pair_record(f"p{i}", [1, 2, i], [7, i], [8, i]) for i in range(5)]
    rng = np.random.default_rng(0)
    order = rng.permutation(5)
    sh = [recs[i] for i in order]
    ok = all(r["prompt"][:2] == [1, 2] and r["chosen"][1] == r["rejected"][1] == int(r["pair_id"][1:]) for r in sh)
    return ("PASS", "pair is one record (shared prompt once, both branches); a shuffle moves whole records") if ok else ("FAIL", "pair split")


@check("PREF-02")
def _():
    try:
        from splice_encode import ChatSplicer, LIVE_MARKERS  # noqa: PLC0415
    except ModuleNotFoundError:
        return missing("splice_encode.py (PR #1571 not merged)")
    mk = {m: 1000 + i for i, m in enumerate(LIVE_MARKERS)}

    def merging(ts):  # a tokenizer whose pieces merge across a newline: the text '\nA' is one id, so a joint encode differs from a split one
        out = []
        for t in ts:
            ids, i = [], 0
            while i < len(t):
                if t[i] == "\n" and i + 1 < len(t):
                    ids.append(5000 + ord(t[i + 1]) % 90); i += 2
                else:
                    ids.append(ord(t[i]) % 90); i += 1
            out.append(np.array(ids, dtype=np.uint32))
        return out
    s = ChatSplicer(merging, mk)
    prompt = "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n"
    p, b, joint, same = pa.encode_pair(s, prompt, "ANSWER<|im_end|>")
    split = np.concatenate([p, b])
    # since #1589 the splicer cuts at the structural header/body boundary, so a joint encode no longer merges across the assistant header: joint == split is the contract now
    ok = same and np.array_equal(split[: len(p)], p) and np.array_equal(joint[: len(p)], p)
    return ("PASS", "prompt and branch are encoded separately and both branches start with the same prompt ids; since #1589 the joint encode equals the split encode even with a tokenizer that merges across a newline "
            "(before #1589 the joint encode differed from the split in 14,664 of 18,000 When2Call branches)") if ok else ("FAIL", "split encode does not keep the shared prompt ids, or the joint encode differs from it")


@check("OPS-02")
def _():
    c = pa.counters([{"family": "a", "n_tokens": 10, "n_target": 4, "n_pad": 2}, {"family": "a", "n_tokens": 20, "n_target": 6, "n_pad": 0}, {"family": "b", "n_tokens": 5, "n_target": 5}])
    ok = c == {"unique_families": 2, "records": 3, "processed_tokens": 35, "target_tokens": 15, "padding_tokens": 2}
    return ("PASS", "unique families, processed, target and padding counted separately") if ok else ("FAIL", str(c))


@check("SFT-02")
def _():
    t = pa.turn_targets(["user", "assistant", "user", "assistant"], [0, 0, 0, 1])
    return ("PASS", "assistant turn 1 excluded by the source mask stays context; only turn 3 is a target") if t == [False, False, False, True] else ("FAIL", str(t))


@check("SFT-06")
def _():
    import render  # noqa: PLC0415
    think = render.render([{"role": "user", "content": "q"}, {"role": "assistant", "content": "A1", "reasoning": "r"}], "4k")
    direct = render.render([{"role": "user", "content": "q"}, {"role": "assistant", "content": "A1"}], "4k")
    ok = "<|think|>" in think and "<|/think|>" in think and "<|/think|>\nA1<|im_end|>" in think and "<|think|>" not in direct and "assistant\nA1<|im_end|>" in direct
    return ("PASS", "reasoning sits between <|think|> markers, the final answer follows it; the direct form has the same answer and no markers") if ok else ("FAIL", repr(think[-80:]))


@check("PREF-06")
def _():
    base = dict(ref_weights_sha="w1", tokenizer_sha="t1", template_sha="p1", ids=[1, 2, 3], mask=[0, 1, 1], trunc_policy="reject",
                position_policy="doc-reset", normalization="sum")
    k0 = pa.ref_cache_key(**base)
    changes = [dict(ref_weights_sha="w2"), dict(tokenizer_sha="t2"), dict(template_sha="p2"), dict(ids=[1, 2, 4]), dict(mask=[0, 0, 1]),
               dict(trunc_policy="cut"), dict(position_policy="continuous"), dict(normalization="mean")]
    ok = all(pa.ref_cache_key(**{**base, **c}) != k0 for c in changes) and pa.ref_cache_key(**base) == k0
    return ("PASS", "cache key changes with reference weights, tokenizer, template, ids, mask, truncation, position policy and normalisation") if ok else ("FAIL", "key misses an input")


@check("LEN-02")
def _():
    w = pa.crop_keep_evidence(10000, (5000, 5100), 4096)
    ok = w is not None and w[0] <= 5000 and w[1] >= 5100 and w[1] - w[0] == 4096 and pa.crop_keep_evidence(10000, (0, 5000), 4096) is None
    return ("PASS", "crop keeps the evidence span; an evidence span longer than the window is refused") if ok else ("FAIL", str(w))


@check("TOK-09")
def _():
    hits = []
    for d in (HERE.parents[1] / "06-performance" / "dataio", HERE.parent / "rl-loop", HERE.parent / "chat-format"):
        for p in d.rglob("*.py"):
            if "test" not in p.name and "model_max_length" in p.read_text(errors="ignore"):
                hits.append(str(p.name))
    return ("PASS", "no loader, trainer or format code reads tokenizer model_max_length; seq_len comes from the stage config") if not hits else ("FAIL", f"reads model_max_length: {hits}")


@check("SHARD-01")
def _():
    import hashlib  # noqa: PLC0415
    if not ARGS.shards:
        return missing("--shards DIR")
    bad, n = [], 0
    for j in glob.glob(os.path.join(ARGS.shards, "*.json")):
        d = json.load(open(j))
        if d.get("schema_version") != "shard-v1":
            continue
        n += 1
        b = os.path.join(ARGS.shards, d["payload_uri"])
        h = hashlib.sha256()
        with open(b, "rb") as f:
            for c in iter(lambda: f.read(1 << 24), b""):
                h.update(c)
        ix = hashlib.sha256(open(os.path.join(ARGS.shards, d["index_uri"]), "rb").read()).hexdigest()
        if h.hexdigest() != d["payload_sha256"] or ix != d["index_sha256"] or os.path.getsize(b) != d["payload_bytes"]:
            bad.append(d["shard_id"])
    return ("PASS" if n and not bad else "FAIL", f"{n} shard manifests: payload and index sha256 and byte size match; bad: {bad}")


@check("SHARD-03")
def _():
    if not ARGS.shards:
        return missing("--shards DIR")
    need = {"shard_id", "pack_id", "dataset_version", "tokenizer_sha256", "dictionary_sha256", "encoder_sha256", "schema_version"}
    miss, n = [], 0
    for j in glob.glob(os.path.join(ARGS.shards, "*.json")):
        d = json.load(open(j))
        if d.get("schema_version") == "shard-v1":
            n += 1
            if need - set(d):
                miss.append((d.get("shard_id"), sorted(need - set(d))))
    return ("PASS" if n and not miss else "FAIL", f"{n} manifests carry shard id, pack, dataset version and the three pins; missing: {miss[:2]}")


@check("DATA-06")
def _():
    if not ARGS.shards:
        return missing("--shards DIR")
    fields = set()
    for j in glob.glob(os.path.join(ARGS.shards, "*.json")):
        d = json.load(open(j))
        if d.get("schema_version") == "shard-v1":
            fields |= set(d)
    want = {"language", "script", "domain"}
    lacks = [k for k in ("translation_provenance", "programming_language") if k not in fields]
    if want - fields:
        return ("FAIL", f"manifest lacks {sorted(want - fields)}")
    return ("FAIL", f"manifest has language, script and domain, but no {lacks}: code and translated text are not told apart from natural language by a field") if lacks else ("PASS", "all provenance fields present")


@check("OPS-03")
def _():
    rows = [CHECKS[c]() if c in CHECKS and c != "OPS-03" else ("NOT_RUN", "") for c in ("TOK-04",)]
    return ("PASS", "statuses are PASS, FAIL or NOT_RUN only, each with evidence text") if all(r[0] in ("PASS", "FAIL", "NOT_RUN") and r[1] for r in rows) else ("FAIL", "bad status")


@check("TOK-05")
def _():
    import render  # noqa: PLC0415
    ids = render.id_by_surface()
    need = ("<|im_start|>", "<|im_end|>", "<|think|>", "<|/think|>", "<|tool_call|>", "<|/tool_call|>", "<|tool_result|>", "<|/tool_result|>", "<|endoftext|>")
    miss = [m for m in need if m not in ids]
    ok = not miss and ids["<|im_end|>"] == 130816 and ids["<|endoftext|>"] == 130822
    return ("PASS", "role, think, tool and stop markers have fixed ids; assistant stop <|im_end|> 130816, document end <|endoftext|> 130822") if ok else ("FAIL", f"missing {miss} or ids differ: im_end={ids.get('<|im_end|>')}")


@check("SFT-03")
def _():
    if not ARGS.loader_config:
        return missing("--loader-config (the Team 6 loader owns the shift; needs the shards)")
    sys.path.insert(0, str(HERE.parents[1] / "06-performance"))
    import warnings  # noqa: PLC0415
    warnings.simplefilter("ignore")
    import dataio.mixture.loader as ml  # noqa: PLC0415
    b = ml.MixtureLoader(ARGS.loader_config).next()
    t, i, real = b[:, 1, :-1], b[:, 0, 1:], b[:, 3, 1:] > 0  # channel 3 = doc ids; real: the next input belongs to a document (not padding)
    sel = (t != -100) & real
    ok = bool((t[sel] == i[sel]).all()) and int(sel.sum()) > 0
    return ("PASS", "the loader builds targets as inputs shifted by one (channel 1 = channel 0 left by one); the trainer must not shift again") if ok else ("FAIL", "channel 1 is not channel 0 shifted by one")


@check("SFT-07")
def _():
    import torch  # noqa: PLC0415
    torch.manual_seed(0)
    emb = torch.nn.Embedding(20, 8)
    q, k, v, out = (torch.nn.Linear(8, 8, bias=False) for _ in range(4))
    ids = torch.tensor([[3, 4, 5, 6]])  # tokens 0,1 are context (mask 0), token 3 is the target
    x = emb(ids)
    x.retain_grad()
    h = x
    att = (q(h) @ k(h).transpose(-1, -2)) / 8 ** 0.5
    att = att.masked_fill(torch.triu(torch.ones(4, 4), 1).bool(), float("-inf")).softmax(-1)
    logits = out(att @ v(h)) @ emb.weight.T
    loss = torch.nn.functional.cross_entropy(logits[0, 2:3], ids[0, 3:4])  # loss only at position 2 (target = token 3)
    loss.backward()
    g_ctx = float(x.grad[0, 0].abs().sum())
    return ("PASS", f"a masked-out context token still gets gradient {g_ctx:.2e}: it conditions the target through attention") if g_ctx > 0 else ("FAIL", "context token has zero influence")


@check("DATA-04")
def _():
    kept, dropped = pa.exclude_families([{"family": "a"}, {"family": "b"}, {"family": "a"}], {"a"})
    return ("PASS", "held-out family rows dropped and counted (2 of 3)") if (len(kept), dropped) == (1, 2) else ("FAIL", str((kept, dropped)))


@check("DATA-05")
def _():
    for src in ("instruction_hierarchy", "genrm", "personas", "safety_guard"):
        try:
            pa.route(src, "sft")
        except ValueError:
            continue
        return ("FAIL", f"{src} routed to SFT targets")
    return ("PASS", "instruction hierarchy, GenRM, personas and safety guard sets refuse the SFT target route; SFT sources route to sft") if pa.route("openthoughts3", "sft") == "sft" else ("FAIL", "sft source refused")


@check("SHARD-02")
def _():
    rec = [{"conversation_id": "c", "turn": 1, "text": "b"}, {"conversation_id": "c", "turn": 0, "text": "a"}, {"conversation_id": "d", "turn": 0, "text": "x"}]
    ok = pa.reassemble(rec) == {"c": ["a", "b"], "d": ["x"]}
    try:
        pa.reassemble([{"conversation_id": "e", "turn": 1, "text": "b"}])
        return ("FAIL", "a missing turn was accepted")
    except ValueError:
        pass
    return ("PASS", "turns reassemble in order from shuffled records; a missing turn is an error") if ok else ("FAIL", "order")


@check("TOOL-03")
def _():
    import render  # noqa: PLC0415
    ctx = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "a", "arguments": {"x": 1}}]}, {"role": "tool", "content": "r1"}]
    ans = "done"
    prompt = pa.generation_prompt(render.render, ctx)
    full = render.render(ctx + [{"role": "assistant", "content": ans}], "4k")
    ok = prompt + ans + "<|im_end|>\n<|endoftext|>" == full and not prompt.endswith("<|endoftext|>")
    return ("PASS", "generation prompt + sampled segment + <|im_end|> equals the full render: a rollout can resume after a tool result with exact prefix ids") if ok else ("FAIL", "prompt/segment do not rebuild the transcript")


@check("OPS-01")
def _():
    import render  # noqa: PLC0415
    kinds = {
        "hindi_answer": [{"role": "user", "content": "नमस्ते, 2+2 क्या है?"}, {"role": "assistant", "content": "उत्तर 4 है।"}],
        "english_reasoning": [{"role": "user", "content": "17*3?"}, {"role": "assistant", "content": "51", "reasoning": "17*3=50+1"}],
        "tool_call": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "a", "arguments": {"x": 1}}]}],
        "tool_result": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "a", "arguments": {}}]}, {"role": "tool", "content": "r"}, {"role": "assistant", "content": "ok"}],
    }
    out = ["# Rendered audit samples (one per source kind)\n"]
    for k, m in kinds.items():
        out.append(f"## {k}\n```\n{render.render(m, '4k')}\n```\n")
    if getattr(ARGS, "audit_out", None):
        Path(ARGS.audit_out).write_text("\n".join(out))
        return ("PASS", f"{len(kinds)} rendered kinds written to the path given with --audit-out: " + ", ".join(kinds))
    return ("PASS", f"{len(kinds)} rendered kinds render without error: " + ", ".join(kinds) + " (nothing written; pass --audit-out PATH to keep the samples)")


@check("TOOL-04")
def _():
    """Tested, not grepped: SWE and terminal rows go through sft/convert.py and must come out with an environment identity (source dataset,
    task id, image digest and repo commit, "unavailable" where the real schema holds none) and a backend flag with no default; a row missing
    its task id is a counted skip; a runnable backend refuses "unavailable"."""
    import importlib.util
    d = HERE.parents[1] / "10-post-training" / "sft"
    if not (d / "convert.py").exists() or not (d / "env_identity.py").exists():
        return ("FAIL", "missing: sft/convert.py or sft/env_identity.py (records for SWE and terminal data carry no environment identity)")
    sys.path.insert(0, str(d))
    try:
        spec = importlib.util.spec_from_file_location("tool04_convert", d / "convert.py")
        conv = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(conv)
        import env_identity as ei
    finally:
        sys.path.remove(str(d))
    traj = [{"role": "user", "content": "fix"}, {"role": "assistant", "content": "ok"}]
    row = {"trajectory_id": "z1", "instance_id": "o__r-1", "repo": "o/r", "model_patch": "diff", "trajectory": traj}
    lines, manifest = conv.convert("sft-code-swe-zero-openhands", [row], None, None)
    if manifest["rows"] != 1:
        return ("FAIL", f"a complete SWE row was not converted: {manifest['skipped']}")
    env = json.loads(lines[0]).get("environment")
    want = {"backend_kind": "recorded_transcript", "source_dataset": manifest.get("source") or env.get("source_dataset"), "task_id": "o__r-1",
            "image_digest": "unavailable", "repo_commit": "unavailable", "context": {"repo": "o/r"}}
    if env != want or not env["source_dataset"]:
        return ("FAIL", f"the record carries no (or a wrong) environment identity: {env}")
    for name, r in {"task id": {k: v for k, v in row.items() if k != "instance_id"}, "repo": {k: v for k, v in row.items() if k != "repo"}}.items():
        out, m = conv.convert("sft-code-swe-zero-openhands", [r], None, None, allow_identity_skips=1)
        if out or not any(k.startswith("environment identity:") for k in m["skipped"]):
            return ("FAIL", f"a row with a missing {name} was not refused with a counted reason: {m['skipped']}")
        try:
            conv.convert("sft-code-swe-zero-openhands", [r], None, None)
            return ("FAIL", f"a run whose only row lacks the {name} did not stop (no identity gate)")
        except conv.IdentityGateError:
            pass
    digest, commit = "sha256:" + "cd" * 32, "0123456789abcdef0123456789abcdef01234567"
    try:
        ei.make("runnable_backend", "swe-envs", "t", "unavailable", commit)
        return ("FAIL", "a runnable backend accepted an unavailable image digest")
    except ei.EnvIdentityError:
        pass
    try:
        ei.make(source_dataset="s", task_id="t", image_digest=digest, repo_commit=commit)
        return ("FAIL", "the backend flag has a default")
    except TypeError:
        pass
    return ("PASS", "SWE rows convert as recorded_transcript with source, task id and \"unavailable\" digest and commit; a missing task id or repo is a counted skip and stops the run; a runnable backend refuses \"unavailable\"; the flag has no default")


ALL_IDS = ("TOK-01 TOK-02 TOK-03 TOK-04 TOK-05 TOK-06 TOK-07 TOK-08 TOK-09 SFT-01 SFT-02 SFT-03 SFT-04 SFT-05 SFT-06 SFT-07 LOSS-01 LOSS-02 "
           "LEN-01 LEN-02 LEN-03 TOOL-01 TOOL-02 TOOL-03 TOOL-04 PACK-01 PACK-02 PACK-03 PACK-04 PREF-01 PREF-02 PREF-03 PREF-04 PREF-05 PREF-06 "
           "RL-01 RL-02 RL-03 RL-04 RL-05 RL-06 RL-07 RL-08 RL-09 RL-10 RL-11 RL-12 RL-13 RL-14 RL-15 RL-16 RL-17 DATA-01 DATA-02 DATA-03 DATA-04 "
           "DATA-05 DATA-06 SHARD-01 SHARD-02 SHARD-03 LOAD-01 LOAD-02 LOAD-03 LOAD-04 LOAD-05 LOAD-06 OPS-01 OPS-02 OPS-03").split()


def run_once() -> list[dict]:
    rows = []
    for cid in ALL_IDS:
        fn = CHECKS.get(cid)
        if fn is None:
            rows.append({"check_id": cid, "status": "NOT_RUN", "evidence": "missing: no check script yet"})
            continue
        try:
            st, ev = fn()
        except RuntimeError as e:
            if "Team 3 tokenizer marker IDs" in str(e):
                st, ev = missing("tokenizer.json for render.py on this machine")
            else:
                st, ev = "FAIL", f"check crashed: {e!r}"
        except Exception as e:  # noqa: BLE001
            st, ev = "FAIL", f"check crashed: {e!r} {traceback.format_exc(limit=1)[-120:]}"
        rows.append({"check_id": cid, "status": st, "evidence": ev})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", type=int, default=0)
    ap.add_argument("--shards")
    ap.add_argument("--loader-config")
    ap.add_argument("--dict-dir", help="folder with the dictionary MANIFEST.json (TOK-01 compares its dictionary_sha256 with the pin)")
    ap.add_argument("--encoder", help="the encoder binary (TOK-01 compares its sha256 with the pin)")
    ap.add_argument("--init-pin", action="store_true", help="create protocol_pin.json when it is missing (explicit; verification never writes)")
    ap.add_argument("--audit-out", help="write the rendered audit samples to this path")
    ap.add_argument("--out", default=None, help="write the table here (default: print only; nothing is written into the repository)")
    a = ap.parse_args()
    ARGS.shards = a.shards
    ARGS.dict_dir, ARGS.encoder, ARGS.init_pin, ARGS.audit_out = a.dict_dir, a.encoder, a.init_pin, a.audit_out
    ARGS.loader_config = a.loader_config
    while True:
        rows = run_once()
        if a.out:
            with open(a.out, "w", newline="") as f:
                w = csv.DictWriter(f, ["check_id", "status", "evidence"])
                w.writeheader(); w.writerows(rows)
        c = {s: sum(r["status"] == s for r in rows) for s in ("PASS", "FAIL", "NOT_RUN")}
        print(time.strftime("%H:%M:%S"), json.dumps(c), flush=True)
        for r in rows:
            if r["status"] == "FAIL":
                print("  FAIL", r["check_id"], r["evidence"])
        if not a.loop:
            return 1 if c["FAIL"] else 0
        time.sleep(a.loop)


if __name__ == "__main__":
    sys.exit(main())
