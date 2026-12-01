"""T2 (#891): the distant-fact test (#825, step 4). Can a model use a fact placed far back in its context?

Held-out bits per byte barely tests long context: most tokens are predicted from nearby text. This test asks directly.
Each item is one long text: filler, a FACT ("Note: the locker code for Asha is 4817."), more filler of a chosen
length, then a QUESTION that ends where the code should follow ("... the locker code for Asha is"). The model scores
K candidate codes (the true one and K - 1 others); the item is correct when the true code gets the highest
log-probability. Chance is 1/K.

Distance bins (tokens from the end of the fact to the start of the question):
  near  64 to 256        both a 2,048 and a 4,096 model can see the fact: the SHORT VERSION. A model must solve it
                         before a failure at a distance means anything (#825).
  mid   1,024 to 1,536   still inside a 2,048 window
  far   2,560 to 3,584   beyond 2,048, inside 4,096: only a model scored with a 4,096 window can see the fact
Conditions:
  fact     the fact is present
  removed  the fact sentence is replaced by a filler sentence of the same token length (control: accuracy should be
           chance; above chance means the model guesses from something other than the fact)
Languages: English and Hindi (#825: English and native-script Indic). Filler is held-out text of the same language
(heldout_v1, never trained on). Names and codes are drawn with a fixed seed, so two models are scored on the same items.

Each model is scored at its supported window (#825): the text is cut from the left to the window, so for a model at
2,048 a far fact is cut away. Compare two models item by item with `compare` (paired bootstrap; #825's rule: the
lower 95% bound of the improvement in far accuracy is above zero).

    python teams/05-architecture/lab5/sequence_length/distant_fact.py score <run out dir> <window> <tokenizer.json> \\
        <byte table .npz> <heldout.jsonl> <heldout_sources.jsonl> [--items 100] [--k 10] [--device cuda] [--out f.json]
    python teams/05-architecture/lab5/sequence_length/distant_fact.py compare <a.json> <b.json>

Run from the repository root. A run out dir holds manifest.json and checkpoint.pt (the trainer's output).
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

TEAM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEAM / "harness"))

BINS = {"near": (64, 256), "mid": (1024, 1536), "far": (2560, 3584)}
CONDITIONS = ("fact", "removed")
LEAD = 128  # filler tokens before the fact, so the fact is never the very start of the text
TEMPLATES = {
    "en": dict(fact="\n\nNote: the locker code for {name} is {code}.\n\n",
               question="\n\nQuestion: what is the locker code for {name}? Answer: the locker code for {name} is",
               names=["Asha", "Ravi", "Meera", "Arjun", "Kavya", "Rohan", "Priya", "Vikram", "Neha", "Kabir",
                      "Ananya", "Dev", "Isha", "Karan", "Leela", "Manav", "Nisha", "Omkar", "Pooja", "Sameer"]),
    "hi": dict(fact="\n\nसूचना: {name} के लॉकर का कोड {code} है।\n\n",
               question="\n\nप्रश्न: {name} के लॉकर का कोड क्या है? उत्तर: {name} के लॉकर का कोड",
               names=["आशा", "रवि", "मीरा", "अर्जुन", "काव्या", "रोहन", "प्रिया", "विक्रम", "नेहा", "कबीर",
                      "अनन्या", "देव", "ईशा", "करण", "लीला", "मानव", "निशा", "ओंकार", "पूजा", "समीर"]),
}


# ----------------------------------------------------------------------------- items (token ids only; no model)

def build_items(filler, encode, n_items, k, seed=1234, langs=("en", "hi")):
    """filler: {lang: [token ids]} of held-out text; encode: text -> ids. Returns a list of items, each with
    `context` (ids up to the answer), `candidates` (k lists of ids; index 0 is the true code), lang, bin, condition,
    distance (tokens from the end of the fact to the start of the question) and fact_len."""
    rng = random.Random(seed)
    items = []
    for lang in langs:
        t, stream = TEMPLATES[lang], filler[lang]
        for b, (lo, hi) in BINS.items():
            for n in range(n_items):
                name = t["names"][rng.randrange(len(t["names"]))]
                codes = rng.sample(range(1000, 10000), k)
                fact = encode(t["fact"].format(name=name, code=codes[0]))
                question = encode(t["question"].format(name=name))
                distance = rng.randint(lo, hi)
                need = LEAD + len(fact) + distance
                assert len(stream) > need, "not enough held-out %s text for a %d-token item" % (lang, need)
                start = rng.randrange(len(stream) - need)
                lead = stream[start:start + LEAD]
                gap = stream[start + LEAD:start + LEAD + distance]
                swap = stream[start + LEAD + distance:start + LEAD + distance + len(fact)]
                if len(swap) < len(fact):
                    swap = (swap + stream[:len(fact)])[:len(fact)]
                cands = [encode(" %d" % c) for c in codes]
                for cond in CONDITIONS:
                    middle = fact if cond == "fact" else swap
                    items.append(dict(id="%s-%s-%03d-%s" % (lang, b, n, cond), lang=lang, bin=b, condition=cond,
                                      distance=distance, fact_len=len(fact), context=lead + middle + gap + question,
                                      candidates=cands))
    return items


def items_digest(items):
    h = hashlib.sha256()
    for it in items:
        h.update(json.dumps([it["id"], it["context"], it["candidates"]]).encode())
    return h.hexdigest()


def cut_to_window(context, candidate, window):
    """Keep the last tokens so context + candidate fit the window (the model's supported context, #825)."""
    keep = window - len(candidate)
    return context[-keep:] if len(context) > keep else context


def fact_visible(item, window):
    """Whether the fact's first token is still inside the window after the cut (longest candidate)."""
    longest = max(len(c) for c in item["candidates"])
    question = len(item["context"]) - LEAD - item["fact_len"] - item["distance"]
    from_end = item["distance"] + item["fact_len"] + question
    return from_end <= window - longest


# ----------------------------------------------------------------------------- scoring (needs torch and a model)

def candidate_logprobs(model, context, candidates, window, device="cpu"):
    """Sum of log-probabilities of each candidate's tokens after the (cut) context. One batch of K rows,
    right-padded; the head is applied only at the positions that predict candidate tokens."""
    import torch
    from torch.nn import functional as F
    rows, spans = [], []
    for cand in candidates:
        ctx = cut_to_window(context, cand, window)
        rows.append(ctx + cand)
        spans.append((len(ctx), len(cand)))
    width = max(len(r) for r in rows)
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    valid = torch.zeros(len(rows), width, dtype=torch.bool)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r)
        valid[i, :len(r)] = True
    with torch.no_grad():
        h = model.hidden(ids.to(device), valid.to(device))
        out = []
        for i, (at, n) in enumerate(spans):
            logp = F.log_softmax(model.head(h[i, at - 1:at - 1 + n]).float(), dim=-1)
            target = ids[i, at:at + n].to(device)
            out.append(float(logp.gather(1, target[:, None]).sum()))
    return out


def score_items(model, items, window, device="cpu", progress=None):
    results = []
    for j, it in enumerate(items):
        lp = candidate_logprobs(model, it["context"], it["candidates"], window, device)
        best_other = max(lp[1:])
        results.append(dict(id=it["id"], lang=it["lang"], bin=it["bin"], condition=it["condition"],
                            distance=it["distance"], visible=fact_visible(it, window),
                            correct=bool(lp[0] > best_other), margin=lp[0] - best_other))
        if progress and (j + 1) % progress == 0:
            print("  scored %d of %d items" % (j + 1, len(items)), flush=True)
    return results


def wilson(c, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = c / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return (mid - half, mid + half)


def summarize(results, k):
    out = {}
    for r in results:
        key = "%s/%s/%s" % (r["lang"], r["bin"], r["condition"])
        s = out.setdefault(key, dict(n=0, correct=0, visible=0, margin=0.0))
        s["n"] += 1
        s["correct"] += r["correct"]
        s["visible"] += r["visible"]
        s["margin"] += r["margin"]
    for s in out.values():
        s["accuracy"] = s["correct"] / s["n"]
        s["ci95"] = wilson(s["correct"], s["n"])
        s["mean_margin"] = s.pop("margin") / s["n"]
        s["chance"] = 1 / k
    return out


def compare(a, b, resamples=10000, seed=0):
    """Paired difference in accuracy (b minus a) per lang/bin/condition, on the same items, with a paired bootstrap
    95% interval (#825 step 5: approve 4,096 only if the lower bound for far items is above zero)."""
    ra = {r["id"]: r for r in a["results"]}
    rb = {r["id"]: r for r in b["results"]}
    assert ra.keys() == rb.keys() and a["items_sha256"] == b["items_sha256"], "different items: score both with the same settings"
    rng = random.Random(seed)
    groups = {}
    for i in ra:
        r = ra[i]
        groups.setdefault("%s/%s/%s" % (r["lang"], r["bin"], r["condition"]), []).append(i)
    out = {}
    for g, ids in sorted(groups.items()):
        d = [int(rb[i]["correct"]) - int(ra[i]["correct"]) for i in ids]
        n = len(d)
        boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
        out[g] = dict(n=n, a=sum(int(ra[i]["correct"]) for i in ids) / n, b=sum(int(rb[i]["correct"]) for i in ids) / n,
                      diff=sum(d) / n, ci95=(boots[int(0.025 * resamples)], boots[int(0.975 * resamples) - 1]),
                      only_b=sum(1 for x in d if x > 0), only_a=sum(1 for x in d if x < 0))
    return out


# ----------------------------------------------------------------------------- command line

def load_filler(heldout, sources, encode, langs=("en", "hi")):
    slices = [json.loads(l)["slice"] for l in open(sources, encoding="utf8") if l.strip()]
    filler = {lang: [] for lang in langs}
    for line, sl in zip(open(heldout, encoding="utf8"), slices):
        if sl in filler:
            filler[sl] += encode(json.loads(line)["text"]) + encode("\n\n")
    return filler


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    for a in ("run", "window", "tokenizer", "table", "heldout", "sources"):
        s.add_argument(a)
    s.add_argument("--items", type=int, default=100, help="items per language, bin and condition")
    s.add_argument("--k", type=int, default=10, help="candidates per item (chance = 1/k)")
    s.add_argument("--seed", type=int, default=1234)
    s.add_argument("--device", default="cpu")
    s.add_argument("--out")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = p.parse_args(argv)
    if args.cmd == "compare":
        a, b = (json.load(open(f, encoding="utf8")) for f in (args.a, args.b))
        print("b = %s (window %s) minus a = %s (window %s)" % (b["run"], b["window"], a["run"], a["window"]))
        for g, r in compare(a, b).items():
            print("%-18s n %3d  a %.2f  b %.2f  diff %+.2f  95%% [%+.2f, %+.2f]  only b %d, only a %d"
                  % (g, r["n"], r["a"], r["b"], r["diff"], r["ci95"][0], r["ci95"][1], r["only_b"], r["only_a"]))
        return
    import torch
    from week2.artifacts import Artifacts, TOKENIZER_RELEASES
    from week2.model import LanguageModel
    run, window = Path(args.run), int(args.window)
    cfg = json.loads((run / "manifest.json").read_text(encoding="utf8"))["config"]["model"]
    trained_at = cfg["block_size"]
    artifacts = Artifacts(args.tokenizer, args.table, expected_tokenizer_sha=TOKENIZER_RELEASES["frozen-p1536"])
    model = LanguageModel(dict(cfg, block_size=window), artifacts.bytes, artifacts.lengths)
    model.load_state_dict(torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)["model"], strict=True)
    model.to(args.device).eval()
    items = build_items(load_filler(args.heldout, args.sources, artifacts.encode), artifacts.encode, args.items, args.k, args.seed)
    results = score_items(model, items, window, args.device, progress=100)
    report = dict(run=run.name, trained_at=trained_at, window=window, k=args.k, seed=args.seed,
                  items_sha256=items_digest(items), summary=summarize(results, args.k), results=results)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf8")
    print("distant facts: %s trained at %d, scored at window %d, k = %d (chance %.2f)" % (run.name, trained_at, window, args.k, 1 / args.k))
    for g, s in sorted(report["summary"].items()):
        print("  %-18s accuracy %.2f  95%% [%.2f, %.2f]  fact visible %3d of %3d  mean margin %+.2f"
              % (g, s["accuracy"], s["ci95"][0], s["ci95"][1], s["visible"], s["n"], s["mean_margin"]))


if __name__ == "__main__":
    main(sys.argv[1:])
