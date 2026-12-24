"""Independent offline reductions, match reconstruction and paired decision gates."""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

import data_s73 as d
from data_s73 import ROOT, J, check, file_sha

SEEDS = (7311, 7312)
REGIMES = {"P": "B0", "PR": "BR"}
GRID = (61, 122, 183, 243)
POINTS = ("243", "matched")
FORBIDDEN = re.compile(
    r"(?i)\b(?:[AHL]\d{2,3}S?|\d+\s*Gi?B|nvi"
    + "dia|co"
    + "lab|mo"
    + "dal|light"
    + "ning|V"
    + "100|L"
    + "4|in"
    + "tel|am"
    + "d)\b|/Us"
    + "ers/|[\u2013\u2014]"
)


def close(x, y):
    if isinstance(x, dict):
        check(x.keys() == y.keys(), "metric keys")
        for k in x:
            close(x[k], y[k])
    elif isinstance(x, str):
        check(x == y, "metric label")
    else:
        check(
            math.isfinite(x) and math.isclose(x, y, abs_tol=1e-9, rel_tol=1e-9),
            ("metric", x, y),
        )


def measured(raw, base, data):
    def array(key, shape):
        a = np.asarray(raw[key], float)
        check(a.shape == shape and np.isfinite(a).all() and (a >= -1e-5).all(), key)
        return a

    docs = array("docs", (1059, 2))
    indic = array("indic", (256, 2))
    b = np.array(base["docs"])[:, 0]
    nats = docs[:, 0]
    diff = nats - b
    bytes_ = np.array([r[2] for r in data["docs"]])
    tokens = np.array([len(r[3]) for r in data["docs"]])
    check((bytes_.sum(), tokens.sum()) == (3775551, 549042), "support")
    sl = np.array([r[1] for r in data["docs"]])
    ds = {}
    for s, n in d.SLICES.items():
        ix = sl == s
        check(ix.sum() == n, "slice")
        ds[s] = float(diff[ix].sum() / (math.log(2) * bytes_[ix].sum()))
    subset = ~np.isin(sl, ["code", "math"])
    out = {
        "bpb": nats.sum() / (math.log(2) * 3775551),
        "delta_bpb_all": diff.sum() / (math.log(2) * 3775551),
        "slices": ds,
        "max_slice": max(ds.values()),
        "argmax": max(ds, key=ds.get),
        "violations": sum(v > 0.05 for v in ds.values()),
        "general_nll_free": nats.sum() / 549042,
        "K": docs[:, 1].sum() / 549042,
        "general_nll_free_13": nats[subset].sum() / tokens[subset].sum(),
        "K_13": docs[subset, 1].sum() / tokens[subset].sum(),
        "D": indic[:, 0].sum() / 62123,
        "indic_K": indic[:, 1].sum() / 62123,
        "code": array("code", (48,)).sum() / 2499,
        "math": array("math", (96,)).sum() / 697,
        "eval_nll": array("dev", (147,)).sum() / 168892,
    }
    out["L"] = (out["code"] + out["math"]) / 2
    shared = {}
    for key, panel in d.panels(data["dev"]).items():
        rows = raw["panels"][key]
        check(len(rows) == int(key), "panel size")
        for row, r in zip(rows, panel):
            cl, rep, valid, eos, cap, n, empty = row
            limit = min(1536, 2048 - r["prompt_len"])
            check(
                all(x in (0, 1) for x in (cl, rep, valid, eos, cap, empty))
                and valid + empty <= cl
                and cl + eos + cap == 1
                and 1 <= n <= limit
                and (not cap or n == limit),
                "turn",
            )
            check(
                shared.setdefault(tuple(d.prefix(r)), row) == row, "duplicate weights"
            )
        for i, name in enumerate(
            ("cl", "rep", "valid", "eos", "cap", "length", "empty")
        ):
            count = sum(x[i] for x in rows)
            out[name + key] = count
            out[("mean_length" if name == "length" else name + "_rate") + key] = (
                count / int(key)
            )
    return out


def replay_match(cell, w0):
    match = cell["match"]
    left = [0, w0]
    right = None
    for step in GRID:
        v = cell["scores"][str(step)]["metrics"]["eval_nll"]
        if left[1] > 5.55 >= v:
            right = [step, v]
            break
        left = [step, v]
    if right is None:
        check(
            match == {"miss": True, "step": None, "probes": []}
            and "matched" not in cell["scores"],
            "missing bracket",
        )
        return False
    check(len(match["probes"]) <= 6, "probe cap")
    for t, v in match["probes"]:
        check(
            right[0] - left[0] > 1
            and t == (left[0] + right[0]) // 2
            and math.isfinite(v),
            "probe order",
        )
        if v <= 5.55:
            right = [t, v]
        else:
            left = [t, v]
    check(
        right[0] == left[0] + 1
        and right[0] == match["step"]
        and match["left"] == left
        and match["right"] == right,
        "bracket",
    )
    check(
        match["miss"] == (right[1] < 5.54)
        and match["tokens"]
        == sum(x["n"] + x["extra"] for x in cell["trace"][: right[0]]),
        "match support",
    )
    close(match["overshoot"], 5.55 - right[1])
    close(cell["scores"]["matched"]["metrics"]["eval_nll"], right[1])
    if right[0] in GRID:
        check(
            cell["scores"]["matched"] == cell["scores"][str(right[0])], "right snapshot"
        )
    return not match["miss"]


def audit_trace(cell, data):
    plan = data["plans"][str(cell["seed"])]
    check(
        len(cell["trace"]) == 243
        and cell["seconds"] > 0
        and math.isfinite(cell["seconds"]),
        "fit length",
    )
    state = set()
    for row, batch, replay in zip(
        cell["trace"], plan["chat"], plan["replay"], strict=True
    ):
        items = [data["train"][j] for j in batch]
        n = sum(sum(r["loss_mask"][1:]) for r in items)
        p = sum(max(np.flatnonzero(r["loss_mask"])) for r in items)
        extra = sum(len(x) - 1 for x in replay) if cell["arm"] in ("PR", "BR") else 0
        check(
            (n, extra) == (row["n"], row["extra"]) and math.isfinite(row["loss"]),
            "step support",
        )
        c, r = np.asarray(row["chat"]), np.asarray(row["replay"])
        for x, target in [(c, [p] * 7 + [n]), (r, [extra] * 8)]:
            check(
                x.shape == (8, 16)
                and x.dtype.kind in "iu"
                and (x >= 0).all()
                and (x.sum(1) == np.array(target) * 2).all(),
                "traffic",
            )
        allowed = np.concatenate([np.ones((8, 4)), np.repeat(c + r, 3, axis=1)], axis=1)
        check(row["exposure"] == np.flatnonzero(allowed).tolist(), "exposure")
        writes = set(row["writes"])
        state.update(writes)
        check(
            row["active"] == len(writes) > 0
            and row["gradient"] == sorted(writes) == row["writes"]
            and writes <= set(row["exposure"])
            and row["state"] == sorted(state),
            "step writes",
        )
        idle = row["idle"]
        if len(writes) < 416:
            check(
                idle[0] in set(range(416)) - writes
                and re.fullmatch("[a-f0-9]{64}", idle[2])
                and (idle[3] is not None) == (idle[0] in state),
                "idle sample",
            )
        else:
            check(idle is None, "idle sample")


def resample(cells, base, data):
    """One common set of indices across all arms, seeds and endpoints."""
    rng = np.random.Generator(np.random.PCG64(7300))
    keys = [
        (point, arm, s)
        for point in POINTS
        for arm in ("P", "B0", "PR", "BR")
        for s in SEEDS
        if point in cells[s, arm]["scores"]
    ]
    raw = [cells[s, a]["scores"][p]["raw"] for p, a, s in keys]
    n = 10000

    def draws(size):
        # Multiplicity matrix, one complete paired sample per row.
        idx = rng.integers(size, size=(n, size)) + np.arange(n)[:, None] * size
        return (
            np.bincount(idx.ravel(), minlength=n * size).reshape(n, size).astype(float)
        )

    diff = (
        np.array([x["docs"] for x in raw])[:, :, 0].T
        - np.array(base["docs"])[:, 0, None]
    )
    den = np.array([x[2] for x in data["docs"]]) * np.log(2)
    sl = np.array([x[1] for x in data["docs"]])
    pooled = np.zeros((n, len(keys)))
    total = np.zeros((n, 1))
    maximum = np.full_like(pooled, -np.inf)
    for name in sorted(d.SLICES):
        mask = sl == name
        w = draws(int(mask.sum()))
        a = w @ diff[mask]
        b = w @ den[mask, None]
        pooled += a
        total += b
        np.maximum(maximum, a / b, out=maximum)
    stats = {"delta_bpb_all": pooled / total, "max_slice": maximum}

    def groups(rows):
        users = [r["user"] for r in rows]
        ix = np.unique(users, return_inverse=True)[1]
        return draws(int(ix.max() + 1))[:, ix]

    w = groups(data["dev"])
    stats["eval_nll"] = (w @ np.array([r["dev"] for r in raw]).T) / (
        w @ np.array([[sum(x["loss_mask"][1:])] for x in data["dev"]])
    )
    for k, panel in d.panels(data["dev"]).items():
        w = groups(panel)
        for j, field in enumerate(("cl", "rep", "valid")):
            vals = np.array([x["panels"][k] for x in raw])[:, :, j].T
            stats[field + k] = int(k) * (w @ vals) / w.sum(1, keepdims=True)
    result = {}
    for p in POINTS:
        for a, b in REGIMES.items():
            if any((p, arm, s) not in keys for arm in (a, b) for s in SEEDS):
                continue
            ix = [keys.index((p, arm, s)) for arm in (a, b) for s in SEEDS]
            result[p + "_" + a] = {
                k: np.percentile(
                    (v[:, ix[0]] - v[:, ix[2]] + v[:, ix[1]] - v[:, ix[3]]) * 0.5,
                    [2.5, 97.5],
                ).tolist()
                for k, v in stats.items()
            }
    return result


def decide(cells, intervals):
    """Gate net paired closures at each seed and point, not every lost prompt.

    A gain offsets a loss within that pair. At 243 the two seeds must also
    average at least one net gain. Pooled counts sum the seed-prompt pairs.
    """
    closure = {}
    reasons = []
    means = {}
    pairs = {}
    slowdown = {}

    def gate(ok, why):
        if not ok:
            reasons.append(why)

    for a, b in REGIMES.items():
        slowdown[a] = float(
            np.median(
                [cells[s, a]["seconds"] / cells[s, b]["seconds"] - 1 for s in SEEDS]
            )
        )
        gate(slowdown[a] <= 0.10 + 1e-12, a + " slowdown")
        for p in POINTS:
            key = p + "_" + a
            pairs[key] = []
            per_seed = {}
            closure[key] = {"per_seed": per_seed, "pooled": None}
            for s in SEEDS:
                ca, cb = cells[s, a], cells[s, b]
                tag = key + "_" + str(s) + " "
                if p == "matched" and (ca["match"]["miss"] or cb["match"]["miss"]):
                    reasons.append(tag + "dev miss")
                    if any(p not in x["scores"] for x in (ca, cb)):
                        continue
                va, vb = [cell["scores"][p] for cell in (ca, cb)]
                x, y = va["metrics"], vb["metrics"]
                delta = {
                    k: float(x[k] - y[k]) for k in x if k not in ("argmax", "slices")
                }
                delta.update(
                    {"slice_" + k: x["slices"][k] - y["slices"][k] for k in d.SLICES}
                )
                for k in ("32", "45"):
                    one, two = [np.array(v["raw"]["panels"][k]) for v in (va, vb)]
                    for j, field in enumerate(("cl", "rep", "valid")):
                        z = one[:, j] - two[:, j]
                        delta[field + k + "_gain"] = int((z > 0).sum())
                        delta[field + k + "_loss"] = int((z < 0).sum())
                    gate(
                        not ((one[:, 0] > two[:, 0]) & (one[:, 6] > 0)).any(),
                        tag + "empty " + k,
                    )
                gained, lost = delta["cl45_gain"], delta["cl45_loss"]
                per_seed[str(s)] = {
                    "cl45_gained": gained,
                    "cl45_lost": lost,
                    "cl45_net": gained - lost,
                }
                check(gained - lost == delta["cl45"], "paired closure counts")
                pairs[key].append(delta)
                for name in (
                    "max_slice",
                    "delta_bpb_all",
                    "violations",
                    "rep32",
                    "rep45",
                ):
                    gate(delta[name] <= 0, tag + name)
                for name in ("cl32", "cl45", "valid45"):
                    gate(delta[name] >= 0, tag + name)
                for name in ("K", "general_nll_free"):
                    gate(delta[name] < 0, tag + name)
                if p == "243":
                    gate(x["cl45"] >= 34, tag + "closure floor")
                    gate(x["violations"] == 0, tag + "slice threshold")
                    gate(
                        delta["eval_nll"] < 0 and delta["L"] < 0, tag + "dev or sealed"
                    )
            if len(pairs[key]) != 2:
                reasons.append(key + " incomplete")
                continue
            closure[key]["pooled"] = {
                k: sum(row[k] for row in per_seed.values())
                for k in ("cl45_gained", "cl45_lost", "cl45_net")
            }
            m = {k: sum(z[k] for z in pairs[key]) / 2 for k in pairs[key][0]}
            means[key] = m
            gate(m["general_nll_free_13"] <= 0, key + " non-code non-math")
            if p == "243":
                for k, target in [
                    ("eval_nll", -0.010),
                    ("delta_bpb_all", -0.002),
                    ("max_slice", -0.005),
                ]:
                    gate(m[k] <= target, key + " " + k)
                gate(m["cl45"] >= 1, key + " mean closure")
                for k in ("eval_nll", "delta_bpb_all"):
                    gate(intervals[key][k][1] < 0, key + " uncertain " + k)
    interaction = {
        p: {k: means[p + "_PR"][k] - v for k, v in means[p + "_P"].items()}
        for p in POINTS
        if p + "_P" in means and p + "_PR" in means
    }
    return {
        "promote": not reasons,
        "reject_reasons": reasons,
        "median_slowdown": slowdown,
        "pairs": pairs,
        "closure": closure,
        "means": means,
        "interaction": interaction,
        "intervals": intervals,
    }


def verify(out, synthetic=False):
    data = d.load(False)
    for f in out.glob("*.json"):
        check(not FORBIDDEN.search(f.read_text()), f.name)
    tag = (
        "synthetic73"
        if synthetic
        else J(
            [d.CONTENT]
            + [
                file_sha(ROOT / p)
                for p in (
                    "data_s73.py",
                    "eval_s73.py",
                    "muon_s73.py",
                    "study_s73.py",
                    "verify_s73.py",
                )
            ]
        )
    )

    def read(key):
        f = out / (key + ".json")
        marker = json.loads((out / ("COMMITTED_" + key + ".json")).read_bytes())
        check(
            marker == {"key": key, "sha": file_sha(f), "tag": tag}, "cell seal " + key
        )
        return json.loads(f.read_bytes())

    start = json.loads((out / "startup.json").read_bytes())
    check(
        start["tag"] == tag
        and start["manifest"] == d.CONTENT
        and start["words"] == 65536
        and start["self_kl"] == 0
        and start["active"] == 416
        and 0 < start["peak"] <= 5 * 2**30,
        "startup",
    )
    base, w0 = read("Base"), read("W0")

    def score(v):
        close(measured(v["raw"], base["raw"], data), v["metrics"])

    score(base)
    score(w0)
    m = base["metrics"]
    check(
        m["K"] == 0
        and w0["metrics"]["indic_K"] == 0
        and abs(m["eval_nll"] - 5.732080) <= 0.001
        and abs(m["bpb"] - 2.056086) <= 0.001
        and m["cl32"] == 0,
        "Base",
    )
    cells = {}
    for s in SEEDS:
        for a in ("B0", "P", "BR", "PR"):
            cell = read(f"{s}_{a}")
            check(
                (cell["seed"], cell["arm"]) == (s, a)
                and cell["frozen"]
                == "855773c7bd92ed87cb2bda6fc30c0e25f65e2f26b60dd76f16577d7ede45e189",
                "identity",
            )
            audit_trace(cell, data)
            check(
                set(cell["scores"])
                in [set(map(str, GRID)), set(map(str, GRID)) | {"matched"}],
                "scores",
            )
            for v in cell["scores"].values():
                score(v)
            replay_match(cell, w0["metrics"]["eval_nll"])
            cells[s, a] = cell
    report = decide(cells, resample(cells, base["raw"], data))
    if synthetic:
        report["promote"] = False
        report["reject_reasons"].append("synthetic fixture")
    report.update(synthetic=synthetic, manifest=d.CONTENT, bootstrap=10000)
    (out / "decision.json").write_bytes(d.encode(report))
    print(
        "STUDY73_VERIFY_PASS",
        json.dumps(
            {
                k: report[k]
                for k in ("synthetic", "promote", "reject_reasons", "median_slowdown")
            }
        ),
    )
    return report


def synthetic(out):
    """Full manifest cardinalities and step traces. Synthetic cells cannot be promoted."""
    import eval_s73 as ev
    import muon_s73 as mu
    import study_s73 as study

    out.mkdir(parents=True, exist_ok=True)
    data = d.load(False)
    tag = "synthetic73"
    study.atomic(
        out / "startup.json",
        {
            "tag": tag,
            "manifest": d.CONTENT,
            "words": 65536,
            "self_kl": 0,
            "peak": 1,
            "active": 416,
        },
    )
    meta = ev.support(data)
    panels = d.panels(data["dev"])
    order = list(map(d.prefix, panels["45"]))
    base = None

    def score(dev, delta, kl, closed):
        raw = {
            "dev": [dev * n for _, n in meta["dev"]],
            "docs": [
                [(2.056086 + delta) * math.log(2) * b, kl * n]
                for _, b, n in meta["docs"]
            ],
            "indic": [[(len(x) - 1) * 3, kl * (len(x) - 1)] for x in data["indic"]],
            "panels": {},
        }
        for k in ("code", "math"):
            raw[k] = [(4 + delta) * sum(r["loss_mask"][1:]) for r in data[k]]
        for k, rows in panels.items():
            raw["panels"][k] = [
                [1, 0, 1, 0, 0, 20, 0]
                if order.index(d.prefix(r)) < closed
                else [0, 0, 0, 1, 0, 10, 0]
                for r in rows
            ]
        return {
            "raw": raw,
            "metrics": ev.metrics(raw, base["raw"] if base else raw, meta),
        }

    base = score(5.732080, 0, 0, 0)
    w0 = score(5.732, 0.0001, 0, 0)
    for k, v in [("Base", base), ("W0", w0)]:
        study.save_cell(out, k, v, tag)

    def traffic(p, n):
        def hits(k):
            return [2 * k // 16 + int(i < 2 * k % 16) for i in range(16)]

        return [hits(p)] * 7 + [hits(n)]

    for seed, arm in study.ORDER:
        plan = data["plans"][str(seed)]
        trace = []
        ids = list(range(416))
        for batch, replay in zip(plan["chat"], plan["replay"]):
            masks = [data["train"][j]["loss_mask"] for j in batch]
            p = sum(max(np.flatnonzero(m)) for m in masks)
            n = sum(sum(m[1:]) for m in masks)
            r = sum(len(x) - 1 for x in replay) if arm in ("PR", "BR") else 0
            trace.append(
                {
                    "n": n,
                    "extra": r,
                    "loss": 4.0,
                    "chat": traffic(int(p), n),
                    "replay": traffic(r, r),
                    "exposure": ids,
                    "writes": ids,
                    "state": ids,
                    "gradient": ids,
                    "active": 416,
                    "idle": None,
                }
            )
        cand = arm.startswith("P")

        def value(v, cand=cand):
            return score(
                v, 0.008 if cand else 0.018, 0.01 if cand else 0.02, 37 if cand else 35
            )

        scores = {str(k): value(5.45 - k / 1000 - 0.02 * cand) for k in GRID}
        match = study.bisect(
            [0, w0["metrics"]["eval_nll"]],
            [61, scores["61"]["metrics"]["eval_nll"]],
            lambda t: 5.732 - 0.005 * t,
        )
        t = match["right"][0]
        match.update(tokens=sum(x["n"] + x["extra"] for x in trace[:t]), step=t)
        scores["matched"] = value(match["right"][1])
        cell = {
            "seed": seed,
            "arm": arm,
            "seconds": 400.0,
            "frozen": mu.FROZEN,
            "trace": trace,
            "scores": scores,
            "match": match,
        }
        study.save_cell(out, f"{seed}_{arm}", cell, tag)
    return verify(out, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out", "--persist-dir", type=Path)
    args = parser.parse_args()
    if args.synthetic:
        synthetic(args.out or d.OPS / "synthetic")
    else:
        verify(args.out or ROOT / "out")
