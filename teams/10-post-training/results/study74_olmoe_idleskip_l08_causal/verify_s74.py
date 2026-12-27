"""Independent offline verification of cell manifests, raw panels and contrasts."""

import argparse
import itertools
import json
import re
from pathlib import Path

import numpy as np

import data_s74 as data
from data_s74 import digest, encode, require, sha

SOURCES = (
    "data_s74",
    "muon_s74",
    "study_s74",
    "verify_s74",
    "veto_s74_cpu",
    "test_s74",
)
SEEDS = (7211, 7212)
ARMS = ("B_0", "A_0", "R_0", "P_0", "B_1", "A_1", "R_1", "P_1", "Q", "E", "J")
CELLS = ["base"] + [f"{s}_{a}" for s in SEEDS for a in ARMS]
PREFIX_COUNT = 9
PREFIX_CODE_SHA256 = "e9cd20d9f4acd7e7540fc2bc6dbe3d069e3ab0fe020f941f16d00e6103b6c292"
PREFIX_CONFIG_SHA256 = (
    "b98bc6ec415e7313bb5fd5be99ac04a56cd14d539f0152d1a33edaa66159f3d9"
)
PREFIX_MANIFEST_SHA256 = (
    "16537d8019f442db693940940c95377bb68e0f8febd06f991089598625e38b8c"
)
PREFIX_V1 = CELLS[:PREFIX_COUNT]
PREFIX_V2 = CELLS[PREFIX_COUNT:20]
PREFIX_V2_CODE_SHA256 = (
    "c2897bad02d3d11df409117a246f1db22ff89584ec0bc945c794a9107d56e279"
)
PREFIX_V2_CONFIG_SHA256 = (
    "5acb38d3add5e1274a34aed61e600e9b44f9b74408ff29bf88e0ccbcd397c720"
)
PREFIX_V2_MANIFEST_SHA256 = (
    "988186167a8090c067f8ab7554d1e302c26356826dc0b67933ba7783bcace4be"
)
CORNERS = sorted(
    {"".join(x) for x in itertools.product("EJ", repeat=4)}
    | {h + t * 3 for h in "QEJ" for t in "QEJ"}
)
DRAWS = 100000
TAIL = 0.05 / 32
BOOT_SEED = 7499
FROZEN = "78aca7ea5185974e3972c3e7840b88e77ebab6a905858445903af17868f843bc"
HIST = {
    "B_0": [0.8613247229077388, 0.10496859773438016],
    "P_0": [0.847790701649501, 0.09606529767846167],
    "Q": [0.8467062895942945, 0.0975274283423967],
    "E": [0.8501704291702481, 0.10559586194710456],
    "J": [0.8469784186600009, 0.11570290473678407],
}
GAPS = [0.01149173965677619, 0.0078094759956002235]
FREE = [0.027301970100870838, -0.007087884521511824]
FIXED = [0.024721935450524944, -0.00678158952838344]
LIMIT = 24 * 2**20


def hygiene(raw):
    terms = [
        "nvi" + "dia",
        "ge" + "force",
        "rt" + "x",
        "in" + "tel",
        "a" + "md",
        "ry" + "zen",
        "ap" + "ple",
        "a" + "100",
        "h" + "100",
        "h" + "200",
        "l" + "40s",
        "l" + "4",
        "v" + "100",
        "b" + "200",
        "light" + "ning",
        "mo" + "dal",
        "col" + "ab",
        "a" + "ws",
        "az" + "ure",
        "g" + "cp",
        "run" + "pod",
        "go" + "ogle",
        "lam" + "bda",
        "ad" + "amw",
    ]
    banned = re.compile(
        r"\b(?:"
        + "|".join(terms)
        + r")\b|\d+(?:\.\d+)?\s*[gmt]i?b\b|(?<![\w*/.-])/(?:Users|home|tmp|mnt|private|var)/|[A-Z]:\\",
        re.IGNORECASE,
    )
    require(raw.isascii() and not banned.search(raw.decode()), "forbidden string")


def config(tiny=False, synthetic=False):
    parts = data.synthetic(tiny) if tiny or synthetic else None
    seal = data.OPS / "s74.seal"
    return {
        "tiny": tiny,
        "synthetic": synthetic,
        "model": data.MODEL_REV if not parts else "fixture",
        "steps": 4 if tiny else 64,
        "seeds": SEEDS,
        "cells": CELLS,
        "lr": 0.0001,
        "wd": 0.1,
        "beta": 0.95,
        "ns": 5,
        "eps": 1e-7,
        "microbatch": 2,
        "batch": 8,
        "ema": 0.9,
        "clip": [0.25, 4],
        "precision": "BF16_SR",
        "skip_zero_grad": ["B_1", "A_1", "R_1", "P_1"],
        "unit_load": ["B_0", "B_1", "A_0", "A_1"],
        "ns_coefficients": [3.4445, -4.775, 2.0315],
        "attention": {
            a: (
                [0.5, 0.88]
                if a == "E"
                else [0.88, 0.5]
                if a == "J"
                else [((0.5**2 + 0.88**2) / 2) ** 0.5] * 2
                if a == "Q"
                else [0.69] * 2
                if a[0] in "AP"
                else [1.0, 1.0]
            )
            for a in ARMS
        },
        "schedule": "constant",
        "data_sha256": sha(parts)
        if parts
        else (seal.read_text() if seal.exists() else None),
        "code_sha256": sha(
            {n: digest((data.HERE / (n + ".py")).read_bytes()) for n in SOURCES}
        ),
    }


def layout(parts):
    return {
        k: [[r["id"], r["group"], r["source"]] for r in rows]
        for k, rows in parts.items()
    }


def order_hashes(train, seed, steps):
    rng = np.random.Generator(np.random.PCG64(seed))
    a, b = rng.permutation(256), rng.permutation(256) + 256
    return [
        sha([train[j][0] for j in (*a[i : i + 4], *b[i : i + 4])])
        for i in range(0, steps * 4, 4)
    ]


def hexadecimal(s, n=64):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{" + str(n) + "}", s)


def prefix_config(cfg, code=PREFIX_CODE_SHA256, pin=PREFIX_CONFIG_SHA256):
    if cfg["tiny"] or cfg["synthetic"] or not cfg["data_sha256"]:
        return None
    prefix_cfg = {**cfg, "code_sha256": code}
    return prefix_cfg if sha(prefix_cfg) == pin else None


def read_cells(root, cfg, partial=False):
    for path in root.glob("*.json"):
        require(path.stat().st_size < LIMIT, "unbounded payload")
        hygiene(path.read_bytes())
    files = {p.name for p in root.glob("COMMITTED_*.json")}
    require(
        files == {f"COMMITTED_{k}.json" for k in CELLS[: len(files)]}
        and (partial or len(files) == len(CELLS)),
        "manifest set",
    )
    # Verify the same bytes we parse. No individual legacy cell is portable.
    manifests = {
        c: (root / f"COMMITTED_{c}.json").read_bytes() for c in CELLS[: len(files)]
    }
    pinned = {}
    if (
        manifests
        and json.loads(manifests["base"])["config_sha256"] == PREFIX_CONFIG_SHA256
    ):
        # A standalone v1 archive remains readable. Any continuation requires
        # both complete, ordered generations before accepting a current cell.
        generations = [(PREFIX_V1, prefix_config(cfg), PREFIX_MANIFEST_SHA256)]
        if len(files) > PREFIX_COUNT:
            require(
                sha(cfg) == sha(config(False)),
                "manifest identity: current configuration",
            )
            v2 = prefix_config(cfg, PREFIX_V2_CODE_SHA256, PREFIX_V2_CONFIG_SHA256)
            generations.append((PREFIX_V2, v2, PREFIX_V2_MANIFEST_SHA256))
        for group, derived, pin in generations:
            require(
                derived is not None
                and all(c in manifests for c in group)
                and sha({c: digest(manifests[c]) for c in group}) == pin,
                "manifest identity: pinned prefix",
            )
            pinned.update(dict.fromkeys(group, derived))
    results = {}
    for cell, raw in manifests.items():
        expected = pinned.get(cell, cfg)
        m = json.loads(raw)
        require(encode(m) == raw and m.pop("checksum") == sha(m), "manifest checksum")
        require(
            m["cell"] == cell
            and hexadecimal(m["key"], 32)
            and m["config_sha256"] == sha(expected)
            and all(m[k] == expected[k] for k in ("code_sha256", "data_sha256")),
            "manifest identity",
        )
        raw = (root / (m["key"] + ".json")).read_bytes()
        require(
            len(raw) < LIMIT and digest(raw) == m["sha256"], "payload size or checksum"
        )
        results[cell] = json.loads(raw)
        require(encode(results[cell]) == raw, "noncanonical payload")
        if cell == "base":
            require(sha(results[cell]["config"]) == m["config_sha256"], "base config")
    validate(results, cfg)
    return results


def array(x, n, minimum=-1e-6):
    v = np.asarray(x, dtype=float)
    require(
        v.shape == (n,) and np.isfinite(v).all() and v.min() >= minimum,
        "shape or range",
    )
    return v


def check_diag(report, first, tiny):
    require(set(report) == {str(i) for i in range(first, 16)}, "router layers")
    e, k = (4, 2) if tiny else (64, 8)
    for row in report.values():
        n = row["n"]
        require(
            n > 0
            and row["kappa"] is None
            and row["router_delta"] == 0
            and 0 <= row["margin"] <= 1
            and -1.0001 <= row["rho"] <= 1.0001,
            "router stats",
        )
        for key, name in (
            ("proposed", "overload_proposed"),
            ("dispatched", "overload"),
        ):
            hits = array(row[key], e, 0)
            require(
                hits.sum() == n * k
                and abs(e * hits.max() / (k * n) - row[name]) < 1e-5,
                "router load",
            )


def check_ret(v, n, first, tiny):
    for key in "KG":
        array(v[key], n)
    churn = array(v["churn"], n, 0)
    layers = array(v["layers"], 16 - first, 0)
    require(
        layers.max() <= 1
        and churn.max() <= 1
        and abs(churn.mean() - layers[-8:].mean()) < 1e-8,
        "churn",
    )
    check_diag(v["diag"], first, tiny)


def vector_delta(actual, reference):
    a, b = np.asarray(actual), np.asarray(reference)
    require(a.shape == b.shape and a.ndim == 1, "identity shape")
    diff = np.abs(a - b)
    return {
        "max_abs": float(diff.max()),
        "argmax": int(diff.argmax()),
        "count": int(np.count_nonzero(a != b)),
    }


def identity_delta(actual, ref):
    return {
        k: vector_delta(actual[k], ref[k][8:] if k == "layers" else ref[k])
        for k in ("layers", "K", "G", "churn")
    }


def validate(cells, cfg):
    require(list(cells) == CELLS[: len(cells)], "order")
    if not cells:
        return
    b = cells["base"]
    tiny = cfg["tiny"]
    steps = cfg["steps"]
    fixture = tiny or cfg["synthetic"]
    parts = data.synthetic(tiny) if fixture else data.load()
    # read_cells binds the base payload to its manifest before incremental fits.
    base_cfg = cfg
    if len(cells) >= PREFIX_COUNT and sha(b["config"]) == PREFIX_CONFIG_SHA256:
        base_cfg = prefix_config(cfg)
    require(
        layout(parts) == b["layout"] and b["config"] == json.loads(encode(base_cfg)),
        "layout/config",
    )
    for key, n in data.PANELS.items():
        rows = b["layout"][key]
        size = 2 if tiny and key != "train" else n
        ss = data.SOURCES[2:] if key in ("ret", "fresh") else data.SOURCES[:2]
        require(
            [r[2] for r in rows] == [s for s in ss for _ in range(size)], "source order"
        )
    for col in (0, 1):
        used = {r[col] for k in ("train", "eval", "ret") for r in b["layout"][k]}
        for k in ("dev", "target", "fresh"):
            for r in b["layout"][k]:
                require(r[col] not in used, "panel overlap")
                used.add(r[col])
    frozen = b["frozen"][0]
    require(hexadecimal(frozen) and (fixture or frozen == FROZEN), "reference freeze")
    for cell, c in cells.items():
        require(
            c["cell"] == cell
            and c["frozen"] == [frozen] * 2
            and 0 <= c["train_s"] <= c["wall_s"]
            and c["wall_s"] > 0,
            "cell identity",
        )
        require(tiny or 0 < c["peak_bytes"] < 42.17 * 2**30, "memory")
        for key in ("eval", "target"):
            array(c[key], len(parts[key]), 0)
            check_diag(c[key + "_diag"], 0, tiny)
        for key in ("ret", "fresh"):
            for mode in ("free", "clamped"):
                v = c[key][mode]
                check_ret(v, len(parts[key]), 0, tiny)
                if mode == "clamped":
                    require(max(v["layers"][:8]) == 0, "early clamp")
                if cell == "base":
                    require(
                        max(map(abs, v["K"])) <= 1e-6 and max(v["layers"]) == 0,
                        "base KL",
                    )
        if cell == "base":
            require(not c["trace"] and not c["train_s"], "untrained base")
            continue
        seed, arm = cell.split("_", 1)
        require(
            c["train_s"] > 0
            and len(c["trace"]) == steps
            and c["order"] == order_hashes(b["layout"]["train"], int(seed), steps),
            "paired order",
        )
        total = routed = 0.0
        for t in c["trace"]:
            routed += t["routed"]
            require(
                t["routed_total"] == routed
                and t["routed"] >= 0
                and t["attention"] >= 0
                and abs(t["norm"] ** 2 - t["attention"] - t["routed"]) < 1e-6
                and 0 <= t["clipped_mass"] <= 1,
                "trace energy",
            )
            hits = np.asarray(t["hits"])
            require(
                hits.shape == (16, 4 if tiny else 64) and hits.min() >= 0, "traffic"
            )
            for i in range(15):
                require(
                    t["hits"][i] == t["diag"][str(i)]["dispatched"],
                    "double counted traffic",
                )

            total += t["attention"]
            layer = np.array(t["layer"])
            require(
                t["attention_total"] == total
                and abs(sum(t["quarters"]) - t["attention"]) < 1e-6
                and len(t["quarters"]) == 4
                and 0 <= t["clip"] <= 1
                and t["realized"] > 0,
                "trace",
            )
            require(
                layer.shape == (16, 16)
                and layer.min() >= 0
                and np.isfinite(layer).all(),
                "write stats",
            )
            check_diag(t["diag"], 0, tiny)
            if arm.endswith("_1"):
                require(
                    np.array_equal(layer[:, 0], layer[:, 6])
                    and not layer[:, [8, 9, 15]].any(),
                    "idle mutation",
                )
            else:
                require(not layer[:, 6].any(), "legacy skip")
        if arm in ("B_1", "P_1"):
            require(
                set(c["checks"]) == {str(i) for i in range(0, steps + 1, steps // 4)},
                "checkpoints",
            )
            require(c["checks"]["0"] == b["initial"], "initial checkpoint")
            for point in c["checks"].values():
                check_diag(point["dev_diag"], 0, tiny)
                check_diag(point["ret_diag"], 0, tiny)
                array(point["L"], len(parts["dev"]), 0)
                for k in "KG":
                    array(point[k], len(parts["fresh"]))
            for k in "KG":
                require(
                    c["checks"][str(steps)][k] == c["fresh"]["free"][k], "final check"
                )
        if arm == "J":
            for k in ("ret", "fresh"):
                swaps = c["swaps"][k]
                require(sorted(swaps) == CORNERS, "corner set")
                for code, v in swaps.items():
                    check_ret(v, len(parts[k]), 8, tiny)
                    if len(set(code)) == 1:
                        ref = cells[seed + "_" + code[0]][k]["clamped"]
                        delta = identity_delta(v, ref)
                        print(
                            "S74_IDENTITY",
                            seed,
                            k,
                            code,
                            encode(delta).decode(),
                            flush=True,
                        )
                        require(
                            all(d["count"] == 0 for d in delta.values()),
                            "identity replay",
                        )


def reconstruct(cells):
    def arr(a, k):
        return np.array(
            [
                cells[f"{seed}_{a}"]["eval"]
                if k == "L"
                else cells[f"{seed}_{a}"]["ret"]["clamped" if k == "C" else "free"][
                    "K" if k == "C" else k
                ]
                for seed in SEEDS
            ]
        )

    pooled = {a: [float(arr(a, k).mean()) for k in "LK"] for a in HIST}
    g = arr("P_0", "G") - arr("B_0", "G")
    free = (arr("J", "K") - arr("E", "K")).mean(1)
    fixed = (arr("J", "C") - arr("E", "C")).mean(1)
    energy = {}

    measured = {
        "pooled": pooled,
        "G": g.mean(1).tolist(),
        "K": free.tolist(),
        "clamped": fixed.tolist(),
    }
    checks = {
        **{a: (pooled[a], expected, 0.0005) for a, expected in HIST.items()},
        "G": (measured["G"], GAPS, 0.0001),
        "K": (free, FREE, 0.001),
        "clamped": (fixed, FIXED, 0.001),
        "means": ([free.mean(), fixed.mean()], [0.010107, 0.008970], 0.001),
    }
    diffs = {name: np.subtract(x, y).tolist() for name, (x, y, _) in checks.items()}
    measured["diffs"] = diffs
    measured["max_abs_diffs"] = {name: max(map(abs, d)) for name, d in diffs.items()}
    print("S74_RECONSTRUCT", encode(measured).decode(), flush=True)
    for name, (x, y, atol) in checks.items():
        require(
            np.allclose(x, y, rtol=0, atol=atol), f"historical reconstruction {name}"
        )
    for seed in SEEDS:

        def total(a, seed=seed):
            return cells[f"{seed}_{a}"]["trace"][-1]["attention_total"]

        for a in "JQ":
            gap = abs(total("E") / total(a) - 1)
            require(gap <= 0.01, "energy mismatch")
            energy[f"{seed}_E/{a}"] = gap
    return {
        **measured,
        "energy": energy,
        "G_se": float(paired_se(g.mean(0))),
    }


def decomposition(f, a="E", b="J"):
    baseline = f[a * 4]
    T = f[b * 4] - baseline
    H = f[b + a * 3] - baseline
    W = f[a + b * 3] - baseline
    I = T - H - W
    d = {
        "T": T,
        "H": H,
        "W": W,
        "I": I,
        "h": H + I / 2,
        "w": W + I / 2,
        "H_reverse": H + I,
        "W_reverse": W + I,
    }
    d["h-w"] = H - W
    if (a, b) != ("E", "J"):
        return d
    for axis in "qvx":
        d[axis] = 0.0
    for h in "EJ":
        for perm in itertools.permutations(range(1, 4)):
            code = h + "EEE"
            for i in perm:
                new = code[:i] + "J" + code[i + 1 :]
                d["hqvx"[i]] += (f[new] - f[code]) / 12
                code = new
    for mask in range(1, 16):
        subset = [i for i in range(4) if mask >> i & 1]
        name = "effect_" + "".join("hqvx"[i] for i in subset)
        d[name] = sum(
            (-1) ** (len(subset) - j.bit_count())
            * f["".join("J" if j >> i & 1 else "E" for i in range(4))]
            for j in range(16)
            if (j & mask) == j
        )
    require(
        np.allclose(d["h"] + d["w"], T, rtol=0, atol=1e-11)
        and np.allclose(d["q"] + d["v"] + d["x"], d["w"], rtol=0, atol=1e-11),
        "closure",
    )
    return d


def factorial(v):
    result = {}
    for s in "01":
        b, a, r, p = [v[k + "_" + s] for k in "BARP"]
        for name, value in zip(
            ("d", "A-B", "R-B", "interaction", "P-R", "P-A"),
            (p - b, a - b, r - b, p - a - r + b, p - r, p - a),
            strict=True,
        ):
            result[name + "_" + s] = value
    result["D"] = result["d_0"] - result["d_1"]
    return result


def matched(b, p):
    end = max(map(int, b))
    goal = np.mean(b[str(end)]["L"])
    keys = sorted(map(int, p))
    for lft, rgt in itertools.pairwise(keys):
        l, r = p[str(lft)], p[str(rgt)]
        a, z = np.mean(l["L"]), np.mean(r["L"])
        if a >= goal >= z and a > z:
            alpha = (a - goal) / (a - z)
            return dict(
                goal=goal,
                bracket=[lft, rgt],
                alpha=alpha,
                **{
                    k: float(
                        np.mean(
                            (1 - alpha) * np.asarray(l[k])
                            + alpha * np.asarray(r[k])
                            - np.asarray(b[str(end)][k])
                        )
                    )
                    for k in "KG"
                },
            )
    return None


def paired_se(v):
    return np.sqrt(np.var(v.reshape(2, -1), axis=1, ddof=1).mean() / len(v))


def bootstrap(values, rng, draws=DRAWS):
    # One row per canonical group. All columns and both fits share every draw.
    v = np.asarray(values, dtype=float).reshape(2, -1, values.shape[-1])
    n = v.shape[1]
    out = np.zeros((draws, v.shape[-1]))
    for source in v:
        for j in range(0, draws, 1024):
            m = min(1024, draws - j)
            ix = rng.integers(n, size=(m, n))
            counts = np.bincount(
                (ix + n * np.arange(m)[:, None]).ravel(), minlength=m * n
            ).reshape(m, n)
            out[j : j + m] += (counts @ source) / (2 * n)
    return out


def summary(x):
    v = x.mean(0)
    top = np.argsort(-np.abs(v))[:10]
    rest = np.delete(v, top)
    net = v.sum()
    return {
        "mean": float(v.mean()),
        "seeds": x.mean(1).tolist(),
        "sources": v.reshape(2, -1).mean(1).tolist(),
        "se": float(paired_se(v)),
        "median": float(np.median(v)),
        "p95": float(np.quantile(v, 0.95)),
        "top10_share": float(v[top].sum() / net) if net else None,
        "leave10": float(rest.mean()) if len(rest) else None,
    }


def intervals(contrasts):
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    keys = list(contrasts)
    require(len(keys) == 16, "family")
    result = {}
    for group in (keys[:1], keys[1:]):
        v = np.stack([contrasts[k].mean(0) for k in group], axis=1)
        lo, hi = np.quantile(bootstrap(v, rng), [TAIL, 1 - TAIL], axis=0)
        for k, l, h in zip(group, lo, hi, strict=True):
            result[k] = dict(
                **summary(contrasts[k]),
                lower=float(l),
                upper=float(h),
                width=float(h - l),
            )
    return result


def gates(ci, matches, ratio, warm, other, identical):
    def positive(k):
        return ci[k]["lower"] > 0 and min(ci[k]["seeds"]) > 0

    g = ci["d1G"]
    recipe = (
        all(
            ci[k]["mean"] <= v and ci[k]["upper"] < 0 and max(ci[k]["seeds"]) < 0
            for k, v in (("d1L", -0.005), ("d1K", -0.003))
        )
        and g["upper"] < 0.005
        and max(g["sources"] + g["seeds"]) <= 0.005
        and all(x is not None and x["G"] <= 0.005 for x in matches)
        and ratio <= 1.10
    )
    skip = (
        positive("d0G") and positive("D") and ci["D"]["mean"] >= 0.003 and not identical
    )
    idle = skip and warm > 0 and not other
    loc = positive("T")
    h = (
        loc
        and ci["h-w"]["lower"] > 0
        and all(min(ci[k]["seeds"]) > 0 for k in ("H", "H_reverse"))
    )
    w = (
        loc
        and ci["h-w"]["upper"] < 0
        and all(min(ci[k]["seeds"]) > 0 for k in ("W", "W_reverse"))
    )
    return {
        "recipe": recipe,
        "skip": skip,
        "idle": idle,
        "resolved": idle and g["upper"] < 0.005,
        "reject_rescue": g["lower"] > 0.005,
        "identical_trajectories": identical,
        "penalties": [
            k
            for k in ("attention", "load", "interaction")
            if positive(k) and ci[k]["mean"] >= 0.003
        ],
        "localization": loc,
        "dominance": "residual" if h else "tail" if w else "unresolved",
        "late": [k for k in "qvx" if loc and positive(k)],
        "significant_I": ci["I"]["lower"] > 0 or ci["I"]["upper"] < 0,
        "mixed": [k for k, v in ci.items() if min(v["seeds"]) < 0 < max(v["seeds"])],
        "sensitive": [
            k
            for k, v in ci.items()
            if v["leave10"] is not None and v["leave10"] * v["mean"] < 0
        ],
    }


def analyze(cells, cfg):
    history = None if cfg["tiny"] else reconstruct(cells)

    def stack(a, read):
        return np.array([read(cells[f"{s}_{a}"]) for s in SEEDS])

    factors = {}
    results = {}
    family = {}
    fresh_effects = {}
    fresh_swaps = {}
    for metric in "LKG":

        def endpoint(c, metric=metric):
            return c["target"] if metric == "L" else c["fresh"]["free"][metric]

        v = {a: stack(a, endpoint) for a in ARMS}
        results[metric] = {a: summary(x) for a, x in v.items()}
        d = factorial(v)
        factors[metric] = {k: summary(x) for k, x in d.items()}
        family["d1" + metric] = d["d_1"]
        if metric == "G":
            fresh_effects = d
            free_g = v
    base = np.array(cells["base"]["fresh"]["free"]["G"])
    rel = {a: summary(x - base) for a, x in free_g.items()}
    d = fresh_effects
    family.update(
        d0G=d["d_0"],
        D=d["D"],
        attention=d["A-B_0"],
        load=d["R-B_0"],
        interaction=d["interaction_0"],
    )
    swaps = {}
    for panel in ("ret", "fresh"):
        swaps[panel] = {}
        for metric in ("G", "churn", "K"):
            f = {
                code: np.asarray(
                    [cells[f"{s}_J"]["swaps"][panel][code][metric] for s in SEEDS]
                )
                for code in CORNERS
            }
            swaps[panel][metric] = {}
            for a, b in (("Q", "E"), ("Q", "J"), ("E", "J")):
                dec = decomposition(f, a, b)
                if (panel, metric, a, b) == ("fresh", "K", "E", "J"):
                    fresh_swaps = dec
                swaps[panel][metric][b + "-" + a] = {
                    k: summary(x) for k, x in dec.items()
                }
    dec = fresh_swaps
    family.update({k: dec[k] for k in ("T", "h", "w", "I", "h-w", "q", "v", "x")})
    ci = intervals(family)
    full = {**ci, **{k: summary(dec[k]) for k in ("H", "W", "H_reverse", "W_reverse")}}
    matches = [
        matched(cells[f"{s}_B_1"]["checks"], cells[f"{s}_P_1"]["checks"]) for s in SEEDS
    ]

    def duration(c):
        return c["train_s"]

    ratio = float(np.median(stack("P_1", duration) / stack("B_1", duration)))

    def sum_field(s, a, j):
        return sum(
            sum(row[j] for row in t["layer"]) for t in cells[f"{s}_{a}"]["trace"]
        )

    warm = min(sum(sum_field(s, a + "_0", 14) for a in "BP") for s in SEEDS)
    other = sum(
        sum_field(s, a + "_" + skip, 13) for s in SEEDS for a in "BP" for skip in "01"
    )
    identical = all(
        sum_field(s, a + "_0", 8) + sum_field(s, a + "_0", 9) == 0
        for s in SEEDS
        for a in "BARP"
    )
    decisions = gates(full, matches, ratio, warm, other, identical)
    decisions["suppressed_adaptation"] = [
        k
        for k in decisions["penalties"]
        if k != "interaction" and rel["B_0"]["mean"] < 0
    ]
    decisions["conditional_reversals"] = [
        k
        for k, j in (("A-B", "P-R"), ("R-B", "P-A"))
        if d[k + "_0"].mean() * d[j + "_0"].mean() < 0
    ]
    eligible = not (cfg["tiny"] or cfg["synthetic"])
    return {
        "history": history,
        "results": results,
        "relative_G": rel,
        "factorial": factors,
        "swaps": swaps,
        "intervals": ci,
        "draws": DRAWS,
        "seed": BOOT_SEED,
        "tail": TAIL,
        "matched": matches,
        "ratio": ratio,
        "warm": warm,
        "other": other,
        "diagnostics": decisions,
        "eligible": eligible,
        "advance": eligible and decisions["recipe"],
        "cells": len(cells),
        "wall_s": sum(c["wall_s"] for c in cells.values()),
        "config_sha256": sha(cfg),
    }


def verify(root):
    m = json.loads((root / "COMMITTED_base.json").read_bytes())
    current = config()
    cfg = next(
        (
            c
            for c in (config(True), config(False, True), current)
            if sha(c) == m["config_sha256"]
        ),
        None,
    )
    if m["config_sha256"] == PREFIX_CONFIG_SHA256 and prefix_config(current):
        cfg = current  # read_cells must authenticate the entire prefix.
    require(cfg is not None, "unknown configuration")
    result = analyze(read_cells(root, cfg), cfg)
    result["code_sha256"] = cfg["code_sha256"]
    generations = {}
    if m["config_sha256"] == PREFIX_CONFIG_SHA256:
        result["prefix_code_sha256"] = PREFIX_CODE_SHA256
        generations["v1"] = {
            "cells": PREFIX_V1,
            "code_sha256": PREFIX_CODE_SHA256,
            "config_sha256": PREFIX_CONFIG_SHA256,
        }
        generations["v2"] = {
            "cells": PREFIX_V2,
            "code_sha256": PREFIX_V2_CODE_SHA256,
            "config_sha256": PREFIX_V2_CONFIG_SHA256,
        }
    generations["v3"] = {
        "cells": CELLS[20:] if generations else CELLS,
        "code_sha256": cfg["code_sha256"],
        "config_sha256": sha(cfg),
    }
    result["code_generations"] = generations
    print(encode(result).decode())
    print(
        "STUDY74_VERIFY_PASS",
        "tiny=" + str(cfg["tiny"]),
        "synthetic=" + str(cfg["synthetic"]),
        "advance=" + str(result["advance"]),
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--persist-dir", type=Path, default=Path("out"))
    verify(parser.parse_args().persist_dir)
