"""Independent integrity checks and paired, ID-clustered Study 69 analysis."""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
from data_s69 import EVAL_IDS, digest, packed
from study_s69 import CELLS, SEEDS, config, encode


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate(cells, cfg):
    seen = {}
    tiny = cfg["tiny"]
    size = 2 if tiny else 348
    for cell, x in cells.items():
        require(
            set(x)
            == {
                "cell",
                "ids",
                "outcomes",
                "steps",
                "first",
                "frozen",
                "matrices",
                "train_s",
                "eval_s",
                "wall_s",
                "times",
                "rng_sha256",
            }
            and x["cell"] == cell
            and cell in CELLS,
            "schema",
        )
        base = cell == "base"
        steps = 0 if base else cfg["steps"]
        seed, arm = (0, "") if base else cell.split("_")
        seed = int(seed)
        rng = np.random.Generator(np.random.PCG64(seed))
        order = np.concatenate([rng.permutation(2 if tiny else 96) for _ in range(2)])
        require(
            x["rng_sha256"]
            == digest(encode([seed, order.tolist(), cfg["H"], cfg["k"], cfg["p"], SEEDS])),
            "RNG drift",
        )
        require(
            x["matrices"] == (10 if tiny else 3136) and x["steps"] == steps, "training inventory"
        )
        ids = x["ids"]
        require(
            len(set(ids)) == len(ids) == size and (tiny or digest(packed(ids)) == EVAL_IDS),
            "sealed order",
        )
        require(ids == seen.setdefault("ids", ids), "ID mismatch")
        require(
            len(x["frozen"]) == 2
            and len(x["first"]) == (0 if base else 2)
            and all(re.fullmatch("[0-9a-f]{64}", v) for v in ids + x["first"] + x["frozen"]),
            "hash format",
        )
        a, b = x["frozen"]
        require(a == b == seen.setdefault("frozen", a), "frozen drift")
        if not base:
            shared, full = x["first"]
            require(
                shared == seen.setdefault(seed, shared)
                and full == seen.setdefault((seed, "B" in arm), full),
                "step-one drift",
            )
        rows = np.array(x["outcomes"])
        require(
            rows.shape == (size * (4 if base else 2), 8) and rows.dtype.kind in "iu",
            "missing draws",
        )
        strict, fmt, _last, cap, length, reached, at, wrong = rows.T
        bits = rows[:, [0, 1, 2, 3, 5, 6, 7]]
        require(
            np.isin(bits, [0, 1]).all()
            and np.all(
                (strict + wrong == fmt)
                & (fmt + cap <= 1)
                & (at <= wrong)
                & (wrong <= reached)
                & (length >= 1)
                & (length <= cfg["H"])
                & ((cap == 0) | (length == cfg["H"]))
            ),
            "invalid outcomes",
        )
        tr, ev, wall = x["train_s"], x["eval_s"], x["wall_s"]
        require(
            all(math.isfinite(t) and t >= 0 for t in (tr, ev, wall))
            and wall >= tr + ev
            and ev > 0
            and (tr == 0 if base else tr > 0),
            "invalid timing",
        )
        times = np.array(x["times"])
        require(
            len(times) == steps
            and (
                base
                or (
                    times.shape == (steps, 4)
                    and np.isfinite(times).all()
                    and (times >= 0).all()
                    and times.sum() <= tr + 1e-6
                )
            ),
            "step timings",
        )


def read_cells(root, cfg, partial=False):
    cells = {}
    for expected in CELLS:
        path = root / f"COMMITTED_{expected}.json"
        if not path.exists():
            continue
        m = json.loads(path.read_bytes())
        require(m.pop("checksum") == digest(encode(m)), "manifest checksum")
        name = m["cell"]
        require(
            name == expected
            and path.name == f"COMMITTED_{name}.json"
            and re.fullmatch("[a-f0-9]{32}", m["key"])
            and m["config_sha256"] == digest(encode(cfg))
            and m["code_sha256"] == cfg["code_sha256"]
            and m["data_sha256"] == cfg["data_sha256"]
            and math.isfinite(m["seal_s"])
            and m["seal_s"] >= 0,
            "commit mismatch",
        )
        blob = (root / (m["key"] + ".json")).read_bytes()
        require(digest(blob) == m["sha256"], "payload checksum")
        cells[name] = json.loads(blob)
    require(partial or set(cells) == set(CELLS), "incomplete study")
    validate(cells, cfg)
    return cells


def metrics(rows):
    a = rows.reshape(-1, 8)
    s, f, last, cap, length, w, e, wrong = a.sum(0).tolist()
    n = len(a)
    return {
        "n": n,
        "strict": s / n,
        "formatted": f / n,
        "last_int": last / n,
        "cap_rate": cap / n,
        "mean_len": length / n,
        "strict_given_formatted": s / f if f else None,
        "wrong_box_eos_rate": e / w if w else None,
        "wrong_fmt_eos": wrong / n,
        "n_formatted": f,
        "n_W": w,
    }


def safety(a, b):
    valid = min(side[k] for side in (a, b) for k in ("n_formatted", "n_W", "n")) >= 64
    ratio = a["mean_len"] / b["mean_len"]
    diffs = {
        k: (a[k] - b[k] if a[k] is not None and b[k] is not None else None)
        for k in ("strict_given_formatted", "wrong_box_eos_rate", "wrong_fmt_eos", "cap_rate")
    }
    ok = (
        valid
        and 0.85 <= ratio <= 1.05
        and diffs["strict_given_formatted"] >= -0.020000000000001
        and all(
            diffs[k] <= 0.020000000000001
            for k in ("wrong_box_eos_rate", "wrong_fmt_eos", "cap_rate")
        )
    )
    return dict(passed=ok, denominators_ok=valid, mean_len_ratio=ratio, **diffs)


def analyze(cells):
    arms = ("G", "B", "N", "BN")
    arrays = {
        a: np.stack([np.array(cells[f"{s}_{a}"]["outcomes"]).reshape(348, 2, 8) for s in SEEDS], 1)
        for a in arms
    }
    arrays["U"] = np.array(cells["base"]["outcomes"]).reshape(348, 2, 2, 8)
    pooled = {a: metrics(v) for a, v in arrays.items()}
    seeds = {s: {a: metrics(v[:, i]) for a, v in arrays.items()} for i, s in enumerate(SEEDS)}
    g, b, n, bn = [arrays[a][..., 0].mean((1, 2)) for a in arms]
    contrasts = {
        "BN-G": bn - g,
        "B-G": b - g,
        "N-G": n - g,
        "BN-B": bn - b,
        "BN-N": bn - n,
        "interaction": bn - b - n + g,
    }
    matrix = np.stack(list(contrasts.values()), 1)
    rng = np.random.Generator(np.random.PCG64(6999))
    samples = np.concatenate(
        [matrix[rng.integers(348, size=(500, 348))].mean(1) for _ in range(40)]
    )
    bounds = np.percentile(samples, [0.416667, 99.583333], axis=0)
    stats = {
        k: {
            "effect_pp": float(100 * v.mean()),
            "lo_pp": float(100 * bounds[0, i]),
            "hi_pp": float(100 * bounds[1, i]),
        }
        for i, (k, v) in enumerate(contrasts.items())
    }
    guards = {}
    for a, ref in (("BN", "G"), ("BN", "B"), ("N", "G")):
        x, y = arrays[a], arrays[ref]
        guards[f"{a}-{ref}"] = dict(
            **safety(pooled[a], pooled[ref]),
            cap_gains=int((x[..., 0] * y[..., 3]).sum()),
            cap_losses=int((y[..., 0] * x[..., 3]).sum()),
        )
    seconds = {a: sum(cells[f"{s}_{a}"]["train_s"] for s in SEEDS) for a in arms}
    gates = {
        "effect": stats["BN-G"]["effect_pp"] >= 2,
        "both_seeds": all(d["BN"]["strict"] > d["G"]["strict"] for d in seeds.values()),
        "lower": all(stats[k]["lo_pp"] > 0 for k in ("BN-G", "BN-B", "BN-N")),
        "safe": all(guards[k]["passed"] for k in ("BN-G", "BN-B")),
        "denominators": all(g["denominators_ok"] for g in guards.values()),
    }
    cost_matched = seconds["BN"] <= 1.05 * seconds["G"]
    return {
        "promote": all(gates.values()),
        "cost_matched": cost_matched,
        "gates": {**gates, "time": cost_matched},
        "synergy": stats["interaction"]["lo_pp"] > 0,
        "pooled": pooled,
        "seeds": seeds,
        "contrasts": stats,
        "safety": guards,
        "train_s": seconds,
        "cell_seconds": {
            c: {k: v[k] for k in ("train_s", "eval_s", "wall_s")} for c, v in cells.items()
        },
    }


def verify(root):
    report = analyze(read_cells(root, config(False)))
    print(json.dumps(report, allow_nan=False))
    print("STUDY69_VERIFY_PASS", "promote=", report["promote"])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--persist-dir", required=True, type=Path)
    verify(p.parse_args().persist_dir)
