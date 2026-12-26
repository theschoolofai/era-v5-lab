"""Standalone CPU verification with no model, network or private bundle dependency."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

import data_s72 as data
from data_s72 import digest, encode, require, sha

SOURCES = (
    "data_s72",
    "muon_s72",
    "study_s72",
    "verify_s72",
    "veto_s72_cpu",
    "test_s72",
)
SEEDS = (7211, 7212)
ARMS = ("B0", "P", "E", "J", "D", "Q")
ORDERS = (ARMS, ARMS[::-1])
CELLS = ["base"] + [f"{s}_{arm}" for s, order in zip(SEEDS, ORDERS) for arm in order]
FIELDS = ("L_math", "L_code", "K_openbookqa_free", "K_winogrande_free")
CLAMPED = ("K_openbookqa_clamped", "K_winogrande_clamped")
DRAWS = 20000
BOOT_SEED = 7299


def config(tiny, synthetic=False):
    fixture = data.synthetic() if tiny or synthetic else None
    return {
        "tiny": tiny,
        "synthetic": synthetic,
        "model": "synthetic" if fixture else data.MODEL_REV,
        "steps": 2 if tiny else 64,
        "seeds": SEEDS,
        "train_order": None
        if fixture
        else {
            "7211": "3b1e2b9bbaff378e24bd56d5c3e0657ed8619cc3fb47359f8e60a04be3430204",
            "7212": "ad3378af4bd3b9d9a394affcc173ab6e79faf729c1a3357cc22aeae74869a42c",
        },
        "cells": CELLS,
        "lr": 1e-4,
        "wd": 0.1,
        "beta": 0.95,
        "ns": 5,
        "microbatch": 2,
        "groups_sha256": sha(data.groups(fixture)) if fixture else data.GROUP_SHA256,
        "ids": data.hashes(fixture)
        if fixture
        else [data.TRAIN_IDS_SHA256, data.EVAL_IDS_SHA256, data.RET_IDS_SHA256],
        "data_sha256": sha(fixture) if fixture else data.BUNDLE_META_SHA256,
        "code_sha256": sha(
            {n: digest((data.HERE / (n + ".py")).read_bytes()) for n in SOURCES}
        ),
    }


def hexadecimal(s, n=64):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{" + str(n) + "}", s)


def validate(cells, cfg):
    require(list(cells) == CELLS[: len(cells)], "cell order")
    if not cells:
        return
    base = cells["base"]
    tiny = cfg["tiny"]
    require(
        base["split_hashes"] == cfg["ids"]
        and sha(base["groups"]) == cfg["groups_sha256"],
        "split/group mismatch",
    )
    frozen = base["frozen"][0]
    probe = base["probe"]
    require(
        hexadecimal(frozen)
        and probe["frozen"] == frozen
        and probe["sr"]
        and probe["grouped"]
        and probe["covered"] == (32 if tiny else 3136),
        "startup",
    )
    require(
        tiny or 0 < probe["peak_bytes"] < probe["limit_bytes"] <= 42.17 * 2**30,
        "memory",
    )
    depth = 2 if tiny else 16
    half = depth // 2
    for cell, x in cells.items():
        require(
            x["cell"] == cell and x["frozen"] == [frozen, frozen],
            "identity or frozen drift",
        )
        require(
            0 < x["eval_s"] <= x["wall_s"]
            and x["wall_s"] >= x["train_s"] + x["eval_s"]
            and np.isfinite(x["wall_s"]),
            "timing",
        )
        require(tiny or 0 < x["peak_bytes"] < probe["limit_bytes"], "peak")
        for key, n in [
            *((k, 128) for k in FIELDS + CLAMPED),
            *(
                (k + mode, 256)
                for mode in ("free", "clamped")
                for k in ("general_nll_", "late_churn_")
            ),
            ("overlap_free", depth),
            ("overlap_clamped", depth),
        ]:
            v = np.asarray(x[key])
            require(
                v.shape == (n,)
                and np.isfinite(v).all()
                and v.min() >= (-1e-5 if key.startswith("K_") else 0),
                "invalid " + key,
            )
            if key.startswith(("overlap_", "late_churn_")):
                require(v.max() <= 1, "overlap")
        require(x["overlap_clamped"][:half] == [1.0] * half, "early clamp")
        for mode in ("free", "clamped"):
            require(
                abs(
                    np.mean(x["late_churn_" + mode])
                    + np.mean(x["overlap_" + mode][half:])
                    - 1
                )
                < 1e-12,
                "late churn",
            )
        if cell == "base":
            require(
                not x["trace"]
                and not x["train_s"]
                and all(abs(a) <= 1e-6 for k in FIELDS[2:] + CLAMPED for a in x[k])
                and min(x["overlap_free"] + x["overlap_clamped"]) == 1
                and x["order_sha256"] == sha([]),
                "base",
            )
            continue
        s, _arm = cell.split("_")
        require(x["train_s"] > 0 and len(x["trace"]) == cfg["steps"], "step count")
        require(
            hexadecimal(x["order_sha256"])
            and x["order_sha256"]
            == cells[s + "_" + ORDERS[SEEDS.index(int(s))][0]]["order_sha256"],
            "unpaired order",
        )
        if cfg["train_order"]:
            require(x["order_sha256"] == cfg["train_order"][s], "training permutation")
        totals = {"attention": 0.0, "routed": 0.0}
        for t in x["trace"]:
            require(
                np.isfinite(list(t.values())).all()
                and min(t["attention"], t["routed"], t["realized"], t["norm"]) > 0
                and 0 <= t["clip"] <= 1
                and 0 <= t["clipped_mass"] <= 1
                and t["cv"] >= 0
                and np.isfinite(t["weighted_excess"]),
                "trace",
            )
            require(
                abs((t["attention"] + t["routed"]) ** 0.5 / t["norm"] - 1) < 1e-6,
                "energy",
            )
            for key, value in totals.items():
                totals[key] = value + t[key]
                require(t[key + "_total"] == totals[key], "cumulative energy")


def read_cells(root, cfg, partial=False):
    files = {p.name for p in root.glob("COMMITTED_*.json")}
    require(
        files == {f"COMMITTED_{k}.json" for k in CELLS[: len(files)]}
        and (partial or len(files) == len(CELLS)),
        "manifest set",
    )
    results = {}
    for cell in CELLS[: len(files)]:
        raw = (root / f"COMMITTED_{cell}.json").read_bytes()
        m = json.loads(raw)
        require(encode(m) == raw and m.pop("checksum") == sha(m), "manifest checksum")
        require(
            m["cell"] == cell
            and hexadecimal(m["key"], 32)
            and m["config_sha256"] == sha(cfg)
            and all(m[k] == cfg[k] for k in ("code_sha256", "data_sha256")),
            "manifest identity",
        )
        raw = (root / (m["key"] + ".json")).read_bytes()
        require(
            len(raw) < 120000 and digest(raw) == m["sha256"], "payload size or checksum"
        )
        results[cell] = json.loads(raw)
        require(encode(results[cell]) == raw, "noncanonical payload")
    validate(results, cfg)
    return results


def bootstrap(groups, values, rng):
    # Sample clusters with replacement. Weight each sampled cluster by its row count.
    _, inv = np.unique(groups, return_inverse=True)
    counts = np.bincount(inv)
    sums = np.zeros((len(counts), values.shape[1]))
    np.add.at(sums, inv, values)
    draws = rng.integers(len(counts), size=(DRAWS, len(counts)))
    weights = np.zeros(draws.shape, dtype=np.float64)
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    return (weights @ sums) / (weights @ counts)[:, None]


def analyze(cells, tiny=False, synthetic=False):
    """Keep both fixed seeds together in every paired group resample."""
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))

    def array(arm, keys):
        return np.array(
            [[cells[f"{s}_{arm}"][key] for key in keys] for s in SEEDS], dtype=float
        )

    scores = {arm: array(arm, FIELDS) for arm in ARMS}
    # First two columns are E-reference on all four sources. On retention
    # sources also resample the J-E churn, free KL and mediation contrasts.
    diff = np.stack([scores["E"] - scores[a] for a in ("B0", "P")], axis=-1)
    free = (scores["J"] - scores["E"])[:, 2:]
    fixed = array("J", CLAMPED) - array("E", CLAMPED)
    churn = (array("J", ["late_churn_free"]) - array("E", ["late_churn_free"])).reshape(
        free.shape
    )
    causal = np.stack([churn, free, free - fixed], axis=-1)
    samples = []
    for i, groups in enumerate(cells["base"]["groups"]):
        rows = diff[:, i]
        if i >= 2:
            rows = np.concatenate((rows, causal[:, i - 2]), axis=-1)
        samples.append(bootstrap(groups, rows.mean(0), rng))
    draws_l = (samples[0] + samples[1]) / 2
    draws_k = (samples[2] + samples[3]) / 2
    upper = np.quantile([draws_l, draws_k[:, :2]], 1 - 0.05 / 4, axis=1)
    lower = np.quantile(draws_k[:, 2:], 0.05 / 3, axis=0)
    d_l = diff[:, :2].mean((0, 1, 2))
    d_k = diff[:, 2:].mean((0, 1, 2))
    wins = bool(
        (diff[:, :2].mean(2) < 0).all() and (diff[:, 2:].mean((1, 2)) < 0).all()
    )
    pooled = {arm: v.reshape(2, 2, -1).mean((0, 2)) for arm, v in scores.items()}
    dominated = [
        a
        for a in ("J", "D", "Q")
        if (pooled[a] <= pooled["E"]).all() and (pooled[a] < pooled["E"]).any()
    ]
    ratio = float(
        np.median(
            [cells[f"{s}_E"]["train_s"] / cells[f"{s}_B0"]["train_s"] for s in SEEDS]
        )
    )
    passes = bool(
        wins
        and (upper < 0).all()
        and (d_l <= [-0.010, -0.001]).all()
        and (d_k <= -0.001).all()
        and ratio <= 1.05
        and not dominated
    )
    by_seed = causal.mean((1, 2))
    mechanism = bool((by_seed > 0).all() and (lower > 0).all())
    energy = {}
    for seed in SEEDS:

        def total(arm, seed=seed):
            return cells[f"{seed}_{arm}"]["trace"][-1]["attention_total"]

        for arm in ("J", "Q"):
            energy[f"{seed}_E/{arm}"] = abs(total("E") - total(arm)) / total(arm)
    eligible = not (tiny or synthetic)
    return {
        "tiny": tiny,
        "synthetic": synthetic,
        "bootstrap": DRAWS,
        "seed": BOOT_SEED,
        "pooled_L_K": {k: v.tolist() for k, v in pooled.items()},
        "contrasts": {
            "E-" + arm: {
                "dL": float(d_l[i]),
                "dK": float(d_k[i]),
                "upper_L": float(upper[0, i]),
                "upper_K": float(upper[1, i]),
            }
            for i, arm in enumerate(("B0", "P"))
        },
        "J-E": {
            k: {"seeds": by_seed[:, i].tolist(), "lower": float(lower[i])}
            for i, k in enumerate(("late_churn", "K_free", "K_free_minus_clamped"))
        },
        "both_seeds": wins,
        "dominated_by": dominated,
        "median_train_ratio": ratio,
        "equal_energy_ok": max(energy.values()) <= 0.01,
        "relative_energy_gap": energy,
        "promotion_gates": passes,
        "mechanism_gates": mechanism,
        "promote": eligible and passes,
        "mechanism_supported": eligible and mechanism,
    }


def verify(root):
    manifest = json.loads((root / "COMMITTED_base.json").read_bytes())
    tiny = manifest["config_sha256"] == sha(config(True))
    synthetic = manifest["config_sha256"] == sha(config(False, True))
    cfg = config(tiny, synthetic)
    cells = read_cells(root, cfg)
    result = analyze(cells, tiny, synthetic)
    result.update(
        config_sha256=sha(cfg),
        code_sha256=cfg["code_sha256"],
        data_sha256=cfg["data_sha256"],
        frozen=cells["base"]["frozen"][0],
        cells=len(cells),
        wall_s=sum(v["wall_s"] for v in cells.values()),
    )
    print(encode(result).decode())
    print(
        "STUDY72_VERIFY_PASS promote=",
        result["promote"],
        "mechanism=",
        result["mechanism_supported"],
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--persist-dir", type=Path, required=True)
    verify(parser.parse_args().persist_dir)
