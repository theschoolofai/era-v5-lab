"""Standalone CPU verification with no model, network or private bundle dependency."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

import data_s70 as data
from data_s70 import digest, encode, require, sha

SOURCES = (
    "data_s70",
    "muon_s70",
    "study_s70",
    "verify_s70",
    "veto_s70_cpu",
    "test_s70",
)
SEEDS = (7011, 7012)
ORDERS = (("B0", "P", "C", "O", "U", "F", "S"), ("S", "F", "U", "O", "P", "C", "B0"))
CELLS = ["base"] + [f"{s}_{arm}" for s, order in zip(SEEDS, ORDERS) for arm in order]
FIELDS = ("L_math", "L_code", "K_openbookqa", "K_winogrande")
CONTRASTS = {
    "P-B0": {"P": 1, "B0": -1},
    "P-C": {"P": 1, "C": -1},
    "I": {"P": 1, "U": -1, "O": -1, "B0": 1},
    "F-P": {"F": 1, "P": -1},
    "S-P": {"S": 1, "P": -1},
    "S-F": {"S": 1, "F": -1},
}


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
            "7011": "af2bc72219f46de5b1723479564a0d40f8df21fb38effbe2d78a869a942b2262",
            "7012": "87393b7e33b8a99043194c7d401f0984798ee056383031dfbecd100318702aee",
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
    require(
        np.isfinite([probe["attention_kl"], probe["routed_kl"]]).all(), "sensitivity"
    )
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
        require(tiny or x["peak_bytes"] > 0, "peak")
        for key, n in [
            *((k, 128) for k in FIELDS),
            ("general_nll", 256),
            ("overlap", 2 if tiny else 16),
        ]:
            v = np.asarray(x[key])
            require(
                v.shape == (n,)
                and np.isfinite(v).all()
                and v.min() >= (-1e-5 if key.startswith("K_") else 0),
                "invalid " + key,
            )
            if key == "overlap":
                require(v.max() <= 1, "overlap")
        if cell == "base":
            require(
                not x["trace"]
                and not x["train_s"]
                and all(abs(a) <= 1e-6 for k in FIELDS[2:] for a in x[k])
                and min(x["overlap"]) == 1,
                "base",
            )
            continue
        s, arm = cell.split("_")
        require(x["train_s"] > 0 and len(x["trace"]) == cfg["steps"], "step count")
        require(
            hexadecimal(x["order_sha256"])
            and x["order_sha256"]
            == cells[s + "_" + ORDERS[SEEDS.index(int(s))][0]]["order_sha256"],
            "unpaired order",
        )
        if cfg["train_order"]:
            require(x["order_sha256"] == cfg["train_order"][s], "training permutation")
        for i, t in enumerate(x["trace"]):
            require(
                np.isfinite(list(t.values())).all()
                and min(
                    t["attention"],
                    t["routed"],
                    t["realized"],
                    t["raw"],
                    t["norm"],
                    t["g"],
                )
                > 0
                and 0 <= t["clip"] <= 1
                and 0 <= t["clipped_mass"] <= 1
                and t["cv"] >= 0
                and np.isfinite(t["weighted_excess"]),
                "trace",
            )
            require(
                abs((t["attention"] + t["routed"]) ** 0.5 / t["norm"] - 1) < 1e-6
                and abs(t["raw"] * t["g"] / t["norm"] - 1) < 1e-5,
                "energy",
            )
            if arm == "C":
                err = abs(t["norm"] / cells[s + "_P"]["trace"][i]["norm"] - 1)
                require(err < 1e-5 and abs(err - t["error"]) < 1e-12, "C norm")
            else:
                require(t["g"] == 1 and t["error"] == 0, "unexpected gain")


def read_cells(root, cfg, partial=False):
    files = {p.name for p in root.glob("COMMITTED_*.json")}
    require(
        files == {f"COMMITTED_{k}.json" for k in CELLS[: len(files)]}
        and (partial or len(files) == 15),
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
    draws = rng.integers(len(counts), size=(20000, len(counts)))
    weights = np.zeros(draws.shape, dtype=np.float64)
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    return (weights @ sums) / (weights @ counts)[:, None]


def analyze(cells, tiny, synthetic=False):
    rng = np.random.Generator(np.random.PCG64(7099))
    by_seed = {}
    deltas = []
    for seed in SEEDS:
        arms = {
            a: np.array([cells[f"{seed}_{a}"][k] for k in FIELDS]) for a in ORDERS[0]
        }
        d = np.stack(
            [
                sum(arms[a] * coef for a, coef in contrast.items())
                for contrast in CONTRASTS.values()
            ],
            axis=-1,
        )
        deltas.append(d)
        by_seed[seed] = {
            name: dict(zip(FIELDS, arr.mean(1).tolist())) for name, arr in arms.items()
        }
    stacked = np.stack(deltas)
    pooled = stacked.mean(0)
    samples = np.stack(
        [bootstrap(g, v, rng) for g, v in zip(cells["base"]["groups"], pooled)]
    )
    report = {}
    for i, name in enumerate(CONTRASTS):
        metrics = {}
        for j, key in ((0, "L"), (2, "K")):
            value = {
                "delta": float(pooled[j : j + 2, :, i].mean()),
                "seeds": stacked[:, j : j + 2, :, i].mean((1, 2)).tolist(),
            }
            if name != "S-F":
                value["ci"] = np.percentile(
                    samples[j : j + 2, :, i].mean(0), [0.25, 99.75]
                ).tolist()
            metrics[key] = value
        report[name] = metrics

    def better(name, margin=0.0):
        return report[name]["L"]["ci"][1] < 0 and (
            report[name]["K"]["ci"][1] <= margin
            if margin
            else report[name]["K"]["ci"][1] < 0
        )

    ratio = float(
        np.median(
            [cells[f"{s}_P"]["train_s"] / cells[f"{s}_B0"]["train_s"] for s in SEEDS]
        )
    )
    effects = stacked[:, :, :, 0].mean(2)
    improves = bool((effects[:, :2] < 0).all() and (effects[:, 2:].mean(1) < 0).all())
    p = report["P-B0"]
    promote = (
        not tiny
        and not synthetic
        and improves
        and better("P-B0")
        and p["L"]["delta"] <= -0.010
        and p["K"]["delta"] <= -0.001
        and ratio <= 1.05
    )
    return {
        "tiny": tiny,
        "synthetic": synthetic,
        "by_seed": by_seed,
        "contrasts": report,
        "median_train_ratio": ratio,
        "both_seeds": improves,
        "promote": promote,
        "dominance": better("P-C"),
        "synergy": better("I"),
        "fan_out": better("F-P", 0.001),
        "full_rule": better("S-P", 0.001),
        "bootstrap": 20000,
        "seed": 7099,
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
    print("STUDY70_VERIFY_PASS promote=", result["promote"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--persist-dir", type=Path, required=True)
    verify(parser.parse_args().persist_dir)
