"""Authenticate the full receipt set and analyze paired outcomes."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

HASH = re.compile(r"[0-9a-f]{64}")
ID = re.compile(
    r"math-(?:algebra|counting_and_probability|geometry|intermediate_algebra|number_theory|prealgebra|precalculus)-[0-9]+"
)
SEEDS = (6411, 6412)
FROZEN_LAYERS = 16
MAX_NEW_TOKENS = 448


def require(check):
    if not check:
        raise ValueError("invalid or incomplete Study 64 receipt")


def manifest_ok(m):
    require(
        set(m)
        == {
            "pairs",
            "pilot_ids",
            "sealed_ids",
            "template_sha256",
            "task_sha256",
            "eligible_pairs",
            "remaining",
            "joins",
            "eligible_bodies",
            "chat_template_sha256",
            "assistant_prefix_sha256",
            "suffix_sha256",
        }
    )
    require(
        HASH.fullmatch(m["template_sha256"])
        and m["task_sha256"]
        == "9a8e0fb42e8d21a7b7a2f6614618d4f822aebc469c0e3b5931d83f2aacf70eb6"
    )
    canonical = json.dumps(m, sort_keys=True, separators=(",", ":")).encode()
    require(
        hashlib.sha256(canonical).hexdigest()
        == "801428c60bdd9030eb4aae21c1d08d642dc8b9d83c1bf98fd86f32daaf82045f"
    )
    ids = [x for pair in m["pairs"] for x in pair] + m["pilot_ids"] + m["sealed_ids"]
    require(len(m["pairs"]) == 48 and all(len(p) == 2 for p in m["pairs"]))
    require(len(m["pilot_ids"]) == 64 and len(m["sealed_ids"]) == 384)
    require(len(set(ids)) == 544 and all(ID.fullmatch(x) for x in ids))


def check_eval(ev, ids, k):
    require(
        set(ev) == {"ids", "hits", "last_hits", "formatted", "lengths", "capped"}
        and ev["ids"] == ids
    )
    for field in set(ev) - {"ids"}:
        x = np.asarray(ev[field])
        require(x.shape == (len(ids), k) and x.dtype.kind in "iu")
        require(
            np.all((x >= 1) & (x <= MAX_NEW_TOKENS))
            if field == "lengths"
            else np.all((x == 0) | (x == 1))
        )
    require(np.all(np.array(ev["hits"]) <= np.array(ev["formatted"])))
    require(np.all(np.array(ev["hits"]) <= np.array(ev["last_hits"])))
    require(np.all(np.array(ev["formatted"]) + np.array(ev["capped"]) <= 1))
    require(
        np.all((np.array(ev["capped"]) == 0) | (np.array(ev["lengths"]) == MAX_NEW_TOKENS))
    )


def analysis(evals):
    keys = {f"{a}{s}" for s in SEEDS for a in "SGDP"}
    require(set(evals) == keys | {"U"})

    def mean(arm, field="hits"):
        return np.stack(
            [
                np.asarray(evals["U" if arm == "U" else f"{arm}{s}"][field]).mean(1)
                for s in SEEDS
            ]
        )

    ds = np.stack([mean("S") - mean(a) for a in "GDPU"]) * 100
    pooled = ds.mean(1)
    require(pooled.shape == (4, 384))
    rng = np.random.Generator(np.random.PCG64(6499))
    samples = np.concatenate(
        [pooled[:, rng.integers(384, size=(250, 384))].mean(2) for _ in range(80)],
        axis=1,
    )
    bounds = np.percentile(samples, [0.625, 99.375], axis=1, method="linear")
    means = pooled.mean(1)
    stats = {
        key: {"mean": float(v), "lo": float(l), "hi": float(h)}
        for key, v, l, h in zip(("S-G", "S-D", "S-P", "S-U"), means, *bounds)
    }
    promote = bool(
        np.all(means[:4] >= 3)
        and np.all(bounds[0, :4] > 0)
        and np.all(ds[:4].mean(2) > 0)
        and mean("S", "lengths").mean() <= 1.10 * mean("G", "lengths").mean()
        and mean("S", "capped").mean() - mean("G", "capped").mean() <= 0.01 + 1e-14
        and mean("S", "last_hits").mean() > mean("G", "last_hits").mean()
    )
    for idx, arm in enumerate("GDPU"):
        contrast = stats["S-" + arm]
        contrast["seed_pp"] = ds[idx].mean(1).tolist()

        # Compare matched seed/draw solves. U is shared across seeds.
        def outcomes(a):
            return np.array(
                [evals["U" if a == "U" else f"{a}{seed}"]["hits"] for seed in SEEDS]
            )

        paired = outcomes("S") - outcomes(arm)
        contrast.update(
            gained=int((paired > 0).sum()),
            lost=int((paired < 0).sum()),
            ids_improved=int((pooled[idx] > 0).sum()),
            ids_worse=int((pooled[idx] < 0).sum()),
        )
    return stats, promote


def verify(out):
    from study_s64 import pilot_pass

    expected = {"manifest.json", "pilot.json", "run_summary.json"}
    sums = {}
    for line in (out / "SHA256SUMS.txt").read_text().splitlines():
        h, name = line.split("  ")
        require(
            name in expected | {"results.json", "pilot_passed.flag"}
            and name not in sums
            and HASH.fullmatch(h)
        )
        sums[name] = h
    require({p.name for p in out.iterdir()} == set(sums) | {"SHA256SUMS.txt"})
    for name, h in sums.items():
        require(hashlib.sha256((out / name).read_bytes()).hexdigest() == h)
    require(expected <= set(sums))

    def unique(pairs):
        require(len(dict(pairs)) == len(pairs))
        return dict(pairs)

    def read(name):
        return json.loads(
            (out / (name + ".json")).read_bytes(), object_pairs_hook=unique
        )

    m = read("manifest")
    manifest_ok(m)
    pilot = read("pilot")
    check_eval(pilot, m["pilot_ids"], 8)
    summary = read("run_summary")
    if summary == {"status": "pilot_vetoed", "updates": 0, "evaluations": 0}:
        require(not pilot_pass(pilot) and set(sums) == expected)
        return {"status": "pilot_vetoed"}
    require(
        set(sums) == expected | {"results.json", "pilot_passed.flag"}
        and pilot_pass(pilot)
    )
    require(
        (out / "pilot_passed.flag").read_text()
        == json.dumps({"passed": True}, indent=2) + "\n"
    )
    require(
        set(summary) == {"updates", "evaluations", "status", "peak_bytes"}
        and summary["status"] in ("complete", "inconclusive")
    )
    require(
        summary["updates"] == 192
        and summary["evaluations"] == (9 if summary["status"] == "complete" else 0)
        and 0 <= summary["peak_bytes"] <= 74 * 2**30
    )
    results = read("results")
    require(set(results) == {"runs", "evals"})
    runs, evals = results["runs"], results["evals"]
    valid = valid_runs(runs)
    if summary["status"] == "inconclusive":
        require(not valid and evals == {})
        return {"status": "inconclusive", "promote": False}
    require(set(evals) == set(runs) | {"U"})
    for ev in evals.values():
        check_eval(ev, m["sealed_ids"], 2)
    stats, promote = analysis(evals)
    return {
        "status": "complete" if valid else "inconclusive",
        "promote": bool(valid and promote),
        "contrasts": stats,
        "format_counts": {k: int(np.sum(ev["formatted"])) for k, ev in evals.items()},
        "eos_counts": {
            k: int(np.size(ev["capped"]) - np.sum(ev["capped"]))
            for k, ev in evals.items()
        },
        "strict_counts": {k: int(np.sum(ev["hits"])) for k, ev in evals.items()},
        "last_integer_counts": {
            k: int(np.sum(ev["last_hits"])) for k, ev in evals.items()
        },
        "mean_lengths": {k: float(np.mean(ev["lengths"])) for k, ev in evals.items()},
        "capped_counts": {k: int(np.sum(ev["capped"])) for k, ev in evals.items()},
    }


def valid_runs(runs):
    require(set(runs) == {f"{a}{s}" for s in SEEDS for a in "SGDP"})
    frozen_names = {
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
    } | {
        f"model.layers.{i}.{n}.weight"
        for i in range(FROZEN_LAYERS)
        for n in (
            "self_attn.q_norm",
            "self_attn.k_norm",
            "mlp.gate",
            "input_layernorm",
            "post_attention_layernorm",
        )
    }
    valid = True
    for seed in SEEDS:
        first = set()
        for arm in "SGDP":
            rec = runs[f"{arm}{seed}"]
            require(
                set(rec) == {"before", "after", "steps"}
                and rec["before"] == rec["after"] == runs["S6411"]["before"]
            )
            require(
                set(rec["before"]) == frozen_names
                and all(HASH.fullmatch(h) for h in rec["before"].values())
            )
            steps = rec["steps"]
            require(len(steps) == 24)
            for i, r in enumerate(steps):
                fields = {
                    "mixed",
                    "sd_sum",
                    "sd_count",
                    "gap_sum",
                    "gap_count",
                    "formatted",
                    "last_hits",
                    "hits",
                    "tokens",
                    "capped",
                }
                require(set(r) == (fields | {"first_sha256"} if i == 0 else fields))
                require(
                    all(
                        isinstance(r[k], (int, float))
                        and math.isfinite(r[k])
                        and r[k] >= 0
                        for k in fields
                    )
                )
                require(
                    r["mixed"] <= 8
                    and 64 <= r["tokens"] <= 64 * MAX_NEW_TOKENS
                    and max(r[k] for k in ("formatted", "hits", "last_hits", "capped"))
                    <= 64
                )
                require(all(type(r[k]) is int for k in fields - {"sd_sum", "gap_sum"}))
                require(
                    r["hits"] <= min(r["formatted"], r["last_hits"])
                    and r["formatted"] + r["capped"] <= 64
                    and r["tokens"] >= 64 + (MAX_NEW_TOKENS - 1) * r["capped"]
                )
                valid &= r["sd_count"] == (
                    8 * r["mixed"] if arm == "S" and i < 12 else 0
                )
                if arm == "S" and i == 0:
                    valid &= (
                        r["sd_count"]
                        <= r["gap_count"]
                        <= min(MAX_NEW_TOKENS * r["sd_count"], r["tokens"])
                    )
                else:
                    require(r["gap_count"] == r["gap_sum"] == 0)
            first.add(steps[0]["first_sha256"])
            require(HASH.fullmatch(steps[0]["first_sha256"]))
            valid &= sum(r["mixed"] for r in steps) >= 48
            if arm == "S":
                count = sum(r["sd_count"] for r in steps[:12])
                valid &= (
                    count > 0 and sum(r["sd_sum"] for r in steps[:12]) >= 0.02 * count
                )
                valid &= (
                    steps[0]["gap_count"] > 0
                    and steps[0]["gap_sum"] >= 0.02 * steps[0]["gap_count"]
                )
        valid &= len(first) == 1
    return bool(valid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "out")
    result = verify(parser.parse_args().out)
    label = (
        "STUDY64_VERIFY_PASS"
        if result["status"] != "inconclusive"
        else "STUDY64_INCONCLUSIVE"
    )
    print(label, json.dumps(result, sort_keys=True))
    raise SystemExit(int(result["status"] == "inconclusive"))
