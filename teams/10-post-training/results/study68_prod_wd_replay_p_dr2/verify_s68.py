"""Independent replay of Study 68 counters, scaling, endpoint sums and decision."""

import itertools
import json
import math
import sys
from pathlib import Path

import data_s68 as data
import load_muon_s68 as mu
import numpy as np

POLICY = ("B0", "P0", "BR", "PR", "PT", "CR")
SEEDS = (6811, 6812, 6813, 6814)


def require(ok, what):
    if not ok:
        raise ValueError(what)


def read(path):
    obj = json.loads(path.read_bytes())
    json.dumps(obj, allow_nan=False)
    return obj


def close(x, y, what):
    require(np.shape(x) == np.shape(y) and np.allclose(x, y, rtol=0, atol=1e-12), what)


def counts(raw, p, s):
    a = np.asarray(raw)
    limit = np.array([p] * 7 + [s])
    require(
        a.shape == (8, 16)
        and a.dtype.kind == "i"
        and (a >= 0).all()
        and (a <= limit[:, None]).all()
        and (a.sum(1) == 2 * limit).all(),
        "masked counts",
    )
    return a


def exposure(t):
    p, s = t["prefix"], t["supervised"]
    require(type(p) == type(s) == int and 0 < s <= p <= 1020, "mask sizes")
    a = counts(t["live"], p, s)
    attn = np.full((8, 4), p)
    attn[-1, [0, 3]] = s
    return a, np.column_stack((attn, np.repeat(a, 3, axis=1))).ravel()


def check_rule6(report):
    require(
        report["names_sha256"] == data.digest(mu.NAMES)
        and len(set(mu.NAMES)) == 416
        and set(report["arms"]) == set(POLICY),
        "coverage fixture",
    )
    for arm, row in [("full", report["all_active"]), *report["arms"].items()]:
        _, exp = exposure(row)
        expected = sorted(n for n, e in zip(mu.NAMES, exp, strict=True) if e)
        path = row["on"]
        require(
            row["off"] == path
            and set(path)
            == {"grad_none", "grad_all_zero", "grad_nonzero", "frozen_grads"}
            and path["frozen_grads"] == []
            and path["grad_nonzero"] == expected,
            "coverage parity",
        )
        missing = path["grad_none"] + path["grad_all_zero"]
        require(
            path["grad_none"] == sorted(path["grad_none"])
            and path["grad_all_zero"] == sorted(path["grad_all_zero"])
            and sorted(missing) == sorted(set(mu.NAMES) - set(expected))
            and row["explanations"] == {n: "zero masked exposure" for n in missing},
            "unexplained coverage",
        )
        if arm == "full":
            require(len(expected) == 416, "all-active coverage")
        else:
            require(
                row == report["arms"]["B0" if arm in ("B0", "P0") else "BR"],
                "inconsistent coverage batch",
            )


def replay_metrics(totals):
    require(totals["K_tokens"] == totals["D_tokens"], "KL support")
    result = {}
    for key in ("code", "math", "D", "K"):
        n = totals[key + "_tokens"]
        require(type(n) is int and n > 0, "token denominator")
        result[key] = totals[key] / n
        require(math.isfinite(result[key]) and result[key] >= 0, "endpoint value")
    result["L"] = (result["code"] + result["math"]) * 0.5
    return result


def check_analysis(evals, fits, reported):
    """Replay the entire decision from raw sums and measured paired times."""
    keys = {f"{s}_{a}" for s in SEEDS for a in POLICY}
    require(set(evals) == keys | {"base"} and set(fits) == keys, "analysis inventory")
    raw = {k: replay_metrics(ev["totals"]) for k, ev in evals.items()}
    require(all(raw[k] == ev["metrics"] for k, ev in evals.items()), "endpoints")
    require(reported["by_seed"] == raw, "per-seed endpoints")
    metrics = tuple(raw["base"])
    samples = np.array(list(itertools.product(range(4), repeat=4)))
    require(reported["resamples"] == len(samples) == 256, "resamples")
    means = {a: {} for a in POLICY}
    paired = {}
    for metric in metrics:
        values = {a: np.array([raw[f"{s}_{a}"][metric] for s in SEEDS]) for a in POLICY}
        for a, v in values.items():
            means[a][metric] = float(v.mean())
        diffs = {
            f"{a}-{b}": values[a] - values[b]
            for a, b in itertools.permutations(POLICY, 2)
        }
        diffs["(PR-BR)-(P0-B0)"] = diffs["PR-BR"] - diffs["P0-B0"]
        require(set(reported["contrasts"]) == set(diffs), "contrast inventory")
        for pair, d in diffs.items():
            row = reported["contrasts"][pair]
            require(set(row) == set(metrics), "metric inventory")
            entry = row[metric]
            require(
                entry["by_seed"] == dict(zip(map(str, SEEDS), d.tolist())),
                "seed deltas",
            )
            close(entry["draws"], d[samples].mean(1), "paired draws")
            ordered = np.sort(d[samples].mean(1))

            def percentile(q, ordered=ordered):
                j = 255 * q
                i = int(j)
                return float(ordered[i] + (j - i) * (ordered[i + 1] - ordered[i]))

            avg, lo, hi = float(d.mean()), percentile(0.025), percentile(0.975)
            close([entry["mean"], entry["lo"], entry["hi"]], [avg, lo, hi], "bootstrap")
            paired[pair, metric] = (float(d.max()), avg, hi)
    require(reported["means"] == means, "arm means")
    ratios = [
        fits[f"{s}_PR"]["fit_seconds"] / fits[f"{s}_BR"]["fit_seconds"] for s in SEEDS
    ]
    median = sum(sorted(ratios)[1:3]) / 2
    require(
        reported["paired_time_ratios"] == ratios
        and reported["median_time_ratio"] == median,
        "timing",
    )
    gates = {"complete": True, "audits": True, "time": median <= 1.1}
    for pair in ("PR-BR", "PR-CR"):
        l, k = paired[pair, "L"], paired[pair, "K"]
        gates[pair] = (
            max(l[0], l[2], k[0], k[2]) < 0
            and l[1] <= -0.01
            and k[1] <= -0.001
            and max(paired[pair, "code"][1], paired[pair, "math"][1]) < 0
            and paired[pair, "D"][1] <= 0.01
        )
    for pair in ("P0-B0", "PR-P0"):
        gates[pair] = max(paired[pair, "L"][1], paired[pair, "K"][1]) < 0
    gates["PR-PT"] = max(paired["PR-PT", "L"][1], paired["PR-PT", "K"][1]) <= 0
    synergy = max(paired["(PR-BR)-(P0-B0)", m][2] for m in ("L", "K")) < 0
    require(
        reported["gates"] == gates
        and reported["promote"] is all(gates.values())
        and reported["synergy"] is synergy
        and reported["scope"] == "opt-in DR3 screening only",
        "decision",
    )


def check_manifest(manifest):
    rows = manifest["rows"]
    require(
        manifest["generation"] == data.GENERATION
        and manifest["chat_marker_hits"] == 0
        and manifest["sha256"] == data.digest(rows)
        and len(rows) == 980,
        "generator seal",
    )
    forbidden = set(data.MARKERS)
    require(
        all(
            len(row) == 256
            and row[0] == 130725
            and not forbidden.intersection(row)
            and all(type(i) == int and 0 <= i < 131072 for i in row)
            for row in rows
        ),
        "draw integrity",
    )
    require(set(manifest["shards"]) == set(map(str, SEEDS)), "shards")
    for index, seed in enumerate(SEEDS):
        shard = manifest["shards"][str(seed)]
        start = 245 * index
        records = shard["chat"]
        require(
            shard["offset"] == start
            and shard["sha256"] == data.digest(rows[start : start + 245])
            and len(records) == 128
            and data.digest(records) == data.EXPECTED_SCHEDULES[str(seed)],
            "shard seal",
        )
        c = np.array([r["code"] + r["math"] for r in records])
        goal = round(157 * int(c.sum()) / 843)
        cum = np.rint(goal * c[:97].cumsum() / c[:97].sum()).astype(int)
        q = np.diff(cum, prepend=0).tolist() + [0] * 31
        require(q == shard["quotas"] and sum(q) == goal, "quota")
        close(
            [shard["share"], shard["mean_share"]],
            [goal / (goal + c.sum()), np.mean(q / (c + q))],
            "exposure",
        )
        cursor = start
        prefixes = []
        for needed in q:
            parts = []
            while needed:
                require(cursor < start + 245, "capacity")
                seq = rows[cursor]
                n = min(needed, next((j for j in range(1, 256) if seq[j] == 36), 255))
                parts.append([cursor, seq[: n + 1], [0] + [1] * n])
                cursor += 1
                needed -= n
            prefixes.append(data.digest(parts))
        require(
            shard["prefixes"] == prefixes and shard["rows_used"] == cursor - start,
            "prefix seal",
        )


def check_steps(fit, shard, targets):
    arm = fit["arm"]
    require(
        arm in POLICY and fit["completed_steps"] == len(fit["telemetry"]) == 128,
        "fit length",
    )
    require(arm != "CR" or (targets is not None and len(targets) == 128), "missing PR")
    ema = np.zeros((8, 16))
    ns = 0
    for i, t in enumerate(fit["telemetry"]):
        record = shard["chat"][i]
        c, r, p = record["code"] + record["math"], shard["quotas"][i], record["prefix"]
        require(
            t["step"] == i + 1
            and t["chat_record"] == record
            and (t["C"], t["R"], t["prefix"]) == (c, r, p)
            and t["replay_sha256"] == shard["prefixes"][i]
            and 0 < c <= p <= 1020,
            "paired exposure",
        )
        pre = counts(t["chat_prefix"], p, p)
        labels = counts(t["chat_labels"], c, c)
        require((labels <= pre).all(), "prefix containment")
        chat = pre.copy()
        chat[-1] = labels[-1]
        rep = counts(t["replay"], r, r)
        require(
            t["replay_only"] == ((chat == 0) & (rep > 0)).sum(1).tolist(), "replay-only"
        )
        on = arm not in ("B0", "P0")
        loss = (t["chat_ce"] + on * t["replay_ce"]) / (c + r)
        require(
            min(t["chat_ce"], t["replay_ce"]) >= 0
            and (r or t["replay_ce"] == 0)
            and math.isclose(t["loss"], loss, rel_tol=2e-7)
            and t["seconds"] > 0,
            "loss",
        )
        a = np.ones((8, 16))
        if arm not in ("B0", "BR"):
            if i:
                w = np.sqrt(np.clip(ema / ema.mean(1, keepdims=True), 0.25, 4))
                for j in range(8):
                    idx = chat[j] > 0
                    a[j, idx] = w[j, idx] / w[j, idx].mean()
            ema = 0.9 * ema + 0.1 * (chat + rep if arm == "PT" else chat)
        close(t["a"], a, "lagged normalization")
        active = np.unpackbits(
            np.frombuffer(bytes.fromhex(t["active_bits"]), dtype=np.uint8)
        )
        load = chat + rep if on else chat
        eligible = np.column_stack(
            (np.ones((8, 4)), np.repeat(load, 3, axis=1))
        ).ravel()
        require(
            active.size == 416 and active.any() and not active[eligible == 0].any(),
            "active mask",
        )
        ns += int(active.sum())
        require(
            t["ns_calls"] == ns
            and t["rng_draws"] == (i + 1) * int(mu.NUMEL.sum())
            and t["decay"] == 0.9999,
            "idle writes",
        )
        norm = t["raw_norm"]
        require(norm > 0 and t["proposed"] > 0 and t["realized"] >= 0, "norm")
        target = targets[i] if arm == "CR" else norm
        require(
            target > 0
            and t["g"] == target / norm
            and abs(t["proposed"] / target - 1) <= 1e-5,
            "step match",
        )
    require(
        sum(t["seconds"] for t in fit["telemetry"]) <= fit["fit_seconds"], "fit timing"
    )


def verify_out_dir(out):
    out = Path(out)
    order = []
    for seed in SEEDS:
        arms = np.random.Generator(np.random.PCG64(seed)).permutation(POLICY).tolist()
        if arms.index("CR") < arms.index("PR"):
            arms = [{"PR": "CR", "CR": "PR"}.get(arm, arm) for arm in arms]
        order.extend(f"{seed}_{arm}" for arm in arms)
    files = {"run_summary.json", "eval_base.json", "replay_manifest.json"} | {
        f"{kind}_{k}.json" for kind in ("eval", "fit") for k in order
    }
    require(
        {p.name for p in out.iterdir()} == files | {"SHA256SUMS.txt"}, "file inventory"
    )
    require(
        (out / "SHA256SUMS.txt").read_text()
        == "".join(f"{data.sha256_file(out / f)}  {f}\n" for f in sorted(files)),
        "SHA256SUMS mismatch",
    )
    rs = read(out / "run_summary.json")
    hashes = {
        f: data.sha256_file(Path(__file__).with_name(f))
        for f in ("data_s68.py", "load_muon_s68.py", "study_s68.py", "verify_s68.py")
    }
    require(rs["code_sha256"] == hashes, "code_sha256 mismatch")
    require(
        rs["study"] == 68
        and rs["status"] == "complete"
        and rs["sr_parity"] is True
        and rs["wall_seconds"] > 0
        and rs["fit_order"] == order
        and rs["n_fits"] == 24
        and rs["n_evals"] == 25
        and rs["n_trainable_matrices"] == 416,
        "run inventory",
    )
    require(
        rs["inputs"] == data.EXPECTED_INPUTS
        and rs["manifest_sha256"] == data.EXPECTED_MANIFEST
        and rs["schedule_sha256"] == data.EXPECTED_SCHEDULES
        and rs["frozen_sha256"] == mu.FROZEN
        and rs["ckpt_sha256"] == data.EXPECTED_CKPT_SHA256,
        "sealed inputs",
    )
    check_rule6(rs["rule6_grad_coverage"])
    path = out / "replay_manifest.json"
    require(rs["replay_manifest_sha256"] == data.sha256_file(path), "replay digest")
    manifest = read(path)
    check_manifest(manifest)
    evals, fits, targets = {}, {}, {}
    for k in ["base"] + order:
        ev = evals[k] = read(out / f"eval_{k}.json")
        require(
            ev["key"] == k
            and ev["step"] == (0 if k == "base" else 128)
            and ev["passages"] == 256
            and ev["eval_seconds"] > 0
            and {n: v for n, v in ev["totals"].items() if n.endswith("_tokens")}
            == data.SUPPORT
            and ev["metrics"] == replay_metrics(ev["totals"]),
            "endpoint support",
        )
        counts(ev["indic_counts"], 62123, 62123)
        if k == "base":
            require(ev["metrics"]["K"] == 0, "base KL")
            continue
        sd, arm = k.split("_")
        fit = read(out / f"fit_{k}.json")
        require(
            fit["seed"] == int(sd)
            and fit["arm"] == arm
            and fit["fit_seconds"] > 0
            and fit["frozen_before"] == fit["frozen_after"] == mu.FROZEN
            and fit["schedule_sha256"] == data.EXPECTED_SCHEDULES[sd],
            "fit identity",
        )
        check_steps(fit, manifest["shards"][sd], targets.get(sd))
        if arm == "PR":
            targets[sd] = [t["proposed"] for t in fit["telemetry"]]
        fits[k] = {"fit_seconds": fit["fit_seconds"]}
    check_analysis(evals, fits, rs["analysis"])
    return {
        "status": "STUDY68_VERIFY_PASS",
        "fits": len(fits),
        "evals": len(evals),
        "resamples": 256,
        "promote": rs["analysis"]["promote"],
        "synergy": rs["analysis"]["synergy"],
    }


if __name__ == "__main__":
    print(json.dumps(verify_out_dir(sys.argv[1])))
