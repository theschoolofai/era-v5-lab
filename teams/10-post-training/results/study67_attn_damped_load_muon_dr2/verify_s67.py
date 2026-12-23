"""Independent replay of Study 67 counters, scaling, endpoint sums and decision."""

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import data_s67 as data
import load_muon_s67 as mu
import study_s67 as study

POLICY = {
    "B0": (1.0, 1.0, 0),
    "O": (1.0, 1.0, 1),
    "P": (0.69, 1.0, 1),
    "Q": (0.66, 1.0, 1),
    "U": (0.69, 1.0, 0),
    "C": (0.859424, 0.859424, 1),
}
SEEDS = (6711, 6712, 6713, 6714)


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
            require(row == report["arms"]["B0"], "inconsistent coverage batch")


def check_steps(fit):
    a, r, z = POLICY[fit["arm"]]
    steps = fit["telemetry"]
    require(len(steps) == fit["completed_steps"] == 64, "incomplete fit")
    ema = np.zeros((8, 16))
    tau = np.zeros(416, dtype=int)
    for i, t in enumerate(steps, 1):
        live, exp = exposure(t)
        grad = np.array(t["grad_inf"])
        require(
            grad.shape == (416,) and np.isfinite(grad).all() and min(grad) >= 0,
            "gradient norms",
        )
        active = (exp > 0) & (grad > 0)
        ids = np.flatnonzero(active)
        require(
            t["active_ids"] == ids.tolist()
            and t["active_bits"] == np.packbits(active).tobytes().hex()
            and t["active_matrices"] == len(ids) > 0,
            "active mask",
        )
        tau += active
        require(
            t["tau"] == tau.tolist()
            and t["ns_calls"] == tau.sum()
            and t["rng_draws"] == int(tau @ mu.NUMEL),
            "idle accounting",
        )
        require(
            t["step"] == i
            and t["q"] == 1
            and t["loss"] >= 0
            and t["seconds"] > 0
            and 0 < t["peak_allocated_gib"] <= fit["peak_allocated_gib"],
            "step trace",
        )
        require(t["attention_mu"] == a and t["routed_target"] == r, "arm")
        close(t["ema"], ema, "causal EMA")
        w = np.ones((8, 16))
        if z and i > 1:
            w = np.sqrt(np.clip(16 * ema / ema.sum(1)[:, None], 0.25, 4))
        close(t["scores"], w, "raw scores")
        mult = np.full(416, a)
        quartile = np.full(416, -1)
        err = cast = 0.0
        for layer in range(8):
            start = 52 * layer + 4
            sel = np.arange(start, start + 48)
            idx = sel[active[sel]]
            ranks = ema[layer].argsort(kind="stable").argsort()
            quartile[sel] = np.repeat(ranks // 4, 3)
            if idx.size:
                raw = w[layer, (idx - start) // 3]
                mult[idx] = r * raw / raw.mean()
                err = max(err, abs(mult[idx].mean() - r))
                cast = max(cast, abs(mult[idx].astype("f").mean(dtype=float) - r))
        require(
            err <= 1e-12
            and cast <= 1e-7
            and t["mean_error"] <= 1e-12
            and t["cast_error"] <= 1e-7,
            "normalization",
        )
        close([t["mean_error"], t["cast_error"]], [err, cast], "mean errors")
        close(t["active_mu"], mult[ids], "active mu")
        routed = mult[active & (quartile >= 0)]
        close(
            [t["mean_mu"], t["mean_mu2"]],
            [routed.mean(), (routed**2).mean()] if routed.size else [0.0, 0.0],
            "moments",
        )
        sq = np.zeros((416, 2))
        require(np.shape(t["update_sq"]) == (len(ids), 2), "update sizes")
        sq[ids] = t["update_sq"]
        require((sq >= 0).all() and len(t["quartiles"]) == 4, "updates")
        close([t["proposed"], t["realized"]], np.sqrt(sq.sum(0)), "norms")
        for q, row in enumerate(t["quartiles"]):
            idx = active & (quartile == q)
            require(row["n"] == int(idx.sum()), "quartile size")
            close(
                [row["proposed"], row["realized"]],
                np.sqrt(sq[idx].sum(0)),
                "quartile norms",
            )
        ema = 0.9 * ema + 0.1 * live
    require(
        fit["ns_calls"] == tau.sum()
        and fit["rng_draws"] == int(tau @ mu.NUMEL)
        and sum(t["seconds"] for t in steps) <= fit["fit_seconds"],
        "fit accounting",
    )


def check_routing(diag, evals, fits):
    require(
        set(diag) == {"passages", "indic", "fits"}
        and diag["passages"] == 256
        and set(diag["fits"]) == set(fits)
        and diag["indic"] == {k: v["indic_counts"] for k, v in evals.items()},
        "routing receipt",
    )

    def normalized(x):
        a = np.array(x, dtype=float)
        return (a / a.mean(1, keepdims=True)).flatten()

    def rank(x):
        _, inv, n = np.unique(x, return_inverse=True, return_counts=True)
        return (n.cumsum() - (n - 1) / 2)[inv]

    def corr(x, y):
        x = x - x.mean()
        y = y - y.mean()
        den = math.sqrt((x @ x) * (y @ y))
        return (x @ y) / den if den else None

    for k, f in fits.items():
        d = diag["fits"][k]
        require(
            set(d) == {"arm", "seed", "steps", "sft", "vs_base", "vs_fit"}
            and d["arm"] == f["arm"]
            and d["seed"] == f["seed"],
            "routing key",
        )
        require(
            d["steps"]
            == [
                {
                    name: t[name]
                    for name in (
                        "step",
                        "live",
                        "prefix",
                        "supervised",
                        "ema",
                        "scores",
                        "active_ids",
                        "quartiles",
                    )
                }
                for t in f["telemetry"]
            ],
            "routing steps",
        )
        total = np.sum([t["live"] for t in f["telemetry"]], axis=0)
        require(d["sft"] == total.tolist(), "SFT routing")
        x = normalized(total)
        for name, key in (("vs_base", "base"), ("vs_fit", k)):
            y = normalized(diag["indic"][key])
            require(set(d[name]) == {"pearson", "spearman"}, "correlation fields")
            for stat, v in (
                ("pearson", corr(x, y)),
                ("spearman", corr(rank(x), rank(y))),
            ):
                if v is None:
                    require(d[name][stat] is None, "constant route")
                else:
                    close(d[name][stat], v, "correlation")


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
        diffs["(P-U)-(O-B0)"] = diffs["P-U"] - diffs["O-B0"]
        require(set(reported["contrasts"]) == set(diffs), "contrast inventory")
        for pair, d in diffs.items():
            row = reported["contrasts"][pair]
            require(set(row) == set(metrics), "metric inventory")
            entry = row[metric]
            require(
                entry["by_seed"] == dict(zip(map(str, SEEDS), d.tolist())),
                "seed deltas",
            )
            ordered = np.sort(d[samples].mean(1))

            def percentile(q):
                j = 255 * q
                i = int(j)
                return float(ordered[i] + (j - i) * (ordered[i + 1] - ordered[i]))

            avg, lo, hi = float(d.mean()), percentile(0.025), percentile(0.975)
            close([entry["mean"], entry["lo"], entry["hi"]], [avg, lo, hi], "bootstrap")
            paired[pair, metric] = (float(d.max()), avg, hi)
    require(reported["means"] == means, "arm means")
    frontier = {}
    for a, v in means.items():
        if not any(
            r["L"] <= v["L"]
            and r["K"] <= v["K"]
            and (r["L"] < v["L"] or r["K"] < v["K"])
            for r in means.values()
        ):
            frontier[a] = {m: v[m] for m in ("L", "K", "D")}
    require(reported["pareto"] == frontier, "frontier")
    ratios = [
        fits[f"{s}_P"]["fit_seconds"] / fits[f"{s}_B0"]["fit_seconds"] for s in SEEDS
    ]
    median = sum(sorted(ratios)[1:3]) / 2
    require(
        reported["paired_time_ratios"] == ratios
        and reported["median_time_ratio"] == median,
        "paired times",
    )
    gates = {}
    for pair in ("P-B0", "P-U", "P-C"):
        worst, _, upper = paired[pair, "L"]
        gates[pair] = worst < 0 and upper < 0
    worst_k, _, upper_k = paired["P-B0", "K"]
    gates.update(
        code=paired["P-B0", "code"][0] < 0,
        math=paired["P-B0", "math"][0] < 0,
        drift=worst_k <= 0 and upper_k <= 0,
        mean_loss=paired["P-B0", "L"][1] <= -0.010,
        matched_K=means["P"]["K"] <= means["C"]["K"],
        time=median <= 1.05,
        complete=True,
        audits=True,  # Invoked only after the artifact and telemetry audits pass.
    )
    win = all(gates.values())
    require(
        reported["gates"] == gates
        and reported["promote"] is win
        and reported["winner"] == ("P" if win else "B0")
        and reported["decision"] == ("opt-in validation only" if win else "retain B0"),
        "statistical analysis mismatch",
    )


def verify_out_dir(out):
    arms = list(POLICY)
    order = [f"{s}_{a}" for i, s in enumerate(SEEDS) for a in arms[i:] + arms[:i]]
    expected = {"run_summary.json", "eval_base.json", "routing_diagnostic.json"} | {
        f"{kind}_{k}.json" for kind in ("eval", "fit") for k in order
    }
    require(
        {p.name for p in out.iterdir()} == expected | {"SHA256SUMS.txt"},
        "file inventory",
    )
    require(
        (out / "SHA256SUMS.txt").read_bytes()
        == "".join(
            f"{data.sha256_file(out / f)}  {f}\n" for f in sorted(expected)
        ).encode(),
        "SHA256SUMS mismatch",
    )
    rs = read(out / "run_summary.json")
    require(rs.get("code_sha256") == study.code_hashes(), "code_sha256 mismatch")
    require(
        rs["study"] == 67
        and rs["status"] == "complete"
        and not rs.get("aborted_reason")
        and rs["sr_parity"] is True
        and rs["wall_seconds"] > 0,
        "run status",
    )
    require(
        rs["n_fits"] == 24
        and rs["n_evals"] == 25
        and rs["n_trainable_matrices"] == 416
        and rs["fit_order"] == order,
        "inventory",
    )
    require(
        rs["ckpt_sha256"] == data.EXPECTED_CKPT_SHA256
        and rs["frozen_sha256"] == mu.FROZEN
        and rs["inputs"] == data.EXPECTED_INPUTS,
        "hashes",
    )
    require(
        rs["manifest_sha256"] == data.EXPECTED_MANIFEST
        and rs["schedule_sha256"] == data.EXPECTED_SCHEDULES,
        "pairing",
    )
    check_rule6(rs["rule6_grad_coverage"])
    path = out / "routing_diagnostic.json"
    require(rs["routing_sha256"] == data.sha256_file(path), "routing digest")
    evals = {}
    fits = {}
    masks = {}
    for key in ["base"] + order:
        ev = read(out / f"eval_{key}.json")
        totals = ev["totals"]
        require(
            {k: v for k, v in totals.items() if k.endswith("_tokens")} == data.SUPPORT
            and ev["passages"] == 256,
            "token support",
        )
        n = data.SUPPORT["D_tokens"]
        counts(ev["indic_counts"], n, n)
        require(
            ev["metrics"] == replay_metrics(totals)
            and min(ev["metrics"].values()) >= 0
            and ev["eval_seconds"] > 0,
            "endpoints",
        )
        evals[key] = ev
        if key == "base":
            require(ev["metrics"]["K"] == 0, "base KL")
            continue
        sd, arm = key.split("_")
        fit = read(out / f"fit_{key}.json")
        require(
            fit["seed"] == int(sd)
            and fit["arm"] == arm
            and fit["schedule_sha256"] == data.EXPECTED_SCHEDULES[sd],
            "unpaired fit",
        )
        require(
            not fit.get("aborted_reason")
            and fit["frozen_ok"] is True
            and fit["frozen_before"] == fit["frozen_after"] == mu.FROZEN,
            "frozen",
        )
        require(
            fit["nonfinites"] == 0
            and fit["fit_seconds"] > 0
            and 0 < fit["peak_allocated_gib"] <= 6.5,
            "fit audit",
        )
        check_steps(fit)
        trace = [(t["prefix"], t["supervised"]) for t in fit["telemetry"]]
        require(masks.setdefault(sd, trace) == trace, "paired masks")
        fits[key] = fit
    check_routing(read(path), evals, fits)
    check_analysis(evals, fits, rs["analysis"])
    return dict(
        status="STUDY67_VERIFY_PASS",
        fits=len(fits),
        evals=len(evals),
        winner=rs["analysis"]["winner"],
    )


if __name__ == "__main__":
    print(json.dumps(verify_out_dir(Path(sys.argv[1]))))
