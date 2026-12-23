"""Verify Study 66 artifacts from raw endpoint sums and per-step records."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import data_s66 as data
import load_muon_s66 as mu
import study_s66 as study


def require(ok, what):
    if not ok:
        raise ValueError(what)


def read(path):
    obj = json.loads(path.read_bytes())
    json.dumps(obj, allow_nan=False)
    return obj


def check_steps(fit, static):
    scale = mu.Scaling(fit["arm"], static)
    steps = fit["telemetry"]
    require(len(steps) == fit["completed_steps"] == 64, "incomplete fit")
    ns = 0
    for i, t in enumerate(steps, 1):
        live = np.array(t["live"])
        require(
            live.shape == (8, 16) and live.dtype.kind == "i" and (live >= 0).all(),
            "live counts",
        )
        totals = live.sum(axis=1)
        require(
            np.all(totals[:7] == totals[0])
            and 0 < totals[-1] <= totals[0] <= 2040
            and not (totals % 2).any(),
            "mask totals",
        )
        active = np.unpackbits(
            np.frombuffer(bytes.fromhex(t["active_bits"]), np.uint8)
        ).astype(bool)
        exp = mu.exposures(live, totals[0] // 2, totals[-1] // 2)
        require(
            active.shape == (416,) and not (active & (exp == 0)).any(), "idle update"
        )
        require(
            t["active_matrices"] == active.sum() > 0
            and t["step"] == i
            and t["loss"] >= 0,
            "active trace",
        )
        ns += t["active_matrices"]
        _, expected = scale.advance(live, active)
        for k, v in expected.items():
            if isinstance(v, float):
                require(abs(t[k] - v) <= 1e-12, "scaling " + k)
            else:
                require(t[k] == v, "scaling " + k)
        require(len(t["quartiles"]) == 4, "quartiles")
        for q, row in enumerate(t["quartiles"]):
            require(
                row["n"] == (active & (scale.quartile == q)).sum()
                and min(row["proposed"], row["realized"]) >= 0,
                "update norms",
            )
    require(fit["ns_calls"] == ns and fit["rng_draws"] > 0, "update accounting")


def verify_out_dir(out):
    keys = {f"{s}_{a}" for s in data.SEEDS for a in mu.ARMS}
    expected = {"run_summary.json", "eval_base.json"} | {
        f"{kind}_{k}.json" for kind in ("eval", "fit") for k in keys
    }
    sums = (out / "SHA256SUMS.txt").read_text().splitlines()
    require(
        {p.name for p in out.iterdir()} == expected | {"SHA256SUMS.txt"},
        "file inventory",
    )
    require(
        sums == [f"{data.sha256_file(out / f)}  {f}" for f in sorted(expected)],
        "SHA256SUMS mismatch",
    )
    rs = read(out / "run_summary.json")
    require(rs["code_sha256"] == study.code_hashes(), "code_sha256 mismatch")
    require(
        rs["study"] == 66
        and rs["status"] == "complete"
        and rs.get("aborted_reason") is None
        and rs["sr_parity"] is True,
        "run status",
    )
    require(
        rs["n_fits"] == 24
        and rs["n_evals"] == 25
        and rs["n_trainable_matrices"] == 416,
        "counts",
    )
    require(
        rs["ckpt_sha256"] == data.EXPECTED_CKPT_SHA256
        and rs["frozen_sha256"] == mu.FROZEN,
        "checkpoint",
    )
    require(
        rs["inputs"]["tok_sha256"] == data.EXPECTED_TOK_SHA256
        and rs["inputs"]["a4_sha256"] == data.EXPECTED_A4_SHA256,
        "input hashes",
    )
    require(
        rs["manifest_sha256"] == data.EXPECTED_MANIFEST
        and rs["schedule_sha256"] == data.EXPECTED_SCHEDULES,
        "pairing",
    )
    evals = {}
    for key in sorted(keys | {"base"}):
        ev = read(out / f"eval_{key}.json")
        totals = ev["totals"]
        require(
            ev["metrics"] == study.endpoints(totals)
            and min(ev["metrics"].values()) >= 0,
            "endpoint mismatch",
        )
        require(ev["eval_seconds"] > 0, "evaluation time")
        evals[key] = ev
    require(evals["base"]["metrics"]["K"] == 0, "Base KL")
    support = {
        k: v for k, v in evals["base"]["totals"].items() if k.endswith("_tokens")
    }
    require(
        min(support.values()) > 0
        and all(
            all(ev["totals"][k] == v for k, v in support.items())
            for ev in evals.values()
        ),
        "token support",
    )
    fits = {}
    for s in data.SEEDS:
        cal = rs["calibration"][str(s)]
        static = np.asarray(cal["counts"])
        require(
            cal["sha256"] == data.digest(cal["counts"]) and static.dtype.kind == "i",
            "calibration digest",
        )
        audit = mu.audit_static(static)
        for k, v in audit.items():
            require(np.allclose(cal[k], v, atol=1e-12, rtol=0), "calibration")
        for arm in mu.ARMS:
            key = f"{s}_{arm}"
            fit = read(out / f"fit_{key}.json")
            require(
                fit["seed"] == s
                and fit["arm"] == arm
                and fit["schedule_sha256"] == data.EXPECTED_SCHEDULES[str(s)],
                "unpaired fit",
            )
            require(
                fit.get("aborted_reason") is None
                and fit["frozen_ok"] is True
                and fit["frozen_before"] == fit["frozen_after"] == mu.FROZEN,
                "frozen hash",
            )
            require(
                fit["nonfinites"] == 0
                and fit["fit_seconds"] > 0
                and 0 < fit["peak_allocated_gib"] <= 6.5,
                "fit audit",
            )
            check_steps(fit, static)
            fits[key] = fit
    require(
        rs["paired_active_diff_and_rms_delta"] == study.paired_activity(fits),
        "paired activity",
    )
    recomputed = study.analyze(evals, fits, True)
    require(recomputed == rs["analysis"], "statistical analysis mismatch")
    return dict(
        status="STUDY66_VERIFY_PASS",
        fits=len(fits),
        evals=len(evals),
        winner=recomputed["winner"],
    )


if __name__ == "__main__":
    print(json.dumps(verify_out_dir(Path(sys.argv[1]))))
