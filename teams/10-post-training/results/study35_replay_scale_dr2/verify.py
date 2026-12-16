"""Recalculate the decision from aggregate data. Recompute paired intervals from numeric totals."""

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

REPORT = Path(__file__).with_name("summary.json")
SHA = "82f614c38cb974feb4650fa82d04ecce0f94e4f7736ce2d667107147114d85f1"


def check(ok, key):
    if not ok:
        raise ValueError(key)


def documents():
    raw = REPORT.with_name("paired_totals.json").read_bytes()
    check(
        hashlib.sha256(raw).hexdigest()
        == "7c1a8fa40499ad35ff59e3512012bfd35748dc508a1b1a6e41a62fac4cade89e",
        "paired totals checksum",
    )
    return json.loads(raw)


def validate_documents(totals, rows):
    lengths = np.asarray(totals["bytes"])
    check(
        lengths.shape == (1059,)
        and np.issubdtype(lengths.dtype, np.integer)
        and (lengths > 0).all()
        and lengths.sum() == 3775551,
        "byte totals",
    )
    check(set(totals["nats"]) == set(rows), "arms")
    for name, values in totals["nats"].items():
        loss = np.asarray(values, dtype=np.float64)
        check(
            loss.shape == lengths.shape
            and np.isfinite(loss).all()
            and (loss >= 0).all(),
            "document losses",
        )
        check(
            math.isclose(math.fsum(values), rows[name]["held_nats"], rel_tol=1e-12),
            "loss totals",
        )
    return lengths


@lru_cache(maxsize=2)
def paired_intervals(raw):
    totals = json.loads(raw)
    # Draw the same document indices for each arm and the byte denominator.
    # Limit temporary arrays to 100 bootstrap draws per block.
    lengths = np.asarray(totals["bytes"])
    arms = {name: np.asarray(v) for name, v in totals["nats"].items()}
    deltas = {}
    for seed in ("4242", "8888"):
        for a, b in (("mixed", "plain"), ("mixed", "scaled"), ("scaled", "plain")):
            deltas[f"{a}_{seed}-{b}"] = (
                arms[a + "_" + seed] - arms[b + "_" + seed]
            ) / math.log(2)
    rng = np.random.default_rng(35003)
    draws = {k: [] for k in deltas}
    for _ in range(100):
        idx = rng.integers(0, len(lengths), size=(100, len(lengths)))
        den = lengths[idx].sum(axis=1)
        for key, diff in deltas.items():
            draws[key].append(diff[idx].sum(axis=1) / den)
    return {
        k: np.quantile(np.concatenate(blocks), [0.025, 0.975])
        for k, blocks in draws.items()
    }


def audit(data, totals=None):
    rows = data["metrics"]
    base = rows["base"]
    check(len(rows) == 7 and len(data["comparisons"]) == 6, "coverage")
    totals = documents() if totals is None else totals
    validate_documents(totals, rows)
    intervals = paired_intervals(json.dumps(totals, allow_nan=False))
    passes = []
    gates = []
    for key, row in rows.items():
        check(
            row["dev_targets"] == 168892 and row["held_bytes"] == 3775551,
            "denominators",
        )
        check(abs(row["dev_sum"] / 168892 - row["dev"]) < 1e-9, "dev")
        check(abs(row["held_nats"] / 3775551 / math.log(2) - row["bpb"]) < 1e-9, "BPB")
        check(
            abs(row["probe_means"][0] - base["probe_means"][0] - row["bos"]) < 1e-9,
            "BOS",
        )
        check(
            len(row["slices"]) == 15
            and sum(x > 0.05 for x in row["slices"].values()) == row["breaches"],
            "slices",
        )
        check(row["closed"] + row["budget"] + row["eos"] == 32, "coverage")
        if key != "base":
            check(
                row["steps"] == 48
                and row["checksums"] == rows["plain_4242"]["checksums"],
                "training",
            )
    for seed in ("4242", "8888"):
        for a, b in (("mixed", "plain"), ("mixed", "scaled"), ("scaled", "plain")):
            x, y = rows[a + "_" + seed], rows[b + "_" + seed]
            check(x["chat_targets"] == y["chat_targets"], "exposure")
            report = data["comparisons"][f"{a}_{seed}-{b}"]
            diff = x["bpb"] - y["bpb"]
            gap = x["dev"] - y["dev"]
            check(
                abs(diff - report["bpb"]) < 1e-9 and abs(gap - report["dev"]) < 1e-9,
                "difference",
            )
            ci = intervals[f"{a}_{seed}-{b}"]
            check(
                len(report["ci"]) == 2
                and np.allclose(ci, report["ci"], rtol=0, atol=1e-12),
                "paired interval",
            )
            passed = diff <= -0.005 and ci[1] < 0 and gap <= 0.015
            guard = x["closed"] >= y["closed"] - 2 and not x["breaches"]
            check(report["screen"] == passed and report["guard"] == guard, "decision")
            if a == "mixed":
                passes.append(passed)
                gates.append(guard)
    check(data["advance"] == all(passes) and data["guards"] == all(gates), "verdict")
    return all(passes), all(gates)


if __name__ == "__main__":
    raw = REPORT.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == SHA, "checksum")
    print("STUDY_35_AUDIT_PASS screen, guards =", audit(json.loads(raw)))
