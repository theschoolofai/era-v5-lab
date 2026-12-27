"""Verify sealed Study 55 artifacts and paired problem-level bootstrap intervals."""
import argparse
import math
from pathlib import Path
import random
import statistics

from artifacts_s55 import ARMS, check_hashes, read


METRICS = ("pass@1", "pass@4", "pass@8", "zero_emb_K_eff", "minilm_K_eff")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metric(row, key):
    if key.endswith("_K_eff"):
        # Prespecified zero effective modes for unsolved prompts in paired contrasts.
        return row[key.removesuffix("_K_eff")]["K_eff"] or 0.0
    return row[key]


def bootstrap(a, b, samples=10000):
    n = len(a)
    require(n > 0 and [r["id"] for r in a] == [r["id"] for r in b], "Paired problem order mismatch")
    deltas = {key: [metric(x, key) - metric(y, key) for x, y in zip(a, b)] for key in METRICS}
    rng = random.Random(5555)
    distributions = {key: [] for key in METRICS}
    for _ in range(samples):
        idx = rng.choices(range(n), k=n)
        for key, values in deltas.items():
            distributions[key].append(sum(values[i] for i in idx) / n)
    return {key: {
        "delta": statistics.mean(values),
        "ci95": [sorted(distributions[key])[int(q * (samples - 1))] for q in (0.025, 0.975)],
        "positive": sum(v > 0 for v in values),
        "negative": sum(v < 0 for v in values),
    } for key, values in deltas.items()}


def verify_arm(arm, item, run):
    expected = run["router_sha256"]
    require(expected and all(len(v) == 64 and set(v) <= set("0123456789abcdef") for v in expected.values()),
            "Invalid frozen-router digest map")
    require(item["router_sha256_before"] == item["router_sha256_after"] == expected,
            f"Router SHA-256 drift in {arm}")
    require(item["steps"] == (0 if arm == "base" else run["steps"]), f"Step count mismatch for {arm}")
    require(arm == "base" or item["arm"] == arm, f"Arm identity mismatch for {arm}")
    rows = item["math_rows"]
    shape = run["config"]["shape"]
    n = shape["draws"]
    require([row["id"] for row in rows] == run["data_ids"]["test_ids"] and
            len({row["id"] for row in rows}) == shape["test"], f"Held-out identity mismatch for {arm}")
    require(sum(item["failure_counts"].values()) == n * len(rows), f"Failure count mismatch for {arm}")
    for row in rows:
        require(len(row["hits"]) == n and all(hit in (0, 1) for hit in row["hits"]), "Binary rollout evidence missing")
        for k in (1, 4, 8):
            expected_pass = 1 - math.comb(n - sum(row["hits"]), k) / math.comb(n, k)
            require(math.isclose(row[f"pass@{k}"], expected_pass, abs_tol=1e-12), "pass@k does not reproduce")
    require(item["general"]["tokens"] > 0 and all(math.isfinite(item["general"][m]) for m in (
        "nll", "k3", "expert_entropy", "expert_gini")), f"General-text metrics invalid in {arm}")


def verify(out, *, partial=False, samples=10000):
    entries = check_hashes(out)
    run = read(out, "run.json")
    done = run["completed"]
    arms = {name: read(out, f"{name}.json") for name in ("base", *ARMS) if f"{name}.json" in entries}
    require(list(arms) == done, "Run completion journal and sealed artifacts differ")
    if "preflight.json" in entries:
        gate = read(out, "preflight.json")
        require(not arms or gate["passed"], "An arm ran before the preflight passed")
    for name, item in arms.items():
        verify_arm(name, item, run)
    if partial:
        return run, arms
    require(run["status"] == "complete" and done == ["base", *ARMS], "Study incomplete")
    require(run["steps"] in (8, 12, 16, 24, 32), "Invalid training horizon")
    shape = run["config"]["shape"]
    if run["steps"] != shape["steps"]:
        require(run.get("amendment", {}).get("steps") == run["steps"], "Missing horizon amendment")
    require(len(run["router_sha256"]) == 16, "Expected all 16 OLMoE router tensors")
    require(shape["test"] >= 64 and shape["passages"] == 64,
            "Held-out evaluation inputs differ from protocol")
    gate = read(out, "preflight.json")
    require(gate["passed"] and gate["prompts"] == shape["preflight"] and gate["group"] == shape["group"] and
            gate["active_g2_frac"] >= 0.25 and min(gate["avg_K_good_active"].values()) >= 1.35 and
            gate["calibration_within_20_pct"], "Preflight gate evidence invalid")
    a0, a1, a2, a3 = ARMS
    contrasts = {f"{a1}_vs_{baseline}": bootstrap(arms[a1]["math_rows"], arms[baseline]["math_rows"], samples)
                 for baseline in (a0, a2, a3)}
    return run, arms, contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "out")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    if args.partial:
        run, arms = verify(args.out, partial=True)
        print(f"STUDY55_PARTIAL_HASHES_PASS status={run['status']} completed={list(arms)}")
        return
    _, arms, contrasts = verify(args.out)
    header = ("arm", "pass@1", "pass@4", "pass@8", "zero K_good", "zero L_y", "zero K_eff",
              "MiniLM K_good", "MiniLM L_y", "MiniLM K_eff", "token H", "NLL", "K3", "load H", "load Gini",
              "dW_F", "survival", "peak GiB", "wall s")
    print("\t".join(header))
    for arm, x in arms.items():
        keys = ("pass@1", "pass@4", "pass@8", "zero_emb_K_good", "zero_emb_L_y", "zero_emb_K_eff",
                "minilm_K_good", "minilm_L_y", "minilm_K_eff", "token_entropy")
        values = [x["math"][k] for k in keys]
        values.extend(x["general"][k] for k in ("nll", "k3", "expert_entropy", "expert_gini"))
        values.extend((x["dW_F"], x["delta_survival"], x["peak_vram_bytes"] / 2**30, x["wall_seconds"]))
        print("\t".join((arm, *("NA" if v is None else f"{v:.6g}" for v in values))))
    for name, metrics in contrasts.items():
        print(name)
        for key, stats in metrics.items():
            lo, hi = stats["ci95"]
            print(f"  {key}: {stats['delta']:+.6g} [{lo:+.6g}, {hi:+.6g}] +{stats['positive']}/-{stats['negative']}")
    print("STUDY55_VERIFY_PASS")


if __name__ == "__main__":
    main()
