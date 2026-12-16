"""Verify the original Study 34 receipts and reproduce the offline comparisons."""

import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "out"
MANIFEST_SHA = "22a0629cc2318910e52cc1e50305f677422fa312f2ed626a98679e965c298db0"
ARMS = ("base", "plain", "half", "old", "corrected", "bos")
REPLAY = ("old", "corrected", "bos")
GATE_HASHES = [
    "5c4704b2d2f31dc76e1a04b098fc056d14a9743924630489e1409357d027e17d",
    "1eca1976c199bbae37dc0fc62470114412317e87790cfe310a6af4e497c8d1b5",
]
STEPS, CHAT_BATCH, CHAT_TARGETS = 48, 4, 13176
DEV_ROWS, DEV_TARGETS = 147, 168892
PROBES, PROBE_ROWS, ROW_TARGETS = ("BOS", "36", "EOS"), 32, 128
DEV_TOLERANCE, BOS_SWITCH = 0.015, 0.01


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_array(values, shape, label):
    array = np.asarray(values, dtype=float)
    require(
        array.shape == shape and np.isfinite(array).all(), f"{label}: invalid array"
    )
    return array


def load(out):
    manifest = (out / "SHA256SUMS").read_bytes()
    require(
        hashlib.sha256(manifest).hexdigest() == MANIFEST_SHA,
        "SHA256SUMS differs from the original Study 34 manifest",
    )
    hashes = {
        name: digest for digest, name in map(str.split, manifest.decode().splitlines())
    }
    records = {}
    for arm in ARMS:
        name = f"{arm}.json"
        raw = (out / name).read_bytes()
        require(
            hashlib.sha256(raw).hexdigest() == hashes[name], f"{name}: SHA-256 mismatch"
        )
        record = json.loads(raw)
        dev = finite_array(record["dev_sums"], (DEV_ROWS,), f"{arm} dev")
        probes = finite_array(
            record["probes"], (len(PROBES), PROBE_ROWS), f"{arm} probes"
        )
        require(record["dev_targets"] == DEV_TARGETS, f"{arm}: wrong dev target count")
        dev_nll = math.fsum(dev) / DEV_TARGETS
        require(
            math.isclose(dev_nll, record["dev_nll"], rel_tol=0, abs_tol=1e-10),
            f"{arm}: stored dev NLL disagrees with per-row loss sums",
        )
        if arm != "base":
            require(
                (record["arm"], record["steps"], record["seed"], record["targets"])
                == (arm, STEPS, 1234, CHAT_TARGETS),
                f"{arm}: mismatched arm, steps, seed or chat target count",
            )
            require(
                record["gate_hashes"] == GATE_HASHES, f"{arm}: router hashes differ"
            )
            learning = finite_array(record["learning"], (STEPS, 3), f"{arm} learning")
            require((learning[:, 2] > 0).all(), f"{arm}: invalid gradient norms")
            replay = learning[:, 1]
            require(
                (replay > 0).all() if arm in REPLAY else (replay == 0).all(),
                f"{arm}: unexpected replay loss",
            )
        records[arm] = (dev, probes, record)

    first_chat_losses = {records[arm][2]["learning"][0][0] for arm in ARMS[1:]}
    first_replay_steps = {tuple(records[arm][2]["learning"][0]) for arm in REPLAY}
    second_replay_losses = {records[arm][2]["learning"][1][1] for arm in REPLAY}
    require(
        len(first_chat_losses) == 1, "First chat losses disagree across trained arms"
    )
    require(len(first_replay_steps) == 1, "First replay steps disagree")
    require(
        len(second_replay_losses) == len(REPLAY), "Second replay losses should differ"
    )
    return records


def paired_probe(delta, draws):
    lo, hi = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
    return float(delta.mean()), (float(lo), float(hi)), int(np.count_nonzero(delta < 0))


def advance(dev_delta, bos_delta, ci):
    lo, hi = ci
    return (
        abs(dev_delta) <= DEV_TOLERANCE
        and abs(bos_delta) >= BOS_SWITCH
        and (hi < 0 or lo > 0)
    )


def compare(records):
    # Reuse the original paired row indices in every contrast and probe.
    draws = np.random.default_rng(34002).integers(0, PROBE_ROWS, (10_000, PROBE_ROWS))
    results = {}
    for reference, arm in itertools.combinations(ARMS, 2):
        dev, probe, _ = records[arm]
        ref_dev, ref_probe, _ = records[reference]
        dev_delta = math.fsum(dev - ref_dev) / DEV_TARGETS
        probes = {
            name: paired_probe(delta, draws)
            for name, delta in zip(PROBES, probe - ref_probe)
        }
        results[arm, reference] = (dev_delta, probes)
    return results


def main():
    records = load(OUT)
    base_probes = records["base"][1]
    print("Study 34: 6 verified SHA-256 receipts, 15 paired contrasts")
    print(
        f"5 trained arms, seed 1234, {STEPS} updates, {STEPS * CHAT_BATCH} matched chat rows, "
        f"{CHAT_TARGETS} chat targets, {STEPS * ROW_TARGETS} replay targets per replay arm"
    )
    print(
        f"{DEV_ROWS} dev rows, {DEV_TARGETS} dev targets, {len(PROBES)} x {PROBE_ROWS} probe rows"
    )
    print("arm        dev NLL    BOS drift   36 drift    EOS drift")
    for arm, (dev, probe, _) in records.items():
        bos, legacy, eos = (probe - base_probes).mean(axis=1)
        print(
            f"{arm:9}  {math.fsum(dev) / DEV_TARGETS:.6f}   {bos:+.6f}   {legacy:+.6f}   {eos:+.6f}"
        )
    print(
        "contrast         dev delta   BOS delta   paired 95% BOS interval   lower/32  gate"
    )
    results = compare(records)
    for (arm, reference), (dev, probes) in results.items():
        bos, ci, lower = probes["BOS"]
        if arm in REPLAY and reference in REPLAY:
            gate = f"advance={advance(dev, bos, ci)}"
        elif arm in REPLAY and reference == "half":
            gate = (
                f"half_matches={abs(dev) <= DEV_TOLERANCE and abs(bos) <= BOS_SWITCH}"
            )
        else:
            gate = ""
        print(
            f"{arm + '-' + reference:16} {dev:+.6f}   {bos:+.6f}   "
            f"[{ci[0]:+.6f}, {ci[1]:+.6f}]   {lower:2}        {gate}".rstrip()
        )
    print("prefix contrast  probe  NLL delta   paired 95% interval")
    for (arm, reference), (_, probes) in results.items():
        if arm in REPLAY and reference in REPLAY:
            for name in PROBES[1:]:
                delta, (lo, hi), _ = probes[name]
                print(
                    f"{arm + '-' + reference:16} {name:5}  {delta:+.6f}   [{lo:+.6f}, {hi:+.6f}]"
                )
    print("Dev intervals require private per-row target counts.")


if __name__ == "__main__":
    main()
