"""Team 4 cross-check of Team 6's 1(b) pin (#856): the values Team 4 can verify without running V4.

Team 6 pinned design task 1(b) at commit 4c65fc06: V4's Model1B body with the KAS v2 head, config
teams/06-performance/configs/v4_baseline_1b.yaml. The four runs are in teams/06-performance/results/v4_1b/
(pin_{kas_v2,dense}_s{1234,4321}.json, added in 33bacff5 and merged with #995). V4 needs fla and Triton, so this
script does not rerun the timings. It checks the rest:

  C1 code       the config, Team 6's kas_v2.py and v4_kas.py, the runner, and Team 4's fixture and table at
                --pin-lab are the files of the pin (the fixture and table are dry run 2's)
  C2 outputs    each JSON's sha256 equals the value Team 6 posted; each reports git_sha = the pin, git_dirty false
  C3 params     params_head equals the five KAS parameters (W_out, beta, unigram, tok_u, tok_c) at the run's d, and
                V x d for the dense head; the totals differ by the difference of the heads
  C4 bytes      scored_bytes equals the runner's synthetic draw (run_v4_baseline_1b.py) on Team 4's p1536 table
  C5 gradients  grad coverage passed, nothing unexplained, and no head parameter among those without a gradient
  C6 loss       loss_first = loss_ntp + MTP_WEIGHT * loss_mtp + aux (MTP_WEIGHT read from models/v4_kas.py)
  I1 prior      information: the KAS prior alone on uniform ids (logsumexp of the centred unigram) beside the KAS
                runs' first NTP loss, and ln V beside the dense runs'
  I2 NS share   information: Newton-Schulz FLOPs of the KAS head's 2-D matrices over a dense head's, by Team 6's
                optim.py flops() formula, at d = 512, 1024, 4096

Usage, from the repository root (the code comes from a worktree of the pin; the JSONs are on main):
  git worktree add --detach ../pin 4c65fc06fd6f5206b7e6ce243c61f3d1cac4df67
  python -I teams/04-ke2/handoff/kas_v2_team6/pin_1b/crosscheck_pin_1b.py --pin-lab ../pin [--out report.json]

Exit code 0 when every C row passes, 1 otherwise. Text files are hashed with LF line endings, as Git stores them.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
PIN = "4c65fc06fd6f5206b7e6ce243c61f3d1cac4df67"
RESULTS = "teams/06-performance/results/v4_1b"
CONFIG = "teams/06-performance/configs/v4_baseline_1b.yaml"
T6_KAS = "teams/06-performance/models/kas_v2.py"
V4_KAS = "teams/06-performance/models/v4_kas.py"
RUNNER = "teams/06-performance/jobs/run_v4_baseline_1b.py"
FIXTURE = "teams/04-ke2/fixtures/kas_v2/kas_v2_fixture.npz"
TABLE = "teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz"
RUNS = ("pin_kas_v2_s1234", "pin_kas_v2_s4321", "pin_dense_s1234", "pin_dense_s4321")
# sha256 values Team 6 posted with the pin (Team 6 channel, 30 Nov 2026; recorded on #856)
POSTED = {
    CONFIG: "d3e97dc2cb8da93a618a0239d9b98072594999c6d0597941f34983fa7530984a",
    "pin_kas_v2_s1234": "25959b50cfaa91f40c0a95853f51450dc496c4ea8755b79adc46334b580c7fb1",
    "pin_kas_v2_s4321": "0cf57c8e85f44167c401d81ba42068c945ff89fbafbde8d06bde142b198ee663",
    "pin_dense_s1234": "4a739fd35a643d701f3ddf5fba9cd4d8588c61706a5fb1d965282d77967ccf9c",
    "pin_dense_s4321": "a8955b6a153f69da012309c48482e4c68b770f6d01391bc66fb1144a726088e5",
}
# sha256 (LF) of the code at the pin (git show 4c65fc06:<path>); kas_v2.py is the file the head check pins
AT_PIN = {
    T6_KAS: "4d1ad1efb79ef3dc425156eae7b119348ab50d3cd3b2d8549c7c11ebb0c756b7",
    V4_KAS: "7d817b00c6b22a3ad5bbb2dcd432178234c7540ea151dc977ac5e7eab311f794",
    RUNNER: "efd29001e4ff606db89c99ccf75255e8a71efe4a7651af0187fc760768127cc8",
}
# codec_fixture_sha256 and table_file_sha256 in dry run 2's manifest (#869)
DRY_RUN_2 = {
    FIXTURE: "1d77a48ed3fc1e2609dcb9eb91a2036f9ca773613f7a4b4be45d4c198b7cd50f",
    TABLE: "e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0",
}


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CHECK = load_module(HERE.parent / "check_team6_kas_head.py", "check_team6_kas_head")


def kas_head_params(V: int, d: int) -> int:
    """W_out [d, 64*32] + beta [33] + unigram [V] + tok_u [V, 64] + tok_c [64, d]."""
    return d * 2048 + 33 + V + V * 64 + 64 * d


def ns_flops(a: int, b: int) -> int:
    """Team 6 optim.py flops(): 5 * (4 m^2 n + 2 m^3), m <= n, for one a x b matrix."""
    m, n = min(a, b), max(a, b)
    return 5 * (4 * m * m * n + 2 * m**3)


def run(pin_lab: Path, results: Path, pin_lab_commit: str = "") -> dict:
    t0 = time.time()
    C = {}

    def record(name, value, expected, ok=None):
        ok = value == expected if ok is None else ok
        C[name] = {"value": value, "expected": expected, "pass": bool(ok)}

    # C1 the code and Team 4's inputs at --pin-lab
    record(
        "C1_config_sha256_posted", CHECK.sha256_text(pin_lab / CONFIG), POSTED[CONFIG]
    )
    for path, want in AT_PIN.items():
        record(
            f"C1_{Path(path).stem}_py_at_pin", CHECK.sha256_text(pin_lab / path), want
        )
    for path, want in DRY_RUN_2.items():
        record(
            f"C1_{Path(path).stem}_dry_run_2", CHECK.sha256_file(pin_lab / path), want
        )

    # C2 the four outputs
    runs = {}
    for name in RUNS:
        path = results / f"{name}.json"
        runs[name] = r = json.loads(path.read_text(encoding="utf-8"))
        record(f"C2_{name}_sha256_posted", CHECK.sha256_text(path), POSTED[name])
        record(
            f"C2_{name}_git_sha_pin_clean", [r["git_sha"], r["git_dirty"]], [PIN, False]
        )

    # C3 parameter counts
    V = runs[RUNS[0]]["config"]["model"]["vocab_size"]
    for name, r in runs.items():
        d = r["v4_shape"]["hidden_size"]
        want = kas_head_params(V, d) if r["head"] == "kas_v2" else V * d
        record(f"C3_{name}_params_head", r["params_head"], want)
    for seed in (1234, 4321):
        kas, dense = runs[f"pin_kas_v2_s{seed}"], runs[f"pin_dense_s{seed}"]
        record(
            f"C3_seed{seed}_params_total_difference",
            dense["params_total"] - kas["params_total"],
            dense["params_head"] - kas["params_head"],
        )

    # C4 scored bytes: the runner's draw (seed + 1 generator, ids [B, T + 2], targets ids[:, 1:-1]) on Team 4's table
    t6 = load_module(pin_lab / T6_KAS, "team6_kas_v2_at_pin")
    _, lengths = t6.load_kas_table(V)
    lengths = torch.as_tensor(lengths)
    for name, r in runs.items():
        B, T = r["config"]["data"]["batch"], r["config"]["data"]["seq"]
        g = torch.Generator().manual_seed(r["seed"] + 1)
        ids = torch.randint(0, V, (B, T + 2), generator=g)
        got = float(lengths[ids[:, 1:-1]].sum())
        record(f"C4_{name}_scored_bytes", got, r["tokens_per_step"]["scored_bytes"])

    # C5 gradient coverage
    for name, r in runs.items():
        cov = r["grad_coverage"]
        names = [p for e in cov["explained"] for p in e["params"]]
        names += [
            p if isinstance(p, str) else json.dumps(p) for p in cov["unexplained"]
        ]
        in_head = [p for p in names if p.startswith("head.") or "lm_head" in p]
        ok = (
            cov["passed"]
            and not cov["unexplained"]
            and not in_head
            and len(names) == cov["uncovered_count"]
        )
        C[f"C5_{name}_grad_coverage"] = {
            "value": {
                "without_gradient": len(names),
                "unexplained": len(cov["unexplained"]),
                "in_head": in_head,
            },
            "expected": "passed; none unexplained; none in the head",
            "pass": bool(ok),
        }

    # C6 the first loss is NTP + MTP_WEIGHT * MTP + aux
    text = (pin_lab / V4_KAS).read_text(encoding="utf-8")
    weight = float(re.search(r"^MTP_WEIGHT = ([0-9.]+)", text, re.M).group(1))
    for name, r in runs.items():
        parts = r["loss_parts_first_step"]
        total = parts["loss_ntp"] + weight * parts["loss_mtp"] + parts.get("aux", 0.0)
        record(
            f"C6_{name}_loss_first",
            r["loss_first"],
            total,
            ok=abs(r["loss_first"] - total) <= 1e-4,
        )

    # I1 the prior alone on uniform ids: initialize_prior as the KAS runs do (kas_prior: true), then logsumexp(u)
    class PriorOnly(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.out_features = V
            self.unigram = torch.nn.Parameter(torch.zeros(V))

    head = PriorOnly()
    t6.initialize_prior(head, {})
    u = head.unigram.detach().double()
    C["I1_prior_only_ce_on_uniform_ids"] = {
        "value": float(torch.logsumexp(u, 0) - u.mean())
    }
    C["I1_kas_first_ntp_loss"] = {
        "value": {n: runs[n]["loss_parts_first_step"]["loss_ntp"] for n in RUNS[:2]}
    }
    C["I1_ln_V"] = {"value": math.log(V)}
    C["I1_dense_first_ntp_loss"] = {
        "value": {n: runs[n]["loss_parts_first_step"]["loss_ntp"] for n in RUNS[2:]}
    }

    # I2 Newton-Schulz FLOPs of the KAS head's 2-D matrices (W_out, tok_u, tok_c) over a dense V x d head
    for d in (512, 1024, 4096):
        kas = ns_flops(d, 2048) + ns_flops(V, 64) + ns_flops(64, d)
        C[f"I2_ns_kas_over_dense_d{d}"] = {"value": kas / ns_flops(V, d)}

    rep = {
        "what": "Team 4 cross-check of Team 6's 1(b) pin (#856)",
        "provenance": {
            "pin_commit": PIN,
            "pin_lab_commit": pin_lab_commit or CHECK.git_head(pin_lab),
            "results": RESULTS,
            "results_commit": CHECK.git_head(REPO)
            if results.resolve() == (REPO / RESULTS).resolve()
            else "",
            "mtp_weight": weight,
            "command": "python -I teams/04-ke2/handoff/kas_v2_team6/pin_1b/crosscheck_pin_1b.py "
            "--pin-lab <worktree of 4c65fc06>",
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "checks": C,
    }
    rep["pass"] = all(v["pass"] for v in C.values() if "pass" in v)
    rep["status"] = "PASS" if rep["pass"] else "FAIL"
    rep["seconds"] = round(time.time() - t0, 1)
    return rep


def summary_lines(rep: dict) -> list[str]:
    lines = []
    for name, v in rep["checks"].items():
        val = v["value"]
        shown = f"{val:.6g}" if isinstance(val, float) else json.dumps(val)
        if "pass" not in v:
            lines.append(f"INFO  {name}  {shown}")
        else:
            lines.append(f"{'PASS' if v['pass'] else 'FAIL'}  {name}  {shown[:90]}")
    lines.append(f"OVERALL {rep['status']} ({rep['seconds']} s)")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--pin-lab",
        type=Path,
        default=REPO,
        help="checkout of the pin (default: this repository)",
    )
    ap.add_argument(
        "--pin-lab-commit",
        default="",
        help="commit of --pin-lab (default: its git HEAD)",
    )
    ap.add_argument(
        "--results",
        type=Path,
        default=REPO / RESULTS,
        help="folder with the four pin JSONs",
    )
    ap.add_argument("--out", type=Path, default=None, help="write the JSON report here")
    a = ap.parse_args(argv)
    rep = run(a.pin_lab, a.results, a.pin_lab_commit)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(
            json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
    print("\n".join(summary_lines(rep)))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
