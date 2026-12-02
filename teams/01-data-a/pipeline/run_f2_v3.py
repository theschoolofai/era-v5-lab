"""F2 with G9's fingerprint set v3: spec_v1/run_f2.py unchanged, with its pin set to v3.

  python -I teams/01-data-a/pipeline/run_f2_v3.py --inputs <deduped_dir> --out <final_dir>

In a pipeline config: "f2": {"script": "teams/01-data-a/pipeline/run_f2_v3.py", "pool": true, "workers": N}.
f2_pool.py runs it as its --script, and run_pipeline.py records its sha256 as the F2 stage's code_sha256.

v3 is teams/09-evaluation/fingerprints/v3, frozen at set_sha256 db85c9a0... (fingerprints/V3_FROZEN.md, #1148). Its harm
test on Data A's diagnosis gold is results/spec_v1/f2/v3_validation.json (#1136): 31 of 31 packs pass on 4,137 gold
documents.

This file does not reimplement F2 or change run_f2.py. It reads teams/01-data-a/spec_v1/run_f2.py, refuses it unless its
sha256 is RUN_F2_SHA256 (the file of #599), loads it as a module and sets that module's SET and SET_SHA256 to v3 before
any set is loaded. fingerprints(), run_file(), sha256() and inputs() are run_f2.py's own, so every output part,
<part>.f2.json and f2_summary.json is what run_f2.py writes, with v3's set_sha256. Their run_f2_py_sha256 is this file's
sha256, as f2_pool.py writes for any --script, and this file pins run_f2.py's sha256. F2_FINGERPRINTS can point to a copy
of v3 elsewhere; a set with another set_sha256 is refused, as in run_f2.py.

Run alone, it is f2_pool.py with --workers 1 and this file as --script: run_f2.py's checks and files, with the parts in
largest-first order, and a part that cannot finish does not stop the others (the run then exits 1 and writes no
f2_summary.json).
"""
import sys
sys.dont_write_bytecode = True  # no __pycache__ next to run_f2.py or this file

import hashlib, importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN_F2 = HERE.parent / "spec_v1" / "run_f2.py"
RUN_F2_SHA256 = "1651b3725357b2a2b684fda6a047cc5697c1331d1b43bb242712f422403af040"  # spec_v1/run_f2.py of #599
SET = "v3"  # G9's fingerprint set: teams/09-evaluation/fingerprints/<SET>
SET_SHA256 = "db85c9a070ced3efe6ef9d798ca32be3133671de516083c2adef0d6106b89150"  # v3, frozen (#1148), harm test #1136


def load_run_f2():
    """spec_v1/run_f2.py as a module, checked against RUN_F2_SHA256, with its pin set to v3."""
    got = hashlib.sha256(RUN_F2.read_bytes()).hexdigest()
    if got != RUN_F2_SHA256:
        raise ValueError(f"{RUN_F2} has sha256 {got}, not {RUN_F2_SHA256}, the run_f2.py this file was written for. "
                         "See what changed in it before RUN_F2_SHA256 moves.")
    spec = importlib.util.spec_from_file_location("run_f2_pinned_v3", RUN_F2)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.SET, mod.SET_SHA256 = SET, SET_SHA256  # read when the set is loaded; nothing else in run_f2.py changes
    return mod


_RUN_F2 = load_run_f2()
G9 = _RUN_F2.G9
fingerprints, run_file, sha256, inputs = _RUN_F2.fingerprints, _RUN_F2.run_file, _RUN_F2.sha256, _RUN_F2.inputs


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, nargs="+", required=True, help="deduped Parquet folders or files")
    ap.add_argument("--out", type=Path, required=True, help="the final folder")
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("f2_pool", HERE / "f2_pool.py")
    pool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pool)
    try:
        summary, _ = pool.run(args.inputs, args.out, 1, Path(__file__), log=lambda m: print(m, file=sys.stderr, flush=True))
    except pool.Stop as e:
        sys.exit(f"run_f2_v3: {e}")
    print({k: v for k, v in summary.items() if k != "per_file"})
    sys.exit(1 if summary["errors"] else 0)


if __name__ == "__main__":
    main()
