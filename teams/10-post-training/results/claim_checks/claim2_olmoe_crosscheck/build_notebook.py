#!/usr/bin/env python3
"""Build claim2_olmoe.ipynb (Kaggle, the two-GPU accelerator, Internet on): TSAI's claim 2 check on the public OLMoE-1B-7B, using claim2_probe.py embedded."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL, REVISION = "allenai/OLMoE-1B-7B-0924", "6d84c48581ece794365f2b8e9cfb043c68ade9c5"


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def build(out=None):
    probe = (HERE / "claim2_probe.py").read_text()
    cells = [
        md(f"""# TSAI claim 2 on OLMoE-1B-7B (Team 10 check, Kaggle)
Decode-versus-train log-probability gap, and the same gap from a batching change alone (rows reversed, micro-batch halved), plus top-1 expert flips per layer.
Model `{MODEL}` at `{REVISION}` (Apache-2.0, public, no token). **Accelerator: the two-GPU option (2 x 16 GB). Internet: on.** Save Version, then Save & Run All (Commit), or run the cells in order.
Set `RUN_BY` in the settings cell. It takes about 20 to 40 minutes (13.8 GB of weights to download)."""),
        code(f'''
# --- settings --------------------------------------------------------------------------------------------------
MODEL, REVISION = "{MODEL}", "{REVISION}"
SEED, N_PROMPTS, K, MAX_NEW, MICRO = 1234, 16, 4, 64, 8
RUN_BY = ""                      # your GitHub handle (recorded with the result)
'''),
        code("""
import subprocess, sys
print(subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6", "accelerate"], capture_output=True, text=True).stdout[-300:])
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, "gpus", torch.cuda.device_count(),
      [round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1) for i in range(torch.cuda.device_count())])
assert torch.cuda.device_count() >= 2, "choose the two-GPU accelerator: the 13.8 GB bf16 model does not leave room for activations on one 16 GB GPU"
"""),
        code("CODE = " + json.dumps(probe) + "\nopen('/kaggle/working/claim2_probe.py', 'w').write(CODE)\nimport hashlib; print('claim2_probe.py sha256', hashlib.sha256(CODE.encode()).hexdigest())"),
        code("""
import json, subprocess, sys, time
OUT = f"/kaggle/working/claim2_olmoe_seed{SEED}.json"
t0 = time.time()
r = subprocess.run([sys.executable, "/kaggle/working/claim2_probe.py", "--model", MODEL, "--revision", REVISION, "--seed", str(SEED),
                    "--n-prompts", str(N_PROMPTS), "--k", str(K), "--max-new", str(MAX_NEW), "--micro", str(MICRO), "--device", "cuda", "--out", OUT],
                   capture_output=True, text=True)
print(r.stdout[-3000:]); print(r.stderr[-1500:]); print("exit", r.returncode, "seconds", round(time.time() - t0))
assert r.returncode == 0
res = json.load(open(OUT)); res["config"]["run_by"] = RUN_BY; json.dump(res, open(OUT, "w"), indent=1)
"""),
        code("""
res = json.load(open(OUT)); c = res["config"]
print(f"tokens {res['tokens']}  sequences {c['sequences']}  seed {c['seed']}  variant: {c['variant']}")
print(f"gap decode vs train  (mean |dlogp|) {res['gap_decode_train_mean_abs']:.5f}")
print(f"gap variant vs train (mean |dlogp|) {res['gap_variant_train_mean_abs']:.5f}   floor (train vs train) {res['gap_floor_mean_abs']:.5f}")
print(f"ratio variant/decode: mean abs {res['ratio_variant_over_decode_mean_abs']}   mean square {res['ratio_variant_over_decode_mean_sq']}")
print("top-1 flip rate by layer (%):", [round(100 * x, 2) for x in res["top1_flip_rate_by_layer"]])
"""),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
    out = Path(out) if out else HERE / "claim2_olmoe.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=True) + "\n")
    return out


if __name__ == "__main__":
    print("wrote", build())
