"""modal run modal_guard.py  (one L4, about 10 minutes; writes guard_overhead.jsonl next to this file)"""
import pathlib

import modal

HERE = pathlib.Path(__file__).resolve().parent
# teams/05-architecture/harness/week2 locally; inside the container this file sits in /root and WT is not used.
WT = HERE.parents[3] / "harness/week2" if len(HERE.parents) > 3 else HERE
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130")
    .pip_install("numpy")
    .add_local_file(HERE / "guard_overhead.py", "/root/guard_overhead.py")
    .add_local_file(WT / "optim.py", "/root/harness/week2/optim.py")
    .add_local_file(WT / "__init__.py", "/root/harness/week2/__init__.py")
)
app = modal.App("g5-muon-guard-overhead", image=image)


@app.function(gpu="L4", timeout=1800)
def run() -> str:
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "/root/guard_overhead.py", "--out", "/root/out.jsonl"], capture_output=True,
                       text=True, cwd="/root")
    out = pathlib.Path("/root/out.jsonl").read_text() if pathlib.Path("/root/out.jsonl").exists() else ""
    return out + (f"\nrc {r.returncode}\n{r.stderr[-3000:]}" if r.returncode else "")


@app.local_entrypoint()
def main():
    text = run.remote()
    (HERE / "guard_overhead.jsonl").write_text(text)
    print(text)
