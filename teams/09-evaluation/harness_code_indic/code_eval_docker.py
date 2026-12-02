"""Execute evalplus samples (HumanEval+ / MBPP+) in a local Linux container. Same step as code_eval_colab.ipynb, without the upload.

The sandbox that runs model-written code needs Unix signals, so it cannot run on Windows, and running it straight on a
laptop executes model-written code with your own user account. This script runs it in a throwaway container instead.

Two steps:
  1. build   An image with evalplus and the benchmark tests. This is the only step with network access, and it runs no
             model-written code. Docker keeps the layers, so later runs do not download again.
  2. score   A container from that image with --network none. The samples folder is mounted read-only. The only
             writable mount is a new, empty folder (docker_out), which gets a copy of the samples and the results.

Usage (from this folder, with Docker running), after run_codegen.py:
    python code_eval_docker.py --model qwen2.5-1.5b
    python code_eval_docker.py --model qwen2.5-1.5b --datasets humaneval
    python code_eval_docker.py --model qwen2.5-1.5b --replace     (results from an earlier run are moved to .bak)

Reads   runs/<model>/evalplus/<model>__<dataset>.jsonl
Writes  runs/<model>/evalplus/<model>__<dataset>_eval_results.json   (what compare.py reads)
        runs/<model>/evalplus/code_eval_docker.json                  (image digest and id, platform, pip freeze, dataset
                                                                      hash, pass counts, timeouts)
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"
IMAGE = "python:3.12-slim"
EVALPLUS = "evalplus==0.3.1"  # the version run_codegen.py and code_eval_colab.ipynb use
SCORER_IMAGE = "era-g9-evalplus:0.3.1"
DATASETS = ("humaneval", "mbpp")
MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
OUT_FOLDER = "docker_out"
FREEZE_FILE = "pip_freeze.txt"
DOCKER_CHECK_TIMEOUT_S = 60
BUILD_TIMEOUT_S = 1800


def check_model_name(model):
    """The name goes into a shell command inside the container, so only plain names are accepted."""
    if not MODEL_NAME.fullmatch(model):
        sys.exit(f"model name {model!r} is not accepted: use letters, digits, dot, underscore and hyphen only")
    return model


def check_datasets(datasets):
    unknown = [d for d in datasets if d not in DATASETS]
    if unknown or not datasets:
        sys.exit(f"unknown dataset {', '.join(unknown) or '(none)'}: choose from {', '.join(DATASETS)}")
    return datasets


def summarise(results_path):
    """Pass counts and timeouts from an evalplus results file. A plus pass needs the base tests to pass too."""
    data = json.loads(results_path.read_text(encoding="utf-8"))
    rows = [v[0] for v in data["eval"].values()]
    base = sum(r["base_status"] == "pass" for r in rows)
    plus = sum(r["base_status"] == "pass" and r["plus_status"] == "pass" for r in rows)
    timeouts = sum("timeout" in (r["base_status"], r["plus_status"]) for r in rows)
    n = len(rows)
    return {"dataset_hash": data.get("hash"), "n": n, "base_pass": base, "plus_pass": plus, "base": round(100 * base / n, 2), "plus": round(100 * plus / n, 2),
            "timeouts": timeouts}


def clear_old_results(folder, model, datasets, replace):
    """evalplus.evaluate loads <model>__<dataset>_eval_results.json when it exists and does not execute the samples again
    ('Load from previous results'), so results from Colab or an earlier run would be reported as this container's. Stop
    when such a file exists; with --replace, move it to .bak first."""
    old = [p for p in (folder / f"{model}__{d}_eval_results.json" for d in datasets) if p.exists()]
    if old and not replace:
        names = ", ".join(p.name for p in old)
        sys.exit(f"results already exist in {folder}: {names}\nevalplus would load them instead of executing the samples. "
                 "Run again with --replace to move them to .bak, or move them yourself.")
    for p in old:
        backup = p.with_name(p.name + ".bak")
        p.replace(backup)
        print(f"moved {p.name} -> {backup.name}", flush=True)


def dockerfile():
    """The scorer image: the pinned package, then the benchmark tests in evalplus's cache. Everything that needs the
    network happens here, before any model-written code exists in the container."""
    return (f"FROM {IMAGE}\n"
            f"RUN pip install -q --root-user-action=ignore {EVALPLUS}\n"
            "RUN python -c \"from evalplus.data import get_human_eval_plus, get_mbpp_plus; "
            "get_human_eval_plus(); get_mbpp_plus()\"\n")


def build_image():
    out = subprocess.run(["docker", "build", "-q", "-t", SCORER_IMAGE, "-"], input=dockerfile(), capture_output=True,
                         text=True, encoding="utf-8", errors="replace", timeout=BUILD_TIMEOUT_S)
    if out.returncode != 0:
        sys.exit(f"docker build failed:\n{out.stderr[-2000:]}")


def run_command(samples_dir, out_dir, model, datasets, memory):
    """The scoring container: no network, samples read-only at /samples, results in /out."""
    steps = [f"pip freeze > {FREEZE_FILE}",
             "python -c \"import platform; print('platform:', platform.platform())\""]
    for d in datasets:
        steps += [f"cp /samples/{model}__{d}.jsonl .", f"evalplus.evaluate --dataset {d} --samples {model}__{d}.jsonl"]
    return ["docker", "run", "--rm", "--network", "none", "--memory", memory,
            "-v", f"{samples_dir}:/samples:ro", "-v", f"{out_dir}:/out", "-w", "/out", SCORER_IMAGE,
            "bash", "-c", " && ".join(steps)]


def collect(out_dir, folder, model, datasets):
    """Move the results files next to the samples, remove the out folder, and return the pip freeze lines."""
    results = [out_dir / f"{model}__{d}_eval_results.json" for d in datasets]
    missing = [p.name for p in results if not p.exists()]
    if missing:
        sys.exit(f"the container wrote no {', '.join(missing)}; see {out_dir}")
    freeze = [line for line in (out_dir / FREEZE_FILE).read_text(encoding="utf-8").splitlines() if line.strip()]
    for p in results:
        p.replace(folder / p.name)
    shutil.rmtree(out_dir)
    return freeze


def image_field(image, template):
    out = subprocess.run(["docker", "image", "inspect", "--format", template, image],
                         capture_output=True, text=True, timeout=DOCKER_CHECK_TIMEOUT_S)
    return out.stdout.strip() or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="key in published_scores.json 'models'")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--memory", default="6g", help="container memory limit")
    ap.add_argument("--replace", action="store_true", help="move existing *_eval_results.json to .bak and execute again")
    a = ap.parse_args()

    model = check_model_name(a.model)
    datasets = check_datasets([d.strip() for d in a.datasets.split(",") if d.strip()])
    folder = RUNS / model / "evalplus"
    missing = [d for d in datasets if not (folder / f"{model}__{d}.jsonl").exists()]
    if missing:
        sys.exit(f"no samples for {', '.join(missing)} in {folder}: run run_codegen.py --model {model} first")
    if shutil.which("docker") is None:
        sys.exit("docker not found on PATH: install Docker, or use code_eval_colab.ipynb")
    if subprocess.run(["docker", "info"], capture_output=True, timeout=DOCKER_CHECK_TIMEOUT_S).returncode != 0:
        sys.exit("the Docker daemon is not answering: start Docker and try again")
    clear_old_results(folder, model, datasets, a.replace)

    out_dir = folder / OUT_FOLDER
    if out_dir.exists():
        sys.exit(f"{out_dir} is left from an earlier run that did not finish: look at it, then remove it")
    print(f"building {SCORER_IMAGE} (network: {EVALPLUS} and the benchmark tests)", flush=True)
    build_image()
    out_dir.mkdir()
    cmd = run_command(folder, out_dir, model, datasets, a.memory)
    print(" ".join(cmd), flush=True)
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(out.stdout[-3000:], out.stderr[-1500:], sep="\n", flush=True)
    if out.returncode != 0:
        sys.exit(f"container exited with code {out.returncode}; what it wrote is in {out_dir}")
    freeze = collect(out_dir, folder, model, datasets)

    platform_line = next((line for line in out.stdout.splitlines() if line.startswith("platform:")), "platform: unknown")
    results = {d: summarise(folder / f"{model}__{d}_eval_results.json") for d in datasets}
    record = {"image": IMAGE, "image_digest": image_field(IMAGE, "{{join .RepoDigests \",\"}}"), "evalplus": EVALPLUS,
              "scorer_image": SCORER_IMAGE, "scorer_image_id": image_field(SCORER_IMAGE, "{{.Id}}"),
              "network": "none", "samples_mount": "read-only",
              "platform": platform_line.split(":", 1)[1].strip(), "pip_freeze": freeze, "results": results}
    for d in datasets:
        print(d, results[d], flush=True)
    (folder / "code_eval_docker.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
