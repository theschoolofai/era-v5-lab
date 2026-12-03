"""Check the layout of the combined public repository, and build it.

    python teams/11-release/release/public_repo/public_repo.py                 # dry run: check and count, write nothing
    python teams/11-release/release/public_repo/public_repo.py --out <folder>  # also copy the files and write SHA256SUMS

Folder names do not change, because code names them (teams/<NN>-<name>/...). Needs Python and git only.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LEAKS = {
    "e-mail address": re.compile(rb"(?<![\w.%+-])[A-Za-z0-9][\w.%+-]*@(?!users\.noreply\.github\.com|example\.)(?:[A-Za-z0-9-]+\.)+(?:com|org|net|edu|in|io|ai)\b"),
    "access key": re.compile(rb"\b(?:AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36}|hf_[A-Za-z0-9]{34})\b"),
    "private key": re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "home folder": re.compile(rb"(?:/home/|/Users/|[A-Z]:\\\\?Users\\\\?)(?!user\b|you\b|runner\b|<)[A-Za-z][\w.-]+"),
}
PATH = re.compile(r"teams/(\d\d-[a-z0-9-]+)/([A-Za-z0-9_][A-Za-z0-9_./-]*)")


def tracked(root):
    out = subprocess.run(["git", "-C", root, "ls-files", "-z", "teams"], capture_output=True, check=True).stdout
    return sorted(p for p in out.decode("utf-8").split("\0") if p)


def select(layout, files):
    """(kept files, problems). A file is kept when one listed path holds it."""
    kept, problems = [], []
    known = {f.split("/")[1] for f in files if f.count("/") >= 2}
    for t in sorted(known - set(layout["teams"])):
        problems.append(f"team folder without a row: {t}")
    for t, row in sorted(layout["teams"].items()):
        takes = sorted(row["take"])
        for a, b in zip(takes, takes[1:]):
            if a == b or b.startswith(a + "/"):
                problems.append(f"{t}: {b} is listed twice")
        for p in takes:
            hit = [f for f in files if f == f"teams/{t}/{p}" or f.startswith(f"teams/{t}/{p}/")]
            if not hit:
                problems.append(f"{t}: {p} is not on main")
            kept += hit
    return sorted(set(kept)), problems


def scan(root, kept, max_mb):
    """Findings that a person must clear: {kind: [file, ...]}."""
    found = {}
    for f in kept:
        with open(os.path.join(root, f), "rb") as h:
            data = h.read()
        if len(data) > max_mb * 1e6:
            found.setdefault(f"larger than {max_mb} MB", []).append(f)
        for kind, rx in LEAKS.items():
            if rx.search(data):
                found.setdefault(kind, []).append(f)
    return found


def named_paths(text):
    return sorted({f"teams/{t}/{p}".rstrip("./") for t, p in PATH.findall(text)})


def index(files):
    """Every file and every folder above it."""
    out = set(files)
    for f in files:
        parts = f.split("/")
        out.update("/".join(parts[:i]) for i in range(1, len(parts)))
    return out


def outside(paths, kept, files):
    """Paths that exist on main and that the public repository would not have."""
    return [p for p in paths if p in files and p not in kept]


def build(root, kept, out, root_files):
    if os.path.exists(out) and os.listdir(out):
        raise SystemExit(f"{out} is not empty")
    lines = []
    for f, src in sorted([(f, f) for f in kept] + list(root_files.items())):
        dst = os.path.join(out, f)
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        shutil.copyfile(os.path.join(root, src), dst)
        with open(dst, "rb") as h:
            lines.append(f"{hashlib.sha256(h.read()).hexdigest()}  {f}\n")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "SHA256SUMS"), "w", encoding="utf-8", newline="\n") as h:
        h.writelines(lines)
    return len(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=os.path.abspath(os.path.join(HERE, *[".."] * 4)))
    ap.add_argument("--layout", default=os.path.join(HERE, "layout.json"))
    ap.add_argument("--out", help="build the repository here; without it, nothing is written")
    ap.add_argument("--list", action="store_true", help="print every finding")
    a = ap.parse_args(argv)
    with open(a.layout, encoding="utf-8") as h:
        layout = json.load(h)
    files = tracked(a.root)
    kept, problems = select(layout, files)
    size = {f: os.path.getsize(os.path.join(a.root, f)) for f in files}
    print(f"main: {len(files)} files, {sum(size.values()) / 1e6:.1f} MB. Public: {len(kept)} files, {sum(size[f] for f in kept) / 1e6:.1f} MB")
    for t in sorted(layout["teams"]):
        k = [f for f in kept if f.startswith(f"teams/{t}/")]
        print(f"  {t:18} {len(k):5} files {sum(size[f] for f in k) / 1e6:7.1f} MB")
    has, all_paths = index(kept), index(files)
    with open(os.path.join(a.root, layout["root_files"]["README.md"]), encoding="utf-8") as h:
        gap = outside(named_paths(h.read()), has, all_paths)
    code = [f for f in kept if f.endswith((".py", ".sh", ".sbatch", ".yaml", ".json")) and size[f] < 1e6]
    needs = {}
    for f in code:
        with open(os.path.join(a.root, f), encoding="utf-8", errors="replace") as h:
            for p in outside(named_paths(h.read()), has, all_paths):
                needs.setdefault(p, []).append(f)
    found = scan(a.root, kept, layout["max_file_mb"])
    for title, rows in (("layout problems", problems), ("paths that the README names and the public repository lacks", gap),
                        ("paths that kept code names and the public repository lacks", sorted(needs))):
        print(f"{title}: {len(rows)}")
        for r in rows if a.list else rows[:3]:
            print("   ", r)
    for kind, rows in sorted(found.items()):
        print(f"to clear, {kind}: {len(rows)} file(s)")
        for r in rows if a.list else rows[:3]:
            print("   ", r)
    if a.out:
        print(f"built {build(a.root, kept, a.out, layout["root_files"])} files with SHA256SUMS")
    else:
        print("dry run: nothing written")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
