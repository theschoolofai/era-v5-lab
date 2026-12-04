"""Check the layout of the combined public repository, and build it.

    python teams/11-release/release/public_repo/public_repo.py                 # dry run: check and count, write nothing
    python teams/11-release/release/public_repo/public_repo.py --out <folder>  # also copy the files, with SHA256SUMS and
                                                                               # SOURCE_COMMIT
    ... --out <folder> --smoke                                                 # also run the smoke tests on the result
    ... --commit <sha>                                                         # another commit than HEAD
    ... --scrub <file.md>                                                      # also write the scrub list

Every file comes from one commit, so changes that are not committed never go in. The exit code is 1 when the layout has
a problem, when a smoke test fails, or when a file that goes in names a hardware model, belongs to held-back code, is too
large, or holds a key, a signed link or an e-mail address. A large file may go in by name, with its sha256. Folder names
do not change, because code names them (teams/<NN>-<name>/...). Needs Python and git only.
"""
import argparse
import collections
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
# A finding of the first group makes the checker fail. A finding of the second group waits for its owner team.
SECRETS = {
    "access key": re.compile(rb"\b(?:A[KS]IA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36}|hf_[A-Za-z0-9]{34})\b"),
    "private key": re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "signed link": re.compile(rb"X-Amz-Sig" rb"nature=[0-9a-fA-F]{16}"),
    "e-mail address": re.compile(rb"(?<![\w.%+-])[A-Za-z0-9][\w.%+-]*@(?!users\.noreply\.github\.com|example\.)(?:[A-Za-z0-9-]+\.)+(?:com|org|net|edu|in|io|ai)\b"),
}
TO_CLEAR = {
    "home folder": re.compile(rb"(?:/home/|/Users/|[A-Z]:\\\\?Users\\\\?)(?!user\b|you\b|runner\b|<)[A-Za-z][\w.-]+"),
}
# The names are in two parts, so that this file does not name a model itself.
HARDWARE = re.compile("|".join((
    r"(?<![\w-])(?:[AHBPV][1-9]00[A-Z]?|G[BH]?[23]00|L40" r"S|A10" r"G|A[2-6]000|K" r"80)(?!\w)",
    r"\b[RG]" r"TX[ -]?A?\d{4}", r"\b(?:Tes" r"la|GeFor" r"ce|Quad" r"ro) ?[A-Z]{0,3} ?\d{1,4}",
    r"\bGeFor" r"ce\b", r"\bNVIDIA (?:Tes" r"la|Quad" r"ro|Tit" r"an|TIT" r"AN)\b", r"\b(?:DG" r"X|HG" r"X|Jet" r"son)\b",
    r"\bGrace[ -](?:Hop" r"per|Black" r"well)\b", r"\bAMD (?:Rade" r"on|Inst" r"inct)\b", r"\b(?:Gau" r"di|Train" r"ium|Infer" r"entia) ?\d?\b",
    r"\bTPU[ -]?v\d\b", r"\bCore (?:i[3579]|Ultra)\b", r"\bGrav" r"iton\d?\b", r"\b(?:Mac Stu" r"dio|Mac [Mm]i" r"ni|iM" r"ac|Mac P" r"ro)\b",
    r"\bNVIDIA (?:[A-Z][A-Za-z]+ )?(?!R\d{1,2}\b)[A-Z]{1,2}\d{1,4}", r"\bMI[23]\d\d[AX]?\b",
    r"(?:\b(?:an?|one|two|the same|same|free|single|each|per|Kaggle|Colab|Modal)|\d ?(?:x|×|\\u00d7)) ?(?:[TLP]4|M[1-9])s?\b",
    r"\b(?:[TLP]4|M[1-9]) (?:GPUs?|runtime|case|x2|\(\d+(?:\.\d+)? (?:cores|GB))", r", [TLP]4\)",
    r"\b(?:EP" r"YC|Xe" r"on|Ryz" r"en|Threadrip" r"per|MacBo" r"ok)\b", r"\bApple M\d", r"\bM[1-9] (?:Pro|Max|Ultra)\b",
    r"\b(?:p[2-6]|g[4-7])[a-z]{0,2}\.(?:\d+x)?large\b")).encode("utf-8"))
# Some files use such a short word for something else, such as a test name. The layout lists those files.
SHORT = re.compile(rb"(?<![\w./#-])[TLP]4s?(?![\w-])")
PATH = re.compile(r"teams/(\d\d-[a-z0-9-]+)/([A-Za-z0-9_][A-Za-z0-9_./-]*)")


def git(root, *args):
    return subprocess.run(["git", "-C", root, *args], capture_output=True, check=True).stdout


def commit_of(root, name):
    return git(root, "rev-parse", "--verify", name + "^{commit}").decode().strip()


def tracked(root, commit="HEAD"):
    """{file: size} of the team folders at one commit."""
    out = {}
    for row in git(root, "ls-tree", "-r", "-l", "-z", commit, "--", "teams").decode("utf-8").split("\0"):
        if row:
            meta, path = row.split("\t", 1)
            out[path] = int(meta.split()[3]) if meta.split()[3].isdigit() else 0
    return out


def export(root, commit, paths, out):
    """Write the paths, as they are at the commit, below out. The bytes are those of the repository on every system."""
    cmd = ["git", "-C", root, "-c", "core.autocrlf=false", "-c", "core.eol=lf", "archive", commit, "--", *paths]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
        with tarfile.open(fileobj=p.stdout, mode="r|") as t:
            t.extractall(out, filter="data")
        p.stdout.read()  # the padding after the last file; without this git stops with a broken pipe
    if p.returncode:
        raise SystemExit(f"git archive failed for {commit}")


def select(layout, files):
    """(kept files, problems). A file is kept when one listed path holds it and no left-out list names it."""
    kept, problems = [], []
    left_out = {f for rows in layout.get("left_out", {}).values() for f in rows}
    problems += [f"left out and not on main: {f}" for f in sorted(left_out - set(files))]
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
    return sorted(f for f in set(kept) - left_out if not f.endswith(".pyc")), problems


def line_of(data, rx):
    """The number of the first line that matches, or 0."""
    m = rx.search(data)
    return data.count(b"\n", 0, m.start()) + 1 if m else 0


def read(root, f):
    with open(os.path.join(root, f), "rb") as h:
        return h.read()


def hardware(root, kept, short_ok=()):
    """Files that name a hardware model, with the first line. A file in short_ok uses the short words for something else."""
    out = [f"{f} is listed for a short word and does not go in" for f in sorted(set(short_ok) - set(kept))]
    for f in kept:
        data = read(root, f)
        short = 0 if f in short_ok or b"\0" in data[:8000] else line_of(data, SHORT)
        n = min((n for n in (line_of(data, HARDWARE), short) if n), default=0)
        if n:
            out.append(f"{f} line {n}")
    return out


def held_back(root, kept, rule):
    """Files that belong to held-back code: by their path, or code that defines or uses its parts."""
    if not rule:
        return []
    path, code, out = re.compile(rule["path"], re.I), re.compile(rule["code"].encode(), re.M), []
    for f in kept:
        if path.search(f):
            out.append(f"{f} (path)")
        elif f.endswith((".py", ".ipynb", ".c", ".cpp", ".cu", ".sh")):
            n = line_of(read(root, f), code)
            if n:
                out.append(f"{f} line {n}")
    return out


def large(root, kept, max_mb, allow):
    """Files over the limit, except those that are allowed by name and have the sha256 that the layout gives."""
    out = [f"{f} is allowed and does not go in" for f in sorted(set(allow) - set(kept))]
    for f in kept:
        if f in allow:
            if hashlib.sha256(read(root, f)).hexdigest() != allow[f]:
                out.append(f"{f} does not have the sha256 of the layout")
        elif os.path.getsize(os.path.join(root, f)) > max_mb * 1e6:
            out.append(f"{f} is over {max_mb} MB")
    return out


def scan(root, kept, kinds):
    """{kind: [file line n, ...]}. The line is named, never the text."""
    found = {}
    for f in kept:
        data = read(root, f)
        for kind, rx in kinds.items():
            n = line_of(data, rx)
            if n:
                found.setdefault(kind, []).append(f"{f} line {n}")
    return found


def scrub_rows(src, layout, kept):
    """[(team, file, what, line)] of the files that an owner team must clean. The line is 0 when Release found it by hand."""
    rows = []
    for why, files in layout.get("left_out", {}).items():
        for f in files:
            if why.startswith("a hardware name"):
                data = read(src, f) if os.path.isfile(os.path.join(src, f)) else b""
                rows.append((f.split("/")[1], f, "a hardware name", line_of(data, HARDWARE) or line_of(data, SHORT)))
            elif why.startswith("a person's name"):
                rows.append((f.split("/")[1], f, "a person's name", 0))
    for kind, found in scan(src, kept, TO_CLEAR).items():
        for r in found:
            f, n = r.rsplit(" line ", 1)
            rows.append((f.split("/")[1], f, f"a {kind} name", int(n)))
    return sorted(rows)


def scrub_text(rows, layout, commit, when):
    """The scrub list as Markdown: a count per team folder, then each file with what to clean and its line."""
    held = collections.Counter(f.split("/")[1] for why, files in layout.get("left_out", {}).items()
                               if why.startswith("held back") for f in files)
    kinds = ("a hardware name", "a person's name", "a home folder name")
    count = {t: collections.Counter(w for tt, _, w, _ in rows if tt == t) for t in layout["teams"]}
    out = ["# Scrub list of the public repository", "",
           f"**Date:** {when}", "**Owner of this file:** Release", "",
           f"`public_repo.py --scrub` wrote this list from main `{commit[:8]}`. Run it again for the current list.", "",
           "A file with a hardware name or a person's name stays out of the public repository until its owner team cleans it.",
           "Release then takes it off `layout.json`, and the checker lets it in. A home folder name does not keep a file out.",
           "The owner team still clears it.", "",
           "How to clean a file:", "",
           "- **A hardware name:** write the hardware type only, such as \"a 16 GB GPU\".",
           "- **A person's name:** write the name of the team, or leave the name out.",
           "- **A home folder name:** write a path from the repository root, or `<home>`.", "",
           "The line is the first one that the checker finds, so check the whole file. Release found the names of people by hand.",
           "Held-back files wait for TSAI's decision, not for a clean-up, so they are only counted here.", "",
           "| Team folder | Hardware names | Names of people | Home folder names | Held back, TSAI decides |",
           "|---|---:|---:|---:|---:|"]
    for t in sorted(layout["teams"]):
        out.append(f"| `{t}` | " + " | ".join(str(count[t][k]) for k in kinds) + f" | {held[t]} |")
    out.append("| **All** | " + " | ".join(str(sum(c[k] for c in count.values())) for k in kinds)
               + f" | {sum(held.values())} |")
    for t in sorted({r[0] for r in rows}):
        out += ["", f"## `{t}`", "", "| File | What to clean | Line |", "|---|---|---:|"]
        out += [f"| `{f[len('teams/' + t + '/'):]}` | {w} | {n or 'by hand'} |" for tt, f, w, n in rows if tt == t]
    return "\n".join(out) + "\n"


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


def build(root, kept, out, root_files, source=None):
    if os.path.exists(out) and os.listdir(out):
        raise SystemExit(f"{out} is not empty")
    os.makedirs(out, exist_ok=True)
    rows = []
    for f, src in [(f, f) for f in kept] + list(root_files.items()):
        os.makedirs(os.path.dirname(os.path.join(out, f)), exist_ok=True)
        shutil.copyfile(os.path.join(root, src), os.path.join(out, f))
        rows.append(f)
    if source:
        with open(os.path.join(out, "SOURCE_COMMIT"), "w", encoding="utf-8", newline="\n") as h:
            h.write(source)
        rows.append("SOURCE_COMMIT")
    with open(os.path.join(out, "SHA256SUMS"), "w", encoding="utf-8", newline="\n") as h:
        h.writelines(f"{hashlib.sha256(read(out, f)).hexdigest()}  {f}\n" for f in sorted(rows))
    return len(rows)


def smoke(built, commands):
    """Run on a copy of the built folder: every Python file compiles, and each command gives exit code 0."""
    bad = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        copy = os.path.join(d, "r")
        shutil.copytree(built, copy)
        count = 0
        for base, _, files in os.walk(copy):
            for f in (os.path.join(base, f) for f in files if f.endswith(".py")):
                count += 1
                try:
                    with warnings.catch_warnings(), open(f, "rb") as h:
                        warnings.simplefilter("ignore")
                        compile(h.read(), f, "exec")
                except (SyntaxError, ValueError) as e:
                    bad.append(f"{os.path.relpath(f, copy)} does not compile: {e}".replace(os.sep, "/"))
        print(f"smoke: {count} Python files, {len(bad)} do not compile")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        for cmd in commands:
            run = [sys.executable if c == "python" else c for c in cmd]
            try:
                r = subprocess.run(run, cwd=copy, env=env, capture_output=True, timeout=900)
                last = (r.stdout + r.stderr).decode("utf-8", "replace").strip().split("\n")[-1][:150]
                ok = r.returncode == 0
            except (OSError, subprocess.TimeoutExpired) as e:
                ok, last = False, type(e).__name__
            print(f"smoke: {'pass' if ok else 'FAIL'}  {' '.join(cmd)}")
            if not ok:
                bad.append(f"{' '.join(cmd)}: {last}")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=os.path.abspath(os.path.join(HERE, *[".."] * 4)))
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--layout", default=os.path.join(HERE, "layout.json"))
    ap.add_argument("--out", help="build the repository here; without it, nothing is written")
    ap.add_argument("--smoke", action="store_true", help="with --out: run the smoke tests of the layout")
    ap.add_argument("--list", action="store_true", help="print every finding")
    ap.add_argument("--scrub", help="also write the scrub list to this Markdown file")
    a = ap.parse_args(argv)
    with open(a.layout, "rb") as h:
        raw = h.read().replace(b"\r\n", b"\n")
    layout = json.loads(raw)
    commit = commit_of(a.root, a.commit)
    size = tracked(a.root, commit)
    kept, problems = select(layout, sorted(size))
    print(f"commit {commit}")
    print(f"main: {len(size)} files, {sum(size.values()) / 1e6:.1f} MB. Public: {len(kept)} files, {sum(size[f] for f in kept) / 1e6:.1f} MB")
    for t in sorted(layout["teams"]):
        k = [f for f in kept if f.startswith(f"teams/{t}/")]
        print(f"  {t:18} {len(k):5} files {sum(size[f] for f in k) / 1e6:7.1f} MB")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as src:
        paths = [f"teams/{t}/{p}" for t, row in layout["teams"].items() for p in row["take"]]
        on_main = index(size)
        paths += list(layout["root_files"].values())
        export(a.root, commit, sorted({p for p in paths if p in on_main}), src)
        has = index(kept)
        gap = outside(named_paths(read(src, layout["root_files"]["README.md"]).decode("utf-8")), has, on_main)
        needs = set()
        for f in kept:
            if f.startswith("teams/11-release/release/public_repo/"):
                continue  # the list of this tool names every path that stays out
            if f.endswith((".py", ".sh", ".sbatch", ".yaml", ".json")) and size[f] < 1e6:
                needs.update(outside(named_paths(read(src, f).decode("utf-8", "replace")), has, on_main))
        allow = layout.get("allow_large", {})
        big = large(src, kept, layout["max_file_mb"], allow)
        secret = [f"{k}: {r}" for k, rows in sorted(scan(src, kept, SECRETS).items()) for r in rows]
        names, head = hardware(src, kept, layout.get("short_words", ())), held_back(src, kept, layout.get("held_back"))
        for f in sorted(allow):
            print(f"allowed by name: {f}" + ("" if any(b.startswith(f + " ") for b in big) else ", sha256 ok"))
        for why, rows in sorted(layout.get("left_out", {}).items()):
            print(f"left out, {why}: {len(rows)} file(s)")
        for title, rows in (("layout problems", problems), ("hardware names (must be 0)", names),
                            ("held-back files (must be 0)", head), ("large files (must be 0)", big),
                            ("keys, signed links and e-mail addresses (must be 0)", secret),
                            ("paths that the README names and the public repository lacks", gap),
                            ("paths that kept code names and the public repository lacks", sorted(needs))):
            print(f"{title}: {len(rows)}")
            for r in rows if a.list else rows[:3]:
                print("   ", r)
        for kind, rows in sorted(scan(src, kept, TO_CLEAR).items()):
            print(f"to clear, {kind}: {len(rows)} file(s)")
            for r in rows if a.list else rows[:3]:
                print("   ", r)
        if a.scrub:
            when = datetime.datetime.fromtimestamp(int(git(a.root, "show", "-s", "--format=%ct", commit)), datetime.timezone.utc)
            rows = scrub_rows(src, layout, kept)
            with open(a.scrub, "w", encoding="utf-8", newline="\n") as h:
                h.write(scrub_text(rows, layout, commit, f"{when.day} {when:%b %Y}"))
            print(f"scrub list: {len(rows)} file(s) in {a.scrub}")
        failed = bool(problems or names or head or big or secret)
        if a.out and not failed:
            note = f"commit {commit}\nlayout.json sha256 {hashlib.sha256(raw).hexdigest()}\n"
            print(f"built {build(src, kept, a.out, layout['root_files'], note)} files with SHA256SUMS and SOURCE_COMMIT")
    if a.out and failed:
        print("not built")
    elif not a.out:
        print("dry run: nothing written")
    elif a.smoke:
        broken = smoke(a.out, layout.get("smoke", []))
        for b in broken:
            print("   ", b)
        failed = bool(broken)
    print("FAIL" if failed else "PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
