"""Checks the commit hashes in each team's Lab 5 evidence list (G11 Release).

TSAI asked for this check in the review of #1053: every hash in a team's `lab5_evidence.md` resolves to a commit
on main, or to the head of the pull request named in the same table cell.

What counts as a hash: inline code of 7 to 40 hex characters, such as `3dafa047`. Inline code right after "sha256"
(or "sha1", "md5", "set_sha256") is a file hash, and inline code right after "version" is a notebook or package
version. Neither is a commit, so both are skipped. Each table cell is checked on its own. A line outside a table
counts as one cell.

A short hash can be all digits, such as `1234567`. Such a value is checked like any other hash. Only when it is not
a commit at all is it skipped, as it is then a number, such as a date. The summary line counts these skips.

Each hash gets one result:
  main       the commit is on main
  pr-head    the commit is the head of an open pull request named in the same cell (#1097, or a /pull/1097 link)
  pr-merged  the commit is the head of a named pull request that has merged, but it is not on main, as after a
             squash merge. The error names the merge commit to cite                                      (error)
  pr-old     the commit is in a named pull request, but that pull request has moved on or merged         (error)
  unknown    none of the above                                                                           (error)
  skipped    all digits, and not a commit: a number, not a hash

Usage:
    python check_evidence_hashes.py [file ...] [--main-ref upstream/main] [--repo theschoolofai/era-v5-lab] [--all]
With no file, it checks every lab5_evidence.md under teams/, at any depth. --all prints every hash, not only
the errors. Run it from the repository root, with main fetched: it uses git for main, and the GitHub API for the
heads of pull requests. The token comes from GITHUB_TOKEN or GH_TOKEN, or from `gh auth token`. Without one, the
API still answers, with a lower rate limit.

Exit code: 0 when every hash resolves, 1 when one does not, 2 when the check itself cannot run.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

HASH = re.compile(r"`([0-9a-fA-F]{7,40})`")
SKIP_AFTER = ("sha256", "sha1", "md5", "set_sha256", "version")
ERRORS = ("pr-merged", "pr-old", "unknown")
PR_REF = re.compile(r"(?:/pull/|#)(\d+)\b")


def cells(line):
    """The table cells of a line, or the whole line when it is not a table row."""
    text = line.strip()
    if text.startswith("|") and text.endswith("|") and len(text) > 1:
        return text[1:-1].split("|")
    return [line]


def find_hashes(text):
    """Yield (line number, hash, pull requests named in the same cell, all digits) for each hash in the text."""
    for number, line in enumerate(text.splitlines(), start=1):
        for cell in cells(line):
            prs = sorted({int(n) for n in PR_REF.findall(cell)})
            for match in HASH.finditer(cell):
                value = match.group(1).lower()
                before = cell[:match.start()].rstrip().lower()
                if before.endswith(SKIP_AFTER):
                    continue
                yield number, value, prs, value.isdigit()


def classify(value, prs, on_main, pr_head, pr_commits, pr_merge=lambda pr: None, digits=False):
    """Return (result, detail) for one hash. The functions are passed in so that tests need no git or API."""
    result, detail = _classify(value, prs, on_main, pr_head, pr_commits, pr_merge)
    if digits and result == "unknown":
        return "skipped", "all digits, and not a commit"
    return result, detail


def _classify(value, prs, on_main, pr_head, pr_commits, pr_merge):
    if on_main(value):
        return "main", ""
    for pr in prs:
        head = pr_head(pr)
        if head and head.startswith(value):
            merged = pr_merge(pr)
            if merged:
                return "pr-merged", f"the head of #{pr}, which merged as `{merged[:8]}`: cite that commit"
            return "pr-head", f"#{pr}"
    for pr in prs:
        if any(sha.startswith(value) for sha in pr_commits(pr)):
            merged = pr_merge(pr)
            if merged:
                return "pr-old", f"in #{pr}, which merged as `{merged[:8]}`: cite that commit"
            return "pr-old", f"in #{pr}, whose head is now `{(pr_head(pr) or '')[:8]}`"
    merges = [f"#{pr} merged as `{pr_merge(pr)[:8]}`" for pr in prs if pr_merge(pr)]
    if merges:
        return "unknown", "not on main, and not in the pull request. " + "; ".join(merges)
    if prs:
        return "unknown", "not on main, and not in " + ", ".join(f"#{p}" for p in prs)
    return "unknown", "not on main, and the cell names no pull request"


class Git:
    def __init__(self, main_ref):
        self.main_ref = main_ref

    def _run(self, *args):
        return subprocess.run(["git", *args], capture_output=True, text=True)

    def check_ref(self):
        return self._run("rev-parse", "--verify", "--quiet", self.main_ref).returncode == 0

    def on_main(self, value):
        full = self._run("rev-parse", "--verify", "--quiet", value + "^{commit}")
        if full.returncode != 0:
            return False
        return self._run("merge-base", "--is-ancestor", full.stdout.strip(), self.main_ref).returncode == 0


class GitHub:
    def __init__(self, repo):
        self.repo = repo
        self.token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or self._gh_token()
        self.heads = {}
        self.merges = {}
        self.commits = {}

    @staticmethod
    def _gh_token():
        try:
            out = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return ""
        return out.stdout.strip() if out.returncode == 0 else ""

    def _get(self, path):
        request = urllib.request.Request(f"https://api.github.com/repos/{self.repo}/{path}")
        request.add_header("Accept", "application/vnd.github+json")
        if self.token:
            request.add_header("Authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            raise

    def pr_head(self, pr):
        if pr not in self.heads:
            data = self._get(f"pulls/{pr}")
            self.heads[pr] = data["head"]["sha"] if data else None
            self.merges[pr] = data.get("merge_commit_sha") if data and data.get("merged_at") else None
        return self.heads[pr]

    def pr_merge(self, pr):
        self.pr_head(pr)
        return self.merges[pr]

    def pr_commits(self, pr):
        if pr not in self.commits:
            shas = []
            for page in range(1, 4):
                data = self._get(f"pulls/{pr}/commits?per_page=100&page={page}") or []
                shas += [item["sha"] for item in data]
                if len(data) < 100:
                    break
            self.commits[pr] = shas
        return self.commits[pr]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check the commit hashes in the Lab 5 evidence lists.")
    parser.add_argument("files", nargs="*")
    parser.add_argument("--main-ref", default="origin/main")
    parser.add_argument("--repo", default="theschoolofai/era-v5-lab")
    parser.add_argument("--all", action="store_true", help="print every hash, not only the errors")
    args = parser.parse_args(argv)

    files = args.files or sorted(glob.glob(os.path.join("teams", "**", "lab5_evidence.md"), recursive=True))
    if not files:
        print("error: no evidence file found. Run from the repository root, or name the files.")
        return 2
    git = Git(args.main_ref)
    if not git.check_ref():
        print(f"error: `{args.main_ref}` is not a git ref here. Fetch main first, or pass --main-ref.")
        return 2
    github = GitHub(args.repo)

    total = errors = skipped = 0
    for path in files:
        try:
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
        except OSError as error:
            print(f"{path}: error: cannot read the file ({error})")
            errors += 1
            continue
        for number, value, prs, digits in find_hashes(text):
            result, detail = classify(value, prs, git.on_main, github.pr_head, github.pr_commits, github.pr_merge,
                                      digits)
            if result == "skipped":
                skipped += 1
            else:
                total += 1
            bad = result in ERRORS
            errors += bad
            if bad or args.all:
                kind = "error" if bad else ("skipped" if result == "skipped" else "ok")
                print(f"{path}:{number}: {kind}: `{value}` {result}" + (f" ({detail})" if detail else ""))
    print(f"{len(files)} file(s), {total} hash(es), {errors} error(s), {skipped} all-digit value(s) skipped")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
