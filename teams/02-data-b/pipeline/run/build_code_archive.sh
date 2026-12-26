#!/bin/bash
# The reproducible code archive of a release (review a91c74fc: the launcher took CODE_FILE as an input with no recipe).
# usage: build_code_archive.sh REPO COMMIT OUT.tgz      (run from anywhere; REPO is a git checkout, COMMIT a full 40-hex commit it contains)
# It exports exactly the `teams` tree of COMMIT (git archive: no working-tree changes, no untracked files), writes teams/BUNDLE_COMMIT = COMMIT, and packs it with sorted names, fixed
# owner and times, normalised modes and an unstamped gzip (written with Python's tarfile, so it is the same on macOS and Linux), so the same commit gives the same bytes and the same sha256 on any machine. It prints `BUNDLE_COMMIT <commit>` and `CODE_SHA256 <sha256>`:
# the second is the manifest's identities.code_sha256. It refuses a tree that lacks the native shard reader (teams/06-performance/dataio/loader.py) and the run glue.
# Each file is the commit's own bytes: git archive writes through the builder's line-end settings, attributes and filters (core.autocrlf=true, the Git for Windows default,
# gave every text file CRLF, so the shell scripts did not run and the sha256 was not the one other machines build). core.autocrlf and core.eol are pinned, and every extracted
# file is hashed as a blob with no conversion and compared with COMMIT's tree: a file changed by an attribute or filter of this machine, missing or extra refuses the build.
set -euo pipefail
REPO=${1:?usage: build_code_archive.sh REPO COMMIT OUT.tgz}; COMMIT=${2:?}; OUT=${3:?}
case "$COMMIT" in [0-9a-f]*) [ ${#COMMIT} -eq 40 ] || { echo "refused: COMMIT must be 40 hex characters" >&2; exit 2; };; *) echo "refused: COMMIT must be 40 hex characters" >&2; exit 2;; esac
git -C "$REPO" cat-file -e "$COMMIT^{commit}" || { echo "refused: $COMMIT is not a commit of $REPO" >&2; exit 2; }
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
git -C "$REPO" -c core.autocrlf=false -c core.eol=lf archive --format=tar "$COMMIT" teams | tar -x -C "$W"
for need in teams/06-performance/dataio/loader.py teams/02-data-b/pipeline/run/run_manifest.py teams/02-data-b/pipeline/stream_v1.py teams/01-data-a/shards/shard_writer.py; do
  [ -f "$W/$need" ] || { echo "refused: $need is not in $COMMIT" >&2; exit 2; }
done
python3 -I - "$REPO" "$COMMIT" "$W" <<'PY'
import os, subprocess, sys
repo, commit, w = sys.argv[1:4]
ls = subprocess.run(["git", "-C", repo, "ls-tree", "-r", "-z", commit, "--", "teams"], capture_output=True, check=True).stdout
entries = [e.split(b"\t", 1) for e in ls.split(b"\0") if e]  # b"<mode> <type> <oid>", path
want = {path.decode(): meta.split()[2].decode() for meta, path in entries if meta.split()[0] in (b"100644", b"100755")}  # the regular files
have = sorted(os.path.relpath(os.path.join(d, f), w) for d, _, fs in os.walk(os.path.join(w, "teams")) for f in fs if not os.path.islink(os.path.join(d, f)))
oids = subprocess.run(["git", "-C", repo, "hash-object", "--no-filters", "--stdin-paths"], input="".join(os.path.join(w, x) + "\n" for x in have),
                      capture_output=True, check=True, text=True).stdout.split()
got = dict(zip(have, oids))
if got != want:  # one comparison in C; the lists below are made only for the refusal
    changed = sorted(x for x in want.keys() & got.keys() if got[x] != want[x])
    missing, extra = sorted(want.keys() - got.keys()), sorted(got.keys() - want.keys())
    print(f"refused: the extracted tree is not {commit}'s: {len(changed)} file(s) changed, {len(missing)} missing, {len(extra)} extra (first: {(changed + missing + extra)[0]}); "
          "git archive applied an attribute or filter of this machine (core.attributesFile, .git/info/attributes, a smudge filter, export-ignore)", file=sys.stderr)
    sys.exit(2)
PY
printf %s "$COMMIT" > "$W/teams/BUNDLE_COMMIT"
python3 -I - "$W" "$OUT" <<'PY'
import gzip, io, os, sys, tarfile
w, out = sys.argv[1:3]
names = []
for d, ds, fs in os.walk(os.path.join(w, "teams")):
    ds.sort()
    names += [os.path.join(d, x) for x in ds + sorted(fs)]
names.sort()
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as t:
    t.add(os.path.join(w, "teams"), arcname="teams", recursive=False, filter=lambda i: (setattr(i, "uid", 0) or setattr(i, "gid", 0) or setattr(i, "uname", "") or setattr(i, "gname", "") or setattr(i, "mtime", 1767225600) or setattr(i, "mode", 0o755) or i))
    for n in names:
        a = os.path.relpath(n, w)
        def norm(i, n=n):
            i.uid = i.gid = 0; i.uname = i.gname = ""; i.mtime = 1767225600
            i.mode = 0o755 if (i.isdir() or os.access(n, os.X_OK)) else 0o644
            return i
        t.add(n, arcname=a, recursive=False, filter=norm)
with open(out, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as g:
    g.write(buf.getvalue())
PY
echo "BUNDLE_COMMIT $COMMIT"; echo "CODE_SHA256 $(python3 -I -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$OUT")"
