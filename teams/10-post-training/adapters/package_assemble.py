"""Generate the packaged acceptance runner, its helpers, the table builder and the top-level evidence aliases from ONE pinned source snapshot, and verify a
package against that snapshot. Nothing in a package is copied by hand.

    python3 package_assemble.py assemble --source ROOT --out EMPTY_DIR --table CURRENT_TABLE.csv --sidecar CURRENT_TABLE.sidecar.json [--launcher]
    python3 package_assemble.py verify   --source ROOT --package DIR            exit 2 and list every mismatched, missing or unmanifested copy

`assemble` writes scripts/run_checks.py (an exact copy of the source runner, or with --launcher the launcher into the pinned source),
scripts/post_adapters.py, checks/build_table.py, the aliases CHECK_TABLE_70_EVIDENCE.csv and CHECK_TABLE_70_EVIDENCE.sidecar.json (byte copies of the
current table and sidecar) and PACKAGE_MANIFEST.json (the sha256 of each). It refuses a sidecar that was not built by this source's builder, and a
folder that is not empty. `verify` re-derives every expected hash from the source and the manifest and also finds any other run_checks.py,
post_adapters.py or build_table.py copy anywhere in the package.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ADAPTERS = Path("teams/10-post-training/adapters")
MANIFEST = "PACKAGE_MANIFEST.json"
ALIASES = {"CHECK_TABLE_70_EVIDENCE.csv": "table", "CHECK_TABLE_70_EVIDENCE.sidecar.json": "sidecar"}
GENERATED = {"scripts/run_checks.py": "run_checks.py", "scripts/post_adapters.py": "post_adapters.py", "checks/build_table.py": "build_table.py"}
GUARDED_NAMES = ("run_checks.py", "post_adapters.py", "build_table.py")
LAUNCHER_MARKER = "LAUNCHER_INTO_PINNED_SOURCE"


def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _src(source, name) -> Path:
    p = Path(source) / ADAPTERS / name
    if not p.is_file():
        raise SystemExit(f"source {source}: {ADAPTERS / name} not found")
    return p


def assemble(source, out, table, sidecar, launcher: bool = False) -> dict:
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out}: the target folder must be empty: a package is generated, never merged into an existing one")
    side = json.loads(Path(sidecar).read_text(encoding="utf-8"))
    builder = _sha(_src(source, "build_table.py"))
    if side.get("builder_sha256") != builder:
        raise SystemExit(f"{sidecar}: builder_sha256 {side.get('builder_sha256')!r} is not this source's build_table.py ({builder}): regenerate the table with the pinned builder")
    files = {}
    for rel, name in GENERATED.items():
        src = _src(source, "launch_checks.py" if (launcher and name == "run_checks.py") else name)
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        files[rel] = _sha(dst)
    for alias, kind in ALIASES.items():
        shutil.copyfile(table if kind == "table" else sidecar, out / alias)
        files[alias] = _sha(out / alias)
    manifest = {"schema": "check-package-manifest/1", "runner": "launcher" if launcher else "exact-copy", "builder_sha256": builder, "files": files}
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify(source, package) -> list[dict]:
    """Every generated file equals what the source (or the manifest, for the aliases) says it must be; no other copy of a guarded script exists."""
    package = Path(package)
    mp = package / MANIFEST
    if not mp.is_file():
        return [{"file": MANIFEST, "problem": "missing: the package has no manifest, so it was not generated from a source snapshot"}]
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    bad = []
    for rel, name in GENERATED.items():
        want_src = "launch_checks.py" if (manifest.get("runner") == "launcher" and name == "run_checks.py") else name
        want = _sha(_src(source, want_src))
        f = package / rel
        if not f.is_file():
            bad.append({"file": rel, "problem": "missing"})
        elif _sha(f) != want:
            bad.append({"file": rel, "problem": "differs from the pinned source", "package_sha256": _sha(f), "source_sha256": want})
    for alias in ALIASES:
        f = package / alias
        if not f.is_file():
            bad.append({"file": alias, "problem": "missing"})
        elif _sha(f) != manifest["files"].get(alias):
            bad.append({"file": alias, "problem": "differs from the manifest", "package_sha256": _sha(f), "manifest_sha256": manifest["files"].get(alias)})
    known = {str(package / rel) for rel in GENERATED}
    for name in GUARDED_NAMES:
        for f in sorted(package.rglob(name)):
            if str(f) not in known:
                bad.append({"file": str(f.relative_to(package)), "problem": "an unmanifested copy of a guarded script"})
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("assemble")
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--table", required=True)
    p.add_argument("--sidecar", required=True)
    p.add_argument("--launcher", action="store_true")
    v = sub.add_parser("verify")
    v.add_argument("--source", required=True)
    v.add_argument("--package", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "assemble":
        print(json.dumps(assemble(a.source, a.out, a.table, a.sidecar, a.launcher), indent=1))
        return 0
    bad = verify(a.source, a.package)
    print(json.dumps({"mismatches": bad}, indent=1))
    return 2 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
