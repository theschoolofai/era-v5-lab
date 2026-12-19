"""Check the control bundles (FL-002, G1). Exit 0 only when every required pack is present, sealed and consistent.

  python3 -I check_control.py --manifest run_manifest.json [--trusted-sha256 S] control-east.tgz control-west.tgz   (the production check)
  python3 -I check_control.py --caps caps.csv control-east.tgz [control-west.tgz]                                   (a rehearsal check, no manifest)

What it refuses (each one was a pass before the 17 Dec review): an empty bundle, a required pack that is in no bundle, an admission manifest that
is not sealed (digest, parts), a queue part whose record differs from the admitted record, a verify sample that is not this queue's, a pack in two
bundles, a queue that is not the manifest's queue (stale). It uses the real validators of the registry and of Data A's verify_sample.py.
"""
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_manifest as rm  # noqa: E402


def check_standalone(path):
    """(problems, {pack: parts}) of one bundle without a manifest: each listed pack is validated with the real validators."""
    try:
        listed, content = rm.read_bundle(path)
    except (rm.ManifestRefused, tarfile.TarError, OSError) as e:
        return [f"{path}: {e}"], {}
    problems, packs = [], {}
    if not listed:
        problems.append(f"{path}: PACKS.txt lists no pack (an empty bundle)")
    if len(set(listed)) != len(listed):
        problems.append(f"{path}: PACKS.txt lists a pack twice")
    for p in dict.fromkeys(listed):
        problems += rm.validate_pack_content(p, content[p])
        if content[p]["queue"]:
            try:
                packs[p] = len(rm.queue_lines(content[p]["queue"]))
            except ValueError:
                problems.append(f"{p}: queue.jsonl is not JSON lines")
    return problems, packs


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="check_control.py", add_help=True, allow_abbrev=False)
    ap.add_argument("--manifest")
    ap.add_argument("--trusted-sha256")
    ap.add_argument("--caps")
    ap.add_argument("bundles", nargs="*")
    try:
        ns = ap.parse_args(list(argv))
    except SystemExit:
        return 2                                # a misspelt flag is a refusal, never a silent run without the trusted pin
    opt = {f"--{k.replace('_', '-')}": v for k, v in (("manifest", ns.manifest), ("trusted_sha256", ns.trusted_sha256), ("caps", ns.caps)) if v is not None}
    paths = [a for a in ns.bundles if a.endswith(".tgz")]
    if len(paths) != len(ns.bundles) or not paths:
        print("usage: check_control.py (--manifest M [--trusted-sha256 S] | --caps CAPS.csv) bundle.tgz [bundle.tgz]", file=sys.stderr)
        return 2
    bad = 0
    if "--manifest" in opt:
        try:
            m = rm.load(opt["--manifest"], opt.get("--trusted-sha256"))
        except (rm.ManifestRefused, OSError, ValueError) as e:
            print(f"refused: {e}")
            print("CONTROL_CHECK FAIL")
            return 1
        by_region = {}
        for p in paths:
            region = "west" if "west" in Path(p).name else "east"
            by_region[region] = p
        problems = rm.check(m, by_region)
        for pr in problems[:50]:
            print("  PROBLEM", pr)
        print(f"manifest {m['digest'][:12]}: {m['totals']['packs']} packs, {m['totals']['parts']} parts, {len(problems)} problems")
        bad = len(problems)
    elif "--caps" in opt:
        seen, allp = {}, {}
        for path in paths:
            problems, packs = check_standalone(path)
            for p in packs:
                if p in seen:
                    problems.append(f"{p}: in both {seen[p]} and {path}")
                seen[p] = path
            allp.update(packs)
            bad += len(problems)
            print(f"{path}: {len(packs)} packs, {sum(packs.values())} parts, {len(problems)} problems")
            for pr in problems[:30]:
                print("  PROBLEM", pr)
        queued = rm.queued_packs(opt["--caps"])
        missing = [p for p in queued if p not in seen]
        extra = [p for p in seen if p not in queued]
        print(f"caps: {len(queued)} queued packs, {len(missing)} not in any bundle: {missing}")
        if missing or extra:
            for p in missing:
                print("  PROBLEM", f"{p}: queued in the caps file, in no bundle")
            for p in extra:
                print("  PROBLEM", f"{p}: in a bundle, not queued in the caps file")
            bad += len(missing) + len(extra)
    else:
        print("refused: give --manifest (production) or --caps (rehearsal); a bundle alone has no list of what it must hold", file=sys.stderr)
        return 2
    print("CONTROL_CHECK", "FAIL" if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
