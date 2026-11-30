r"""Pack R2's download: ke2_r2_heldout_text.tar and SHA256SUMS, byte for byte the same on every run.

    python -I teams/01-data-a/ke2/pack_r2_release.py out/ke2_r2 out/ke2_r2_checks out/ke2_r2_release

The tar holds ke2_r2/<lane>/docs.parquet (four lanes), ke2_r2/r2_summary.json and ke2_r2/heldout_checks.json, in
sorted order, as USTAR with mtime 0, uid and gid 0, no owner names and mode 644, so its sha256 depends only on the
files. SHA256SUMS lists each member's sha256 and the tar's, in `sha256sum -c` form.
"""
import hashlib, io, sys, tarfile
from pathlib import Path

LANES = ("code-adjacent", "english", "math", "science")


def members(r2, checks):
    m = [(f"ke2_r2/{lane}/docs.parquet", Path(r2) / lane / "docs.parquet") for lane in LANES]
    m += [("ke2_r2/r2_summary.json", Path(r2) / "r2_summary.json"),
          ("ke2_r2/heldout_checks.json", Path(checks) / "heldout_checks.json")]
    return sorted(m)


def pack(items, tar_path):
    with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as t:
        for name, path in items:
            data = Path(path).read_bytes()
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode, info.uid, info.gid, info.uname, info.gname = len(data), 0, 0o644, 0, 0, "", ""
            t.addfile(info, io.BytesIO(data))


def main(argv=None):
    r2, checks, out = (Path(x) for x in (argv or sys.argv[1:]))
    out.mkdir(parents=True, exist_ok=True)
    items = members(r2, checks)
    tar = out / "ke2_r2_heldout_text.tar"
    pack(items, tar)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    lines = [f"{sha(p)}  {name}" for name, p in items] + [f"{sha(tar)}  {tar.name}"]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(f"{tar} {tar.stat().st_size} bytes sha256 {sha(tar)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
