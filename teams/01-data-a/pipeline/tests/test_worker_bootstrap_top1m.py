"""worker_bootstrap_top1m.sh on made-up files in the shapes TSAI ships (no real dictionary or encoder, no network): the one
archive of 8 Dec 2026 (BUNDLE_URI: a top folder with dictionary/, byte_table/, supertok_enc_v2_linux_x86_64 and
BUNDLE_SHA256SUMS.txt) and the three separate files (DICT_URI, ENC_URI, BYTE_TABLE_URI) must land at the same paths
and pass the same checks; a wrong archive, a changed file or a missing pin stops it. FETCH=cp stands in for the S3 copy.
The encoder is a shell script that writes the golden ids.

  python -m pytest teams/01-data-a/pipeline/tests/test_worker_bootstrap_top1m.py -q
"""
import hashlib
import os
import shutil
import subprocess
import tarfile

import pytest

from conftest import PIPELINE

BOOT = PIPELINE / "worker_bootstrap_top1m.sh"
VERSION = "v5p-top1m-indic3-forced6-2026-12-06"
GOLDEN = b"golden-ids"
ENCODER = '#!/bin/sh\n# docs unit TOKENIZER IN OUT THREADS TABLES: writes the golden ids to OUT\nprintf "golden-ids" > "$5"\n'

pytestmark = pytest.mark.skipif(not all(shutil.which(t) for t in ("bash", "sha256sum", "tar")), reason="needs bash, sha256sum and tar")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sums(folder, name, header=""):
    """A sha256sum -c file of every file below folder (but itself), paths relative to it."""
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != name)
    (folder / name).write_text(header + "".join(f"{sha(p)}  {p.relative_to(folder).as_posix()}\n" for p in files))


def make_dictionary(d):
    (d / "golden").mkdir(parents=True)
    (d / "tables").mkdir()
    (d / "tokenizer_p1536.json").write_text('{"model": "made up"}\n')
    (d / "golden" / "golden_in.jsonl").write_text('{"text": "a"}\n')
    (d / "golden" / "golden_ids.sha256").write_text(f"{hashlib.sha256(GOLDEN).hexdigest()}  golden_ids.bin\n")
    (d / "tables" / "units.bin").write_bytes(b"\x00\x01")
    (d / "MANIFEST.json").write_text('{"dictionary_sha256": "d1c7"}\n')
    sums(d, "SHA256SUMS")


def make_byte_table(b):
    b.mkdir(parents=True)
    for name, data in (("byte_table_lengths.u8", b"\x01"), ("byte_table_bytes.bin", b"ab"), ("byte_table_offsets.u32", b"\x00\x00\x00\x00")):
        (b / name).write_bytes(data)
    sums(b, "byte_table.sha256", header="# byte table\n")


def make_share(share):
    make_dictionary(share / "dictionary")
    make_byte_table(share / "byte_table")
    enc = share / "supertok_enc_v2_linux_x86_64"
    enc.write_text(ENCODER)
    enc.chmod(0o755)
    sums(share, "BUNDLE_SHA256SUMS.txt")
    return share


def tar_gz(out, folder, arcname):
    with tarfile.open(out, "w:gz") as t:
        t.add(folder, arcname=arcname)
    return out


@pytest.fixture
def made(tmp_path):
    share = make_share(tmp_path / "src" / "indic3_share")
    env = {"PATH": os.environ["PATH"], "FETCH": "cp", "DICTIONARY_SHA256": "d1c7",
           "ENC_SHA256": sha(share / "supertok_enc_v2_linux_x86_64"), "BYTE_TABLE_SHA256": sha(share / "byte_table" / "byte_table.sha256")}
    return tmp_path, share, env


def boot(env, dest, **extra):
    return subprocess.run(["bash", str(BOOT)], env={**env, "DEST": str(dest), **extra}, capture_output=True, text=True)


def tree(dest):
    """{path: sha256} of every file the bootstrap left."""
    return {p.relative_to(dest).as_posix(): sha(p) for p in sorted(dest.rglob("*")) if p.is_file()}


def bundle_run(tmp, env, archive, **extra):
    return boot(env, tmp / "dest", BUNDLE_URI=str(archive), BUNDLE_SHA256=extra.pop("BUNDLE_SHA256", sha(archive)), **extra)


def test_the_one_archive_and_the_three_files_land_at_the_same_paths(made):
    tmp, share, env = made
    archive = tar_gz(tmp / "bundle.tar.gz", share, "indic3_share")
    r = bundle_run(tmp, env, archive)
    assert r.returncode == 0, r.stderr
    assert f"dir {tmp / 'dest' / f'top1m-{VERSION}'}" in r.stdout
    # the three-file way, from the same files
    dict_tar = tar_gz(tmp / "dictionary.tar.gz", share / "dictionary", f"top1m-{VERSION}")
    bt_tar = tar_gz(tmp / "byte_table.tar.gz", share / "byte_table", ".")
    r3 = boot(env, tmp / "dest3", DICT_URI=str(dict_tar), DICT_ARCHIVE_SHA256=sha(dict_tar),
              ENC_URI=str(share / "supertok_enc_v2_linux_x86_64"), BYTE_TABLE_URI=str(bt_tar))
    assert r3.returncode == 0, r3.stderr
    got = tree(tmp / "dest")
    assert got == tree(tmp / "dest3")
    assert {"supertok_enc", "byte_table/byte_table.sha256", f"top1m-{VERSION}/MANIFEST.json"} <= set(got)
    assert not (tmp / "dest" / "dl").exists()


def test_an_archive_without_a_top_folder_is_found_too(made):
    tmp, share, env = made
    r = bundle_run(tmp, env, tar_gz(tmp / "flat.tar.gz", share, "."))
    assert r.returncode == 0, r.stderr


def test_a_wrong_archive_a_changed_file_or_no_sums_file_stops_it(made):
    """The runs share one DEST, as reruns on a node would: a stopped run must not leave files the next run reads."""
    tmp, share, env = made
    archive = tar_gz(tmp / "bundle.tar.gz", share, "indic3_share")
    assert bundle_run(tmp, env, archive, BUNDLE_SHA256="0" * 64).returncode != 0
    (share / "byte_table" / "byte_table_bytes.bin").write_bytes(b"changed")      # BUNDLE_SHA256SUMS.txt no longer matches
    assert bundle_run(tmp, env, tar_gz(tmp / "changed.tar.gz", share, "indic3_share")).returncode != 0
    (share / "BUNDLE_SHA256SUMS.txt").unlink()
    r = bundle_run(tmp, env, tar_gz(tmp / "nosums.tar.gz", share, "indic3_share"))
    assert r.returncode != 0 and "no BUNDLE_SHA256SUMS.txt" in r.stderr


def test_the_pins_still_apply_to_the_archive(made):
    tmp, share, env = made
    archive = tar_gz(tmp / "bundle.tar.gz", share, "indic3_share")
    assert bundle_run(tmp, env, archive, ENC_SHA256="0" * 64).returncode != 0
    r = bundle_run(tmp, env, archive, DICTIONARY_SHA256="other")
    assert r.returncode != 0 and "dictionary sha256 d1c7, expected other" in r.stderr
    r = bundle_run(tmp, {k: v for k, v in env.items() if k != "BYTE_TABLE_SHA256"}, archive)
    assert r.returncode != 0 and "BYTE_TABLE_SHA256" in r.stderr


def test_an_https_link_goes_to_curl_on_stdin_not_as_an_argument():
    text = BOOT.read_text(encoding="utf-8")
    line = next(ln for ln in text.splitlines() if ln.strip().startswith("https://*)"))
    assert "-K -" in line and '"$1"' not in line.split("|", 1)[1]


def test_a_rerun_leaves_exactly_the_release_both_ways(made):
    """SHA256SUMS and byte_table.sha256 check only the files they list, so a file left in the dictionary or byte table folder by an earlier run
    would stay unnoticed: both folders are emptied before the copy (archive) or the unpack (three files)."""
    tmp, share, env = made
    archive = tar_gz(tmp / "bundle.tar.gz", share, "indic3_share")
    dict_tar = tar_gz(tmp / "dictionary.tar.gz", share / "dictionary", f"top1m-{VERSION}")
    bt_tar = tar_gz(tmp / "byte_table.tar.gz", share / "byte_table", ".")
    three = dict(DICT_URI=str(dict_tar), DICT_ARCHIVE_SHA256=sha(dict_tar), ENC_URI=str(share / "supertok_enc_v2_linux_x86_64"), BYTE_TABLE_URI=str(bt_tar))
    for name, run in (("archive", lambda dest: boot(env, dest, BUNDLE_URI=str(archive), BUNDLE_SHA256=sha(archive))),
                      ("three files", lambda dest: boot(env, dest, **three))):
        dest = tmp / f"dest-{name.replace(' ', '-')}"
        first = run(dest)
        assert first.returncode == 0, (name, first.stderr)
        release = tree(dest)
        (dest / f"top1m-{VERSION}" / "stray.json").write_text("{}")
        (dest / f"top1m-{VERSION}" / "tables" / "old.bin").write_bytes(b"old")
        (dest / "byte_table" / "stray.bin").write_bytes(b"old")
        again = run(dest)
        assert again.returncode == 0, (name, again.stderr)
        assert tree(dest) == release, name


def test_a_uri_with_a_line_break_is_refused_before_anything_is_fetched(made, tmp_path):
    """curl reads the link from a config line on stdin: a line break would start another option, so such a URI is refused, and not printed."""
    tmp, share, env = made
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    marker = tmp_path / "curl-ran"
    (bin_dir / "curl").write_text(f"#!/bin/sh\ntouch {marker}\nexit 1\n")
    (bin_dir / "curl").chmod(0o755)
    env = {**env, "PATH": f"{bin_dir}:{env['PATH']}"}
    for uri in ("https://example.invalid/a?sig=x\n-o /tmp/elsewhere", "https://example.invalid/a\r\nheader = \"x: y\"", str(tmp / "bundle.tar.gz") + "\nx"):
        r = boot(env, tmp / "dest-nl", BUNDLE_URI=uri)
        assert r.returncode != 0 and "line break" in r.stderr
        assert "sig=x" not in r.stderr and "example.invalid" not in r.stderr
    assert not marker.exists()
