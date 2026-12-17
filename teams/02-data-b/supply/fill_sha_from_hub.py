"""Fill the blank sha256 of a file list from the Hub's own LFS object ids (one tree listing per dataset, revision and folder).
usage: python3 -I fill_sha_from_hub.py FILE.csv [--dry-run]. Needs network. A row is changed only when the Hub lists its path with an LFS sha256 and the size matches the
row's bytes; any other blank row is reported and left blank (admission then still refuses it). Gated sets list their files without a token."""
import csv, json, re, sys, urllib.parse, urllib.request
from collections import defaultdict


def tree(hub_id, rev, folder):
    url = f"https://huggingface.co/api/datasets/{hub_id}/tree/{rev}/{urllib.parse.quote(folder)}?recursive=true&expand=false"
    out = []
    try:   # a gated set lists its LFS hashes masked (asterisks) without a login: use the login stored on this machine (never printed)
        from huggingface_hub import get_token
        head = {"Authorization": "Bearer " + get_token()} if get_token() else {}
    except ImportError:
        head = {}
    while url:
        with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=120) as r:
            out += json.load(r)
            nxt = r.headers.get("Link", "")
        url = nxt.split("<")[1].split(">")[0] if 'rel="next"' in nxt else None
    return out


def main(argv):
    path, dry = argv[0], "--dry-run" in argv
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    cols = list(rows[0])
    need = defaultdict(list)
    for r in rows:
        if not r["sha256"]:
            need[(r["hub_id"], r["revision"], r["path"].split("/")[0] if "/" in r["path"] else "")].append(r)
    done = left = 0
    for (hub, rev, folder), rs in need.items():
        lfs = {x["path"]: x for x in tree(hub, rev, folder) if x.get("type") == "file"}
        for r in rs:
            x = lfs.get(r["path"]); oid = ((x or {}).get("lfs") or {}).get("oid", "")
            if x and re.fullmatch(r"[0-9a-f]{64}", oid) and str(x.get("size")) == str(r["bytes"]):
                r["sha256"] = oid; done += 1
            else:
                left += 1
    print(f"{path}: filled {done}, left blank {left}")
    if not dry:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1:])
