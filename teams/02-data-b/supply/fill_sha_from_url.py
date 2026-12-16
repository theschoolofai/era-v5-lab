"""Fill the blank sha256 of file-list rows whose url is not on the Hub (HPLT) by streaming each file once.
usage: python3 -I fill_sha_from_url.py FILE.csv [--dry-run] [--results RESULTS.txt]
Without --results the file is streamed from its url. With --results the hashes come from a text file of lines `path sha256 bytes` that a download on another machine wrote
(`curl URL | tee >(wc -c) | sha256sum`). A row is changed only when the url host is not huggingface.co, the sha256 is blank and the byte count equals the row's bytes; any other
row is left as it is and reported."""
import csv, hashlib, sys, urllib.request


def host(url):
    return url.split("//", 1)[-1].split("/", 1)[0].lower()


def stream_hash(url):
    h, n = hashlib.sha256(), 0
    with urllib.request.urlopen(url, timeout=300) as r:
        for block in iter(lambda: r.read(1 << 20), b""):
            h.update(block); n += len(block)
    return h.hexdigest(), n


def fill(rows, results=None, hasher=stream_hash):
    """Returns (changed, notes). `results` maps path -> (sha256, bytes); without it `hasher(url)` is called."""
    changed, notes = 0, []
    for r in rows:
        url = r.get("url") or ""
        if r.get("sha256") or not url or host(url) == "huggingface.co" or host(url).endswith(".huggingface.co"):
            continue
        sha, n = results.get(r["path"], (None, None)) if results is not None else hasher(url)
        if not sha:
            notes.append(f"{r['path']}: no hash available"); continue
        if str(n) != str(r["bytes"]):
            notes.append(f"{r['path']}: {n} bytes read, the row says {r['bytes']}; left blank"); continue
        r["sha256"] = sha; changed += 1
    return changed, notes


def main(argv):
    path, dry = argv[0], "--dry-run" in argv
    results = None
    if "--results" in argv:
        results = {}
        for line in open(argv[argv.index("--results") + 1], encoding="utf-8"):
            parts = line.split()
            if len(parts) == 3 and len(parts[1]) == 64:
                results[parts[0]] = (parts[1], parts[2])
    rows = list(csv.DictReader(open(path, encoding="utf-8", newline="")))
    cols = list(rows[0])
    changed, notes = fill(rows, results)
    for n in notes:
        print(n)
    print(f"{changed} rows filled" + (" (dry run)" if dry else ""))
    if changed and not dry:
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n"); w.writeheader(); w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
