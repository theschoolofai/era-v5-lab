"""Fill the blank sha256 of file-list rows whose url is not on the Hub (HPLT) by streaming each file once.
usage: python3 -I fill_sha_from_url.py FILE.csv [--dry-run] [--results RESULTS.txt]
Without --results the file is streamed from its url. With --results the hashes come from a text file of lines `path sha256 bytes` that a download on another machine wrote
(`curl URL | tee >(wc -c) | sha256sum`). A row is changed only when the url host is not huggingface.co, the sha256 is blank and the byte count equals the row's bytes; any other
row is left as it is and reported."""
import csv, hashlib, sys, urllib.request


def host(url):
    return url.split("//", 1)[-1].split("/", 1)[0].lower()


def open_range(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    return urllib.request.urlopen(req, timeout=300)


def stream_hash(url, size=None, chunk=256 << 20, retries=8, opener=open_range):
    """sha256 and byte count of a file read in ranges (the HPLT server resets a connection after about 0.5 GB but serves ranges). Each range is retried; a range that returns
    fewer bytes than asked is continued from where it stopped, so a reset costs only the bytes since the last block."""
    if size is None:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=120) as r:
            size = int(r.headers["Content-Length"])
    h, pos, fails = hashlib.sha256(), 0, 0
    while pos < size:
        end = min(pos + chunk, size) - 1
        try:
            with opener(url, pos, end) as r:
                while True:
                    block = r.read(1 << 20)
                    if not block:
                        break
                    h.update(block); pos += len(block); fails = 0
        except OSError:
            fails += 1
            if fails > retries:
                raise
    return h.hexdigest(), pos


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
    text = open(path, encoding="utf-8", newline="").read()
    lines = text.split("\n")
    cols = next(csv.reader([lines[0]]))
    rows = [dict(zip(cols, next(csv.reader([l])))) if l.strip() else None for l in lines[1:]]
    live = [r for r in rows if r]
    changed, notes = fill(live, results, lambda url: stream_hash(url))
    for n in notes:
        print(n)
    k = cols.index("sha256")
    for i, r in enumerate(rows):
        if r and r["sha256"] and (lines[i + 1].split(",")[k] == "" if '"' not in lines[i + 1] else False):
            parts = lines[i + 1].split(",")
            parts[k] = r["sha256"]
            lines[i + 1] = ",".join(parts)
    print(f"{changed} rows filled" + (" (dry run)" if dry else ""))
    if changed and not dry:
        open(path, "w", encoding="utf-8", newline="").write("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
