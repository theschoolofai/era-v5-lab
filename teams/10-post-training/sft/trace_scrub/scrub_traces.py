"""Scrub agent trace files before they are read by an adapter. Written 16 Dec 2026.
usage: python3 -I scrub_traces.py IN.jsonl[.gz] OUT.jsonl
Per row (one JSON object per line): e-mail addresses become user@example.com; the user-name part of home paths (/Users/<n>/, /home/<n>/, C:\\Users\\<n>\\) becomes `user`;
a row that matches any secret pattern of trace_privacy_scan (API keys, tokens, JWT, private key blocks, Bearer tokens) is DROPPED whole, never partly edited.
Prints counts only: rows in, rows kept, rows dropped for a secret, e-mails replaced, paths replaced. Re-scanning the output with trace_privacy_scan must show 0 emails and 0 home paths."""
import gzip, json, pathlib, re, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import trace_privacy_scan as scan

EMAIL = scan.PATTERNS["email"]
SECRET_KEYS = [k for k in scan.PATTERNS if k.startswith("key_") or k in ("jwt", "private_key", "bearer")]
UNIX_HOME = re.compile(r"(/Users/|/home/)(?!runner/|user/|ubuntu/|root/|node/|vscode/)[A-Za-z0-9._-]{2,}/")
WIN_HOME = re.compile(r"([A-Z]:\\Users\\)(?!Public\\|user\\)[A-Za-z0-9._ -]{2,}(\\)")


def has_secret(text: str) -> bool:
    return any(scan.PATTERNS[k].search(text) for k in SECRET_KEYS)


def scrub_text(text: str):
    """Returns (new_text, emails_replaced, paths_replaced)."""
    text, e = EMAIL.subn("user@example.com", text)
    text, p1 = UNIX_HOME.subn(r"\1user/", text)
    text, p2 = WIN_HOME.subn(r"\1user\2", text)
    return text, e, p1 + p2


def scrub_value(value, acc):
    """Scrub every string inside a decoded JSON value; acc counts replacements. A string with a secret raises Secret."""
    if isinstance(value, str):
        if has_secret(value):
            raise Secret
        new, e, p = scrub_text(value)
        acc[0] += e; acc[1] += p
        return new
    if isinstance(value, dict):
        return {k: scrub_value(v, acc) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub_value(v, acc) for v in value]
    return value


class Secret(Exception):
    pass


def scrub_file(src: pathlib.Path, dst: pathlib.Path) -> dict:
    op = gzip.open if src.name.endswith(".gz") else open
    stats = {"rows_in": 0, "rows_kept": 0, "dropped_secret": 0, "dropped_not_json": 0, "emails_replaced": 0, "paths_replaced": 0}
    with op(src, "rt", encoding="utf-8", errors="replace") as f, open(dst, "w", encoding="utf-8") as out:
        for line in f:
            if not line.strip():
                continue
            stats["rows_in"] += 1
            try:
                obj = json.loads(line)
            except ValueError:
                stats["dropped_not_json"] += 1      # a line that does not parse cannot be scrubbed safely
                continue
            acc = [0, 0]
            try:
                new = scrub_value(obj, acc)
            except Secret:
                stats["dropped_secret"] += 1
                continue
            stats["emails_replaced"] += acc[0]; stats["paths_replaced"] += acc[1]; stats["rows_kept"] += 1
            out.write(json.dumps(new, ensure_ascii=False) + "\n")
    return stats


def _parses(line: str) -> bool:
    try:
        json.loads(line); return True
    except ValueError:
        return False


def main(argv):
    if len(argv) != 2:
        print(__doc__); return 2
    print(json.dumps(scrub_file(pathlib.Path(argv[0]), pathlib.Path(argv[1])), sort_keys=True)); return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
