"""Count personal data and secrets in agent trace files. Prints COUNTS per pattern, never the matched text.
usage: python3 -I trace_privacy_scan.py FILE [FILE ...]   (.jsonl, .jsonl.gz, .json, .parquet; parquet: every string column)
Patterns: email, api keys and tokens (OpenAI/Anthropic sk-, GitHub ghp_/gho_/github_pat_, AWS AKIA, Slack xox, Google AIza, HF hf_, JWT, private key blocks, 'Bearer ' tokens),
home paths with a user name (/Users/<n>/, /home/<n>/, C:\\Users\\<n>\\), IPv4 addresses that are not private ranges, phone-like numbers are NOT scanned (too many false hits).
Exit 0 always; the report decides. A file with any secret pattern should be filtered or dropped before training."""
import gzip, json, pathlib, re, sys

PATTERNS = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@(?!example\.(?:com|org|net)\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "key_sk": re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_-]{20,}"),
    "key_github": re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{40,}"),
    "key_aws": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "key_slack": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),
    "key_google": re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    "key_hf": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    "bearer": re.compile(r"\bBearer [A-Za-z0-9._~+/-]{20,}"),
    "home_path": re.compile(r"(?:/Users/|/home/)(?!runner\b|user\b|ubuntu\b|root\b|node\b|vscode\b)[A-Za-z0-9._-]{2,}/|[A-Z]:\\Users\\(?!Public\\|user\\)[A-Za-z0-9._ -]{2,}\\"),
    "public_ipv4": re.compile(r"\b(?!(?:10|127|0)\.)(?!192\.168\.)(?!172\.(?:1[6-9]|2\d|3[01])\.)(?:\d{1,3}\.){3}\d{1,3}\b"),
}


def scan_text(text: str, counts: dict) -> None:
    for name, pat in PATTERNS.items():
        n = len(pat.findall(text))
        if n:
            counts[name] = counts.get(name, 0) + n


def iter_texts(path: pathlib.Path):
    name = path.name
    if name.endswith(".parquet"):
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=256):
            for row in batch.to_pylist():
                yield json.dumps(row, ensure_ascii=False, default=str)
    elif name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            yield from f
    else:
        with open(path, encoding="utf-8", errors="replace") as f:
            yield from f


def strings_of(value):
    """Every string inside a decoded JSON value (keys excluded). Scanning decoded strings, not the raw line, keeps JSON escapes such as \\n from gluing onto the next word."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from strings_of(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from strings_of(v)


def scan_file(path: pathlib.Path) -> dict:
    counts: dict = {}
    rows = 0
    for text in iter_texts(path):
        rows += 1
        try:
            obj = json.loads(text)
        except ValueError:
            scan_text(text, counts)
            continue
        for st in strings_of(obj):
            scan_text(st, counts)
    return {"file": path.name, "rows": rows, "counts": counts}


def main(argv):
    for a in argv:
        r = scan_file(pathlib.Path(a))
        secrets = sum(v for k, v in r["counts"].items() if k.startswith(("key_", "jwt", "private_key", "bearer")))
        print(json.dumps({**r, "secret_hits": secrets}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
