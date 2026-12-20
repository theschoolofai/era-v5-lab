"""access_check.py - before a node leases any file of a gated source, prove that this node's credential can read it (PT-003).

A pack of a gated Hub dataset (the nine `gated: yes` packs: the code sets and Nemotron math/code) needs HF_TOKEN on the worker. A node that starts without it, or with
an expired token, or with a token whose account never accepted the terms, would lease the pack's files and fail each one. This check reads ONE byte of the pack's first
file with the downloader's own header rule (the token goes to huggingface.co only and is dropped on a redirect to another host) and classifies the answer once per pack:

  OK              the file answers 200 or 206
  NO_CREDENTIAL   HF_TOKEN is not set on this node (the secret was not provisioned)
  CREDENTIAL      401: the token is wrong, revoked or expired
  NO_ACCESS       403: the account has not accepted the dataset's terms
  NOT_FOUND       404: the pinned file or revision is not there
  UNREACHABLE     a network error or a 5xx: retry later; not a configuration failure

Exit codes: 0 OK, 3 a configuration failure (NO_CREDENTIAL, CREDENTIAL, NO_ACCESS, NOT_FOUND), 4 UNREACHABLE, 2 usage. The token value is never printed or logged.

  access_check.py --pack code-go --queue out/control/code-go/queue.jsonl [--out result.json]
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import stream_v1  # noqa: E402

CONFIG_FAILURES = {"NO_CREDENTIAL", "CREDENTIAL", "NO_ACCESS", "NOT_FOUND"}


def first_url(queue_path):
    for p in stream_v1.read_queue(queue_path):
        for f in p.get("files") or []:
            if f.get("url"):
                return f["url"], f.get("bytes")
    return None, None


def classify(url, gated=True, env=None, opener=None):
    env = os.environ if env is None else env
    headers = {"User-Agent": stream_v1.USER_AGENT, "Range": "bytes=0-0", **stream_v1.hf_auth_headers(url, env)}
    if gated and "Authorization" not in headers and stream_v1.hf_auth_headers(url, {"HF_TOKEN": "x"}):
        return "NO_CREDENTIAL", "HF_TOKEN is not set on this node, so the gated file cannot be read"
    req = urllib.request.Request(stream_v1.request_url(url), headers=headers)
    try:
        r = (opener or urllib.request.build_opener(stream_v1._DropAuthOnOtherHost()).open)(req, timeout=60)
        code = getattr(r, "status", None) or r.getcode()
        try:
            r.close()
        except Exception:  # noqa: BLE001
            pass
    except urllib.error.HTTPError as e:
        code = e.code
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        return "UNREACHABLE", f"network error: {type(e).__name__}"
    if code in (200, 206):
        return "OK", f"HTTP {code}"
    return ({401: ("CREDENTIAL", "401: the token is wrong, revoked or expired"), 403: ("NO_ACCESS", "403: this account has not accepted the dataset terms"),
             404: ("NOT_FOUND", "404: the pinned file or revision is not there")}.get(code) or ("UNREACHABLE" if code >= 500 or code in (408, 429) else "NOT_FOUND", f"HTTP {code}"))


def main(argv=None, opener=None, env=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--queue", required=True)
    ap.add_argument("--out")
    ap.add_argument("--not-gated", action="store_true", help="the pack is not gated: a missing token is not a failure")
    a = ap.parse_args(argv)
    url, size = first_url(a.queue)
    if url is None:
        print(f"{a.pack}: OK (the queue names no file to download: the converter reads its own range)")
        return 0
    verdict, why = classify(url, gated=not a.not_gated, env=env, opener=opener)
    rec = {"pack": a.pack, "verdict": verdict, "why": why, "host": stream_v1.urllib.parse.urlparse(url).hostname}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{a.pack}: {verdict} ({why})")
    return 0 if verdict == "OK" else 3 if verdict in CONFIG_FAILURES else 4


if __name__ == "__main__":
    raise SystemExit(main())
