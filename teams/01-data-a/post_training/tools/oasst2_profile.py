r"""Conversation-level profile of OpenAssistant/oasst2 (Team 10's sft-oasst2), counts only, with F2 and canaries.

    python -s teams/01-data-a/post_training/tools/oasst2_profile.py <work dir> <out.json>

Reads data/train and data/validation parquet at revision 179dd21f (Apache-2.0, not gated) with hf_hub_download.
Per split:
  - messages kept: not deleted and review_result true (counts of each reason to drop);
  - generator check per message, as Team 10's licence row asks: synthetic and model_name (all values counted);
  - a conversation is the top-ranked path through a message tree: from the root prompt, the kept child with the
    lowest rank (an unranked child after ranked ones; then created_date, message_id), down to a leaf, cut after its
    last assistant turn; it is usable for SFT when that leaves at least two turns. How many top paths already end on
    an assistant turn is counted too (a stricter rule), and so are the root-to-leaf paths of the kept trees (the most
    conversations a tree could give);
  - per conversation: turns, the root's language, and frozen p1536 tokens of the turns' text (content only, no chat
    template);
  - F2 (Team 9's decontam_check.py, fingerprints v2 full set) and canary_scan.py on every usable conversation, the
    turns joined with "\n\n", run on a projection parquet in <work dir> (doc_id = oasst2:<split>:<message_tree_id>).
Writes <out.json>: the revision and files with sha256, the counts, the tools' commands and results (doc_ids and
benchmark item ids only). No message text leaves <work dir>.
"""
import hashlib, json, re, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
D = REPO / "teams" / "09-evaluation" / "decontam"
REPO_ID, REV = "OpenAssistant/oasst2", "179dd21fc55192153d94adb0e0ce8f69e222bf75"
F2_SET_SHA256 = "2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a"  # fingerprints v2, full set
FILES = {"train": "data/train-00000-of-00001-88ba0162028a73fc.parquet",
         "validation": "data/validation-00000-of-00001-1deeef95c3248fe0.parquet"}
TOK = {"path": Path.home() / "Workspace/era-v5-data/tokenizers/p1536-sample-v0/tokenizer.json",
       "sha256": "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"}
COLS = ["message_id", "parent_id", "message_tree_id", "role", "lang", "text", "deleted", "review_result", "rank",
        "synthetic", "model_name", "created_date"]


def kept(m):
    return not m["deleted"] and m["review_result"] is True


def top_path(root, children):
    """The top-ranked path from root: at each step the kept child with the lowest rank (unranked last)."""
    path, node = [root], root
    while children.get(node["message_id"]):
        node = min(children[node["message_id"]],
                   key=lambda c: (c["rank"] is None, c["rank"] if c["rank"] is not None else 0,
                                  str(c["created_date"]), c["message_id"]))
        path.append(node)
    return path


def trim_to_last_assistant(path):
    """The path cut after its last assistant turn ([] if it has none)."""
    last = max((i for i, m in enumerate(path) if m["role"] == "assistant"), default=-1)
    return path[:last + 1]


def leaves(root, children):
    stack, n = [root], 0
    while stack:
        x = stack.pop()
        kids = children.get(x["message_id"], [])
        n += not kids
        stack.extend(kids)
    return n


def conversations(msgs):
    """(usable conversations [(tree_id, path)], counters) for one split's messages."""
    c = Counter()
    keep = []
    for m in msgs:
        if m["deleted"]:
            c["dropped_deleted"] += 1
        elif m["review_result"] is not True:
            c["dropped_review_" + str(m["review_result"]).lower()] += 1
        else:
            keep.append(m)
    c["messages_kept"] = len(keep)
    ids = {m["message_id"] for m in keep}
    children = defaultdict(list)
    roots = []
    for m in keep:
        if m["parent_id"] is None:
            roots.append(m)
        elif m["parent_id"] in ids:
            children[m["parent_id"]].append(m)
        else:
            c["orphaned_by_a_dropped_parent"] += 1
    convs = []
    for r in sorted(roots, key=lambda m: m["message_tree_id"]):
        c["trees_with_a_kept_root"] += 1
        c["root_to_leaf_paths"] += leaves(r, children)
        p = top_path(r, children)
        c["top_paths_ending_on_assistant"] += p[-1]["role"] == "assistant"
        p = trim_to_last_assistant(p)
        if len(p) >= 2:
            convs.append((r["message_tree_id"], p))
        else:
            c["top_paths_not_usable"] += 1
    c["conversations_usable"] = len(convs)
    return convs, c


def stats(xs):
    xs = sorted(xs)
    q = lambda f: xs[min(len(xs) - 1, int(f * len(xs)))] if xs else 0
    return {"n": len(xs), "total": sum(xs), "mean": round(sum(xs) / len(xs), 1) if xs else 0,
            "p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": xs[-1] if xs else 0}


def run(cmd, ok=(0,)):
    """The finished process; stops unless its exit code is in ok (decontam_check: 0; canary_scan: 0, or 1 on a hit)."""
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    if r.returncode not in ok:
        sys.exit(f"{' '.join(cmd)} failed ({r.returncode}): {r.stderr[-500:]}")
    return r


def checker_commands(projection):
    fingerprints = str(REPO / "teams" / "09-evaluation" / "fingerprints" / "v2")
    return ([sys.executable, "-s", str(D / "decontam_check.py"), str(projection), "--fingerprints", fingerprints,
             "--max-items", "100000"],
            [sys.executable, "-s", str(D / "canary_scan.py"), str(projection), "--fingerprints", fingerprints])


def main(argv=None):
    work, out = (Path(x) for x in (argv or sys.argv[1:]))
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    if hashlib.sha256(TOK["path"].read_bytes()).hexdigest() != TOK["sha256"]:
        sys.exit("not the frozen p1536 tokenizer")
    tok = Tokenizer.from_file(str(TOK["path"]))
    work.mkdir(parents=True, exist_ok=True)
    rec = {"repo": REPO_ID, "revision": REV, "license": "apache-2.0 (Hub tag at the revision)", "files": {},
           "conversation": "the top-ranked path through each message tree, usable when >= 2 turns and it ends on "
                           "an assistant turn", "splits": {}}
    proj_ids, proj_text = [], []
    for split, f in FILES.items():
        p = Path(hf_hub_download(REPO_ID, f, repo_type="dataset", revision=REV, local_dir=str(work / "raw")))
        rec["files"][f] = hashlib.sha256(p.read_bytes()).hexdigest()
        msgs = pq.read_table(p, columns=COLS).to_pylist()
        convs, c = conversations(msgs)
        texts = ["\n\n".join(m["text"] for m in path) for _, path in convs]
        toks = [sum(len(e.ids) for e in tok.encode_batch([m["text"] for m in path], add_special_tokens=False))
                for _, path in convs]
        langs = Counter(path[0]["lang"] for _, path in convs)
        en = [t for (_, path), t in zip(convs, toks) if path[0]["lang"] == "en"]
        rec["splits"][split] = {
            "messages": len(msgs), "trees": len({m["message_tree_id"] for m in msgs}), **dict(sorted(c.items())),
            "generator_check": {"synthetic": dict(Counter(str(m["synthetic"]) for m in msgs)),
                                "model_name": dict(Counter(str(m["model_name"]) for m in msgs)),
                                "usable_conversations_with_a_synthetic_turn":
                                    sum(any(m["synthetic"] for m in path) for _, path in convs)},
            "turns": stats([len(path) for _, path in convs]),
            "p1536_tokens": stats(toks), "p1536_tokens_english": stats(en),
            "languages": dict(sorted(langs.items(), key=lambda kv: (-kv[1], kv[0]))),
            "conversations_over_8192_tokens": sum(t >= 8192 for t in toks),
        }
        proj_ids += [f"oasst2:{split}:{tid}" for tid, _ in convs]
        proj_text += texts
    proj = work / "oasst2_conversations_text.parquet"
    pq.write_table(pa.table({"doc_id": proj_ids, "text": proj_text}), proj, compression="zstd")
    f2_cmd, can_cmd = checker_commands(proj)
    f2 = run(f2_cmd)
    can = run(can_cmd, ok=(0, 1))
    m = re.search(r"set_sha256 ([0-9a-f]{64}) \((.+?)\)", f2.stderr)
    d = re.search(r"docs (\d+) flagged (\d+) .*?by benchmark (\{.*\})", f2.stderr)
    cd = re.search(r"docs (\d+) with_canary (\d+) hits (\d+)", can.stderr)
    if not (m and d and cd) or int(d.group(1)) != len(proj_ids) or int(cd.group(1)) != len(proj_ids):
        sys.exit("could not read the tools' summary lines, or they checked another number of docs")
    if m.group(2) != "full set" or m.group(1) != F2_SET_SHA256:
        sys.exit(f"F2 ran with {m.group(2)} {m.group(1)}, not the agreed full set {F2_SET_SHA256}")
    flagged = [json.loads(x) for x in f2.stdout.splitlines() if x.strip()]
    rec["f2"] = {"command": "python -s teams/09-evaluation/decontam/decontam_check.py <projection> --fingerprints teams/09-evaluation/fingerprints/v2 --max-items 100000",
                 "projection_sha256": hashlib.sha256(proj.read_bytes()).hexdigest(), "docs": int(d.group(1)),
                 "set_sha256": m.group(1), "scope": m.group(2), "flagged": int(d.group(2)),
                 "by_benchmark": json.loads(d.group(3).replace("'", '"')),
                 "flagged_docs": [{"doc_id": x.get("doc_id"),
                                   "item_ids": [h["item"] for h in x.get("hits", [])]}
                                  for x in flagged]}
    rec["canary"] = {"command": "python -s teams/09-evaluation/decontam/canary_scan.py <projection> --fingerprints teams/09-evaluation/fingerprints/v2",
                     "docs": int(cd.group(1)), "docs_with_canary": int(cd.group(2)), "hits": int(cd.group(3))}
    rec["tokenizer_sha256"] = TOK["sha256"]
    out.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    tr = rec["splits"]["train"]
    print(json.dumps({"train_usable": tr["conversations_usable"], "val_usable": rec["splits"]["validation"]["conversations_usable"],
                      "f2_flagged": rec["f2"]["flagged"], "canary_hits": rec["canary"]["hits"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
