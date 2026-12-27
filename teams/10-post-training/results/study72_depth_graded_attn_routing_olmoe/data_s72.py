"""Pinned anonymous CPU preparation. Only token arrays and provenance go to the runner."""

import argparse
import ast
import collections
import gzip
import hashlib
import io
import json
import os
import re
import tarfile
import tempfile
import textwrap
import unicodedata
import urllib.request
import warnings
from operator import attrgetter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPS = HERE / ".ops"
BUNDLE = "s72_data_bundle.json.gz"
MODEL_ID = "allenai/OLMoE-1B-7B-0125-Instruct"
MODEL_REV = "b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e"
SOURCES = ("math", "code", "openbookqa", "winogrande")
PINS = {
    "math": (
        "openai/gsm8k",
        "main",
        "740312add88f781978c0658806c59bc2815b9866",
        "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
    ),
    "openbookqa": (
        "allenai/openbookqa",
        "main",
        "388097ea7776314e93a529163e0fea805b8a6454",
        "98148f8a54e62eb862346a75192d5fb824d6cbb68f2f59aecd793d39ecb5cd8b",
    ),
    "winogrande": (
        "allenai/winogrande",
        "winogrande_xl",
        "01e74176c63542e6b0bcb004dcdea22d94fb67b5",
        "5d8c38ad12b9a6c88f79b6e00aaf0f40781f93d4f94816f6cff2b67625d67399",
    ),
}
DJANGO = (
    "https://codeload.github.com/django/django/tar.gz/refs/tags/3.2",
    "f9525d7348335cefa4b7a5ce8dc9359d7bced612ab8db26b80274ed34e38cb50",
)
MATH = (
    "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl",
    "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
)
DENY = [
    (
        "*/study_moe_*/private/mbpp_src/mbpp.jsonl",
        "ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f",
    ),
    (
        "*/repo/teams/10-post-training/rl-loop/results/e1_eval/end_math500.json",
        "c93d921c80add5329e136c2b6ce169b4816ebfe42392b46c54d38a01a3933246",
    ),
]
RAW = "https://raw.githubusercontent.com/"
PROOFS = {
    "math": (
        RAW + "openai/grade-school-math/master/LICENSE",
        "86bbb73e855821d7c401912fd4bf82e34313e6e3b6fd6f909f2b6cc9e209a53b",
    ),
    "openbookqa": (
        "https://huggingface.co/datasets/allenai/openbookqa/raw/73e82e82f9ee7106779d591716ddf1bb7ea6f83d/README.md",
        "ba13afea6f3504966afce38334fe8deda21b56a93143ecaa27011a98289a89a0",
    ),
    "winogrande": (
        RAW + "allenai/winogrande/727e837f77521ef38bcc56df3b275c8da43f45af/README.md",
        "6dc5ec952a9e5d6e553e2800c24b43b1fa8add70d998e60b76262e2195413efe",
    ),
}
LICENSES = {
    "math": "MIT",
    "code": "BSD-3-Clause",
    "openbookqa": "Apache-2.0",
    "winogrande": "CC-BY",
}
ATTRIBUTION = [
    "Cobbe et al., GSM8K, human problems and solutions, calculator markup removed",
    "Django Software Foundation and individual contributors, Django 3.2, function headers with optional docstrings split",
    "Mihaylov et al., OpenBookQA, crowd-written stems only",
    "Sakaguchi et al., WinoGrande, crowdsourced, gold option substituted for evaluation only",
]
TRAIN_IDS_SHA256 = "aa323b07df09f56aebfa458063da2aeacbf08e6aef29f4dd7c63a98cf31a557c"
EVAL_IDS_SHA256 = "b8fe7ab3ab49d7068d651e279a5de8436587075e9515a06b571ff757d0b6323f"
RET_IDS_SHA256 = "8a5c47100108cc6b546d14d054783245470ab06473e1f71ec26034277e2644b0"
BUNDLE_META_SHA256 = "ffd4695f89fb49a6051ade91b33e9eaccfef05c59acdf36299d0e0b1c79cea22"
GROUP_SHA256 = "4cc85134d93a3a0ff0339ddcab710fd400b01f8dbaa24b33b146468da69a8955"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sha(obj):
    return digest(encode(obj))


def checked(raw, pin):
    require(digest(raw) == pin, "source digest mismatch " + pin)
    return raw


def fetch(url, pin):
    with urllib.request.urlopen(url, timeout=120) as stream:
        return checked(stream.read(), pin)


def canonical(s):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))


def parse_source(src):
    # Historical sources contain regex strings that now emit syntax warnings.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(src)


def fingerprints(q, a="", code=False, stem=""):
    fields = {canonical(x) for x in (q, q + " " + a, stem) if x}
    trees = set()
    if code:
        fields.add(canonical(a))
        for src in (a, q + "\n" + textwrap.indent(a, "    ")):
            try:
                tree = parse_source(textwrap.dedent(src))
            except (SyntaxError, ValueError):
                continue
            trees.add(sha(ast.dump(tree)))
            for fn in ast.walk(tree):
                if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    body = fn.body[int(ast.get_docstring(fn) is not None) :]
                    trees.add(sha(ast.dump(ast.Module(body=body, type_ignores=[]))))
    grams = []
    for field in sorted(fields):
        w = field.split()
        if len(w) >= 5:
            grams.append(
                sorted(
                    {digest(" ".join(w[i : i + 5]).encode()) for i in range(len(w) - 4)}
                )
            )
    return {"exact": sorted(map(sha, fields)), "trees": sorted(trees), "grams": grams}


class Index:
    def __init__(self):
        self.keys = set()
        self.bygram = collections.defaultdict(list)
        self.rows = []

    def add(self, fp):
        self.keys.update(fp["exact"] + fp["trees"])
        for grams in fp["grams"]:
            for g in grams:
                self.bygram[g].append(len(self.rows))
            self.rows.append(len(grams))

    def collision(self, fp):
        if self.keys.intersection(fp["exact"] + fp["trees"]):
            return True
        for grams in fp["grams"]:
            counts = collections.Counter(
                i for g in grams for i in self.bygram.get(g, ())
            )
            if any(
                5 * n >= 4 * (self.rows[i] + len(grams) - n) for i, n in counts.items()
            ):
                return True
        return False


def deny():
    def local_manifest(pattern, pin):
        for file in HERE.parent.parent.glob(pattern):
            raw = file.read_bytes()
            if digest(raw) == pin:
                return raw
        raise FileNotFoundError("missing pinned deny manifest " + pin)

    mb, local = [local_manifest(pattern, pin) for pattern, pin in DENY]
    ids = {x["id"] for x in json.loads(local)["rows"]}
    problems = [
        json.loads(line)
        for line in checked((OPS / "math500.jsonl").read_bytes(), MATH[1]).splitlines()
    ]
    require(
        len(ids) == len(problems) == 500
        and ids
        == {"math500-" + re.sub(r"[/.]", "_", p["unique_id"]) for p in problems},
        "MATH-500 coverage",
    )
    idx = Index()
    for p in problems:
        idx.add(fingerprints(p["problem"], p["solution"]))
    rows = [json.loads(line) for line in mb.splitlines()]
    require(len({r["task_id"] for r in rows}) == 974, "MBPP coverage")
    for r in rows:
        idx.add(fingerprints(r["text"], r["code"], True))
    return idx


PRIOR = HERE.parent / "study70_olmoe_cross_scale_load_muon" / ".ops"
PRIOR_META = "64a1b9405a86191899cb170c0d6c6cbf1d71dacff3751f266b2e7426a9829bed"


def prior_index():
    idx = deny()
    prior = json.loads(
        gzip.decompress((PRIOR / "s70_data_bundle.json.gz").read_bytes())
    )
    meta = prior["meta"]
    require(
        sha(meta) == PRIOR_META and sha(prior["parts"]) == meta["arrays"],
        "prior bundle",
    )
    rows = [r for split in prior["parts"].values() for r in split]
    audit = json.loads(gzip.decompress((PRIOR / "audit.gz").read_bytes()))
    ids = {r["id"] for r in rows}
    require(
        sha(audit) == meta["audit"]
        and len(ids) == len(audit) == 1024
        and ids == {r[0] for r in audit},
        "prior audit",
    )
    for _, fp in audit:
        idx.add(fp)
    return idx, ids, {r["group"] for r in rows}


def functions(archive):
    for member in sorted(archive, key=attrgetter("name")):
        name = member.name.removeprefix("django-3.2/")
        if (
            not member.isfile()
            or not name.startswith("django/")
            or not name.endswith(".py")
        ):
            continue
        if re.search(
            r"/(?:tests?|test_[^/]*|migrations?|vendor[^/]*|generated|_?six|third_party)(?:/|\.py)",
            name,
        ):
            continue
        src = archive.extractfile(member).read().decode("utf-8-sig")
        if re.search(
            "generated by|auto.?generated|do not edit|vendored|copied from",
            src[:1200],
            re.IGNORECASE,
        ):
            continue
        lines = src.splitlines()
        for fn in ast.walk(parse_source(src)):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            # 167 unseen modules have eligible documented functions. Also use
            # human signatures alone where the original has no docstring.
            documented = ast.get_docstring(fn) is not None
            if documented and len(fn.body) < 2:
                continue
            cut = fn.body[0].end_lineno if documented else fn.body[0].lineno - 1
            if cut < fn.lineno or cut >= fn.body[int(documented)].lineno:
                continue
            q = textwrap.dedent("\n".join(lines[fn.lineno - 1 : cut]))
            a = textwrap.dedent("\n".join(lines[cut : fn.end_lineno])).strip()
            if len(canonical(a).split()) < 5:
                continue
            try:
                parse_source(a)
            except SyntaxError:
                continue
            yield name, q, a, ""


def records(src, ds):
    for row in ds:
        if src == "math":
            q = row["question"]
            yield (
                canonical(q),
                q,
                re.sub(r"<<.*?>>", "", row["answer"], flags=re.DOTALL),
                "",
            )
        elif src == "openbookqa":
            q = row["question_stem"]
            yield canonical(q), q, "", q
        else:
            q = row["sentence"]
            require(row["answer"] in ("1", "2") and q.count("_") == 1, "gold option")
            yield canonical(q), q.replace("_", row["option" + row["answer"]]), "", q


def tokenize(tok, q, a):
    if not a:
        ids = tok.encode(q, add_special_tokens=False)
        if 9 <= len(ids) <= 256:
            return ids, len(ids) - 8
        return None
    chat = [{"role": "user", "content": q}]
    prefix = tok.apply_chat_template(
        chat, add_generation_prompt=True, return_dict=False
    )
    ids = tok.apply_chat_template(
        chat + [{"role": "assistant", "content": a}], return_dict=False
    )
    if len(ids) > 256 or ids[: len(prefix)] != prefix:
        return None
    require(
        ids[-1] == tok.eos_token_id and len(ids) > len(prefix) + 1, "assistant span"
    )
    return ids, len(prefix)


def select(src, records, tok, index, parts, audit, excluded):
    groups = collections.defaultdict(list)
    for group, q, a, stem in records:
        if not q or re.search(r"<<|>>", a) and src == "math":
            continue
        groups[group].append((sha([src, q, a]), q, a, stem))

    def order_key(g):
        return digest(f"s72|{src}|{g}".encode())

    order = iter(sorted(groups, key=order_key))
    for split, n in (
        [("eval", 128), ("train", 256)] if src in SOURCES[:2] else [("ret", 128)]
    ):
        count = 0
        for g in order:
            if sha(g) in excluded:
                continue
            used = 0
            for rid, q, a, stem in sorted(groups[g]):
                packed = tokenize(tok, q, a)
                if not packed:
                    continue
                fp = fingerprints(q, a, src == "code", stem)
                if index.collision(fp):
                    continue
                index.add(fp)
                audit.append((rid, fp))
                ids, start = packed
                parts[split].append(
                    {
                        "id": rid,
                        "source": src,
                        "group": sha(g),
                        "ids": ids,
                        "start": start,
                    }
                )
                count += 1
                used += 1
                if split != "train" or used == 4 or count == n:
                    break
            if count == n:
                break
        require(count == n, f"insufficient {src} rows {count}/{n}")


def groups(parts):
    return [
        [r["group"] for r in parts[split] if r["source"] == s]
        for split, ss in [("eval", SOURCES[:2]), ("ret", SOURCES[2:])]
        for s in ss
    ]


def hashes(parts):
    return [sha([r["id"] for r in parts[p]]) for p in ("train", "eval", "ret")]


def proof():
    for name, (_, pin) in PROOFS.items():
        raw = checked((OPS / (name + ".grant")).read_bytes(), pin)
        require(
            {
                "math": b"MIT License",
                "openbookqa": b"license: apache-2.0",
                "winogrande": b"The dataset is licensed under CC-BY.",
            }[name]
            in raw,
            "license proof",
        )
    require(
        b"Neither the name of Django" in (OPS / "code.grant").read_bytes(), "BSD notice"
    )


def load(directory=OPS, audit=False):
    obj = json.loads(gzip.decompress((directory / BUNDLE).read_bytes()))
    meta, parts = obj["meta"], obj["parts"]
    require(
        sha(meta) == BUNDLE_META_SHA256 and meta["arrays"] == sha(parts),
        "bundle integrity",
    )
    require(
        hashes(parts) == [TRAIN_IDS_SHA256, EVAL_IDS_SHA256, RET_IDS_SHA256]
        and sha(groups(parts)) == GROUP_SHA256,
        "split integrity",
    )
    if audit:
        proof()
        require((OPS / "code.grant").read_text() == meta["notice"], "notice integrity")
        require(
            meta["licenses"] == LICENSES
            and meta["cold"]
            and meta["attribution"] == ATTRIBUTION,
            "provenance",
        )
        idx, prior_ids, excluded = prior_index()
        require(
            all(
                [r["source"] for r in parts[k]] == [src for src in ss for _ in range(n)]
                for k, ss, n in (
                    ("train", SOURCES[:2], 256),
                    ("eval", SOURCES[:2], 128),
                    ("ret", SOURCES[2:], 128),
                )
            ),
            "source order",
        )
        require(
            meta["prior"] == PRIOR_META
            and all(
                r["id"] not in prior_ids and r["group"] not in excluded
                for part in parts.values()
                for r in part
            ),
            "prior overlap",
        )
        require(
            all(len(set(g)) == len(g) == 128 for g in groups(parts)), "held-out groups"
        )
        rows = json.loads(gzip.decompress((OPS / "audit.gz").read_bytes()))
        require(
            sha(rows) == meta["audit"]
            and len(rows) == 1024
            and {x[0] for x in rows}
            == {r["id"] for items in parts.values() for r in items},
            "audit ids",
        )
        for _, fp in rows:
            require(not idx.collision(fp), "overlap")
            idx.add(fp)
        for split, items in parts.items():
            require(
                max(collections.Counter(r["group"] for r in items).values()) <= 4, "cap"
            )
            for r in items:
                require(
                    0 < r["start"] < len(r["ids"]) <= 256
                    and (
                        len(r["ids"]) - r["start"] == 8
                        if split == "ret"
                        else r["ids"][-1] == 50279
                    ),
                    "mask",
                )
        require(
            not {r["group"] for r in parts["train"]}.intersection(
                r["group"] for r in parts["eval"]
            ),
            "group leak",
        )
    return parts


def stage():
    OPS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OPS) as cold:
        os.environ.update(
            HF_HOME=cold,
            HF_HUB_CACHE=cold + "/hub",
            HF_DATASETS_CACHE=cold + "/datasets",
            HF_HUB_DISABLE_XET="1",
            HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        )
        from datasets import load_dataset
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        for name, pair in PROOFS.items():
            (OPS / (name + ".grant")).write_bytes(fetch(*pair))
        (OPS / "math500.jsonl").write_bytes(fetch(*MATH))
        idx, _prior_ids, excluded = prior_index()
        with tarfile.open(fileobj=io.BytesIO(fetch(*DJANGO)), mode="r:gz") as archive:
            notice = archive.extractfile("django-3.2/LICENSE").read()
            (OPS / "code.grant").write_bytes(notice)
            proof()
            tok = AutoTokenizer.from_pretrained(
                MODEL_ID, revision=MODEL_REV, token=False, trust_remote_code=False
            )
            for filename, pin in [
                (
                    "tokenizer.json",
                    "d1e645ebd850d79567e531a3c103ac575d8e9cf45fa941420afc584b293438ea",
                ),
                (
                    "tokenizer_config.json",
                    "67ac3cdae4e25e84d5d0f4faadb961dd36341cf04e02c7be90a8fd8e697617eb",
                ),
            ]:
                path = hf_hub_download(
                    MODEL_ID,
                    filename,
                    revision=MODEL_REV,
                    token=False,
                    local_files_only=True,
                )
                checked(Path(path).read_bytes(), pin)
            parts = {"train": [], "eval": [], "ret": []}
            audit = []
            for src in SOURCES:
                if src == "code":
                    stream = functions(archive)
                else:
                    repo, config, rev, pin = PINS[src]
                    ds = load_dataset(
                        repo, config, revision=rev, split="train", token=False
                    )
                    path = hf_hub_download(
                        repo,
                        config + "/train-00000-of-00001.parquet",
                        repo_type="dataset",
                        revision=rev,
                        token=False,
                        local_files_only=True,
                    )
                    checked(Path(path).read_bytes(), pin)
                    stream = records(src, ds)
                select(src, stream, tok, idx, parts, audit, excluded)
                print("S72_SELECTED", src, len(audit), flush=True)
        meta = {
            "cold": True,
            "prior": PRIOR_META,
            "pins": PINS,
            "django": DJANGO,
            "tokenizer": [MODEL_ID, MODEL_REV],
            "deny": [p for _, p in DENY] + [MATH[1]],
            "licenses": LICENSES,
            "proofs": PROOFS,
            "notice": notice.decode(),
            "attribution": ATTRIBUTION,
            "arrays": sha(parts),
            "audit": sha(audit),
        }
        print("S72_HASHES", *hashes(parts), sha(meta), sha(groups(parts)), flush=True)
        (OPS / "audit.gz").write_bytes(
            gzip.compress(encode(audit), compresslevel=1, mtime=0)
        )
        (OPS / BUNDLE).write_bytes(
            gzip.compress(encode({"parts": parts, "meta": meta}), mtime=0)
        )
        load(audit=True)
        print(
            "S72_STAGE_OK",
            LICENSES,
            "rows=1024 prior=1024 mbpp=974 math500=500 overlap=0",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", action="store_true", required=True)
    parser.parse_args()
    stage()


def synthetic():
    """Offline, full-cardinality fixture. Cannot be mistaken for staged data."""
    import random

    rng = random.Random(72)
    parts = {}
    for split, ss, n in [
        ("train", SOURCES[:2], 256),
        ("eval", SOURCES[:2], 128),
        ("ret", SOURCES[2:], 128),
    ]:
        rows = []
        for s in ss:
            for i in range(n):
                size = 10 + i % 5
                ids = [rng.randrange(2, 32) for _ in range(size - 1)] + [1]
                rows.append(
                    {
                        "id": sha([s, split, i]),
                        "source": s,
                        "group": sha(
                            [
                                s,
                                split,
                                i // (4 if s == "code" and split == "train" else 1),
                            ]
                        ),
                        "ids": ids,
                        "start": size - (8 if split == "ret" else 4),
                    }
                )
        parts[split] = rows
    return parts
