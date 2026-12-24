"""Pinned anonymous CPU preparation. Only token arrays and provenance go to the runner."""

import argparse
import ast
import collections
import gzip
import hashlib
import io
import json
import re
import tarfile
import textwrap
import unicodedata
import urllib.request
import warnings
from operator import attrgetter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPS = HERE / ".ops"
BUNDLE = "s74_data_bundle.json.gz"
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
SYMPY = (
    "https://codeload.github.com/sympy/sympy/tar.gz/refs/tags/sympy-1.13.3",
    "3cfd34ee7393c3786356b8ce49c3d6d212960d4c87c61d47e29a381cb5f41f58",
)
SYMPY_LICENSE = "07a5e9819f727b4986ad2829c7a29a6320d42575f720eb24d71b7fef573a0286"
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
HISTORY_META = "ffd4695f89fb49a6051ade91b33e9eaccfef05c59acdf36299d0e0b1c79cea22"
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
    idx.prompts = set()
    for p in problems:
        idx.prompts.add(canonical(p["problem"]))
        idx.add(fingerprints(p["problem"], p["solution"]))
    rows = [json.loads(line) for line in mb.splitlines()]
    require(len({r["task_id"] for r in rows}) == 974, "MBPP coverage")
    for r in rows:
        idx.prompts.add(canonical(r["text"]))
        idx.add(fingerprints(r["text"], r["code"], True))
    return idx


PRIOR = HERE.parent / "study70_olmoe_cross_scale_load_muon" / ".ops"
PRIOR_META = "64a1b9405a86191899cb170c0d6c6cbf1d71dacff3751f266b2e7426a9829bed"


def functions(archive, package="django"):
    root = {"django": "django-3.2/", "sympy": "sympy-sympy-1.13.3/"}[package]
    for member in sorted(archive, key=attrgetter("name")):
        name = member.name.removeprefix(root)
        if (
            not member.isfile()
            or not member.name.startswith(root + package + "/")
            or name.startswith("sympy/parsing/latex/")  # Separate MIT notice.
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


def synthetic(tiny=False):
    """Offline, full-cardinality fixture. Cannot be mistaken for staged data."""
    import random

    rng = random.Random(72)
    parts = {}
    for split, ss, n in [
        ("train", SOURCES[:2], 256),
        ("eval", SOURCES[:2], 128),
        ("ret", SOURCES[2:], 128),
        ("dev", SOURCES[:2], 64),
        ("target", SOURCES[:2], 128),
        ("fresh", SOURCES[2:], 512),
    ]:
        rows = []
        for s in ss:
            for i in range(2 if tiny and split != "train" else n):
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
                        "start": size - (8 if split in ("ret", "fresh") else 4),
                    }
                )
        parts[split] = rows
    return parts


HISTORY = HERE.parent / "study72_depth_graded_attn_routing_olmoe"
PANELS = {"train": 256, "eval": 128, "ret": 128, "dev": 64, "target": 128, "fresh": 512}
PRIOR_PINS = {
    70: PRIOR_META,
    71: "417f1a9aabe42df856a471bf3e643c747a6829d8ca7eeba071d75d32115f14f2",
    72: HISTORY_META,
}
TOKEN = {
    "tokenizer.json": "d1e645ebd850d79567e531a3c103ac575d8e9cf45fa941420afc584b293438ea",
    "tokenizer_config.json": "67ac3cdae4e25e84d5d0f4faadb961dd36341cf04e02c7be90a8fd8e697617eb",
}


def raw(name, url, pin):
    path = OPS / name
    if not path.exists():
        path.write_bytes(fetch(url, pin))
    return checked(path.read_bytes(), pin)


def tokenizer():
    from transformers import AutoTokenizer

    for f, pin in TOKEN.items():
        raw(f, f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REV}/{f}", pin)
    return AutoTokenizer.from_pretrained(OPS, local_files_only=True)


def prior_file(i, name):
    (path,) = HERE.parent.glob(f"study{i}_*/.ops/{name}")
    return path.read_bytes()


def priors():
    index = deny()
    ids = set()
    excluded = set()
    for i, pin in PRIOR_PINS.items():
        prior = json.loads(gzip.decompress(prior_file(i, f"s{i}_data_bundle.json.gz")))
        meta, parts = prior["meta"], prior["parts"]
        audit = json.loads(gzip.decompress(prior_file(i, "audit.gz")))
        require(
            sha(meta) == pin
            and sha(parts) == meta["arrays"]
            and sha(audit) == meta["audit"],
            "prior integrity",
        )
        rows = [r for group in parts.values() for r in group]
        require(
            {r["id"] for r in rows} == {r[0] for r in audit}
            and len(audit) == len(rows),
            "audit ids",
        )
        for rid, fp in audit:
            index.add(fp)
            ids.add(rid)
        excluded.update(r["group"] for r in rows)
    require(
        [sha([r["id"] for r in parts[k]]) for k in ("train", "eval", "ret")]
        == [TRAIN_IDS_SHA256, EVAL_IDS_SHA256, RET_IDS_SHA256]
        and sha(
            [
                [r["group"] for r in parts[k] if r["source"] == src]
                for k, ss in (("eval", SOURCES[:2]), ("ret", SOURCES[2:]))
                for src in ss
            ]
        )
        == GROUP_SHA256,
        "historical order",
    )
    require(
        meta["licenses"] == LICENSES
        and meta["attribution"] == ATTRIBUTION
        and meta["tokenizer"] == [MODEL_ID, MODEL_REV]
        and meta["notice"] == (OPS / "code.grant").read_text(),
        "license or revision",
    )
    return parts, index, ids, excluded


def earlier_math(index, table):
    import pyarrow.parquet as pq

    (run,) = HERE.parent.glob("study55_*/out/run.json")
    old = json.loads(
        checked(
            run.read_bytes(),
            "ff21b15c25ad15241851984a6d4010850131c32d48ba21b19042f26db8e54502",
        )
    )["data_ids"]
    repo, config, split, rev = old["general_source"]
    b = raw(
        "general55",
        f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{config}/{split}-00000-of-00001.parquet",
        "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    )
    passages = pq.read_table(io.BytesIO(b))["text"]
    for i in old["general_ids"]:
        q = passages[i].as_py().strip()
        index.prompts.add(canonical(q))
        index.add(fingerprints(q))
    # Reconstructed with data_s58.build_study58_splits, checked against its CPU receipt.
    paired = json.loads(
        checked(
            (OPS / "s58_manifest.json").read_bytes(),
            "4d5d3aa2f568e9e4cd8dbf08b1436fa4b35b410fde6b87f0d85dd1b8ff2a9deb",
        )
    )
    require(
        old["gsm_revision"] == paired["gsm_rev"] == PINS["math"][2], "prior revision"
    )
    test = raw(
        "math_test",
        f"https://huggingface.co/datasets/openai/gsm8k/resolve/{paired['gsm_rev']}/main/test-00000-of-00001.parquet",
        "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    )
    for i in set(old["train_ids"] + paired["seed_5811_ids"] + paired["seed_5812_ids"]):
        _, q, a, _ = table[i]
        index.prompts.add(canonical(q))
        index.add(fingerprints(q, a))
    for _, q, a, _ in records("math", pq.read_table(io.BytesIO(test)).to_pylist()):
        index.prompts.add(canonical(q))
        index.add(fingerprints(q, a))


def other_prompts(index):
    import base64

    def add(q):
        c = canonical(q)
        if c and c not in index.prompts:
            index.prompts.add(c)
            index.add(fingerprints(q))

    for i in range(61, 66):
        blob = checked(
            prior_file(i, f"s{i}_data_bundle.json.gz"),
            "04f04f5b751a39346ab1dcf98c76912d487efe225eae7ee04c2a30b2da4c2ce7",
        )
    for line in base64.b64decode(
        json.loads(gzip.decompress(blob))["math_tasks.jsonl"]
    ).splitlines():
        add(json.loads(line)["problem"])
    for name, pin in [
        ("train", "a393b036dde5f73e11c19dc7eeaa5b712c96a74e5cf41be2f08d207fccc8656d"),
        ("sealed", "d45ec04cdd8c9d235394eacf53b849bbe1e45f41c65db84a33aeb904e8cf3ef0"),
    ]:
        for row in json.loads(
            gzip.decompress(checked(prior_file(69, name + ".json.gz"), pin))
        ):
            add(row[1])
    native = json.loads(
        gzip.decompress(
            checked(
                prior_file(73, "s73_data_bundle.json.gz"),
                "6bf77976d7a1c0f466bfcf047b29667b97360b4d83d9da18e0b8af8010e0867a",
            )
        )
    )
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_str(
        checked(
            prior_file(73, "native/tokenizer_p1536.json"),
            "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b",
        ).decode()
    )

    seen = set()

    def decode_prompt(r):
        q = tokenizer.decode(r["input_ids"][: r["prompt_len"]])
        require("user\n" in q and "assistant" in q, "native prompt")
        q = q.split("user\n", 1)[1].rsplit("assistant", 1)[0]
        a = tokenizer.decode(r["input_ids"][r["prompt_len"] :])
        if (q, a) not in seen:
            seen.add((q, a))
            index.prompts.add(canonical(q))
            index.add(fingerprints(q, a, code=True))

    (replay,) = HERE.parent.glob("study68_*/out/replay_manifest.json")
    for row in json.loads(
        checked(
            replay.read_bytes(),
            "1637b3a2a8c7ff5c6b0fcc709d57c762535eb550a0c6c8bd317a7451cda3e92a",
        )
    )["rows"]:
        add(tokenizer.decode(row))
    for row in native["docs"]:
        add(tokenizer.decode(row[-1]))
    for row in native["indic"]:
        add(tokenizer.decode(row))
    for key in ("math", "code", "dev", "train"):
        for r in native[key]:
            decode_prompt(r)
    for name, pin in [
        (
            "heldout_v1",
            "21c6e4b2df8dae9d69e254f4a00fc934d2a3c70f0675065a03724299d94312bb",
        ),
        (
            "math_train",
            "5148ce7a52f8767755957d8981bc9db3a62d8049fcc3369835223762d8180de4",
        ),
        (
            "a4_train",
            "c39626735fe7c25f28821a6252e65df394201396d713460f781e4685f0e9b3e5",
        ),
    ]:
        for i in (60, 66, 67):
            blob = checked(gzip.decompress(prior_file(i, name + ".jsonl.gz")), pin)
        for line in blob.splitlines():
            r = json.loads(line)
            if "text" in r:
                add(r["text"])
            else:
                decode_prompt(r)
    # Any additional study must supply a resolved prompt ledger before sealing.
    return {r["id"] for r in native["train"] + native["dev"]}


class PrefixIndex:
    def __init__(self, prompts):
        self.by_first = collections.defaultdict(set)
        self.update(prompts)

    def update(self, prompts):
        for p in prompts:
            self.by_first[p.partition(" ")[0]].add(p)


def prefix_collision(q, prompts):
    c = canonical(q) + " "
    if isinstance(prompts, PrefixIndex):
        prompts = prompts.by_first[c.partition(" ")[0]]
    return any(c.startswith(p + " ") or (p + " ").startswith(c) for p in prompts)


def order(gid):
    return digest(("S74|" + gid).encode())


def select(src, rows, tok, index, ids, excluded, parts, audit):
    groups = collections.defaultdict(list)
    for g, q, a, stem in rows:
        if q and not (src == "math" and re.search(r"<<|>>", a)):
            groups[sha(g)].append((sha([src, q, a]), q, a, stem))
    available = sorted(groups.keys() - excluded, key=order)
    needed = 192 if src in SOURCES[:2] else 512
    count = eligible = 0
    for gid in available:
        possible = False
        for rid, q, a, stem in sorted(groups[gid]):
            packed = tokenize(tok, q, a)
            if not packed:
                continue
            possible = True
            fp = fingerprints(q, a, src == "code", stem)
            if (
                rid in ids
                or index.collision(fp)
                or any(prefix_collision(x, index.prompts) for x in (q, stem) if x)
            ):
                continue
            key = ("dev" if count < 64 else "target") if needed == 192 else "fresh"
            parts[key].append(
                {
                    "id": rid,
                    "source": src,
                    "group": gid,
                    "ids": packed[0],
                    "start": packed[1],
                }
            )
            audit.append([rid, fp])
            index.add(fp)
            index.prompts.update(canonical(x) for x in (q, stem) if x)
            ids.add(rid)
            excluded.add(gid)
            count += 1
            break
        eligible += int(possible)
        if count == needed:
            break
    return {
        "groups": len(groups),
        "unused": len(available),
        "tokenizable_seen": eligible,
        "selected": count,
        "needed": needed,
    }


def reconstruct():
    import pyarrow.parquet as pq

    OPS.mkdir(exist_ok=True)
    for name, pair in PROOFS.items():
        raw(name + ".grant", *pair)
    raw("math500.jsonl", *MATH)
    tok = tokenizer()
    with tarfile.open(fileobj=io.BytesIO(raw("django", *DJANGO)), mode="r:gz") as ar:
        (OPS / "code.grant").write_bytes(ar.extractfile("django-3.2/LICENSE").read())
        proof()
        parts, index, ids, excluded = priors()
        tables = {"code": list(functions(ar))}
    for src, (repo, config, rev, pin) in PINS.items():
        b = raw(
            src,
            f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{config}/train-00000-of-00001.parquet",
            pin,
        )
        tables[src] = list(records(src, pq.read_table(io.BytesIO(b)).to_pylist()))
    # Recover original prompts (including stems) by the prior content IDs.
    resolved = set()
    for src, table in tables.items():
        for g, q, a, stem in table:
            rid = sha([src, q, a])
            if rid in ids:
                resolved.add(rid)
                index.prompts.update(canonical(x) for x in (q, stem) if x)
    require(resolved == ids, "unresolved prior prompt")
    # Verify masks and IDs against the pinned source text, including every train row.
    old = {r["id"]: r for rows in parts.values() for r in rows}
    for src, table in tables.items():
        for g, q, a, _ in table:
            row = old.get(sha([src, q, a]))
            if row is not None and sha(g) == row["group"]:
                del old[row["id"]]
                require(
                    tokenize(tok, q, a) == (row["ids"], row["start"]),
                    "historical tokenizer/group",
                )

    require(not old, "missing historical group")
    print("S74_HISTORY_REPLAY rows=1024 arrays=" + sha(parts), flush=True)
    earlier_math(index, tables["math"])
    native = other_prompts(index)
    with tarfile.open(fileobj=io.BytesIO(raw("sympy", *SYMPY)), mode="r:gz") as ar:
        notice = checked(
            ar.extractfile("sympy-sympy-1.13.3/LICENSE").read(), SYMPY_LICENSE
        )
        require(
            all(
                line in notice.split(b"----", 1)[0]
                for line in (
                    b"a. Redistributions of source code",
                    b"b. Redistributions in binary form",
                    b"c. Neither the name of SymPy",
                    b"without specific prior written permission.",
                    b'CONTRIBUTORS "AS IS"',
                )
            ),
            "SymPy BSD-3-Clause",
        )
        tables["code"] = list(functions(ar, "sympy"))
    index.prompts = PrefixIndex(index.prompts)
    audit = []
    parts.update(dev=[], target=[], fresh=[])
    stats = {
        src: select(src, tables[src], tok, index, ids, excluded, parts, audit)
        for src in SOURCES
    }
    (OPS / "capacity.json").write_bytes(encode(stats))
    print("S74_CAPACITY", stats, flush=True)
    for src, row in stats.items():
        require(
            row["selected"] == row["needed"],
            f"{src} shortfall {row['selected']}/{row['needed']} distinct groups",
        )
    require(native, "missing native ledger")
    meta = {
        "history": HISTORY_META,
        "prior": PRIOR_PINS,
        "pins": PINS,
        "django": DJANGO,
        "sympy": SYMPY,
        "sympy_notice": notice.decode(),
        "sympy_license_sha256": SYMPY_LICENSE,
        "tokenizer": [MODEL_ID, MODEL_REV],
        "licenses": LICENSES,
        "proofs": PROOFS,
        "attribution": ATTRIBUTION
        + ["SymPy Development Team, SymPy 1.13.3, fresh dev and target code only"],
        "arrays": sha(parts),
        "audit": sha(audit),
    }
    return {"parts": parts, "meta": meta}


def load(directory=OPS, audit=False):
    obj = json.loads(gzip.decompress((directory / BUNDLE).read_bytes()))
    parts, meta = obj["parts"], obj["meta"]
    require(
        meta["arrays"] == sha(parts)
        and sha(meta) == (directory / "s74.seal").read_text(),
        "bundle integrity",
    )
    require(
        meta["history"] == HISTORY_META
        and meta["sympy"] == list(SYMPY)
        and digest(meta["sympy_notice"].encode())
        == meta["sympy_license_sha256"]
        == SYMPY_LICENSE
        and meta["licenses"] == LICENSES
        and meta["tokenizer"] == [MODEL_ID, MODEL_REV],
        "provenance",
    )
    for split, n in PANELS.items():
        ss = SOURCES[2:] if split in ("ret", "fresh") else SOURCES[:2]
        require(
            [r["source"] for r in parts[split]] == [s for s in ss for _ in range(n)],
            "panel",
        )
    if audit:
        require(encode(reconstruct()) == encode(obj), "cold replay")
    return parts


def stage():
    obj = reconstruct()
    path = OPS / BUNDLE
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(encode(obj), mtime=0))
    tmp.replace(path)
    (OPS / "s74.seal").write_text(sha(obj["meta"]))
    load()
    print("STUDY74_STAGE_PASS", sha(obj["meta"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, action="store_true")
    parser.parse_args()
    stage()
