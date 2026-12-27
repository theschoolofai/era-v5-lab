"""CPU-only provenance and exclusion audit. Workers consume only the sealed outputs."""

import gzip
import hashlib
import importlib.util
import json
import random
import shutil
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OPS = ROOT / ".ops"
BUNDLE = OPS / "s73_data_bundle.json.gz"
N = ROOT.parent
W = N / "pr_worktrees"
T = "teams/10-post-training"
D = N / "study54_bf16_sr_muon/.ops"
I = D / "mount/_cpu/inputs"
S = N / "study68_prod_wd_replay_p_dr2"
H = W / "g10_study53_dr2_interior_depth_hiddencfa" / T
S72 = N / "study72_depth_graded_attn_routing_olmoe/data_s72.py"
S68 = S / "data_s68.py"
REF = W / "g10_hybrid_optim_bf16_sr" / T / "capstone/hybrid_optim.py"
ADAPTER = W / "g10_study59_muon_master_vs_sr" / T / "rl-loop/team5_adapter.py"
CONFIG = D / "mount/_cpu/work/adapter.yaml"
TOK = I / "artifacts/tokenizer_p1536.json"
A4 = I / "sft_inputs/a4_train.jsonl"
DEV = I / "sft_inputs/dev.jsonl"
HELD = I / "heldout/heldout_v1.jsonl"
SRC = I / "heldout/heldout_v1_sources.jsonl"
MATH = (
    N.parent
    / "sft-v1-firewall-2026-11-16/rl_rebuild/run2/pool/rl-math-hendrycks-math-train.v1.pool.jsonl"
)
REPLAY = S / "out/replay_manifest.json"
RUNTIME = OPS / "native"
SEEDS = (7311, 7312)
SLICES = dict(
    zip(
        [
            "as",
            "bn",
            "code",
            "en",
            "gu",
            "hi",
            "kn",
            "math",
            "ml",
            "mr",
            "or",
            "pa",
            "sci",
            "ta",
            "te",
        ],
        [20, 27, 338, 140, 31, 34, 38, 55, 30, 38, 53, 27, 170, 37, 21],
        strict=True,
    )
)


def group(root, files):
    return [root / f for f in files.split()]


PINS = [
    (
        N / "dryrun2_real_20261202/private/checkpoint.pt",
        "03378a4e11c21182e474cae5332f744dd6b7acf7ba2615f1f8e4ce8c455f93ac",
    ),
    (
        N / "study29_base_self_replay_muon_dr2/.ops/compact/checkpoint_model_only.pt",
        "010db1b2640783941b05033d5e4b599c14ce4ddaefc2299c821f1d0f58b226d1",
    ),
    (CONFIG, "199c4d240cb1d2e9df7bce31b80fa7b26cb6a2579d0b14dbdabc0e2f3dd0d3dd"),
    (TOK, "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"),
    (A4, "c39626735fe7c25f28821a6252e65df394201396d713460f781e4685f0e9b3e5"),
    (DEV, "29f69de4c467c27a80126b373c9820c6d7d40210225efe932a0406f7c7888538"),
    (HELD, "21c6e4b2df8dae9d69e254f4a00fc934d2a3c70f0675065a03724299d94312bb"),
    (SRC, "95585a25bdccb077130432d49b6427c5ff5f756d5b43b9c7033803326f65e0d6"),
    (MATH, "5148ce7a52f8767755957d8981bc9db3a62d8049fcc3369835223762d8180de4"),
    (
        group(S, "study_s68.py load_muon_s68.py data_s68.py g5_decode.py"),
        "7d09e8e6e80147c858ae99ef2510a87319574d977d09db4720a69f5be293453d",
    ),
    (REPLAY, "1637b3a2a8c7ff5c6b0fcc709d57c762535eb550a0c6c8bd317a7451cda3e92a"),
    (REF, "4695df7962f761978a17f5997f4715cfe267072ad021756771d41c395775b0d0"),
    (
        group(D / "pinned-repo" / T / "capstone", "sft_g5.py forget_bpb_kept.py"),
        "61360ac0436bad306f48ccf4e74a4156b8a6525973792433f8a2b34c548557cf",
    ),
    (
        group(
            W / "g10_study47_review_fix" / T / "results/study47_dr2_2seed_sr5_sr2p5",
            "study_s47.py out/summary.json",
        ),
        "2a4d69c7e6bc2b2f3a7c130cc48f2089489671d248d2285b7ea3a184c30eaa43",
    ),
    (
        group(
            H / "results/study53_dr2_interior_depth_hiddencfa",
            "study_s53.py study_s26.py metrics_s18.py mo"
            + "dal_s16.py cfa_s36.py study16_config.json out/summary.json",
        ),
        "5f1e4031748a976212c3618349bb13c0ead0dbc178e1dc7638bee2826b11929f",
    ),
    (ADAPTER, "7e72fc25cad500d8003d86502d7e71b1a5357c129454f7c10e19cb4f91177a84"),
    (
        H / "licences/licence_table.md",
        "0fadd0d7f1cd4093dbbbbbd8a8b579ff4774d7c4b625abf8c0d0c728e5f261f5",
    ),
    (S72, "76d005d8a9784bb45d0f9cf89fef0068fbc4364638e0c2bde0eac9a110222a6b"),
]
P32 = "ca270a7d8f117c945f1429158b00a6d101d386f4aee94a568ae7b87bab9ae406"
P45 = "f9baad68e4e4474daa2fc2c50ea7b32c4ed7418f21e517d2342fe6b4487a9048"
MANIFEST68 = "b166f0d56ca175e6824bc6e8e78b4fcb76ba8dd550067e41821ff4f47a77b2e0"
DENY = "76d005d8a9784bb45d0f9cf89fef0068fbc4364638e0c2bde0eac9a110222a6b"
RETAINED = "e36783983d0f897ed00754fc90280109c639c73abf8fb17201a749f3d2b68617"
CHAT1 = "ccda1f723b6ae1d24b6a722948b0f840886308936e26b0e229bfab87ed72827c"
CHAT2 = "26241b87bb2a087ae78f4db8b35749ee319efd75497e4e034cc6a8ea2d8ac6cc"
REP1 = "545f3e447aface6b89afaf3a8d9b3747133b27ed1762cec830f351be5ec54c64"
REP2 = "90e166e987af7401a4c8241717c75107971297ba3d0dc6d7970b8869d10045d0"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def J(obj):
    return sha(encode(obj))


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pinned():
    for p, want in PINS:
        actual = (
            sha(b"".join(bytes.fromhex(file_sha(f)) for f in p))
            if isinstance(p, list)
            else file_sha(p)
        )
        check(actual == want, (p, actual, want))
    print("Input pins", [s for _, s in PINS], flush=True)


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return mod


def native_stage():
    import torch
    import yaml

    a, b = [
        torch.load(path, map_location="cpu", weights_only=False) for path, _ in PINS[:2]
    ]
    check(
        a["step"] == b["step"] == 1221
        and len(a["model"]) == 483
        and a["model"].keys() == b["model"].keys()
        and all(torch.equal(v, b["model"][k]) for k, v in a["model"].items()),
        "compact",
    )
    del a, b
    cfg = yaml.safe_load(CONFIG.read_text())

    def put(path, rel):
        dest = RUNTIME / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or file_sha(dest) != file_sha(path):
            shutil.copyfile(path, dest)

    g = cfg["g5"]
    for rel in g["files_sha256"]:
        f = Path("teams/05-architecture") / rel
        put(Path(g["root"]) / f, f)
    f = "teams/04-ke2/fixtures/kas_v2/kas_v2_fixture.npz"
    put(Path(g["root"]) / f, f)
    f = "teams/03-tokenizer/counts/p1536_counts.json"
    put(Path(g["root"]) / f, f)
    g.update(root=".", pin="file_hashes", source_commit=g.pop("commit"))
    for f in ("manifest.json", "summary.json", "checkpoint.pt"):
        put(Path(cfg["run_folder"]["path"]) / f, "run/" + f)
    cfg["run_folder"]["path"] = "run"
    for section, key in [
        ("ke2", "table"),
        ("tokenizer", "path"),
        ("tokenizer", "chat_template"),
    ]:
        src = Path(cfg[section][key])
        put(src, src.name)
        cfg[section][key] = src.name
    for f in ("template_env.py", "render.py"):
        put(ADAPTER.parent.parent / "chat-format" / f, "chat-format/" + f)
    f = "special-tokens/special_tokens_v1.md"
    put(ADAPTER.parent.parent / f, f)
    put(ADAPTER, "rl-loop/team5_adapter.py")
    put(S / "g5_decode.py", "rl-loop/g5_decode.py")
    put(D / "pinned-repo" / T / "sft/bench/gen_diagnostics.py", "gen_diagnostics.py")
    (RUNTIME / "adapter.yaml").write_text(yaml.safe_dump(cfg))
    return {
        str(p.relative_to(RUNTIME)): file_sha(p)
        for p in sorted(RUNTIME.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


def native(device="cpu"):
    sys.path[:0] = [str(RUNTIME / "rl-loop"), str(RUNTIME)]
    import team5_adapter

    bundle = team5_adapter.build(
        RUNTIME / "adapter.yaml", device=device
    ).require_bundle()
    check(
        sum(p.numel() for p in bundle.model.parameters()) == 176398881,
        "parameter count",
    )
    return bundle


def lines(path):
    with path.open() as f:
        return [json.loads(l) for l in f]


def windows(bundle):
    from week2.data import DocumentWindows

    w = DocumentWindows(HELD, bundle.artifacts, 2048, sources_path=SRC)
    docs = []
    offset = 0
    for r in lines(HELD):
        ids = bundle.artifacts.encode(r["text"])
        sl = w.window_slices[offset]
        for start in range(0, len(ids), 2048):
            x, y, _ = w.windows[offset]
            check(
                x + [y[-1]]
                == [ids[start - 1] if start else 130725] + ids[start : start + 2048]
                and w.window_slices[offset] == sl,
                "window",
            )
            offset += 1
        docs.append([r["id"], sl, len(r["text"].encode()), ids])
    check(
        (len({x[0] for x in docs}), offset, w.tokens, w.raw_bytes)
        == (1059, 1125, 549042, 3775551)
        and Counter(x[1] for x in docs) == SLICES,
        "DocumentWindows",
    )
    return docs


def schedules(train, draws):
    plans = {}
    for seed in SEEDS:
        order = list(range(len(train)))
        random.Random(seed).shuffle(order)
        batches = [order[i * 3609 // 243 : (i + 1) * 3609 // 243] for i in range(243)]
        counts = [
            sum(sum(train[j]["loss_mask"][1:]) for j in batch) for batch in batches
        ]
        total = sum(counts[:182])
        cursor = 490 * (seed - SEEDS[0])
        replay = []
        used = 0
        for step in range(243):
            demand = (
                round(Fraction(48079 * sum(counts[: min(step + 1, 182)]), total)) - used
            )
            batch = []
            while demand:
                ids = draws[cursor]
                n = min(demand, ids.index(36, 1) if 36 in ids[1:] else 255)
                batch.append(ids[: n + 1])
                demand -= n
                used += n
                cursor += 1
            replay.append(batch)
        plans[str(seed)] = {"chat": batches, "replay": replay}
    return plans


def prefix(row):
    return row["input_ids"][: row["prompt_len"]]


def panels(dev):
    reps = {}
    for r in dev:
        reps.setdefault(tuple(prefix(r)), r)
    return {
        str(k): sorted(rows, key=lambda x: x["id"])[:k]
        for k, rows in [(32, dev), (45, reps.values())]
    }


def clean():
    from tokenizers import Tokenizer

    meta = A4.with_name("slice.json")
    check(
        file_sha(meta)
        == "d2add2304f681303e31a5eacbd2f0278a0bc9a385db47fe725296b70396eab36",
        "shards",
    )
    info = json.loads(meta.read_text())
    check(
        info["files"][A4.name]["sha256"] == file_sha(A4)
        and [(x["file"], x["shard"]) for x in info["inputs"]]
        == [("pack.firewalled.jsonl", str(i)) for i in range(4)],
        "shard provenance",
    )
    s = module(S68)
    f = module(S72)
    d = s.build_study68_data(A4, MATH, HELD, SRC, TOK)
    check(d["manifest_sha256"] == MANIFEST68, "S68 manifest")
    draws = json.loads(REPLAY.read_text())
    check(s.plan_replay(d["schedules"], draws["rows"])[0] == draws, "draw provenance")
    tok = Tokenizer.from_file(str(TOK))

    def decorate(r):
        prompt = tok.decode(prefix(r), False)
        user = s.normalize_prompt(
            prompt.split("<|im_start|>user\n")[1].split("<|im_end|>")[0]
        )
        ans = tok.decode(r["input_ids"][r["prompt_len"] :], False).split("<|im_end|>")[
            0
        ]
        r["user"] = J(user)
        return user, ans

    def row(r):
        return {
            "id": r.row_id,
            "input_ids": list(r.input_ids),
            "loss_mask": list(r.loss_mask),
            "prompt_len": r.prompt_len,
        }

    sealed = {src: [row(r) for r in rows] for src, rows in d["test_by_src"].items()}
    dev = lines(DEV)
    tests = {"dev": dev, **sealed}
    indices = {"bench": f.deny(), "held": f.Index()}
    for x in lines(HELD):
        indices["held"].add(f.fingerprints(x["text"]))
    for src, rows in tests.items():
        indices[src] = f.Index()
        for r in rows:
            indices[src].add(f.fingerprints(*decorate(r), code=src != "math"))
    code = {r["user"] for r in sealed["code"]}
    other = {r["user"] for r in dev + sealed["math"]}
    exact = {tuple(prefix(r)) for r in sealed["code"]}
    rows = lines(A4)
    check(
        len(rows) == 3903
        and len(code) == 47
        and sum(tuple(prefix(r)) in exact for r in rows) == 208,
        "A4 overlap",
    )
    keep = []
    collisions = []
    for r in rows:
        q, a = decorate(r)
        check(
            r["split"] == "train"
            and r["id"].startswith("sft-code-opencodereasoning-2/")
            and r["user"] not in other,
            "source or dev overlap",
        )
        if r["user"] in code:
            continue
        fp = f.fingerprints(q, a, True)
        for src, idx in indices.items():
            if idx.collision(fp):
                check(
                    src == "code"
                    and any(
                        x["id"].endswith("/24633")
                        and f.canonical(decorate(x)[1]) == f.canonical(a)
                        for x in sealed[src]
                    ),
                    ("unexpected collision", src, r["id"]),
                )
                collisions.append(r["user"])
        keep.append(r)
    check(
        len(keep) == 3624 and len(collisions) == 6 and len(set(collisions)) == 2,
        ("overlap", len(keep), len(collisions)),
    )
    train = [r for r in keep if r["user"] not in collisions]
    plans = schedules(train, draws["rows"])
    for plan in plans.values():
        for batch in plan["replay"]:
            for ids in batch:
                text = tok.decode(ids[1:], False)
                fp = f.fingerprints(text)
                check(
                    not any(idx.collision(fp) for idx in indices.values()),
                    "replay contamination",
                )
    print(
        "S68",
        MANIFEST68,
        "removed 279 + 15, remaining collisions",
        dict.fromkeys(indices, 0),
        flush=True,
    )
    return dict(
        train=train,
        plans=plans,
        dev=dev,
        indic=[list(r.input_ids) for r in d["drift"]],
        **sealed,
    )


def validate(d):
    tr = d["train"]

    def labels(rows):
        return sum(sum(r["loss_mask"][1:]) for r in rows)

    ids = [x["id"] for x in tr]
    check(
        (
            len(tr),
            len({x["user"] for x in tr}),
            sum(len(x["input_ids"]) for x in tr),
            labels(tr),
            J(ids),
        )
        == (3609, 755, 1314696, 258157, RETAINED),
        ("retained", len(tr), J(ids)),
    )
    check(
        [(len(d[k]), labels(d[k])) for k in ["dev", "code", "math"]]
        == [(147, 168892), (48, 2499), (96, 697)],
        "supports",
    )
    check(
        len(d["indic"]) == 256 and sum(len(x) - 1 for x in d["indic"]) == 62123, "Indic"
    )
    for k, p in panels(d["dev"]).items():
        check(
            J(list(map(prefix, p))) == {"32": P32, "45": P45}[k]
            and len({tuple(prefix(r)) for r in p}) == {"32": 23, "45": 45}[k],
            "panel " + k,
        )
        if k == "45":
            check(len({r["user"] for r in p}) == 33, "user groups")
    for i, seed in enumerate(SEEDS):
        p = d["plans"][str(seed)]
        b, r = p["chat"], p["replay"]
        chat = J([[ids[j] for j in batch] for batch in b])
        check(
            Counter(map(len, b)) == {15: 207, 14: 36} and chat == (CHAT1, CHAT2)[i],
            ("chat digest", chat),
        )
        check(
            len(r) == 243
            and sum(map(len, r)) == (282, 290)[i]
            and sum(len(x) - 1 for batch in r for x in batch) == 48079
            and not any(r[182:])
            and J(r) == (REP1, REP2)[i],
            ("replay digest", J(r)),
        )
    return True


def stage():
    OPS.mkdir(exist_ok=True)
    pinned()
    d = clean()
    validate(d)
    d["runtime"] = native_stage()
    d["docs"] = windows(native())
    d["pins"] = [s for _, s in PINS]
    raw = encode(d)
    BUNDLE.write_bytes(gzip.compress(raw, compresslevel=5, mtime=0))
    print(
        "3609 chats 755 users 1314696 tokens 258157 labels",
        RETAINED,
        "\n243 batches 207x15 36x14",
        CHAT1,
        CHAT2,
        "\nCool183 48079 targets 282/290 rows",
        REP1,
        REP2,
        "\ncl32 cl45",
        P32,
        P45,
        "\n1059 docs 1125 windows 549042 targets 3775551 bytes; Indic 256/62123 code 48/2499 math 96/697 dev 147/168892",
    )
    print(
        "BUNDLE",
        file_sha(BUNDLE),
        "CONTENT",
        sha(raw),
        "NATIVE",
        J(d["runtime"]),
        flush=True,
    )


CONTENT = "4e157d4d120de0158ff8ec230681bc60edd9b37c0eeb1da464031a790ff1cf73"
PACKED = "6bf77976d7a1c0f466bfcf047b29667b97360b4d83d9da18e0b8af8010e0867a"


def load(runtime=True):
    check(file_sha(BUNDLE) == PACKED, "compressed bundle")
    raw = gzip.decompress(BUNDLE.read_bytes())
    check(sha(raw) == CONTENT, "bundle content")
    d = json.loads(raw)
    check([h for _, h in PINS] == d["pins"], "pins")
    validate(d)
    if runtime:
        for path, digest in d["runtime"].items():
            check(file_sha(RUNTIME / path) == digest, path)
    return d


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", action="store_true", required=True)
    parser.parse_args()
    stage()

    load()
