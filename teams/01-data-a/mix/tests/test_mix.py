"""make_mix.py and mix_loader.py (D4) on small shards written here: each token of a shard is base + its position, the
base being the shard's own, so a row's first token says which shard and offset it was read from.

  python -m pytest teams/01-data-a/mix/tests/test_mix.py
"""
import hashlib
import json
import random
import textwrap
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / "07-infrastructure" / "ckpt"))
import make_mix as mm  # noqa: E402
import mix_loader as ml  # noqa: E402
from verify_shards import HEADER_BYTES, MAGIC, VERSION  # noqa: E402

TOK = "e6" * 32
SEQ = 16
STEP = 1_000_000  # token values: shard number x STEP + position
# (shard_id, pack, lane, split, tokens)
SHARDS = [
    ("code-a-train-000000", "code-a", "code", "train", 3000), ("code-a-train-000001", "code-a", "code", "train", 2500),
    ("code-b-train-000000", "code-b", "code", "train", 1000),
    ("cadj-a-train-000000", "cadj-a", "code-adjacent", "train", 600),
    ("en-a-train-000000", "en-a", "english", "train", 4000), ("en-a-train-000001", "en-a", "english", "train", 4000),
    ("ind-a-train-000000", "ind-a", "indic", "train", 1000), ("ind-b-train-000000", "ind-b", "indic", "train", 1500),
    ("math-a-train-000000", "math-a", "math", "train", 1600),
    ("sci-a-train-000000", "sci-a", "science", "train", 4000),
    ("code-a-validation-000000", "code-a", "code", "validation", 300),
    ("en-a-validation-000000", "en-a", "english", "validation", 400),
    ("ind-a-validation-000000", "ind-a", "indic", "validation", 200),
]
LANES = {"code": 0.2, "code-adjacent": 0.05, "english": 0.4, "indic": 0.08, "math": 0.12, "science": 0.15}


def write_shard(folder, number, sid, pack, lane, split, n, tok=TOK, tokens=None):
    arr = np.asarray(tokens if tokens is not None else number * STEP + np.arange(n), dtype="<u4")
    header = np.zeros(HEADER_BYTES // 4, dtype="<i4")
    header[:3] = (MAGIC, VERSION, len(arr))
    data = header.tobytes() + arr.tobytes()
    (folder / f"{sid}.bin").write_bytes(data)
    m = {"schema_version": "shard-v1", "dataset_version": "corpus-v1", "shard_id": sid, "payload_uri": f"{sid}.bin",
         "payload_sha256": hashlib.sha256(data).hexdigest(), "payload_bytes": len(data), "token_count": len(arr),
         "tokenizer_sha256": tok, "pack_id": pack, "capability_lane": lane, "split": split}
    (folder / f"{sid}.json").write_text(json.dumps(m), encoding="utf-8")
    return m


@pytest.fixture
def shards(tmp_path):
    folder = tmp_path / "shards"
    folder.mkdir()
    for i, row in enumerate(SHARDS):
        write_shard(folder, i, *row)
    return folder


def spec(tokens=40_000, lanes=None, **train):
    return {"mix_id": "test", "seq_len": SEQ, "seed": 7, "train": {"tokens": tokens, "lanes": lanes or dict(LANES), **train}}


def make(folder, s=None, out=None, **kw):
    mix = mm.resolve(s or spec(), mm.read_shards([folder]), **kw)
    if out:
        mm.write(mix, out)
    return mix


def packs(mix):
    return {p["pack_id"]: p for p in mix["train"]["resolved"]}


# --- make_mix ------------------------------------------------------------------------------------------------------------

def test_rows_shares_and_epochs(shards):
    mix = make(shards)
    t, p = mix["train"], packs(mix)
    assert t["rows"] == 40_000 // SEQ and sum(x["rows"] for x in t["resolved"]) == t["rows"]
    assert [x["pack_id"] for x in t["resolved"]] == ["code-a", "code-b", "cadj-a", "en-a", "ind-a", "ind-b", "math-a",
                                                     "sci-a"]
    assert p["code-a"]["windows"] == (3000 - 1) // SEQ + (2500 - 1) // SEQ and p["code-a"]["shards"] == 2
    for lane, w in LANES.items():  # largest remainder: each lane within one row of its weight
        assert abs(t["lane_rows"][lane] - Fraction(repr(w)) * t["rows"]) < 1
    for x in t["resolved"]:  # ... and each pack within one row of its part of the lane's rows
        lane_share = Fraction(x["share"]) / Fraction(repr(LANES[x["lane"]]))
        assert abs(x["rows"] - lane_share * t["lane_rows"][x["lane"]]) < 1 + 1e-6
        assert x["epochs"] == round(x["rows"] / x["windows"], 4)
    # inside a lane, in proportion to windows: the packs are read about as often as each other
    assert abs(p["ind-a"]["epochs"] - p["ind-b"]["epochs"]) < 0.05
    assert sum(t["lane_rows"].values()) == t["rows"]
    assert abs(t["lane_rows"]["indic"] - 0.08 * t["rows"]) <= 2
    assert mix["validation"] == {"shards": 3, "tokens": 900}
    assert [e["split"] for e in mix["shards"]] == ["train"] * 10 + ["validation"] * 3
    assert mix["tokenizer_sha256"] == TOK and mix["dataset_versions"] == ["corpus-v1"]


def test_pack_weight_and_lane_left_out(shards):
    lanes = dict(LANES, science=0.0, english=0.55)
    mix = make(shards, spec(lanes=lanes, packs={"ind-b": 3.0}))
    p = packs(mix)
    assert "sci-a" not in p and not any(e["pack_id"] == "sci-a" and e["split"] == "train" for e in mix["shards"])
    w_a, w_b = p["ind-a"]["windows"], 3 * p["ind-b"]["windows"]
    assert abs(p["ind-b"]["share"] / p["ind-a"]["share"] - w_b / w_a) < 1e-6
    zero = make(shards, spec(packs={"ind-b": 0}))
    assert "ind-b" not in packs(zero) and packs(zero)["ind-a"]["share"] == pytest.approx(0.08)


@pytest.mark.parametrize("change, message", [
    (lambda s: s["train"]["lanes"].update(code=0.3), "add up to"),
    (lambda s: s["train"]["lanes"].update(general_language=0.0), "must give each of"),
    (lambda s: s["train"]["lanes"].pop("math"), "must give each of"),
    (lambda s: s["train"]["lanes"].update(code=-0.1, english=0.7), "at least 0"),
    (lambda s: s["train"].update(packs={"ind-z": 1}), "ind-z"),
    (lambda s: s["train"].update(lane={"code": 1}), "unknown field lane"),
    (lambda s: s.update(seq_len=0), "seq_len"),
    (lambda s: s["train"].update(tokens=20 * SEQ ** 3), "above max_epochs"),
    (lambda s: s["train"].update(max_epochs=0), "above 0"),
])
def test_spec_refused(shards, change, message):
    s = spec()
    change(s)
    with pytest.raises(mm.Refused, match=message):
        make(shards, s)


def test_above_max_epochs_names_the_pack_and_the_gap(shards):
    with pytest.raises(mm.Refused) as e:
        make(shards, spec(tokens=300_000))
    msg = str(e.value)
    assert "cadj-a (code-adjacent)" in msg and "unique tokens short" in msg and "max 4" in msg


def test_max_epochs_is_configurable(shards):
    mix = make(shards)
    most = max(p["epochs"] for p in mix["train"]["resolved"])
    assert 1 < most <= 4 and mix["train"]["max_epochs"] == 4
    with pytest.raises(mm.Refused, match="max 1"):
        make(shards, spec(max_epochs=1))
    assert make(shards, spec(max_epochs=most + 0.001))["train"]["max_epochs"] == most + 0.001


def test_shards_refused(shards, tmp_path):
    for f in shards.glob("math-a-*"):
        f.rename(tmp_path / f.name)
    with pytest.raises(mm.Refused, match="lane math has weight"):  # a lane with weight and no shard
        make(shards)
    for f in tmp_path.glob("math-a-*"):
        f.rename(shards / f.name)
    write_shard(shards, 90, "en-b-train-000000", "en-b", "english", "train", 500, tok="ab" * 32)
    with pytest.raises(mm.Refused, match="more than one tokenizer_sha256"):
        make(shards)
    for f in shards.glob("en-b-*"):
        f.unlink()
    # a validation .bin copied in as a train shard: the same payload_sha256 under another id
    v = json.loads((shards / "en-a-validation-000000.json").read_text())
    (shards / "en-a-train-900000.bin").write_bytes((shards / "en-a-validation-000000.bin").read_bytes())
    m = dict(v, shard_id="en-a-train-900000", split="train", payload_uri="en-a-train-900000.bin")
    (shards / "en-a-train-900000.json").write_text(json.dumps(m))
    with pytest.raises(mm.Refused, match="same .bin"):
        make(shards)
    (shards / "notes.json").write_text("{}")
    with pytest.raises(mm.Refused, match="not a shard manifest"):
        make(shards)


def test_leak_summary(shards):
    mix = make(shards)
    summary = {"passed": True, "shards": {e["shard_id"]: {"set": e["split"], "payload_sha256": e["payload_sha256"]}
                                          for e in mix["shards"]}}
    got = make(shards, leak_summary=summary, leak_summary_sha256="ab" * 32)
    assert got["leak_check"] == {"summary_sha256": "ab" * 32, "passed": True}
    with pytest.raises(mm.Refused, match="did not pass"):
        make(shards, leak_summary=dict(summary, passed=False), leak_summary_sha256="ab" * 32)
    del summary["shards"]["ind-a-validation-000000"]
    with pytest.raises(mm.Refused, match="does not cover ind-a-validation-000000"):
        make(shards, leak_summary=summary, leak_summary_sha256="ab" * 32)


def test_check_mix_refuses_an_edited_mix(shards):
    mix = make(shards)
    for edit in (lambda m: m["train"]["resolved"][0].update(rows=m["train"]["resolved"][0]["rows"] + 1),
                 lambda m: m["shards"][0].update(payload_sha256="00" * 32),
                 lambda m: m["shards"].pop(),
                 lambda m: m["train"]["resolved"].reverse(),
                 lambda m: m["train"].update(max_epochs=1),
                 lambda m: m["train"].update(exact_lane="general_language")):
        bad = json.loads(json.dumps(mix))
        edit(bad)
        with pytest.raises(mm.Refused):
            mm.check_mix(bad)


def test_cli(shards, tmp_path, capsys):
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(spec()))
    out = tmp_path / "mix.json"
    assert mm.main(["--spec", str(sp), "--shards", str(shards), "--out", str(out), "--print"]) == 0
    printed = capsys.readouterr().out
    assert "| ind-b | indic |" in printed and "validation: 3 shards" in printed
    assert json.loads(out.read_text())["schema_version"] == "mix-v1"
    sp.write_text(json.dumps(spec(tokens=10 ** 9)))
    assert mm.main(["--spec", str(sp), "--shards", str(shards), "--out", str(tmp_path / "no.json")]) == 2
    assert not (tmp_path / "no.json").exists()


def test_lane_caps(shards):
    caps = make(shards)["train"]["lane_caps"]
    rows = 40_000 // SEQ
    assert caps["math"] == round(4 * 99 / rows, 6)  # math-a: 1,599 // 16 = 99 windows
    assert caps["code"] == round(4 * (187 + 156 + 62) / rows, 6)
    with pytest.raises(mm.Refused, match=r"lane math can take at most 0\.1584 at this budget \(weight 0\.17\)"):
        make(shards, spec(lanes=dict(LANES, math=0.17, english=0.35)))
    assert make(shards, spec(lanes=dict(LANES, math=0.158, english=0.362)))["train"]["lane_rows"]["math"] == 395
    weighted = make(shards, spec(packs={"ind-b": 3.0}))["train"]["lane_caps"]  # the most weighted pack binds
    assert weighted["indic"] == round(4 * (62 + 3 * 93) / 3 / rows, 6)


W1 = textwrap.dedent("""\
    # D6 proxy-run mix W1 (the format of #1046's mix/weights/*.yaml)
    name: W1
    lanes:
      english: .335
      code: .292
      code-adjacent: .100
      math: .148
      science: .045
      indic: .08
    """)


def test_weights_file(shards, tmp_path, capsys):
    pytest.importorskip("yaml")
    path = tmp_path / "W1.yaml"
    path.write_text(W1, encoding="utf-8")
    s = spec(tokens=20_000)
    del s["train"]["lanes"]
    w = mm.read_weights(path)
    mix = make(shards, s, weights=w)
    assert mix["train"]["lanes"] == {"english": 0.335, "code": 0.292, "code-adjacent": 0.1, "math": 0.148,
                                     "science": 0.045, "indic": 0.08}
    assert mix["train"]["weights_file"] == {"name": "W1", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    assert mix["train"]["lane_rows"]["indic"] == 100  # 0.08 x 1,250
    with pytest.raises(mm.Refused, match="not both"):
        make(shards, spec(tokens=20_000), weights=w)
    path.write_text(W1 + "exclude_packs: [ind-b]\n", encoding="utf-8")
    assert "ind-b" not in packs(make(shards, s, weights=mm.read_weights(path)))
    path.write_text(W1 + "indic_split: indic_share_v1.csv\n", encoding="utf-8")
    with pytest.raises(mm.Refused, match="indic_split"):
        mm.read_weights(path)
    path.write_text(W1, encoding="utf-8")
    sp, out = tmp_path / "spec.json", tmp_path / "mix.json"
    sp.write_text(json.dumps(s))
    assert mm.main(["--spec", str(sp), "--weights", str(path), "--shards", str(shards), "--out", str(out),
                    "--print"]) == 0
    printed = capsys.readouterr().out
    assert "weights file W1" in printed and "| indic | 0.08 | 100 |" in printed


def test_exact_lane_setting(shards):
    assert make(shards)["train"]["exact_lane"] == "indic"
    off = make(shards, spec(exact_lane=None))
    assert off["train"]["exact_lane"] is None and ml.Plan(off).exact is None
    assert make(shards, spec(exact_lane="math"))["train"]["exact_lane"] == "math"
    assert make(shards, spec(lanes=dict(LANES, indic=0.0, english=0.48)))["train"]["exact_lane"] is None
    with pytest.raises(mm.Refused, match="exact_lane"):
        make(shards, spec(exact_lane="general_language"))


# --- the order ------------------------------------------------------------------------------------------------------------

def floor_or_ceil(got, n, part, total):
    return n * part // total <= got <= -(-n * part // total)


def test_two_items_in_due_order_are_floor_or_ceil_in_every_window():
    rng = random.Random(5)
    for _ in range(40):
        total = rng.randint(50, 20_000)
        a = rng.randint(1, total - 1)
        full = [q for q, _ in ml.due_order([a, total - a], 0, total)]
        for n in (7, 64, 512):
            for s in range(0, max(0, total - n), max(1, (total - n) // 200)):
                assert floor_or_ceil(full[s:s + n].count(0), n, a, total)


def test_the_exact_lane_is_floor_or_ceil_in_every_batch(shards):
    mix = make(shards)
    plan = ml.Plan(mix)
    lanes = [r.lane for r in plan.rows(0, plan.rows_total)]
    indic = mix["train"]["lane_rows"]["indic"]
    for n in (8, 16, 64, 100):
        for s in range(0, plan.rows_total - n + 1):
            assert floor_or_ceil(lanes[s:s + n].count("indic"), n, indic, plan.rows_total)
    assert Counter(lanes) == Counter(mix["train"]["lane_rows"])  # every lane still gets exactly its rows

def test_due_order_exact_counts_and_any_start():
    rng = random.Random(3)
    for _ in range(60):
        counts = [rng.choice([0, 1, 2, 5, 17, 100, 999, 4096]) for _ in range(rng.randint(1, 7))]
        if not sum(counts):
            continue
        full = ml.due_order(counts, 0, sum(counts))
        for q, c in enumerate(counts):  # each item exactly its count, its rows in order
            assert [k for qq, k in full if qq == q] == list(range(c))
        for _ in range(10):
            s = rng.randrange(sum(counts))
            n = rng.randint(1, 80)
            assert ml.due_order(counts, s, n) == full[s:s + n]


def test_every_batch_holds_each_lane_share_to_within_2_rows():
    total = 200_000
    shares = [0.2, 0.05, 0.4, 0.08, 0.12, 0.15]
    counts = [int(s * total) for s in shares]
    full = ml.due_order(counts, 0, sum(counts))
    for b in (64, 512, 1000):
        for start in range(0, sum(counts) - b, 997):
            got = Counter(q for q, _ in full[start:start + b])
            for q, c in enumerate(counts):
                assert abs(got[q] - b * c / sum(counts)) < 2


@pytest.mark.parametrize("n", [1, 2, 3, 5, 16, 17, 255, 1000])
def test_permute_is_a_bijection(n):
    key = ml.perm_key(7, "en-a", 0)
    assert sorted(ml.permute(i, n, key) for i in range(n)) == list(range(n))
    if n > 16:
        assert [ml.permute(i, n, key) for i in range(n)] != list(range(n))
        assert [ml.permute(i, n, key) for i in range(n)] != [ml.permute(i, n, ml.perm_key(7, "en-a", 1)) for i in range(n)]


def test_each_window_is_read_floor_or_ceil_epochs_times(shards):
    mix = make(shards)
    plan = ml.Plan(mix)
    rows = plan.rows(0, plan.rows_total)
    per_pack = Counter(r.pack_id for r in rows)
    reads = Counter((r.shard_id, r.offset) for r in rows)
    for p in mix["train"]["resolved"]:
        assert per_pack[p["pack_id"]] == p["rows"]
        lo, hi = p["rows"] // p["windows"], -(-p["rows"] // p["windows"])
        mine = [reads.get((e["shard_id"], w * SEQ), 0) for e in mix["shards"]
                if e["split"] == "train" and e["pack_id"] == p["pack_id"] for w in range(e["windows"])]
        assert len(mine) == p["windows"] and set(mine) <= {lo, hi}
        assert sum(mine) == p["rows"]


# --- the loader -----------------------------------------------------------------------------------------------------------

def loader_for(shards, tmp_path, s=None, name="mix.json", **kw):
    out = tmp_path / name
    make(shards, s, out)
    return out, (lambda rank, world: ml.MixLoader(out, [shards], rank, world, **kw))


def test_rows_are_the_shard_tokens_and_never_validation(shards, tmp_path):
    out, factory = loader_for(shards, tmp_path, batch_rows=8)
    a = factory(0, 1)
    number = {row[0]: i for i, row in enumerate(SHARDS)}
    validation = {number[sid] for sid, _, _, split, _ in SHARDS if split == "validation"}
    for g in range(30):
        rows = a.rows(a.offset, 8)
        x = a.next().numpy()
        assert x.shape == (8, SEQ + 1)
        for r, row in zip(rows, x):
            n = number[r.shard_id]
            assert n not in validation
            assert row.tolist() == list(range(n * STEP + r.offset, n * STEP + r.offset + SEQ + 1))
    assert a.validation_shards() == ["code-a-validation-000000", "en-a-validation-000000", "ind-a-validation-000000"]


def test_loader_contract(shards, tmp_path):
    import loader_contract
    pytest.importorskip("torch")
    _, factory = loader_for(shards, tmp_path, batch_rows=8)
    assert loader_contract.check(factory) == []


def test_resume_on_another_mix_is_refused(shards, tmp_path):
    _, f1 = loader_for(shards, tmp_path, batch_rows=8)
    _, f2 = loader_for(shards, tmp_path, dict(spec(), seed=8), name="mix2.json", batch_rows=8)
    a = f1(0, 1)
    a.next()
    with pytest.raises(ValueError, match="another mix"):
        f2(0, 1).load_state_dict(a.state_dict())
    st = a.state_dict()
    assert set(st) == {"offset", "skip", "manifest"} and st["offset"] == 8
    a.add_skip(2)
    assert a.state_dict()["skip"] == [[8, 24]] and a.offset == 24


def test_loader_refuses_shards_that_are_not_the_mix(shards, tmp_path):
    out, factory = loader_for(shards, tmp_path, batch_rows=8)
    b = shards / "en-a-train-000000.bin"
    data = bytearray(b.read_bytes())
    data[-1] ^= 1  # same size and header, other content
    b.write_bytes(bytes(data))
    factory(0, 1)  # the default check reads headers and sizes only
    with pytest.raises(mm.Refused, match="sha256"):
        ml.MixLoader(out, [shards], verify="full")
    m = json.loads((shards / "en-a-train-000000.json").read_text())
    (shards / "en-a-train-000000.json").write_text(json.dumps(dict(m, payload_sha256="11" * 32)))
    with pytest.raises(mm.Refused, match="not the shard the mix lists"):
        factory(0, 1)
    (shards / "en-a-train-000000.json").unlink()
    with pytest.raises(mm.Refused, match="no manifest"):
        factory(0, 1)


def test_a_new_mix_rewrites_no_shard(shards, tmp_path):
    def hashes():
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(shards.iterdir())}
    before = hashes()
    out1, f1 = loader_for(shards, tmp_path, batch_rows=8)
    other = dict(LANES, english=0.25, science=0.3)
    out2, f2 = loader_for(shards, tmp_path, spec(lanes=other), name="mix2.json", batch_rows=8)
    a, b = f1(0, 1), f2(0, 1)
    xa = [a.next().numpy().tobytes() for _ in range(10)]
    xb = [b.next().numpy().tobytes() for _ in range(10)]
    assert hashes() == before
    assert out1.read_bytes() != out2.read_bytes() and xa != xb
    l1, l2 = json.loads(out1.read_text())["train"]["lane_rows"], json.loads(out2.read_text())["train"]["lane_rows"]
    assert l2["science"] > 1.9 * l1["science"]


def test_summary_and_cli(shards, tmp_path, capsys):
    out, _ = loader_for(shards, tmp_path)
    mix = json.loads(out.read_text())
    s = ml.summary(mix, mix["train"]["rows"], 64)
    for p in mix["train"]["resolved"]:
        got = s["packs"][p["pack_id"]]
        assert got["rows"] == p["rows"] and got["most_reads_of_a_window"] == -(-p["rows"] // p["windows"])
    for lane in s["lanes"].values():
        assert lane["realized"] == pytest.approx(lane["planned"], abs=1e-6) and lane["most_off_in_a_batch"] < 2
    assert s["exact_lane"] == "indic"
    assert s["lanes"]["indic"]["rows_in_a_batch"] == [5, 6]  # 64 x 200 / 2,500 = 5.12
    assert ml.main(["--mix", str(out), "--rows", "0", "3"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and json.loads(lines[0])["row"] == 0
