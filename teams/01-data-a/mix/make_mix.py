"""Write a mix file (mix-v1, D4): lane weights and a token budget, worked out over shard folders into the rows, windows
and epochs of every pack. The shards are only read: a new mix is a new mix file (mix_design.md).

  python -I teams/01-data-a/mix/make_mix.py --spec <spec.json> [--weights <weights.yaml>] --shards <dir> [<dir> ...] \
      --out <mix.json> [--leak-summary <leak_summary.json>] [--print]

The spec (JSON; every lane of pack_table.LANES is given, 0 leaves a lane out):
  {"mix_id": "corpus-v1-example", "seq_len": 2048, "seed": 20261201,
   "train": {"tokens": 20000000000000,      the budget: training rows = tokens // seq_len
             "max_epochs": 4,               optional (default 4): the most times any window of a pack may be read
             "lanes": {"code": 0.20, "code-adjacent": 0.05, "english": 0.40, "indic": 0.08, "math": 0.12, "science": 0.15},
             "packs": {"ind-hi-indiccorp": 2.0},  optional: a pack's weight inside its lane (default 1; 0 leaves it out)
             "exact_lane": "indic"}}        optional (default "indic"; null for none): the lane the loader keeps at
                                            floor or ceil of its share in every batch (TSAI: Indic 8% of every batch)
--weights takes the lane weights from a D6 weights file instead (mix/weights/*.yaml, #1046: "name", "lanes", optional
"exclude_packs", which become pack weights of 0); the spec then has no train.lanes. Its name and sha256 are recorded.

What it works out, in exact fractions (mix_design.md, "Lane weights and repeats per source"):
  rows      = train.tokens // seq_len: training rows of seq_len tokens (a window is seq_len + 1 tokens)
  rows_l    = lane weight x rows, by largest remainder, so the lanes add up to rows (ties: lane order)
  windows_p = sum over the pack's train shards of (token_count - 1) // seq_len
  rows_p    = rows_l x windows_p x w_p / (sum over the lane's packs of windows_q x w_q), by largest remainder inside
              the lane (ties: pack order); share_p = the same fraction of the lane weight, before rounding
  epochs_p  = rows_p / windows_p: how many times each window of the pack is read
Packs of one lane are read the same number of times (to within a row), unless "packs" weights them.
  lane_caps = per lane, the largest weight this budget allows within max_epochs: max_epochs x (sum of windows_q x w_q)
              / (largest w_q) / rows, at most 1 (to within a row of rounding); written to the mix and printed, and
              named in a refusal: D6's supply caps, from these shards.

Listed in the mix: the train shards of every pack with rows (in pack order: lanes in LANES order, packs and shards by
id), every validation shard in the folders (by id; never sampled into training), both shard-list hashes (as the leak
check writes them), and, with --leak-summary, that summary's sha256 once it is checked to cover the mix.

Refused (exit code 2, nothing written): a spec field that is missing, unknown or of the wrong type; lane weights that
are not the six lanes, are negative or do not add up to 1 (to 1e-9); a "packs" entry for a pack with no train shard; a
lane with weight and no pack to fill it; a pack in two lanes; more than one tokenizer_sha256; a JSON file in a folder
that is neither a shard manifest nor a run file, a manifest without a field the mix needs, the same shard id twice, the
same payload_sha256 twice (a validation .bin copied in as a train shard); a pack with rows above max_epochs x windows
(each such pack, with the unique tokens it is short, and its lane's cap); a leak summary that did not pass or does not
list every shard of the mix, in its set, with the same payload_sha256; an exact_lane that is not a lane; a weights file
with fields other than name, lanes and exclude_packs (indic_split is not read: give pack weights in train.packs), or
together with train.lanes.
"""
import sys
sys.dont_write_bytecode = True

import argparse, hashlib, json
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shards"))
from pack_table import LANES  # noqa: E402
from leak_check import RUN_FILES, shard_list_sha256  # noqa: E402
from verify_shards import sha256  # noqa: E402

SCHEMA = "mix-v1"
SPLITS = ("train", "validation")
NEEDED = ("shard_id", "split", "pack_id", "capability_lane", "token_count", "payload_uri", "payload_sha256",
          "payload_bytes", "tokenizer_sha256", "dataset_version")
MAX_EPOCHS = 4  # "up to 4 epochs per dataset" (1 read + 3 repeats), as D1 reads the rule
SUM_TOLERANCE = Fraction(1, 10 ** 9)
SPEC_KEYS = {"mix_id", "seq_len", "seed", "train"}
TRAIN_KEYS = {"tokens", "max_epochs", "lanes", "packs", "exact_lane"}
EXACT_LANE = "indic"  # TSAI (G1, 29 Nov): Indic is 8% of every batch
WEIGHTS_KEYS = {"name", "lanes", "exclude_packs"}


class Refused(Exception):
    pass


def read_shards(folders):
    """{shard_id: (folder, manifest)} for every shard manifest in the folders (flat, as the shard stage writes them)."""
    shards = {}
    for folder in map(Path, folders):
        if not folder.is_dir():
            raise Refused(f"{folder} is not a folder")
        for p in sorted(folder.glob("*.json")):
            if p.name in RUN_FILES or p.name.endswith(".quality_report.json"):
                continue
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                raise Refused(f"{p}: not valid JSON")
            if not isinstance(m, dict) or m.get("schema_version") != "shard-v1":
                raise Refused(f"{p}: not a shard manifest (schema_version shard-v1) and not a run file")
            missing = [k for k in NEEDED if m.get(k) is None]
            if missing:
                raise Refused(f"{p}: no {', '.join(missing)}")
            sid = m["shard_id"]
            if sid != p.stem:
                raise Refused(f"{p}: its shard_id is {sid!r}")
            if m["split"] not in SPLITS:
                raise Refused(f"{sid}: split {m['split']!r}, expected train or validation")
            if sid in shards:
                raise Refused(f"{sid}: in {shards[sid][0]} and in {folder}")
            shards[sid] = (folder, m)
    if not shards:
        raise Refused(f"no shard manifest in {', '.join(map(str, folders))}")
    return shards


def windows(tokens, seq_len):
    """Whole windows of seq_len + 1 tokens in a shard, the w-th at w x seq_len (they overlap by one token)."""
    return max(0, (tokens - 1) // seq_len)


def number(x, what, positive=False):
    """A JSON number as an exact fraction (0.2 is 1/5, not the nearest binary float)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)) or x != x or x in (float("inf"), float("-inf")):
        raise Refused(f"{what} must be a number, not {x!r}")
    f = Fraction(x) if isinstance(x, int) else Fraction(repr(x))
    if f < 0 or (positive and f == 0):
        raise Refused(f"{what} must be {'above' if positive else 'at least'} 0, not {x!r}")
    return f


def integer(x, what, low):
    if isinstance(x, bool) or not isinstance(x, int) or x < low:
        raise Refused(f"{what} must be a whole number of at least {low}, not {x!r}")
    return x


def largest_remainder(quotas, total):
    """Whole numbers, each the floor or the ceiling of its quota, adding up to total; the largest remainders get the
    extra ones (ties: the earlier entry)."""
    out = [q.numerator // q.denominator for q in quotas]
    order = sorted(range(len(quotas)), key=lambda i: (-(quotas[i] - out[i]), i))
    for i in order[:total - sum(out)]:
        out[i] += 1
    return out


def read_spec(spec):
    if not isinstance(spec, dict):
        raise Refused("the spec must be a JSON object")
    for keys, have, where in ((SPEC_KEYS, spec, "spec"), (TRAIN_KEYS, spec.get("train"), "train")):
        if not isinstance(have, dict):
            raise Refused(f"{where} must be a JSON object")
        unknown = sorted(set(have) - keys)
        if unknown:
            raise Refused(f"{where}: unknown field {', '.join(unknown)} (expected {', '.join(sorted(keys))})")
    missing = [k for k in ("mix_id", "seq_len", "seed", "train") if k not in spec]
    missing += [f"train.{k}" for k in ("tokens", "lanes") if k not in spec["train"]]
    if missing:
        raise Refused(f"spec: no {', '.join(missing)}")
    if not isinstance(spec["mix_id"], str) or not spec["mix_id"]:
        raise Refused("mix_id must be a non-empty string")
    t = spec["train"]
    lanes = t["lanes"]
    if not isinstance(lanes, dict) or set(lanes) != set(LANES):
        got = sorted(lanes) if isinstance(lanes, dict) else lanes
        raise Refused(f"train.lanes must give each of {', '.join(LANES)} (0 leaves a lane out), not {got}")
    weights = {lane: number(lanes[lane], f"train.lanes.{lane}") for lane in LANES}
    if abs(sum(weights.values()) - 1) > SUM_TOLERANCE:
        raise Refused(f"train.lanes add up to {float(sum(weights.values()))!r}, not 1")
    packs = t.get("packs", {})
    if not isinstance(packs, dict):
        raise Refused("train.packs must be a JSON object {pack_id: weight}")
    exact = t.get("exact_lane", EXACT_LANE)
    if exact is not None and exact not in LANES:
        raise Refused(f"train.exact_lane must be one of {', '.join(LANES)} or null, not {exact!r}")
    return {"seq_len": integer(spec["seq_len"], "seq_len", 1), "seed": integer(spec["seed"], "seed", 0),
            "tokens": integer(t["tokens"], "train.tokens", 1),
            "max_epochs": number(t.get("max_epochs", MAX_EPOCHS), "train.max_epochs", positive=True),
            "lanes": weights, "packs": {p: number(w, f"train.packs.{p}") for p, w in packs.items()}, "exact": exact}


def read_weights(path):
    """A D6 weights file (mix/weights/<name>.yaml, #1046) as {"name", "lanes", "exclude_packs", "sha256"}."""
    try:
        import yaml
    except ImportError:
        raise Refused("--weights needs PyYAML")
    path = Path(path)
    try:
        d = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise Refused(f"{path}: not valid YAML ({e})")
    if not isinstance(d, dict) or "lanes" not in d:
        raise Refused(f"{path}: a weights file has lanes (and name, exclude_packs)")
    unknown = sorted(set(d) - WEIGHTS_KEYS)
    if unknown:
        raise Refused(f"{path}: {', '.join(unknown)} is not read here (indic_split: give pack weights in train.packs)")
    excluded = d.get("exclude_packs") or []
    if not isinstance(excluded, list) or not all(isinstance(p, str) for p in excluded):
        raise Refused(f"{path}: exclude_packs must be a list of pack ids")
    return {"name": str(d.get("name", path.stem)), "lanes": d["lanes"], "exclude_packs": excluded, "sha256": sha256(path)}


def with_weights(spec, weights):
    """The spec with the lane weights of a weights file, and its excluded packs at weight 0."""
    t = spec.get("train") if isinstance(spec, dict) else None
    if not isinstance(t, dict):
        raise Refused("train must be a JSON object")
    if "lanes" in t:
        raise Refused("lane weights come from the weights file or from train.lanes, not both")
    packs = dict(t.get("packs") or {})
    both = sorted(p for p in weights["exclude_packs"] if packs.get(p, 0) != 0)
    if both:
        raise Refused(f"{', '.join(both)}: excluded by the weights file and weighted in train.packs")
    packs.update({p: 0 for p in weights["exclude_packs"]})
    return dict(spec, train=dict(t, lanes=weights["lanes"], **({"packs": packs} if packs else {})))


def lane_caps(packs, pack_weights, seq_len, rows, max_epochs):
    """Per lane, the largest lane weight within max_epochs at this budget (see the module docstring)."""
    caps = {}
    for lane in LANES:
        mine = [(pack_weights.get(pid, Fraction(1)), sum(windows(m["token_count"], seq_len) for m in p["shards"]))
                for pid, p in packs.items() if p["lane"] == lane]
        mine = [(w, win) for w, win in mine if w > 0]
        top = max((w for w, _ in mine), default=0)
        caps[lane] = min(Fraction(1), max_epochs * sum(w * win for w, win in mine) / top / rows) if top else Fraction(0)
    return caps


def resolve(spec, shards, leak_summary=None, leak_summary_sha256=None, weights=None):
    """The mix file (a dict) for a spec over {shard_id: (folder, manifest)}, its lane weights from a weights file
    (read_weights) when one is given; raises Refused."""
    if weights is not None:
        spec = with_weights(spec, weights)
    s = read_spec(spec)
    seq_len, lanes = s["seq_len"], s["lanes"]
    lanes = {lane: w / sum(lanes.values()) for lane, w in lanes.items()}  # exactly 1 from here on
    tokenizers = sorted({m["tokenizer_sha256"] for _, m in shards.values()})
    if len(tokenizers) > 1:
        raise Refused(f"more than one tokenizer_sha256 in the shards: {', '.join(tokenizers)}")

    packs = {}  # pack_id -> {"lane", "shards": [manifest, ...]}, train shards only
    for sid in sorted(shards):
        m = shards[sid][1]
        if m["split"] != "train":
            continue
        p = packs.setdefault(m["pack_id"], {"lane": m["capability_lane"], "shards": []})
        if p["lane"] != m["capability_lane"]:
            raise Refused(f"pack {m['pack_id']} is in two lanes: {p['lane']} and {m['capability_lane']} ({sid})")
        if p["lane"] not in LANES:
            raise Refused(f"{sid}: capability_lane {p['lane']!r}, expected one of {', '.join(LANES)}")
        p["shards"].append(m)
    unknown = sorted(set(s["packs"]) - set(packs))
    if unknown:
        raise Refused(f"train.packs names {', '.join(unknown)}, which has no train shard here")

    # rows to the lanes, then each lane's rows to its packs (id order, in proportion to windows x weight; a pack at
    # weight 0 is left out): both by largest remainder, so each lane is within one row of its weight
    rows = s["tokens"] // seq_len
    if rows < 1:
        raise Refused(f"train.tokens {s['tokens']} is less than one row of seq_len {seq_len}")
    caps = lane_caps(packs, s["packs"], seq_len, rows, s["max_epochs"])
    used = [lane for lane in LANES if lanes[lane] > 0]
    order, counts = [], []
    for lane, lane_rows in zip(used, largest_remainder([lanes[lane] * rows for lane in used], rows)):
        mine = [(pid, s["packs"].get(pid, Fraction(1))) for pid in sorted(packs) if packs[pid]["lane"] == lane]
        weighted = {pid: w * sum(windows(m["token_count"], seq_len) for m in packs[pid]["shards"])
                    for pid, w in mine if w > 0}
        total = sum(weighted.values())
        if total == 0:
            raise Refused(f"lane {lane} has weight {float(lanes[lane])} but no train pack with a window of "
                          f"seq_len + 1 = {seq_len + 1} tokens and a weight above 0")
        mine = [(pid, w) for pid, w in mine if w > 0]
        order += [(pid, lane, w, lanes[lane] * weighted[pid] / total) for pid, w in mine]
        counts += largest_remainder([weighted[pid] / total * lane_rows for pid, _ in mine], lane_rows)

    resolved, short, listed = [], [], []
    for (pid, lane, w, share), r in zip(order, counts):
        mans = packs[pid]["shards"]
        win = sum(windows(m["token_count"], seq_len) for m in mans)
        if r > s["max_epochs"] * win:
            missing = (Fraction(r) / s["max_epochs"] - win) * seq_len
            epochs = f"{r / win:.2f} epochs" if win else "no whole window"
            short.append(f"{pid} ({lane}): {r:,} rows, {epochs} (max {float(s['max_epochs']):g}); "
                         f"{float(missing):,.0f} unique tokens short")
        resolved.append({"pack_id": pid, "lane": lane, "weight": float(w), "share": round(float(share), 10),
                         "rows": r, "windows": win, "epochs": round(r / win, 4) if win else None,
                         "tokens": sum(m["token_count"] for m in mans), "shards": len(mans)})
        listed += [{"shard_id": m["shard_id"], "split": "train", "pack_id": pid, "lane": lane,
                    "tokens": m["token_count"], "windows": windows(m["token_count"], seq_len),
                    "payload_sha256": m["payload_sha256"]} for m in mans]
    if short:
        over = sorted({lane for lane in used if lanes[lane] > caps[lane]}, key=LANES.index)
        caps_text = "; ".join(f"lane {lane} can take at most {float(caps[lane]):.4f} at this budget "
                              f"(weight {float(lanes[lane]):g})" for lane in over)
        raise Refused("above max_epochs: " + "; ".join(short) + (f". {caps_text}" if caps_text else ""))
    listed += [{"shard_id": sid, "split": "validation", "pack_id": m["pack_id"], "lane": m["capability_lane"],
                "tokens": m["token_count"], "payload_sha256": m["payload_sha256"]}
               for sid, (_, m) in sorted(shards.items()) if m["split"] == "validation"]
    seen = {}
    for e in listed:
        if e["payload_sha256"] in seen:
            raise Refused(f"{e['shard_id']} has the same .bin (payload_sha256) as {seen[e['payload_sha256']]}")
        seen[e["payload_sha256"]] = e["shard_id"]

    lists = {split: shard_list_sha256({e["shard_id"]: e for e in listed if e["split"] == split}) for split in SPLITS}
    mix = {"schema_version": SCHEMA, "mix_id": spec["mix_id"],
           "dataset_versions": sorted({shards[e["shard_id"]][1]["dataset_version"] for e in listed}),
           "tokenizer_sha256": tokenizers[0], "seq_len": seq_len, "seed": s["seed"],
           "train": {"tokens": s["tokens"], "rows": rows, "max_epochs": spec["train"].get("max_epochs", MAX_EPOCHS),
                     "lanes": spec["train"]["lanes"], "packs": spec["train"].get("packs", {}),
                     **({"weights_file": {"name": weights["name"], "sha256": weights["sha256"]}} if weights else {}),
                     "exact_lane": s["exact"] if s["exact"] in used else None,
                     "lane_rows": {lane: sum(p["rows"] for p in resolved if p["lane"] == lane) for lane in used},
                     "lane_caps": {lane: round(float(caps[lane]), 6) for lane in LANES},
                     "resolved": resolved},
           "validation": {"shards": sum(e["split"] == "validation" for e in listed),
                          "tokens": sum(e["tokens"] for e in listed if e["split"] == "validation")},
           "shards": listed, "shard_list_sha256": lists}
    if leak_summary is not None:
        check_leak_summary(leak_summary, listed)
        mix["leak_check"] = {"summary_sha256": leak_summary_sha256, "passed": True}
    mix["created_by"] = {"tool": "make_mix.py", "code_sha256": sha256(__file__)}
    check_mix(mix)
    return mix


def check_leak_summary(summary, listed):
    """A leak_summary.json (shards/leak_check.py) that passed and lists every shard of the mix in its set."""
    if summary.get("passed") is not True:
        raise Refused("the leak summary did not pass")
    have = summary.get("shards") or {}
    for e in listed:
        got = have.get(e["shard_id"])
        if not got or got.get("set") != e["split"] or got.get("payload_sha256") != e["payload_sha256"]:
            raise Refused(f"the leak summary does not cover {e['shard_id']} ({e['split']}, payload "
                          f"{e['payload_sha256'][:16]}...): it was checked on other shards")


def check_mix(mix):
    """The rules a mix file keeps, checked again where it is read (the loader): raises Refused."""
    try:
        _check_mix(mix)
    except (KeyError, TypeError, AttributeError, ValueError) as e:
        raise Refused(f"not a well-formed mix file: {e!r}")


def _check_mix(mix):
    if not isinstance(mix, dict) or mix.get("schema_version") != SCHEMA:
        raise Refused(f"not a mix file (schema_version {SCHEMA})")
    seq_len, t = integer(mix.get("seq_len"), "seq_len", 1), mix.get("train") or {}
    integer(mix.get("seed"), "seed", 0)
    max_epochs = number(t.get("max_epochs"), "train.max_epochs", positive=True)
    shards = mix.get("shards") or []
    ids, payloads = [e["shard_id"] for e in shards], [e["payload_sha256"] for e in shards]
    if len(set(ids)) != len(ids) or len(set(payloads)) != len(payloads):
        raise Refused("a shard id or a payload_sha256 is listed twice")
    if any(e["split"] not in SPLITS for e in shards):
        raise Refused("a shard of a split other than train and validation")
    for split in SPLITS:
        got = shard_list_sha256({e["shard_id"]: e for e in shards if e["split"] == split})
        if got != (mix.get("shard_list_sha256") or {}).get(split):
            raise Refused(f"shard_list_sha256.{split} is not the hash of the {split} shards listed")
    resolved = t.get("resolved") or []
    if any(p["lane"] not in LANES for p in resolved):
        raise Refused(f"train.resolved has a lane that is not one of {', '.join(LANES)}")
    keys = [(LANES.index(p["lane"]), p["pack_id"]) for p in resolved]
    if keys != sorted(set(keys)) or len({p["pack_id"] for p in resolved}) != len(resolved):
        raise Refused("train.resolved is not in pack order (lanes in LANES order, packs by id, each once)")
    for p in resolved:
        mine = [e for e in shards if e["split"] == "train" and e["pack_id"] == p["pack_id"]]
        if any(e["windows"] != windows(e["tokens"], seq_len) for e in mine):
            raise Refused(f"{p['pack_id']}: a shard's windows are not (tokens - 1) // seq_len")
        if p["windows"] != sum(e["windows"] for e in mine) or p["shards"] != len(mine):
            raise Refused(f"{p['pack_id']}: windows or shards are not those of its listed train shards")
        if any(e["lane"] != p["lane"] for e in mine):
            raise Refused(f"{p['pack_id']}: a listed shard of another lane")
        if integer(p["rows"], f"{p['pack_id']}.rows", 0) > max_epochs * p["windows"]:
            raise Refused(f"{p['pack_id']}: {p['rows']} rows is above max_epochs x {p['windows']} windows")
    train_packs = {e["pack_id"] for e in shards if e["split"] == "train"}
    if train_packs != {p["pack_id"] for p in resolved}:
        raise Refused("the train shards listed are not those of the packs in train.resolved")
    if sum(p["rows"] for p in resolved) != integer(t.get("rows"), "train.rows", 1):
        raise Refused("train.rows is not the sum of the packs' rows")
    if t.get("exact_lane") is not None and t["exact_lane"] not in {p["lane"] for p in resolved}:
        raise Refused(f"train.exact_lane {t['exact_lane']!r} is not a lane with packs in train.resolved")


def write(mix, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(mix, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))


def table(mix):
    """The resolved mix as a Markdown table."""
    t = mix["train"]
    source = f", weights file {t['weights_file']['name']} ({t['weights_file']['sha256'][:12]}...)" \
        if t.get("weights_file") else ""
    lines = [f"mix {mix['mix_id']}: {t['rows']:,} rows of {mix['seq_len']} tokens ({t['rows'] * mix['seq_len']:,} "
             f"of the {t['tokens']:,} budget), max_epochs {t['max_epochs']}, seed {mix['seed']}, exact lane "
             f"{t['exact_lane']}{source}",
             "", f"| Lane | Weight | Rows | Most it can take at this budget (max_epochs {t['max_epochs']}) |",
             "|---|---:|---:|---:|"]
    lines += [f"| {lane} | {t['lanes'][lane]} | {t['lane_rows'].get(lane, 0):,} | {cap:.4f} |"
              for lane, cap in t["lane_caps"].items()]
    lines += ["", "| Pack | Lane | Share | Rows | Windows | Epochs | Shards |", "|---|---|---:|---:|---:|---:|---:|"]
    lines += [f"| {p['pack_id']} | {p['lane']} | {p['share']:.4%} | {p['rows']:,} | {p['windows']:,} | "
              f"{p['epochs']} | {p['shards']} |" for p in t["resolved"]]
    v = mix["validation"]
    lines += ["", f"validation: {v['shards']} shards, {v['tokens']:,} tokens (not sampled into training)"]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", type=Path, required=True, help="the mix spec (JSON)")
    ap.add_argument("--weights", type=Path, help="take the lane weights from a D6 weights file (mix/weights/*.yaml)")
    ap.add_argument("--shards", type=Path, nargs="+", required=True, help="folders with the shards")
    ap.add_argument("--out", type=Path, required=True, help="the mix file to write")
    ap.add_argument("--leak-summary", type=Path, help="a leak_summary.json that covers the shards of the mix")
    ap.add_argument("--print", action="store_true", help="print the resolved table")
    a = ap.parse_args(argv)
    try:
        spec = json.loads(a.spec.read_text(encoding="utf-8"))
        leak = sha = None
        if a.leak_summary:
            leak, sha = json.loads(a.leak_summary.read_text(encoding="utf-8")), sha256(a.leak_summary)
        weights = read_weights(a.weights) if a.weights else None
        mix = resolve(spec, read_shards(a.shards), leak, sha, weights)
    except (Refused, ValueError) as e:  # ValueError: a spec or summary that is not JSON
        print(f"make_mix: refused: {e}", file=sys.stderr)
        return 2
    write(mix, a.out)
    if a.print:
        print(table(mix))
    t = mix["train"]
    print(f"make_mix: wrote {a.out} ({len(t['resolved'])} packs, {t['rows']:,} rows; sha256 {sha256(a.out)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
