"""The mixture loader command line: data and weights resolve into one config; show, summary and same run."""
from __future__ import annotations

import json

import pytest
import yaml

from dataio.mixture import __main__ as cli
from test_mixture_loader import LANES, PACKING, RUNTIME, SPECIALS, Corpus


def _weights(c, tmp_path):
    path = tmp_path / "w.yaml"
    path.write_text(yaml.safe_dump({"lanes": LANES, "always_on": c.always_on()}))
    return path


def _base(tmp_path):
    path = tmp_path / "base.yaml"
    path.write_text(yaml.safe_dump({"seed": 7, "stages": [{"from_batch": 0, "seq_len": 64, "rows": 8}],
                                    "byte_table": str(tmp_path / "c" / "bytes.npz"), "packing": PACKING,
                                    "runtime": RUNTIME,
                                    "shards": {"split": "train", "verify": "size", "allow_verify_size": True,
                                               "missing": "error", **SPECIALS},
                                    "caps": {"max_source_passes": 3}}))
    return path


def test_actions_run_on_a_shard_folder(tmp_path, capsys):
    """show, summary and same on a shard folder, with one manifest's lane fixed from its domain (--fix-lanes)."""
    c = Corpus(tmp_path / "c")
    m = next(p for p in sorted(c.root.glob("*.json")) if "en-web" in p.name)
    m.write_text(json.dumps(json.loads(m.read_text()) | {"capability_lane": "general_language"}))
    args = ["--data", str(c.root), "--weights", str(_weights(c, tmp_path)), "--config", str(_base(tmp_path)),
            "--fix-lanes", "general_language", "--batches", "6", "--work", str(tmp_path / "work")]
    assert cli.main(["show"] + args) == 0
    out = capsys.readouterr().out
    assert "fix-lanes: 1 manifests" in out and "batch 0: 8 rows x 64 tokens" in out and "always on indic" in out
    fixed = tmp_path / "work" / "fixed_lanes"
    assert json.loads((fixed / m.name).read_text())["capability_lane"] == "english"
    assert (fixed / m.name.replace(".json", ".bin")).is_symlink()
    kept = m.read_text()
    m.write_text(json.dumps({k: v for k, v in json.loads(kept).items() if k != "domain"}))
    with pytest.raises(SystemExit, match="no domain to take"):
        cli.fix_lanes(c.root, tmp_path / "nodomain", "general_language")
    m.write_text(kept)
    cfg = yaml.safe_load((tmp_path / "work" / "config.yaml").read_text())
    assert cfg["shards"]["roots"] == [str(fixed)] and cfg["shards"]["missing"] == "error"   # no --allow-missing
    assert cfg["runtime"]["index_cache_dir"] == str(tmp_path / "work" / "index-cache")
    assert cli.main(["summary"] + args) == 0
    assert '"manifest"' in capsys.readouterr().out
    assert cli.main(["same"] + args) == 0
    out = capsys.readouterr().out
    assert out.count("PASS") >= 4 and "FAIL" not in out
    assert cli.main(["caps", "--total-batches", "5"] + args) == 0
    assert "PASS 5 batches" in capsys.readouterr().out
    assert cli.main(["caps", "--total-batches", "10000000"] + args) == 1          # max_source_passes 3 stops it
    out = capsys.readouterr().out
    assert "FAIL 10000000 batches: a cap stops the run at batch" in out and "at 3 passes" in out
    assert cli.main(["caps"] + args) == 2                                      # no --total-batches, none in config
    assert "caps needs a batch count" in capsys.readouterr().err


def test_shape_override_drops_bounds(tmp_path, capsys):
    """Bounds are measured at the config's batch shape: --seq-len / --rows drop them, with a note."""
    c = Corpus(tmp_path / "c")
    base = _base(tmp_path)
    base.write_text(yaml.safe_dump(yaml.safe_load(base.read_text())
                                   | {"bounds": {"on_violation": "error", "lanes": {}, "always_on": {}}}))
    args = ["--data", str(c.root), "--weights", str(_weights(c, tmp_path)), "--config", str(base),
            "--work", str(tmp_path / "work")]
    assert cli.main(["show", "--seq-len", "32"] + args) == 0
    assert "note: bounds dropped" in capsys.readouterr().out
    assert "bounds" not in yaml.safe_load((tmp_path / "work" / "config.yaml").read_text())


def _caps_json(out: str) -> dict:
    """The caps report (indented JSON on its own lines) from the CLI output; the --set lines before it hold braces."""
    start = out.index("\n{\n") + 1
    return json.loads(out[start:out.index("\n}\n", start) + 2])


def test_set_gives_every_plan_value_at_run_time(tmp_path, capsys):
    """--set takes stages, total_batches, caps and prior_epochs from the command line (Admin rule, 6 Dec: no stage
    value fixed in code), and caps reports the values it used. prior_epochs moves the stop exactly as in the config."""
    c = Corpus(tmp_path / "c")
    base = _base(tmp_path)
    cfg = yaml.safe_load(base.read_text())
    cfg.pop("caps")
    cfg["bounds"] = {"on_violation": "error", "lanes": {}, "always_on": {}}
    base.write_text(yaml.safe_dump(cfg))
    args = ["--data", str(c.root), "--weights", str(_weights(c, tmp_path)), "--config", str(base),
            "--work", str(tmp_path / "work")]
    assert cli.main(["caps", "--total-batches", "50"] + args) == 2              # no cap set: nothing to check
    assert "sets no cap" in capsys.readouterr().err

    plan = ["--set", "stages=[{from_batch: 0, seq_len: 64, rows: 8}, {from_batch: 20, seq_len: 32, rows: 16}]",
            "--set", "total_batches=100000", "--set", "caps.max_source_passes=2", "--set", "caps.max_dataset_epochs=2"]
    assert cli.main(["caps"] + plan + args) == 1
    out = capsys.readouterr().out
    assert "note: bounds dropped" in out
    r = _caps_json(out)
    v = r["values"]
    assert v["stages"][1] == {"from_batch": 20, "seq_len": 32, "rows": 16} and v["total_batches"] == 100000
    assert v["caps"]["max_source_passes"] == 2.0 and v["caps"]["max_dataset_epochs"] == 2.0
    assert v["caps"]["prior_epochs"] and set(v["caps"]["prior_epochs"].values()) == {0.0}
    stop0, src = r["stop"], max(r["passes"], key=r["passes"].get)            # the source that binds

    assert cli.main(["caps", "--set", f"caps.prior_epochs={{{json.dumps(src)}: 1.0}}"] + plan + args) == 1
    out = capsys.readouterr().out
    r1 = _caps_json(out)
    assert r1["values"]["caps"]["prior_epochs"][src] == 1.0
    assert r1["stop"] < stop0 and "1 before this run" in r1["cap"]           # one earlier epoch: stops sooner

    # the same values written into the config give the same answer: --set is only a way to pass them
    cfg2 = yaml.safe_load(base.read_text())
    cfg2.pop("bounds")                                   # an empty placeholder above, there only to see it dropped
    cfg2.update(stages=v["stages"], total_batches=100000,
                caps={"max_source_passes": 2, "max_dataset_epochs": 2, "prior_epochs": {src: 1.0}})
    base.write_text(yaml.safe_dump(cfg2))
    assert cli.main(["caps"] + args) == 1
    out = capsys.readouterr().out
    assert _caps_json(out)["stop"] == r1["stop"]


def test_set_refuses_bad_keys(tmp_path):
    for bad, msg in (("caps.max_source_passes", "KEY=VALUE"), ("weights.file=x", "--weights"),
                     ("shards.roots=[x]", "--data"), ("nope=1", "not a config key"), ("caps..x=1", "KEY=VALUE"),
                     ("seed.x=1", "not a mapping"), ("total_batches=[1", "not YAML")):
        with pytest.raises(SystemExit, match=msg):
            cli.apply_sets({"seed": 7}, [bad])
    cfg = {"caps": None}
    assert cli.apply_sets(cfg, ["caps.prior_epochs={a/b: 0.5}", "total_batches=null"]) == [
        ("caps.prior_epochs", {"a/b": 0.5}), ("total_batches", None)]
    assert cfg == {"caps": {"prior_epochs": {"a/b": 0.5}}, "total_batches": None}


def format_pieces(doc, seq_len, lengths, bos=130822, eos=130822):
    """#890's piece rule for one stored doc (tokens end with EOS), written from Team 5's note (section 2)."""
    doc = [int(t) for t in doc]
    return [{"input_ids": [bos if s == 0 else doc[s - 1]] + doc[s:s + seq_len][:-1],
             "targets": doc[s:s + seq_len],
             "byte_lengths": [0 if t == eos else int(lengths[t]) for t in doc[s:s + seq_len]],
             "pos_ids": list(range(len(doc[s:s + seq_len])))} for s in range(0, len(doc), seq_len)]


@pytest.mark.parametrize("sid, pack, first", [("en-web-train-000001", "en-web", 40),       # 2nd shard: numbers restart
                                              ("ind-ta-sangraha-v-train-000000", "ind-ta-sangraha-v", 0)])  # small pack
def test_pieces_dump_matches_the_890_rule(tmp_path, sid, pack, first):
    import numpy as np
    from test_mixture_loader import byte_lengths
    c = Corpus(tmp_path / "c")
    args = ["--data", str(c.root), "--weights", str(_weights(c, tmp_path)), "--config", str(_base(tmp_path)),
            "--seq-len", "16", "--rows", "8", "--batches", "40", "--shard", sid, "--work", str(tmp_path / "work")]
    assert cli.main(["pieces"] + args) == 0
    got = json.loads((tmp_path / "work" / "pieces.json").read_text())
    docs = c.docs[pack][first:]
    lengths = byte_lengths(np.arange(131072))
    seen = sorted({p["doc"] for p in got})
    assert len(seen) >= 2
    for d in seen:
        mine = sorted((p for p in got if p["doc"] == d), key=lambda p: p["piece"])
        want = format_pieces(docs[d], 16, lengths)
        assert [{k: p[k] for k in want[0]} for p in mine] == want, d


def _ns(base, weights, work_data):
    import types
    return types.SimpleNamespace(config=str(base), data=str(work_data), fix_lanes=None, weights=str(weights),
                                 allow_missing=False, seq_len=None, rows=None)


def test_v2_ld006_the_final_dictionary_byte_table_mapping_is_resolved_not_stringified(tmp_path):
    """V2-LD-006: byte_table {folder, sha256, dictionary_manifest} stays a mapping with its paths resolved against the config file; a legacy .npz path
    stays a path; a malformed mapping is refused."""
    c = Corpus(tmp_path / "c")
    w = _weights(c, tmp_path)
    cfg = yaml.safe_load(_base(tmp_path).read_text())
    cfg["byte_table"] = {"folder": "bytes_dir", "sha256": "a" * 64, "dictionary_manifest": "dict/MANIFEST.json"}
    base = tmp_path / "plain.yaml"
    base.write_text(yaml.safe_dump(cfg))
    work = tmp_path / "work1"
    work.mkdir()
    out = yaml.safe_load(cli.build_config(_ns(base, w, c.root), work).read_text())["byte_table"]
    assert out == {"folder": str(tmp_path / "bytes_dir"), "sha256": "a" * 64, "dictionary_manifest": str(tmp_path / "dict" / "MANIFEST.json")}
    cfg["byte_table"] = {"folder": "bytes_dir", "sha256": "a" * 64}
    base.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit, match="needs folder, sha256 and dictionary_manifest"):
        cli.build_config(_ns(base, w, c.root), work)
    legacy = tmp_path / "legacy.yaml"
    legacy.write_text(_base(tmp_path).read_text())
    work2 = tmp_path / "work2"
    work2.mkdir()
    got = yaml.safe_load(cli.build_config(_ns(legacy, w, c.root), work2).read_text())["byte_table"]
    assert got == str(tmp_path / "c" / "bytes.npz")


def test_weights_default_to_the_configs_file_and_take_a_name(tmp_path, capsys, monkeypatch):
    """--weights left out: the config's own weights file, made absolute. A name (equal, skewed, stage1) is that file
    in configs/mixture. A config with no weights file and no --weights is refused."""
    import types
    c = Corpus(tmp_path / "c")
    w = _weights(c, tmp_path)
    base = yaml.safe_load(_base(tmp_path).read_text()) | {"weights": {"file": w.name}}   # relative to the config
    cfg_path = tmp_path / "with_weights.yaml"
    cfg_path.write_text(yaml.safe_dump(base))
    args = ["--data", str(c.root), "--config", str(cfg_path), "--work", str(tmp_path / "work")]
    assert cli.main(["summary"] + args) == 0
    capsys.readouterr()
    assert yaml.safe_load((tmp_path / "work" / "config.yaml").read_text())["weights"] == {"file": str(w.resolve())}

    def resolved(config, weights):
        work = tmp_path / f"w-{weights}-{config.stem}"
        work.mkdir()
        a = types.SimpleNamespace(config=str(config), data=str(c.root), fix_lanes=None, weights=weights,
                                  allow_missing=False, seq_len=None, rows=None)
        return yaml.safe_load(cli.build_config(a, work).read_text())["weights"]["file"]

    stage1 = cli.CONFIGS / "stage1_placeholder.yaml"
    for var in ("G6_BYTE_TABLE_DIR", "G6_DICTIONARY_DIR", "G6_INDEX_CACHE_DIR"):   # the config's archive paths: only
        monkeypatch.setenv(var, str(tmp_path / var))                               # resolved here, never read
    named = yaml.safe_load(stage1.read_text())["weights"]["file"]
    assert resolved(stage1, None) == str((cli.CONFIGS / named).resolve())
    for name in ("equal", "skewed", "stage1"):
        assert resolved(cfg_path, name) == str(cli.CONFIGS / f"weights_{name}.yaml")
    with pytest.raises(SystemExit, match="names no weights file"):
        cli.main(["summary", "--data", str(c.root), "--config", str(_base(tmp_path)), "--work", str(tmp_path / "x")])
