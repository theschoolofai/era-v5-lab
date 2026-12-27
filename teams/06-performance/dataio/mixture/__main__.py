"""Command line for the mixture loader: pick data and weights, then show, check or prove.

  python -m dataio.mixture --data synthetic --weights skewed --allow-missing   (show is the default)
  python -m dataio.mixture --data <shard dir> --weights equal same
  python -m dataio.mixture --data <shard dir> --weights stage1 caps --total-batches N   (the stage 1 mix)
  python -m dataio.mixture --data <shard dir> caps --set 'stages=[...]' --set total_batches=N \
      --set caps.max_source_passes=3 --set caps.max_dataset_epochs=4 --set 'caps.prior_epochs={<source>: 1.0}'
      (a stage plan from the command line: every value set at run time, the report lists the values used)
  python -m dataio.mixture --data <shard dir> --weights equal --fix-lanes general_language --allow-missing proofs

Actions: summary (log header), show (batch 0), same (determinism checks), proofs (jobs/mixture_proofs.py),
caps (exact cap check up to --total-batches, else the config's total_batches; exit 1 if a cap stops the run),
pieces (this loader's pieces of one shard's docs as JSON, for Team 5's piece_check.py --check).
Packs or lanes the data lacks are an error unless --allow-missing (then dropped and listed in the notes).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

from dataio.mixture import loader as ml
from dataio.mixture.config import index_cache_setting, resolve_path

PKG = Path(__file__).resolve().parents[2]                 # teams/06-performance
CONFIGS = PKG / "configs" / "mixture"
PROOFS = PKG / "jobs" / "mixture_proofs.py"
ACTIONS = ("summary", "show", "same", "proofs", "caps", "pieces")


def fix_lanes(src: Path, dst: Path, value: str) -> int:
    """Mirror src into dst with symlinks; shard-v1 manifests whose capability_lane is `value` take their domain as
    the lane instead (for shard sets written before the spec's lane names). Returns the number changed."""
    if dst.exists():
        shutil.rmtree(dst)                                   # no stale files from an earlier source folder
    changed = 0
    for f in sorted(src.rglob("*")):
        if f.is_dir():
            continue
        out = dst / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() or out.is_symlink():
            out.unlink()
        m = json.loads(f.read_text()) if f.suffix == ".json" else None
        shard_v1 = isinstance(m, dict) and m.get("schema_version") == "shard-v1"
        if shard_v1 and m.get("capability_lane") == value:
            if not m.get("domain"):
                raise SystemExit(f"--fix-lanes: {f.name} has capability_lane {value!r} but no domain to take")
            out.write_text(json.dumps(dict(m, capability_lane=m["domain"]), indent=1))
            changed += 1
        else:
            out.symlink_to(f.resolve())
    return changed


SET_REFUSED = ("weights", "shards.roots")           # set by --weights and --data, which resolve their paths


def apply_sets(cfg: dict, sets) -> list:
    """Apply --set KEY=VALUE pairs to cfg in order: KEY is a dotted path (caps.prior_epochs, stages, total_batches),
    VALUE is YAML (3, null, [{from_batch: 0, seq_len: 4096, rows: 32}], {src: 1.0}). Every stage value can come from
    the command line, so nothing needs a default in code. Returns [(key, value)] as applied."""
    from dataio.mixture.config import CONFIG_KEYS
    done = []
    for item in sets or ():
        key, eq, raw = item.partition("=")
        key = key.strip()
        if not eq or not key or any(not p for p in key.split(".")):
            raise SystemExit(f"--set {item!r}: use KEY=VALUE, KEY a dotted path such as caps.max_source_passes")
        if any(key == r or key.startswith(r + ".") for r in SET_REFUSED):
            raise SystemExit(f"--set {key}: use --weights / --data for it")
        path = key.split(".")
        if path[0] not in CONFIG_KEYS:
            raise SystemExit(f"--set {key}: {path[0]!r} is not a config key ({sorted(CONFIG_KEYS)})")
        try:
            value = yaml.safe_load(raw)
        except yaml.YAMLError as e:
            raise SystemExit(f"--set {key}: value {raw!r} is not YAML ({e})") from None
        node = cfg
        for p in path[:-1]:
            if node.get(p) is None:
                node[p] = {}
            if not isinstance(node[p], dict):
                raise SystemExit(f"--set {key}: {p!r} is not a mapping in the config")
            node = node[p]
        node[path[-1]] = value
        done.append((key, value))
    return done


def build_config(a, work: Path) -> Path:
    """Resolve --config, --data, --weights and --set into one config file with absolute paths; returns its path."""
    base = Path(a.config).resolve().parent
    cfg = yaml.safe_load(Path(a.config).read_text())
    stages_before = json.dumps(cfg.get("stages"), sort_keys=True)
    for key, value in apply_sets(cfg, getattr(a, "set", None)):
        print(f"set {key} = {json.dumps(value, sort_keys=True)}")
    if json.dumps(cfg.get("stages"), sort_keys=True) != stages_before and cfg.get("bounds") is not None \
            and not any(s.partition("=")[0].strip().startswith("bounds") for s in getattr(a, "set", None) or ()):
        cfg.pop("bounds")                                      # measured at the config's shape, not this one
        print("note: bounds dropped: they are set for the config's stages, not the --set stages (--set bounds=...)")
    if a.data == "synthetic":
        spec = importlib.util.spec_from_file_location("mixture_proofs", PROOFS)
        proofs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(proofs)
        data, done = work / "synthetic", work / "synthetic.json"
        if done.exists():                                    # the same every time: reuse
            print("synthetic shards (reused):", done.read_text().strip())
        else:
            sc = cfg["shards"]
            info = proofs.write_synthetic(data, sc["tokenizer_sha256"], int(sc["eos_id"]),
                                          dictionary_sha256=sc["dictionary_sha256"])
            done.write_text(json.dumps(info))
            print("synthetic shards:", json.dumps(info))
    else:
        data = Path(a.data).expanduser().resolve()
        if not data.is_dir():
            raise SystemExit(f"--data {a.data}: not a directory (use a shard folder or 'synthetic')")
    if a.fix_lanes:
        n = fix_lanes(data, work / "fixed_lanes", a.fix_lanes)
        print(f"fix-lanes: {n} manifests took their lane from domain")
        data = work / "fixed_lanes"
    if a.weights is None:                                     # the config's own weights file
        if not isinstance(cfg.get("weights"), dict) or "file" not in cfg["weights"]:
            raise SystemExit("--weights: the config names no weights file (none, or inline weights); pass --weights")
        weights = resolve_path(cfg["weights"]["file"], base, "weights.file").resolve()
    elif (CONFIGS / f"weights_{a.weights}.yaml").is_file():   # a name: equal, skewed, stage1
        weights = CONFIGS / f"weights_{a.weights}.yaml"
    else:
        weights = Path(a.weights).resolve()
    cfg["shards"] = dict(cfg["shards"], roots=[str(data)])
    if a.allow_missing:
        cfg["shards"]["missing"] = "renormalise"              # packs or lanes not in the data are dropped (noted)
    if not index_cache_setting(cfg["runtime"].get("index_cache_dir"))[0]:   # null, or $G6_INDEX_CACHE_DIR unset
        cfg["runtime"]["index_cache_dir"] = str(work / "index-cache")
    if a.seq_len or a.rows:
        st = cfg["stages"][0]
        cfg["stages"] = [{"from_batch": 0, "seq_len": a.seq_len or st["seq_len"], "rows": a.rows or st["rows"]}
                         | ({"mtp_depths": st["mtp_depths"]} if "mtp_depths" in st else {})]
        if cfg.pop("bounds", None) is not None:                # measured at the config's shape, not this one
            print("note: bounds dropped: they are set for the config's batch shape, not --seq-len / --rows")
    cfg["weights"] = {"file": str(weights)}
    if cfg.get("sources_file"):
        cfg["sources_file"] = str(resolve_path(cfg["sources_file"], base, "sources_file"))
    bt = cfg.get("byte_table")
    if isinstance(bt, dict):                                   # the final dictionary's plain byte table {folder, sha256, dictionary_manifest}
        need = {"folder", "sha256", "dictionary_manifest"}
        if not need <= set(bt) or not all(bt[k] for k in need):
            raise SystemExit(f"byte_table mapping needs folder, sha256 and dictionary_manifest (got {sorted(bt)})")
        bt = dict(bt)
        for k in ("folder", "dictionary_manifest"):
            bt[k] = str(resolve_path(bt[k], base, f"byte_table.{k}"))
        cfg["byte_table"] = bt                                 # sha256 and any other key are kept as written
    elif bt:                                                   # the legacy p1536 .npz path
        cfg["byte_table"] = str(resolve_path(bt, base, "byte_table"))
    path = work / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def show(cfg: Path) -> None:
    loader = ml.MixtureLoader(str(cfg))
    b, c = loader.next(), loader.composition(0)
    r = b[0]
    print(f"manifest {loader.manifest[:16]}  config {loader.config_sha256[:16]}  packs read {len(loader.packs)}")
    for note in loader.notes:
        print("note:", note)
    print(f"batch 0: {b.shape[0]} rows x {b.shape[2]} tokens, sha {ml.batch_sha256(b)[:16]}")
    for k, name in enumerate(ml.FIELDS):
        print(f"row 0 {name:<12} {r[k, :12].tolist()}")
    print(f"row 0 holds {int(r[3].max())} pieces, {int((r[3] == 0).sum())} padding positions")
    print(f"batch 0: {c['pieces']} pieces, {c['doc_starts']} start a doc, fill {c['tokens'] / c['positions']:.1%}")
    for name, v in c["always_on"].items():
        print(f"always on {name}: {v['share']:.4%} of real tokens (target {v['target']:.2%})")
    print(f"tokens per lane     {c['by_lane']}")
    print(f"tokens per language {c['by_language']}")


def pieces(cfg: Path, shard_id: str, n: int, out: Path) -> int:
    """Pieces of `shard_id`'s docs placed in batches 0..n-1, as [{doc, piece, input_ids, targets, byte_lengths,
    pos_ids}] with doc numbered inside the shard; only docs whose every piece was placed. Returns the doc count."""
    loader = ml.MixtureLoader(str(cfg))
    found = [(p, k) for p, t in loader.tables.items() for k, sh in enumerate(t.shards) if sh.shard_id == shard_id]
    if not found:
        raise SystemExit(f"shard {shard_id} is not in the data")
    pack, k = found[0]
    if pack not in loader.pack_ix:
        raise SystemExit(f"pack {pack} has no weight in these weights")
    t, i = loader.tables[pack], loader.pack_ix[pack]
    first = int(np.nonzero(t.shard == k)[0][0])
    got = {}
    for b in range(n):
        batch_layout, batch = loader.layout(b), loader.global_batch(b)
        mine = np.nonzero(batch_layout.pack == i)[0]
        for j in mine[t.shard[batch_layout.doc[mine]] == k]:
            r, c = int(batch_layout.row[j]), int(batch_layout.col[j])
            m, off = int(batch_layout.length[j]), int(batch_layout.off[j])
            f = batch[r, :, c:c + m]
            got[(int(batch_layout.doc[j]), off)] = {"input_ids": f[0].tolist(), "targets": f[1].tolist(),
                                           "byte_lengths": f[2].tolist(), "pos_ids": f[4].tolist(), "m": m}
    rows, docs = [], 0
    for d in sorted({d for d, _ in got}):
        parts = sorted((off, v) for (dd, off), v in got.items() if dd == d)
        if sum(v["m"] for _, v in parts) != int(t.length[d]) or parts[0][0] != 0:
            continue                                   # a piece of this doc is not placed yet
        docs += 1
        for piece, (off, v) in enumerate(parts):
            rows.append({"doc": d - first, "piece": piece, **{x: v[x] for x in ml.FIELDS if x in v}})
    out.write_text(json.dumps(rows))
    print(f"{docs} docs of {shard_id} ({len(rows)} pieces) from {n} batches written to {out}")
    return docs


def hashes(cfg: Path, n: int) -> list:
    loader = ml.MixtureLoader(str(cfg))
    return [ml.batch_sha256(loader.next()) for _ in range(n)]


def same(cfg: Path, n: int) -> bool:
    runs = []
    for k in (1, 2):
        env = dict(os.environ, PYTHONHASHSEED=str(k), PYTHONPATH=str(PKG))
        out = subprocess.run([sys.executable, "-m", "dataio.mixture", "_hashes", str(cfg), str(n)], cwd=PKG, env=env,
                             capture_output=True, text=True, check=True).stdout
        runs.append(out.split())
    g = [ml.MixtureLoader(str(cfg)).global_batch(i) for i in range(n)]
    checks = [(runs[0] == runs[1], f"two separate runs give the same {n} batches"),
              (runs[0] == [ml.batch_sha256(x) for x in g], "random access gives the same batches as reading in order")]
    for W in (2, 4):
        if g[0].shape[0] % W:
            continue
        ok = all(torch.equal(ml.MixtureLoader(str(cfg), dp_rank=r, dp_world=W).batch(i), g[i][r::W])
                 for r in range(W) for i in range(n))
        checks.append((ok, f"{W} ranks together give the same batches"))
    A, B = ml.MixtureLoader(str(cfg)), ml.MixtureLoader(str(cfg))
    for _ in range(n // 2):
        A.next()
    B.load_state_dict(A.state_dict())
    checks.append((all(torch.equal(B.next(), g[i]) for i in range(n // 2, n)),
                   f"resume at batch {n // 2} continues with the same batches"))
    for ok, what in checks:
        print("PASS" if ok else "FAIL", what)
    return all(ok for ok, _ in checks)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["_hashes"]:                              # child of `same`
        print("\n".join(hashes(Path(argv[1]), int(argv[2]))))
        return 0
    ap = argparse.ArgumentParser(prog="python -m dataio.mixture", description=__doc__.split("\n")[0])
    ap.add_argument("action", nargs="?", default="show", choices=ACTIONS, help="default: show")
    ap.add_argument("--data", required=True, help="'synthetic' or a folder of shard-v1 shards")
    ap.add_argument("--weights", help="equal, skewed, stage1, or a weights file (default: the config's weights file)")
    ap.add_argument("--config", default=str(CONFIGS / "stage1_placeholder.yaml"), help="base config (stages, caps)")
    ap.add_argument("--fix-lanes", metavar="LANE", help="manifests with this capability_lane take their domain instead")
    ap.add_argument("--allow-missing", action="store_true",
                    help="drop packs or lanes the data lacks (shards.missing: renormalise); default: the config's rule")
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--seq-len", type=int, help="override the first stage's seq_len (one stage)")
    ap.add_argument("--rows", type=int, help="override the first stage's rows (one stage)")
    ap.add_argument("--total-batches", type=int, help="caps: batches to check (default: the config's total_batches)")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE",
                    help="set a config value, YAML value, dotted key; repeatable. E.g. --set 'stages=[{from_batch: 0, "
                         "seq_len: 4096, rows: 32}, {from_batch: 1000, seq_len: 8192, rows: 16}]' --set "
                         "caps.max_source_passes=3 --set 'caps.prior_epochs={src: 1.0}' --set total_batches=20000")
    ap.add_argument("--shard", help="pieces: the shard_id whose docs to dump")
    ap.add_argument("--work", help="folder for the resolved config, cache, synthetic shards and proofs (default: one "
                                   "folder per set of arguments under the temp dir, reused)")
    a = ap.parse_args(argv)
    if a.work:
        work = Path(a.work).resolve()
    else:
        key = {k: v for k, v in sorted(vars(a).items()) if k not in ("action", "batches", "shard", "total_batches")}
        key["data"] = a.data if a.data == "synthetic" else str(Path(a.data).resolve())
        work = Path(tempfile.gettempdir()) / "g6-mixture" / hashlib.sha256(json.dumps(key).encode()).hexdigest()[:12]
    work.mkdir(parents=True, exist_ok=True)
    cfg = build_config(a, work)
    print("config:", cfg, flush=True)                       # before any child process prints
    if a.action == "summary":
        print(json.dumps(ml.MixtureLoader(str(cfg)).header(), indent=1, sort_keys=True))
        return 0
    if a.action == "caps":
        resolved = yaml.safe_load(cfg.read_text())
        if a.total_batches is None and resolved.get("total_batches") is None:
            print("caps needs a batch count: --total-batches N, or total_batches in the config", file=sys.stderr)
            return 2
        caps = resolved.get("caps") or {}
        if caps.get("max_source_passes") is None and caps.get("max_dataset_epochs") is None:
            print("caps: the config sets no cap (caps.max_source_passes, caps.max_dataset_epochs): nothing to check; "
                  "set them in the config or with --set", file=sys.stderr)
            return 2
        loader = ml.MixtureLoader(str(cfg))
        r = loader.cap_check(a.total_batches)
        r["values"] = {"stages": resolved["stages"], "total_batches": r["total_batches"], "caps": loader.cap_config,
                       "weights": resolved["weights"]["file"], "config_sha256": loader.config_sha256,
                       "manifest": loader.manifest}           # the values this check used, for the report
        print(json.dumps(r, indent=1, sort_keys=True))
        print("PASS" if r["ok"] else "FAIL", f"{r['total_batches']} batches"
              + ("" if r["ok"] else f": a cap stops the run at batch {r['stop']} ({r['cap']})"))
        return 0 if r["ok"] else 1
    if a.action == "show":
        show(cfg)
        return 0
    if a.action == "same":
        return 0 if same(cfg, a.batches) else 1
    if a.action == "pieces":
        if not a.shard:
            raise SystemExit("pieces needs --shard <shard_id>")
        return 0 if pieces(cfg, a.shard, a.batches, work / "pieces.json") else 1
    env = dict(os.environ, G6_SHARD_ROOT=yaml.safe_load(cfg.read_text())["shards"]["roots"][0], PYTHONPATH=str(PKG))
    return subprocess.run([sys.executable, str(PROOFS), "--config", str(cfg), "--out", str(work / "proofs"),
                           "--batches", str(max(a.batches, 2)), "--resume-at", str(max(a.batches, 2) * 5 // 8 or 1)],
                          cwd=PKG, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
