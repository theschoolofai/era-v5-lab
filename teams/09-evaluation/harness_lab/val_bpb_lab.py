#!/usr/bin/env python3
"""``run_lab_ckpt.py --scorer val_bpb_lab:team5``: bits per byte of one Team 7 store commit on validation shards (#2057).

In simple words: the eval watcher scores every new commit of the main run with run_lab_ckpt.py. Its benchmark scorers
stop at the final dictionary's vocabulary (#1945), and val_bpb.py scores a commit only when a person runs it (#2064).
This scorer gives each commit a bits-per-byte score at any vocabulary with no person in the loop. It is the scoring of
``val_bpb.py --shards`` (Team 5's evaluate on the shards' own tokens, metric_v1, #971), written as eval-mini v1 records:

    python teams/09-evaluation/harness_lab/eval_watcher.py --run-dir <remote_root>/<run_id> --label bpb \\
        --slot-lock ./out/watcher/gpu_slot.lock --scorer val_bpb_lab:team5 -- --device cuda \\
        --model-config <the run's manifest.json> --tokenizer <tokenizer.json> --tokenizer-sha256 <sha256> \\
        --byte-table <dictionary>/byte_table --duplicate-rows <dictionary>/docs/duplicate_rows.tsv --pos-dim <ke_max_pos> \\
        --shards <validation shard store> --manifest-list <pinned manifest list> \\
        --dictionary-sha256 <sha256> --encoder-sha256 <sha256> \\
        --profile-mode run --run-profile <eval_run_profile.json> --max-batch-tokens 16384

Which eval profile. #1795 binds an eval profile to ONE checkpoint file by its sha256, and the watcher scores every commit,
so one --eval-profile cannot serve it. --profile-mode has no default; both ways are here for the leads to keep one:
  commit  one profile per commit, bound to the commit's MANIFEST.json (whose sha256 is the record's model_revision):
              python teams/09-evaluation/val_bpb/shard_contract.py make-profile \\
                  --checkpoint <run>/<commit path>/MANIFEST.json --run-id <run_id> ... --out <dir>/<commit path>.json
          read from --profile-dir <dir> (e.g. <dir>/main/step_00000400-e1.json). The contract is unchanged; whoever
          commits (the trainer, or a job beside it) writes the file. A commit without one is refused.
  run     one profile for the whole run (schema eval-run-profile/1), pinned once:
              python teams/09-evaluation/val_bpb/shard_contract.py make-run-profile --run-id <run_id> ... --out <file>
          and given as --run-profile <file>. It is bound to the run_id that every commit's MANIFEST.json records.
Either way the profile must agree with the loaded tokenizer, byte table and EOS id, and with the native pins
(--dictionary-sha256, --encoder-sha256), before anything is exported.

Records: one per pack (task val_bpb.<pack>), one per lane (val_bpb.lane.<lane>) and the total (val_bpb, primary).
metric "bpb", value the bits per byte (lower is better; eval-mini v1 allows 0-100), n_items the documents scored.
The total's "detail" holds the shard catalog, the profile and the rule, so the record says what was scored.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent                                     # teams/09-evaluation
VAL_BPB = TEAM / "val_bpb"
for folder in (HERE, VAL_BPB):                         # run_lab_ckpt.py imports this module by name
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import lm_eval_lab as lel  # noqa: E402  (the run check, the model and the probe of the eval-mini scorer)
import shard_contract  # noqa: E402
import val_bpb  # noqa: E402  (the shard scoring of val_bpb.py --shards)

NAME = "val_bpb_lab"
VERSION = "1"
TASK = "val_bpb"
PROFILE_MODES = ("commit", "run")
STORE_SOURCE = "v5-ckpt/2"                             # run_lab_ckpt.py facts["source"]["schema_version"] of a store commit


def load_artifacts(a, m: dict):
    """Team 5's Artifacts, as lm_eval_lab.py loads them (a test replaces this with a stand-in)."""
    Artifacts, _ = lel.week2()
    return Artifacts(a.tokenizer, a.byte_table, expected_tokenizer_sha=a.tokenizer_sha256, expected_vocab=m["vocab_size"],
                     **lel.table_args().table_kwargs(a))


class Team5Bpb:
    """The scorer contract of run_lab_ckpt.py (see its docstring) for bits per byte of a Team 5 LanguageModel."""

    name = NAME
    seed = 0   # val_bpb.py and lm_eval_lab.py build the model under torch.manual_seed(0); the scoring draws nothing

    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.m = lel.load_model_config(a.model_config)
        self.run_manifest = lel.read_run_manifest(a.model_config)
        self.unchecked: list[str] = []
        vocab = self.m.get("vocab_size")
        if self.m.get("head_mode") == "kas_v2" and vocab != val_bpb.P1536_VOCAB and not self.m.get("kas_prior"):
            raise SystemExit(f"{a.model_config.name}: a kas_v2 model of {vocab:,} ids needs the run's unigram counts for that "
                             "vocabulary: set model.kas_prior (path, sha256, tokenizer_sha256)")
        lel.week2()
        head = self.m.get("head_mode", "dense")
        if isinstance(head, str) and head.isidentifier() and (lel.HARNESS05 / "week2" / f"{head}.py").is_file():
            importlib.import_module(f"week2.{head}")   # a head's own module registers it, as in lm_eval_lab.py
        self.art = load_artifacts(a, self.m)
        if len(self.art.lengths) != vocab:
            raise SystemExit(f"the byte table has {len(self.art.lengths):,} rows, the model config's vocab_size is {vocab}")
        if Path(a.byte_table).is_dir() and self.art.pos_dim != self.m.get("ke_max_pos"):
            raise SystemExit(f"--pos-dim {self.art.pos_dim} differs from the model config's ke_max_pos {self.m.get('ke_max_pos')}")
        self.t5 = val_bpb.Team5(val_bpb.find_repo(None))
        self.profile = self.profile_source = None
        self.script_sha = hashlib.sha256(lel.text_bytes(Path(__file__))).hexdigest()

    def bind(self, facts: dict, run_dir: Path) -> None:
        """run_lab_ckpt.py's hook before check(): choose the eval profile of this commit, or refuse it (nothing exported)."""
        if facts["source"]["schema_version"] != STORE_SOURCE:
            raise SystemExit("val_bpb_lab scores a Team 7 store commit (--run-dir); for a finished train_week2.py run folder "
                             "use val_bpb.py --shards --checkpoint")
        manifest, commit = facts["manifest"], facts["pointer_path"]
        try:
            if self.a.profile_mode == "commit":
                path = self.a.profile_dir / f"{commit}.json"
                if not path.is_file():
                    raise shard_contract.ShardContractError(
                        f"{path} not found: no eval profile pinned for commit {commit} (shard_contract.py make-profile "
                        "--checkpoint <commit>/MANIFEST.json)")
                ep = shard_contract.load_eval_profile(path, run_dir / commit / "MANIFEST.json")
                source = f"eval-profile:{ep['run_id']}"
            else:
                ep = shard_contract.load_run_profile(self.a.run_profile, manifest)
                source = f"eval-run-profile:{ep['run_id']}"
            self.profile = shard_contract.profile_from_eval(ep, self.art, self.a.dictionary_sha256, self.a.encoder_sha256)
        except shard_contract.ShardContractError as e:
            raise SystemExit(f"eval profile refused, not scored: {e}") from None
        self.profile_source = source
        print(f"eval profile ok: {source} ({self.a.profile_mode} mode, profile "
              f"{self.profile.identity()['profile_sha256'][:12]})", flush=True)

    def check(self, manifest: dict) -> None:
        """The profile first (bind), then lm_eval_lab's run check: the commit is of the run whose model map, artifacts
        and Team 5 code this process loaded."""
        if self.profile is None:
            raise SystemExit("val_bpb_lab needs run_lab_ckpt.py to call bind() before check(): update run_lab_ckpt.py")
        lel.Team5Scorer.check(self, manifest)

    def factory(self):
        return lel.build_model(self.m, self.art)

    def probe(self, model) -> float:
        return lel.probe_loss(model)

    def score(self, model, device: str) -> list[dict]:
        import torch

        a = self.a
        a.device = device   # val_bpb.score_shards reads it
        try:
            shards, catalog = val_bpb.find_shards(a.shards, a.split, a.manifest_list, a.allow_flat_shards)
        except shard_contract.ShardContractError as e:
            raise SystemExit(f"shard set refused: {e}") from None
        if not shards:
            raise SystemExit(f"no {a.split} shard manifests under {a.shards}")
        model.to(device).eval()
        amp, precision = val_bpb.autocast_for(device)
        seq_len = int(self.m["block_size"])
        t0 = time.perf_counter()
        result = val_bpb.score_shards(self.t5, model, self.art, a, seq_len, amp, shards, self.profile)
        seconds = round(time.perf_counter() - t0, 2)
        cuda = device.startswith("cuda")
        common = {
            "format": "bf16" if cuda else "fp32", "dtype": "bfloat16" if cuda else "float32",
            "filter": "none", "metric": "bpb", "stderr": None, "num_fewshot": 0, "decoding": "loglikelihood",
            "item_set": f"shards:{catalog.digest[:16]}" + (f":first{a.max_docs_per_pack}" if a.max_docs_per_pack else ""),
            "notes": ([f"TEST RUN (--max-docs-per-pack {a.max_docs_per_pack}): not a result"] if a.max_docs_per_pack else [])
                     + (["TEST: a flat shard folder (--allow-flat-shards)"] if a.allow_flat_shards else [])
                     + [f"bits per byte, lower is better: metric_v1 (#971), {a.rule} rule ({val_bpb.RULES[a.rule]}), "
                        f"{precision}; eval profile {self.profile_source} ({a.profile_mode} mode)"] + self.unchecked,
            "hardware": torch.cuda.get_device_name(torch.device(device)) if cuda else (platform.processor() or platform.machine()),
            "harness": {"name": NAME, "version": VERSION, "script_sha256": self.script_sha, "rule": a.rule},
        }

        def record(task: str, bpb: float, docs: int, primary: bool, detail: dict) -> dict:
            value = round(float(bpb), 6)
            if not 0 <= value <= 100:
                raise SystemExit(f"{task}: bits per byte {value} is outside eval-mini v1's 0-100; not written")
            return {**common, "task": task, "primary": primary, "value": value, "n_items": int(docs), "detail": detail}

        sums = ("scored_tokens", "utf8_bytes", "nll_nats")
        records = [record(f"{TASK}.{r['pack']}", r["bpb"], r["docs"], False, {"lane": r["lane"], **{k: r[k] for k in sums}})
                   for r in result["packs"]]
        records += [record(f"{TASK}.lane.{lane}", p["bpb_pooled"], p["docs"], False,
                           {"packs": p["packs"], "bpb_pack_mean": p["bpb_pack_mean"], **{k: p[k] for k in sums}})
                    for lane, p in result["lanes"].items()]
        total = result["all"]
        records.append(record(TASK, total["bpb_pooled"], total["docs"], True, {
            "packs": total["packs"], "bpb_pack_mean": total["bpb_pack_mean"], **{k: total[k] for k in sums},
            "shard_catalog": catalog.identity(), "profile": self.profile.identity(), "profile_source": self.profile_source,
            "profile_mode": a.profile_mode, "rule": a.rule, "segmentation": f"bpb@tokwin ({seq_len}-token windows)",
            "max_batch_tokens": a.max_batch_tokens, "seconds": seconds}))
        print(f"BPB {records[-1]['value']} on {total['docs']} documents in {total['packs']} pack(s) ({seconds} s, "
              f"{precision}, {self.profile_source})", flush=True)
        return records


def team5(argv: list[str]) -> Team5Bpb:
    """``run_lab_ckpt.py --scorer val_bpb_lab:team5``: the arguments run_lab_ckpt.py does not know come here."""
    ap = argparse.ArgumentParser(prog="run_lab_ckpt.py --scorer val_bpb_lab:team5", allow_abbrev=False,
                                 description="bits per byte of a Team 7 store commit on validation shards (#2057)")
    ap.add_argument("--model-config", type=Path, required=True,
                    help="the run's manifest.json (its config.model and team7_checkpoint.run_id), or a JSON model map")
    ap.add_argument("--derived-from", metavar="RUN_ID", help="as lm_eval_lab:team5 (a store made from another run's weights)")
    ap.add_argument("--tokenizer", type=Path, required=True, help="the tokenizer.json the run trains with")
    ap.add_argument("--tokenizer-sha256", required=True, help="its sha256")
    ap.add_argument("--byte-table", type=Path, required=True, help=lel.table_args().BYTE_TABLE_HELP)
    lel.table_args().add_table_args(ap)
    ap.add_argument("--shards", type=Path, required=True, help="the validation shard store (as val_bpb.py --shards)")
    ap.add_argument("--split", default="validation", help="the manifests' split to score (default validation)")
    ap.add_argument("--manifest-list", type=Path, help="a pinned JSON list of {path, sha256}: exactly these manifests")
    ap.add_argument("--allow-flat-shards", action="store_true", help="TEST ONLY: a flat folder of manifests (test packs)")
    ap.add_argument("--dictionary-sha256", help="native shards: the run's dictionary sha256 (must equal the profile's)")
    ap.add_argument("--encoder-sha256", help="native shards: the run's encoder binary sha256 (must equal the profile's)")
    ap.add_argument("--pack-table", type=Path, help=f"default: <repo>/{val_bpb.PACK_TABLE}")
    ap.add_argument("--profile-mode", choices=PROFILE_MODES, required=True,
                    help="commit: a profile per commit from --profile-dir; run: one --run-profile for the run (no default)")
    ap.add_argument("--profile-dir", type=Path, help="commit mode: the folder with <commit path>.json per commit")
    ap.add_argument("--run-profile", type=Path, help="run mode: the run's eval-run-profile/1 file")
    ap.add_argument("--rule", choices=sorted(val_bpb.RULES), default="production",
                    help="document start and end, as val_bpb.py (default production)")
    ap.add_argument("--max-batch-tokens", type=int, required=True, help="tokens per scoring batch (no default: a stage value)")
    ap.add_argument("--max-docs-per-pack", type=int, help="TEST ONLY: score the first N docs of each pack")
    a = ap.parse_args(argv)
    if a.profile_mode == "commit" and (a.profile_dir is None or a.run_profile is not None):
        ap.error("--profile-mode commit takes --profile-dir, not --run-profile")
    if a.profile_mode == "run" and (a.run_profile is None or a.profile_dir is not None):
        ap.error("--profile-mode run takes --run-profile, not --profile-dir")
    if a.max_batch_tokens < 1:
        ap.error("--max-batch-tokens must be at least 1; there is no default")
    a.pack_table = a.pack_table or val_bpb.find_repo(None) / val_bpb.PACK_TABLE
    return Team5Bpb(a)
