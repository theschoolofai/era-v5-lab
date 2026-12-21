"""A rehearsal of the main run's inputs together: train_week2.py on a small dictionary, stopped, killed, resumed (D1).

Each input of a dictionary-size main run has its own tests, but each runs alone and most use stand-ins: a stand-in
loader (test_mixture_source.py), a stand-in config and byte table (test_week2_heldout_shards.py), or a stand-in
checkpoint fixture. Here the trainer gets all of them at once, through its command line, as mainrun.sbatch passes them:

  the dictionary   Team 4's stand-in of the final layout (make_stand_in_dictionary.py, small: p1536's 131,072 rows,
                   2,000 units, the 12 forced rows, 500 Indic rows, 25 of them repeats; 133,584 rows), read as a plain
                   byte table folder with --duplicate-rows, and a tokenizer.json written for it in #1510's form A
  the data         Team 6's MixtureLoader (--mixture-config) on shard-v1 train shards pinned to that dictionary, with
                   its plain byte table, and --leak-check written by Team 5's heldout_leak_check.py on those shards
  the prior        unigram counts at the dictionary's row count, by Team 4's unigram_counts.py on the same shards with
                   --duplicate-rows (no counts file exists yet at the final dictionary's size: #1989)
  the held-out set text, slice sidecar, official hash and data-owner report, and its validation shards
                   (--heldout-shards)
  the config       the recommended router arm (A4b+A7, configs/arms/router_balance/sample_window_bias_guard_mask.yaml),
                   with run.head_chunk set, as validate requires above 131,072 ids (#2133)
  the store        Team 7's checkpoint store in a folder, --run-id, --checkpoint-at-start, then a stop (--stop-after)
                   or a kill (SIGKILL in the middle of the run, with no save), and --resume-committed

The tests: a stopped run and a killed run each resume from their newest commit and give the same rows and the same
final weights as the run that was not stopped; a resume with a changed stage config is held (exit 78) before any step;
and the manifest records every input. Team 7's restore falls back to an older commit when a restored state fails its
checks, so the resume tests also check which step was restored and which steps trained.
Every attempt runs in a fresh process, as the launcher starts the trainer. An earlier test in the same pytest process
must not change the weights of a later attempt.

What stays a stand-in: the dictionary itself (Team 4's, not #1510's), the shards (written here in shard-v1, not by
Team 1's pipeline), the model sizes, CPU and fp32 with --smoke (a quality run needs a GPU with bf16 and TSAI's
approval), and the --tokenizer-release entry (none exists for the final dictionary yet; the test adds one for its file).
Not covered: Team 6's always-on Indic share, more than one GPU, and bf16.

    python -m pytest teams/05-architecture/tests/test_week2_mainrun_rehearsal.py -q
"""
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

TEAM = Path(__file__).resolve().parents[1]
TEAMS = TEAM.parent
sys.path.insert(0, str(TEAM / "harness"))
sys.path.insert(0, str(TEAMS / "04-ke2" / "dictionary_table"))
sys.path.insert(0, str(TEAMS / "06-performance"))
sys.path.insert(0, str(TEAMS / "04-ke2" / "src"))
import train_week2  # noqa: E402
from week2.artifacts import Artifacts  # noqa: E402
from week2.scoring import INDIC  # noqa: E402
import make_stand_in_dictionary as stand_in  # noqa: E402
from dataio.mixture import config as mixture_config  # noqa: E402
from dataio.mixture.shards import manifest_sha256, read_shards  # noqa: E402
from dataio.prepare_fineweb import write_shard  # noqa: E402
import unigram_counts  # noqa: E402
from test_week2_artifacts_plain_table import EOS_ID, P1536_TOKENIZER, write_form_a_tokenizer  # noqa: E402

ARM = TEAM / "configs/arms/router_balance/sample_window_bias_guard_mask.yaml"
RUNTIME = TEAM / "configs/runtime.yaml"
RESOLUTION = TEAM / "configs/small/smoke_resolution.yaml"
ENCODER = hashlib.sha256(b"rehearsal stand-in encoder").hexdigest()
SEQ_LEN, ROWS, STEPS, STOP = 16, 2, 6, 3
UNITS, EXTRA, SHARED = 2_000, 500, 25
# Team 6's loader settings for a small corpus, as its tests use them (correctness/test_mixture_loader.py).
PACKING = {"pool": 16, "always_on": {"min_windows": 64, "max_windows": 256, "span_batches": [2, 8],
                                     "max_wait_batches": 2}}
LOADER_RUNTIME = {"snapshot_every": 64, "max_open_shards": 256, "resume_check_batches": 2, "index_cache_dir": None}
# U+0900 >> 7 = 18: the Unicode block of each Indic slice's script, in INDIC's order (hi, bn, ta, te, kn, ml, mr,
# gu, pa, or, as: Devanagari, Bengali, Tamil, Telugu, Kannada, Malayalam, Devanagari, Gujarati, Gurmukhi, Oriya,
# Bengali).
SCRIPT_BLOCKS = (0x900 >> 7, 0x980 >> 7, 0xB80 >> 7, 0xC00 >> 7, 0xC80 >> 7, 0xD00 >> 7, 0x900 >> 7, 0xA80 >> 7,
                 0xA00 >> 7, 0xB00 >> 7, 0x980 >> 7)
PACKS = {"en-web": ("english", "en", "Latn"), "code-py": ("code", "py", "Latn")}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def leak_check_module():
    path = TEAM / "lab5/heldout_guard/heldout_leak_check.py"
    spec = importlib.util.spec_from_file_location("rehearsal_heldout_leak_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Rehearsal:
    """Every input file of a dictionary-size main run, written once in `root`."""

    def __init__(self, root):
        self.root = root = Path(root)
        package = root / "package"
        manifest = stand_in.make(package, units=UNITS, extra=EXTRA, shared=SHARED)
        self.vocab = manifest["vocab_size"]
        self.dictionary = manifest["dictionary_sha256"]
        self.dictionary_manifest = package / "MANIFEST.json"
        self.table = package / "byte_table"
        self.duplicate_rows = package / "duplicate_rows.tsv"
        self.tokenizer = write_form_a_tokenizer(self.table, P1536_TOKENIZER, root / "tokenizer.json")
        self.artifacts = Artifacts(self.tokenizer, self.table, expected_tokenizer_sha=sha256(self.tokenizer),
                                   expected_vocab=self.vocab, duplicate_rows=self.duplicate_rows, pos_dim=32)
        self.repeated = [int(line.split("\t")[0]) for line in self.duplicate_rows.read_text().splitlines()[1:]]
        self.pins = root / "byte_table_pins.json"
        self.pins.write_text(json.dumps({self.dictionary: {
            "byte_table_sha256": sha256(self.table / "byte_table.sha256"), "rows": self.vocab,
            "source": "Team 4's stand-in dictionary (make_stand_in_dictionary.py), this test only"}}), encoding="utf8")
        self.train_shards = self.write_train_shards(root / "shards")
        self.heldout, self.sources, self.heldout_sha256, self.report, self.heldout_shards = self.write_heldout(root)
        self.mixture = self.write_mixture_config(root / "mixture.yaml")
        self.leak = self.write_leak_summary(root / "leak")
        self.kas_prior = self.write_counts(root / "counts.json")

    # -- the dictionary's ids --------------------------------------------------------------------------------------
    def whole_characters(self, ids):
        """The ids whose bytes are whole UTF-8 characters, so a document of them is text, as a real one is."""
        out = []
        for i in ids:
            try:
                self.text_of([i]).decode("utf8")
            except UnicodeDecodeError:
                continue
            if i != EOS_ID and self.artifacts.lengths[i] > 0:
                out.append(int(i))
        return out

    def ids_of(self, rng, n):
        """n ids drawn from every part of the dictionary: p1536 rows, units, Indic rows and the repeated rows."""
        if not hasattr(self, "parts"):
            self.parts = [self.whole_characters(ids) for ids in (
                range(256, 131_072), range(131_072, 131_072 + UNITS), range(self.vocab - EXTRA, self.vocab),
                self.repeated)]
            assert all(self.parts), [len(p) for p in self.parts]
        return [int(rng.choice(self.parts[int(rng.integers(len(self.parts)))])) for _ in range(n)]

    def text_of(self, ids):
        rows, lengths = self.artifacts.bytes, self.artifacts.lengths
        return b"".join(rows[i, : lengths[i]].tobytes() for i in ids)

    # -- train shards: shard-v1, pinned to the dictionary (Team 1's R5 header, Team 6's reader) ------------------------
    def metadata(self, docs, doc_ids=None, raw=None):
        """docs.parquet, with shard_format_v1.md's columns (ids and counts only)."""
        texts = [self.text_of(ids) for ids in docs]
        return {
            "doc_id": doc_ids or [hashlib.sha256(t).hexdigest() for t in texts],
            "input_part": ["rehearsal"] * len(docs), "input_row": list(range(len(docs))),
            "n_tokens": [len(ids) + 1 for ids in docs],
            "n_chars": [len(t.decode("utf8", "replace")) for t in texts],
            "n_bytes": [len(t) for t in texts],
            "n_raw_bytes": raw or [len(t) for t in texts],
            "lang_label": ["rehearsal"] * len(docs),
        }

    def write_shard_files(self, folder, sid, docs, split, pack, lane, language, script, metadata=None):
        metadata = metadata or self.metadata(docs)
        tokens, starts = [], [0]
        for ids in docs:
            tokens += list(ids) + [EOS_ID]
            starts.append(len(tokens))
        write_shard(folder / f"{sid}.bin", tokens, header_sha256=self.dictionary, vocab_size=self.vocab)
        np.save(folder / f"{sid}.idx.npy", np.array(starts, dtype=np.int64))
        manifest = {
            "schema_version": "shard-v1", "dataset_version": "rehearsal", "shard_id": sid,
            "format": "brahmic_u32_v2+doc_index", "token_dtype": "uint32", "payload_uri": f"{sid}.bin",
            "payload_sha256": sha256(folder / f"{sid}.bin"), "payload_bytes": 1024 + 4 * len(tokens),
            "index_uri": f"{sid}.idx.npy", "index_sha256": sha256(folder / f"{sid}.idx.npy"),
            "doc_count": len(docs), "token_count": len(tokens), "eos_token_id": EOS_ID,
            "tokenizer_sha256": sha256(P1536_TOKENIZER), "dictionary_sha256": self.dictionary,
            "encoder_sha256": ENCODER, "pack_id": pack, "language": language, "script": script,
            "domain": lane, "capability_lane": lane, "split": split,
        }
        pq.write_table(pa.table(metadata), folder / f"{sid}.docs.parquet")
        manifest.update(sample_metadata_uri=f"{sid}.docs.parquet",
                        sample_metadata_sha256=sha256(folder / f"{sid}.docs.parquet"))
        (folder / f"{sid}.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")

    def write_train_shards(self, folder):
        folder.mkdir(parents=True)
        rng = np.random.default_rng(1234)
        for pack, (lane, language, script) in PACKS.items():
            for n in range(2):
                docs = [self.ids_of(rng, int(rng.integers(4, 40))) for _ in range(24)]
                self.write_shard_files(folder, f"{pack}-train-{n:06d}", docs, "train", pack, lane, language, script)
        return folder

    # -- the held-out set ----------------------------------------------------------------------------------------
    def write_heldout(self, root):
        """heldout_v1's 15 slices, one document each: English, code, math and science text from p1536 rows, and each
        Indic slice from the stand-in's Indic rows of its own script."""
        rng = np.random.default_rng(99)
        lengths = self.artifacts.lengths
        ascii_rows = [i for i in range(256, 131_072) if 0 < lengths[i] and i != EOS_ID
                      and all(32 <= b < 127 for b in self.text_of([i]))]
        by_script = {}
        for i in self.whole_characters(range(self.vocab - EXTRA, self.vocab)):
            by_script.setdefault(ord(self.text_of([i]).decode("utf8")[0]) >> 7, []).append(i)
        pools = {s: ascii_rows for s in ("en", "code", "math", "sci")}
        pools.update({s: by_script[block] for s, block in zip(INDIC, SCRIPT_BLOCKS)})
        docs = []
        for k, (piece, pool) in enumerate(pools.items()):
            ids = [int(rng.choice(pool)) for _ in range(int(rng.integers(12, 30)))]
            docs.append((f"heldout-{k:02d}", piece, ids, self.text_of(ids).decode("utf8")))
        heldout = root / "heldout.jsonl"
        heldout.write_text("".join(json.dumps({"id": d, "text": t}) + "\n" for d, _, _, t in docs), encoding="utf8")
        sources = root / "heldout_sources.jsonl"
        rows = [{"id": d, "slice": s, "text_sha256": hashlib.sha256(t.encode()).hexdigest()} for d, s, _, t in docs]
        sources.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
        sums = root / "heldout.sha256"
        sums.write_text(f"{sha256(heldout)}  heldout.jsonl\n", encoding="utf8")
        report = root / "heldout_report.json"
        report.write_text(json.dumps({"heldout_sha256": sha256(heldout), "matches": 0, "scope": "full",
                                      "fingerprint_set_id": "rehearsal", "docs_checked": len(docs)}), encoding="utf8")
        shards = root / "heldout_shards"
        shards.mkdir()
        metadata = self.metadata([ids for _, _, ids, _ in docs], doc_ids=[d for d, _, _, _ in docs],
                                 raw=[len(t.encode()) for _, _, _, t in docs])
        self.write_shard_files(shards, "heldout-validation-000000", [ids for _, _, ids, _ in docs], "validation",
                               "heldout", "heldout", "mul", "Latn", metadata=metadata)
        return heldout, sources, sums, report, shards

    # -- Team 6's stage config ------------------------------------------------------------------------------------
    def write_mixture_config(self, path):
        config = {
            "seed": 7,
            "byte_table": {"folder": str(self.table), "sha256": sha256(self.table / "byte_table.sha256"),
                           "dictionary_manifest": str(self.dictionary_manifest)},
            "packing": json.loads(json.dumps(PACKING)),
            "runtime": dict(LOADER_RUNTIME),
            "shards": {"roots": [str(self.train_shards)], "split": "train", "verify": "size", "allow_verify_size": True,
                       "missing": "error", "tokenizer_sha256": sha256(P1536_TOKENIZER),
                       "dictionary_sha256": self.dictionary, "eos_id": EOS_ID, "bos_id": EOS_ID,
                       "pad_id": int(self.artifacts.pad_id)},
            "stages": [{"from_batch": 0, "seq_len": SEQ_LEN, "rows": ROWS}],
            "total_batches": None,
            "weights": {"lanes": {"english": 0.5, "code": 0.5}, "always_on": []},
            "caps": {},
        }
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf8")
        return path

    # -- the leak summary, by Team 5's heldout_leak_check.py on these shards ---------------------------------------
    def write_leak_summary(self, out):
        module = leak_check_module()
        with patch.object(module, "PINS", self.pins):
            code = module.main(["--train", str(self.train_shards), "--heldout", str(self.heldout),
                                "--tokenizer", str(P1536_TOKENIZER), "--byte-table", str(self.table),
                                "--out", str(out)])
        if code:
            raise AssertionError(f"heldout_leak_check.py exited {code}")
        return out / "leak_summary.json"

    # -- the unigram prior's counts at the dictionary's row count, by Team 4's unigram_counts.py (#1989) -------------
    def write_counts(self, path):
        p1536 = sha256(P1536_TOKENIZER)
        shards = read_shards([self.train_shards], p1536, EOS_ID, "train", verify="size",
                             dictionary_sha256=self.dictionary)
        counts_sha = unigram_counts.main([
            "--roots", str(self.train_shards), "--split", "train", "--dictionary-sha256", self.dictionary,
            "--tokenizer", str(P1536_TOKENIZER), "--tokenizer-sha256", p1536, "--eos-id", str(EOS_ID),
            "--vocab-size", str(self.vocab), "--shard-list-sha256", manifest_sha256(shards), "--out", str(path),
            "--duplicate-rows", str(self.duplicate_rows), "--duplicate-rows-sha256", sha256(self.duplicate_rows),
        ])
        return {"path": str(path), "sha256": counts_sha, "tokenizer_sha256": self.dictionary}

    # -- the trainer's command line ---------------------------------------------------------------------------------
    def argv(self, out, store, *start):
        """The argument file's input options, then the launcher's own options as mainrun.sbatch passes them, with
        --device cpu and --smoke in place of --device cuda."""
        return [
            "train_week2.py",
            "--config", str(ARM), "--runtime", str(RUNTIME), "--resolution", str(RESOLUTION),
            "--tokenizer-release", "rehearsal", "--tokenizer", str(self.tokenizer),
            "--byte-table", str(self.table), "--duplicate-rows", str(self.duplicate_rows),
            "--mixture-config", str(self.mixture), "--leak-check", str(self.leak),
            "--heldout-data", str(self.heldout), "--heldout-sources", str(self.sources),
            "--heldout-sha256", str(self.heldout_sha256), "--heldout-report", str(self.report),
            "--heldout-shards", str(self.heldout_shards),
            "--eval-batch-tokens", "64", "--seed", "1234", "--expert-load-every", "1",
            "--smoke", "--smoke-steps", str(STEPS), "--smoke-seq-len", str(SEQ_LEN), "--smoke-batch-size", str(ROWS),
            "--device", "cpu", "--run-id", "rehearsal", "--checkpoint-store", str(store),
            "--checkpoint-interval-s", "600", "--watchdog-s", "600", "--out", str(out), *start,
        ]


def plan(inputs, out, store, *start):
    """What one attempt needs, in a JSON-able form, so a child process can run the same attempt."""
    return {"argv": inputs.argv(out, store, *start), "vocab": inputs.vocab, "kas_prior": inputs.kas_prior,
            "tokenizer_sha256": sha256(inputs.tokenizer), "pins": str(inputs.pins), "out": str(out)}


def train(attempt, kill_at_batch=None):
    """One attempt of train_week2.main() on these inputs. The only changes to the trainer's own path: the arm's sizes
    are made small (its switches stay), the config names the rehearsal's counts file and vocabulary, the stand-in
    tokenizer gets a release entry, Team 6 reads the stand-in dictionary's pin, and the checkpoint clock moves 300 s per
    call, so the 600 s interval commits every second step. kill_at_batch: SIGKILL this process when the trainer asks
    the loader for that batch (1 = the first), as a node that dies mid-run, with no save and no exit note."""
    from week2 import mixture_source

    real_load_runtime = train_week2.load_runtime

    def load_runtime(arm, runtime=None):
        cfg = real_load_runtime(arm, runtime)
        model = cfg["model"]
        model.update(n_embd=16, n_layer=2, n_head=4, n_kv_head=2, vocab_size=attempt["vocab"],
                     kas_prior=dict(attempt["kas_prior"]))
        model["moe"].update(num_experts=4, top_k=2, num_shared=1, ffn_hidden=24)
        cfg["run"].update(pack=True, head_chunk=8)
        return cfg

    real_next, fetched = mixture_source.MixtureStream.next, itertools.count(1)

    def next_batch(stream, device):
        if next(fetched) == kill_at_batch:
            os.kill(os.getpid(), signal.SIGKILL)
        return real_next(stream, device)

    clock = itertools.count(0, 300)
    out = Path(attempt["out"])
    with (
        patch.object(sys, "argv", attempt["argv"]),
        patch.object(train_week2, "load_runtime", load_runtime),
        patch.dict(train_week2.TOKENIZER_RELEASES, {"rehearsal": attempt["tokenizer_sha256"]}),
        patch.object(mixture_config, "BYTE_TABLE_PINS", Path(attempt["pins"])),
        patch.object(mixture_source.MixtureStream, "next", next_batch),
        patch.object(train_week2, "checkpoint_clock", side_effect=lambda: next(clock)),
        patch.object(sys, "path", [str(TEAMS / "07-infrastructure"), *sys.path]),
        patch.dict(os.environ, {"INTERVAL_S": "600", "V5_RUNS_DIR": str(out.parent / f"{out.name}-exit-notes")}),
    ):
        train_week2.main()
    return out


def run_attempt(attempt, kill_at_batch=0):
    """Run one attempt in a fresh process. kill_at_batch 0 means do not kill. Returns the child and its log path."""
    out = Path(attempt["out"])
    plan_path = out.parent / f"{out.name}.json"
    log_path = out.parent / f"{out.name}.log"
    plan_path.write_text(json.dumps(attempt))
    with log_path.open("w") as log:
        child = subprocess.run(
            [sys.executable, "-B", str(Path(__file__).resolve()), str(plan_path), str(kill_at_batch)],
            cwd=Path(__file__).resolve().parent, stdout=log, stderr=subprocess.STDOUT, timeout=600)
    return child, log_path


def train_fresh(attempt):
    """A successful attempt in a fresh process. A non-zero exit is a failed rehearsal, with the log tail."""
    child, log_path = run_attempt(attempt)
    if child.returncode != 0:
        raise AssertionError(f"attempt exited {child.returncode}: {log_path.read_text()[-3000:]}")
    return Path(attempt["out"])


def training_rows(out):
    """The trainer's step rows of the last attempt in out (a resumed run also restores the earlier rows)."""
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines() if line.strip()]
    last = rows[-1]["attempt_id"]
    return {r["step"]: r for r in rows if r.get("attempt_id") == last and r.get("step", 0) > 0 and "loss_ntp" in r}


def committed_steps(store):
    """The steps the store committed for this run, in order (Team 7's commits.jsonl)."""
    lines = (Path(store) / "rehearsal" / "commits.jsonl").read_text().splitlines()
    return [json.loads(line)["step"] for line in lines if line.strip()]


def same_numbers(row):
    """A row without what depends on the clock or the attempt."""
    clock = {"attempt_id", "tokens_per_second", "gpu_alloc_gb", "gpu_peak_gb"}
    return {k: v for k, v in row.items() if k not in clock and not k.startswith("perf/")}


class MainRunRehearsalTests(unittest.TestCase):
    """A run stopped or killed and then resumed through the checkpoint store gives the same rows and the same final
    weights as the run that was not stopped, on every main-run input at once."""

    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.inputs = Rehearsal(cls.root / "inputs")
        cls.straight = train_fresh(plan(cls.inputs, cls.root / "straight", cls.root / "store-straight",
                                        "--checkpoint-at-start"))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def summary(self, out):
        return json.loads((out / "summary.json").read_text())

    def manifest(self, out):
        return json.loads((out / "manifest.json").read_text())

    def assert_continues_the_straight_run(self, resumed, steps):
        # The newest commit is restored, with no fallback to an older one (Team 7 falls back when a restored state
        # fails its checks, e.g. a loader that does not return to its saved position), and only the later steps train.
        self.assertEqual(self.manifest(resumed)["team7_checkpoint"]["restore"]["step"], steps[0] - 1)
        want, got = training_rows(self.straight), training_rows(resumed)
        self.assertEqual(sorted(got), steps)
        for step in steps:
            self.assertEqual(same_numbers(got[step]), same_numbers(want[step]), f"step {step}")
        self.assertEqual(self.summary(resumed)["steps"], STEPS)
        self.assertEqual(self.summary(resumed)["final_model_sha256"], self.summary(self.straight)["final_model_sha256"])

    def test_a_stopped_run_resumes_from_its_commit_and_matches_the_run_that_was_not_stopped(self):
        store = self.root / "store-stopped"
        train_fresh(plan(self.inputs, self.root / "stopped", store, "--checkpoint-at-start", "--stop-after", str(STOP)))
        self.assertEqual(committed_steps(store), [0, 2, STOP])
        resumed = train_fresh(plan(self.inputs, self.root / "stopped-resumed", store, "--resume-committed"))
        self.assert_continues_the_straight_run(resumed, list(range(STOP + 1, STEPS + 1)))

    def test_a_killed_run_resumes_from_its_last_commit_and_matches_the_run_that_was_not_stopped(self):
        # Killed when it asks the loader for batch 6 (one batch per step): step 5 is trained but not committed (the
        # clock commits steps 0, 2, 4 and 6), so the resumed attempt restores step 4 and trains steps 5 and 6 again.
        store = self.root / "store-killed"
        child, log_path = run_attempt(plan(self.inputs, self.root / "killed", store, "--checkpoint-at-start"), 6)
        self.assertEqual(child.returncode, -signal.SIGKILL, log_path.read_text()[-3000:])
        self.assertEqual(committed_steps(store), [0, 2, 4])
        self.assertFalse((self.root / "killed" / "summary.json").exists())
        resumed = train_fresh(plan(self.inputs, self.root / "killed-resumed", store, "--resume-committed"))
        self.assert_continues_the_straight_run(resumed, [5, 6])

    def test_a_resume_with_another_stage_config_is_held_before_any_step(self):
        store = self.root / "store-changed"
        train_fresh(plan(self.inputs, self.root / "changed-first", store, "--checkpoint-at-start", "--stop-after", str(STOP)))
        changed = self.root / "mixture-changed.yaml"
        changed.write_text(self.inputs.mixture.read_text(encoding="utf8").replace("seed: 7\n", "seed: 8\n", 1),
                           encoding="utf8")
        attempt = plan(self.inputs, self.root / "changed-resumed", store, "--resume-committed")
        attempt["argv"][attempt["argv"].index(str(self.inputs.mixture))] = str(changed)
        child, log_path = run_attempt(attempt)
        self.assertEqual(child.returncode, 78, log_path.read_text()[-3000:])  # held, not crashed: a person must look
        self.assertIn("the saved run's config differs from this loader's: seed: 7 -> 8", log_path.read_text())
        self.assertEqual(committed_steps(store), [0, 2, STOP])
        self.assertFalse((self.root / "changed-resumed" / "summary.json").exists())

    def test_the_manifest_records_every_main_run_input(self):
        m, inputs = self.manifest(self.straight), self.inputs
        self.assertEqual(m["artifacts"]["vocab_size"], inputs.vocab)
        self.assertEqual(m["artifacts"]["tokenizer_sha256"], sha256(inputs.tokenizer))
        self.assertEqual(m["artifacts"]["table_file_sha256"], sha256(inputs.table / "byte_table.sha256"))
        self.assertEqual(m["artifacts"]["duplicate_rows_sha256"], sha256(inputs.duplicate_rows))
        source = m["batch_source"]
        self.assertEqual(source["leak_check"]["sha256"], sha256(inputs.leak))
        self.assertEqual(source["leak_check"]["pairs"], 0)
        self.assertEqual(source["leak_check"]["train_shard_list_sha256"], source["shard_manifest_sha256"])
        self.assertEqual(m["leak_check_sha256"], sha256(inputs.leak))
        self.assertEqual(m["kas_v2"]["prior"]["counts_file_sha256"], inputs.kas_prior["sha256"])
        self.assertEqual(m["kas_v2"]["prior"]["vocab_size"], inputs.vocab)
        self.assertEqual([s["shard_id"] for s in m["heldout_shards"]], ["heldout-validation-000000"])
        self.assertEqual(m["heldout_sha256"], sha256(inputs.heldout))
        self.assertEqual(m["heldout_sources_sha256"], sha256(inputs.sources))
        self.assertEqual(m["heldout_provenance"]["docs_checked"], 15)
        self.assertEqual(m["head_chunk"], 8)
        self.assertEqual(m["watchdog_s"], 600)
        self.assertEqual(m["config"]["intended"]["arm"], "router-balance-A4b-A7")


if __name__ == "__main__":
    # A child attempt: <attempt.json> <batch to be killed at, or 0 for no kill>.
    kill_at = int(sys.argv[2])
    train(json.loads(Path(sys.argv[1]).read_text()), kill_at_batch=kill_at or None)
