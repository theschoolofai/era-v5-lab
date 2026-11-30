"""Looped arms (model.attn_res_block, model.layer_loop), TSAI's switches-off rule: with both keys absent, the patched
harness builds, trains and checkpoints exactly as the base commit does.

The reference is live, as in #1084: the base commit's harness is a fresh copy (the tree run_checks.sh archives from
git, or the tree named by LOOPED_BASE_TREE, or a git archive of BASE when this file runs inside a git checkout), and
looped_switches_off_model.py runs on it and on the patched tree, each in a fresh interpreter (a second in-process run
would reuse the first harness, because the check imports train_week2 by name). The two outputs must be identical, so the
check is bit for bit on any OS, CPU and PyTorch version. For four small models (dense head; dense head with MTP; KAS head;
dense head with packed rows, a local-attention layer and a sink) the output holds the state_dict signature, the
initial-weight, logits and per-gradient hashes and the loss as float hex; for four Muon trainer steps of the small test MoE
it holds the exact losses and the final-weight hash. Without a base tree (a zip download, no git history) the tests that
need it are skipped and say so; there are no stored hashes.

If a later change to main alters the default training path on purpose, these tests fail and BASE moves to the main commit
with that change. One switch turned on must change the result, so the check can see a change.
"""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import torch

TEAM = Path(__file__).resolve().parents[1]
REPO = TEAM.parents[1]
sys.path.insert(0, str(TEAM / "harness"))
sys.path.insert(0, str(TEAM / "lab5" / "router_balance"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import looped_switches_off_model as switches_off_model  # noqa: E402
import switches_off_check  # noqa: E402
import train_week2  # noqa: E402
from week2 import model as model_module  # noqa: E402
from week2.model import LanguageModel  # noqa: E402

HARNESS = TEAM / "harness"
SCRIPT = Path(switches_off_model.__file__).resolve()
# upstream main when the patch was made (data-b: Lab 5 task 3 + lead 6, #1041)
BASE = "1712677c401dbc0f0700a33c95fc368abb72626b"
BASE_TREE_ENV = "LOOPED_BASE_TREE"          # teams/05-architecture of an unpatched copy of BASE
# the harness reads the KAS fixture of teams/04-ke2 relative to the repository root, so the base tree is a mini repository
PATHS = ("teams/05-architecture/harness", "teams/05-architecture/configs", "teams/05-architecture/experiments/plan_v1.md",
         "teams/04-ke2/fixtures")
_cache = {}


def fresh(team):
    """looped_switches_off_model.py on team's harness and configs, in a new interpreter."""
    out = subprocess.run([sys.executable, "-B", str(SCRIPT), str(team / "harness"), str(team / "configs")],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out[out.rindex('{\n "dense"'):])


def base_tree():
    """BASE's harness and configs as a team folder, or None (no base tree and no git history)."""
    named = os.environ.get(BASE_TREE_ENV)
    if named:
        return Path(named) if (Path(named) / "harness").is_dir() else None
    try:
        tar = subprocess.run(["git", "-C", str(REPO), "archive", BASE, *PATHS], check=True, capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    temp = tempfile.mkdtemp(prefix="looped-base-")
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(temp, filter="data")
    return Path(temp) / "teams" / "05-architecture"


def base_record():
    if "base" not in _cache:
        tree = base_tree()
        _cache["base"] = None if tree is None else fresh(tree)
    if _cache["base"] is None:
        raise unittest.SkipTest(f"no base tree: set {BASE_TREE_ENV}, or run inside a git checkout that has {BASE[:8]}; "
                                "the switches-off check did not run")
    return _cache["base"]


class SwitchesOffTests(unittest.TestCase):
    def test_switches_off_match_main_bit_for_bit(self):
        """Four small models and four Muon trainer steps give the base commit's exact values, in a fresh interpreter each."""
        want = base_record()
        got = fresh(TEAM)
        for name in switches_off_model.MODELS:
            with self.subTest(model=name):
                self.assertEqual(got[name]["state_dict"], want[name]["state_dict"])        # names, shapes, dtypes
                self.assertEqual(got[name]["initial_weights_sha256"], want[name]["initial_weights_sha256"])
                self.assertEqual(got[name]["logits_sha256"], want[name]["logits_sha256"])
                self.assertEqual(got[name]["loss_hex"], want[name]["loss_hex"])
                self.assertEqual(got[name]["gradient_sha256"], want[name]["gradient_sha256"])
        self.assertEqual(got["trainer"]["steps"], want["trainer"]["steps"])
        self.assertEqual(got["trainer"]["losses_hex"], want["trainer"]["losses_hex"])
        self.assertEqual(got["trainer"]["weights_sha256"], want["trainer"]["weights_sha256"])

    def test_old_checkpoint_keys_load_strictly(self):
        """A state_dict with the base commit's keys, shapes and dtypes loads with strict=True into the switches-off model."""
        want = base_record()
        with tempfile.TemporaryDirectory() as temp:
            c, rows, lengths = switches_off_model.fixture_cfg(HARNESS, "dense", temp)
        model = LanguageModel(c["model"], rows, lengths)
        old = {k: torch.zeros(shape, dtype=getattr(torch, dtype.split(".")[1])) for k, shape, dtype in want["dense"]["state_dict"]}
        model.load_state_dict(old, strict=True)
        self.assertEqual(sorted(model.state_dict()), sorted(old))

    def test_off_path_runs_only_main_code(self):
        """With both keys absent, none of the looped code runs; the trainer's telemetry calls are no-ops."""
        def boom(*args, **kwargs):
            raise AssertionError("looped code ran with the switches off")

        with patch.object(model_module.Block, "forward_ar", boom), patch.object(model_module.Block, "forward_scaled", boom), \
                patch.object(model_module, "depth_mix", boom), patch.object(model_module.MessageGate, "forward", boom), \
                patch.object(model_module, "LoopStats", boom), patch.object(model_module, "unit_rms", boom):
            with tempfile.TemporaryDirectory() as temp:
                c, rows, lengths = switches_off_model.fixture_cfg(HARNESS, "dense", temp)
            model = LanguageModel(c["model"], rows, lengths)
            ids = torch.arange(16).reshape(2, 8) % 31
            targets = (ids + 1) % 31
            loss = train_week2.scored_ntp_loss(model, ids, targets)
            loss.backward()
            model.start_loop_stats()
            self.assertIsNone(model.finish_loop_stats())
            self.assertIsNone(model._stats)
            for block in model.blocks:
                self.assertIsNone(block.moe.expert_load_by_pass)
            got = switches_off_check.run(HARNESS)   # a smoke trainer step, with the telemetry calls in place
        self.assertEqual(got["losses_hex"], base_record()["trainer"]["losses_hex"])

    def test_a_switch_on_changes_the_result(self):
        """Against a switches-off run in the same process, so this holds wherever the test runs."""
        base = switches_off_model.model_record(HARNESS, "dense")
        original = switches_off_model.fixture_cfg

        def with_keys(keys):
            def fixture_cfg(harness, name, tmp, configs=None):
                c, rows, lengths = original(harness, name, tmp, configs)
                c["model"].update(keys)
                return c, rows, lengths
            return fixture_cfg

        # attn_res_block adds parameters: the signature changes.
        with patch.object(switches_off_model, "fixture_cfg", with_keys({"attn_res_block": 1})):
            ar = switches_off_model.model_record(HARNESS, "dense")
        self.assertNotEqual(ar["state_dict"], base["state_dict"])
        # a repeat loop adds no parameters but changes the values
        with patch.object(switches_off_model, "fixture_cfg",
                          with_keys({"layer_loop": {"kind": "repeat", "start": 1, "end": 2, "passes": 2}})):
            sm = switches_off_model.model_record(HARNESS, "dense")
        self.assertEqual(sm["state_dict"], base["state_dict"])
        self.assertNotEqual(sm["logits_sha256"], base["logits_sha256"])
        # and in the trainer: the final weights differ from the switches-off run
        off = switches_off_check.run(HARNESS)
        cfg_fn = switches_off_check.fixture_cfg
        for keys in ({"attn_res_block": 1}, {"layer_loop": {"kind": "repeat", "start": 1, "end": 2, "passes": 2}}):
            def with_switch(*args, keys=keys):
                cfg = cfg_fn(*args)
                cfg["model"].update(keys)
                return cfg

            with self.subTest(keys=keys), patch.object(switches_off_check, "fixture_cfg", with_switch):
                got = switches_off_check.run(HARNESS)
            self.assertNotEqual(got["weights_sha256"], off["weights_sha256"])
            self.assertNotEqual(got["losses_hex"], off["losses_hex"])


if __name__ == "__main__":
    unittest.main()
