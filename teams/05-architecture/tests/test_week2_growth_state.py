"""Role-aware state transfer and atomic same-stage recovery mechanics."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
from week2.growth_checkpoint import _capture_rng, load_stage_checkpoint, save_stage_checkpoint
from week2.growth_optimizer import audit_optimizer, optimizer_members, tree_sha256
from week2.growth_reference import tensor_sha256
from growth_recovery_fixture import identity_for, model_for, optimizer_for, prepare, progress, stream_for, update


class StateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)
        self.model, self.optimizer, self.stream, self.progress, self.lineage = prepare("dense")
        self.identity = identity_for("dense", self.model, self.lineage)
        for _ in range(2):
            update(self.model, self.optimizer, self.stream, self.progress, "dense")
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.directory = Path(self.folder.name)

    def fresh(self):
        model = model_for("dense")
        return model, optimizer_for(model), stream_for()

    def save(self, **kwargs):
        return save_stage_checkpoint(self.directory, self.model, self.optimizer, self.stream,
                                     self.identity, self.progress, **kwargs)

    def test_scalar_tensor_and_structured_hashes(self):
        self.assertEqual(tensor_sha256(torch.tensor(1.0)), tensor_sha256(torch.tensor(1.0)))
        self.assertNotEqual(tree_sha256([1, 2]), tree_sha256((1, 2)))
        self.assertNotEqual(tree_sha256({1: 2}), tree_sha256({"1": 2}))

    def test_native_legacy_membership_cannot_sneak_in(self):
        bad = optimizer_for(self.model)
        embedding = self.model.embedding.projection.weight
        bad.named[0][1].param_groups[0]["params"] = [p for p in bad.named[0][1].param_groups[0]["params"] if p is not embedding]
        bad.named[1][1].param_groups[0]["params"].append(embedding)
        with self.assertRaisesRegex(ValueError, "must use muon"):
            audit_optimizer(self.model, bad)

    def test_checkpoint_restores_everything_and_exact_next_update(self):
        saved = self.save()
        self.assertGreater(saved["optimizer_audit"]["nonzero_muon_buffers"], 0)
        original_rng = tree_sha256(_capture_rng())
        update(self.model, self.optimizer, self.stream, self.progress, "dense")
        expected = tree_sha256((self.model.state_dict(), self.optimizer.state_dict(), self.stream.state_dict(), self.progress, _capture_rng()))
        model, optimizer, stream = self.fresh()
        restored = load_stage_checkpoint(self.directory, model, optimizer, stream, self.identity)
        self.assertEqual(original_rng, tree_sha256(_capture_rng()))
        update(model, optimizer, stream, restored["progress"], "dense")
        actual = tree_sha256((model.state_dict(), optimizer.state_dict(), stream.state_dict(), restored["progress"], _capture_rng()))
        self.assertEqual(expected, actual)

    def test_identical_retry_reuses_payload(self):
        self.save()
        self.assertTrue(self.save()["payload_reused"])

    def test_uncommitted_payload_replays_and_is_reused(self):
        self.save()
        update(self.model, self.optimizer, self.stream, self.progress, "dense")
        def interrupt(point):
            if point == "after_payload":
                raise RuntimeError("interrupted before manifest")
        with self.assertRaises(RuntimeError):
            self.save(publication_hook=interrupt)
        model, optimizer, stream = self.fresh()
        restored = load_stage_checkpoint(self.directory, model, optimizer, stream, self.identity)
        self.assertEqual(restored["progress"]["step"], 2)
        update(model, optimizer, stream, restored["progress"], "dense")
        retry = save_stage_checkpoint(self.directory, model, optimizer, stream, self.identity, restored["progress"])
        self.assertTrue(retry["payload_reused"])

    def test_interruption_after_manifest_keeps_new_checkpoint(self):
        self.save()
        update(self.model, self.optimizer, self.stream, self.progress, "dense")
        def interrupt(point):
            if point == "after_manifest":
                raise RuntimeError("interrupted after commit")
        with self.assertRaises(RuntimeError):
            self.save(publication_hook=interrupt)
        model, optimizer, stream = self.fresh()
        result = load_stage_checkpoint(self.directory, model, optimizer, stream, self.identity)
        self.assertEqual(result["progress"]["step"], 3)

    def test_wrong_identity_rejected_before_mutation(self):
        self.save()
        model, optimizer, stream = self.fresh()
        before = tree_sha256((model.state_dict(), optimizer.state_dict(), stream.state_dict()))
        identity = copy.deepcopy(self.identity)
        identity["lineage_sha256"] = "different source"
        with self.assertRaises(ValueError):
            load_stage_checkpoint(self.directory, model, optimizer, stream, identity)
        self.assertEqual(before, tree_sha256((model.state_dict(), optimizer.state_dict(), stream.state_dict())))

    def test_corrupt_payload_rejected(self):
        self.save()
        manifest = json.loads((self.directory / "checkpoint.json").read_text())
        (self.directory / manifest["payload"]).write_bytes(b"incomplete checkpoint")
        model, optimizer, stream = self.fresh()
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_stage_checkpoint(self.directory, model, optimizer, stream, self.identity)

    def test_pending_router_update_rejected(self):
        self.model.blocks[0].moe._balance_load = torch.ones(1)
        with self.assertRaisesRegex(ValueError, "router updates"):
            self.save()

    def test_bad_sampler_and_inconsistent_lr_rejected(self):
        self.stream.order[0] = self.stream.order[1]
        with self.assertRaisesRegex(ValueError, "Sampler"):
            self.save()
        self.stream = stream_for()
        self.optimizer.named[0][1].param_groups[0]["lr"] = 0.2
        with self.assertRaisesRegex(ValueError, "schedule progress"):
            self.save()

    def test_depth_copy_and_reset_intents_are_executed(self):
        model, optimizer, _, _, lineage = prepare("depth_interposed")
        receipt = lineage["optimizer_migration"]
        self.assertGreater(receipt["copied_parameters"], 0)
        self.assertGreater(receipt["reset_parameters"], 0)
        members, _ = optimizer_members(model, optimizer)
        for entry in receipt["entries"]:
            _, inner, parameter = members[entry["target_key"]]
            state = inner.state.get(parameter, {})
            self.assertEqual(tree_sha256(state), entry["state_sha256"])
            if entry["target_key"].startswith("blocks.1."):
                self.assertEqual(entry["action"], "reset")
                self.assertFalse(state)
        self.assertTrue(members["head.W_out"][1].state.get(members["head.W_out"][2]))

    def test_all_growth_kinds_transfer_without_changing_frozen_groups(self):
        for stage in ("upcycle", "depth_stack", "depth_interior", "expert_warm", "expert_no_warm", "combined"):
            with self.subTest(stage=stage):
                model, optimizer, _, state, lineage = prepare(stage)
                audit_optimizer(model, optimizer)
                self.assertEqual(state["step"], 0)
                self.assertEqual(state["scored_tokens"], 0)
                self.assertGreater(state["cumulative_scored_tokens"], 0)
                self.assertTrue(lineage["optimizer_migration"]["entries"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    unittest.main()
