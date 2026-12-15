"""Team 8's per-step composition keys in the trainer's metrics rows (teams/08-monitoring/docs/composition_w5.md, section 2).

MixtureStream.composition_row() turns Team 6's loader.composition(n) for the batch just returned into indic_share,
lane_share_tokens, lane_share_bytes (Team 8's batch_composition) and data_tokens_seen (the loader's plan). The stand-in
loader here has MixtureLoader's composition interface (composition, tables, supply, passes, position, dp_world).
`RealLoaderTests` runs it on Team 6's real loader when G6_MIXTURE_CONFIG names a config.
"""

import inspect
import itertools
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from test_mixture_source import BOS, PAD, StandInLoader, leak_summary
from test_week2_model import TEAM, fixture
import train_week2
from week2 import mixture_source

PACKS = {"en-web": "english", "ind-hi-fw2": "indic", "ind-hi-sangraha-s": "indic", "cadj-commits": "code-adjacent"}
SUPPLY = {p: 10_000 for p in PACKS}


def tokens_of(n):
    """Tokens per pack of batch n: 1,000 real tokens, of which 8% native Indic and 2% translated."""
    return {"en-web": 800 - n, "ind-hi-fw2": 80, "ind-hi-sangraha-s": 20, "cadj-commits": 100 + n}


class CompositionLoader(StandInLoader):
    """StandInLoader plus MixtureLoader's composition interface; records each composition() call."""

    dp_world = 1
    tables = {p: SimpleNamespace(lane=lane, shards=[]) for p, lane in PACKS.items()}
    supply = SUPPLY

    def __init__(self, rows, seq_len):
        super().__init__(rows, seq_len)
        self.calls = []
        self.hashes = []   # the hashes= argument of each composition() call

    def composition(self, n, sha=None, batch=None, rows_sha=None, by_bytes=None, hashes=True):
        self.calls.append((n, batch))
        self.hashes.append(hashes)
        by_pack = tokens_of(n)
        return {"batch": n, "tokens": sum(by_pack.values()), "by_pack": by_pack,
                "by_pack_bytes": {p: 3 * t if p.startswith("ind-") else t for p, t in by_pack.items()}}

    def passes(self, n):
        placed = {p: 0 for p in PACKS}
        for k in range(n):
            for p, t in tokens_of(k).items():
                placed[p] += t
        return {p: placed[p] / SUPPLY[p] for p in PACKS}


class CompositionRowTests(unittest.TestCase):
    def test_the_keys_of_the_batch_just_returned(self):
        loader = CompositionLoader(2, 8)
        stream = mixture_source.MixtureStream(loader, 2, 8)
        self.assertEqual(stream.composition_row(), {})          # no batch yet
        stream.next("cpu")
        row = stream.composition_row()
        n, batch = loader.calls[-1]
        self.assertEqual(n, 0)
        self.assertIs(batch, stream._last[1])                   # the rows the loader returned, not a rebuilt batch
        self.assertAlmostEqual(row["indic_share"], 0.08)        # native only: the translated pack is not counted
        self.assertEqual(set(row["lane_share_tokens"]), {"english", "indic", "indic_translated", "code"})
        self.assertAlmostEqual(row["lane_share_tokens"]["indic_translated"], 0.02)
        self.assertAlmostEqual(row["lane_share_tokens"]["code"], 0.10)   # code-adjacent is Team 8's code lane
        self.assertAlmostEqual(sum(row["lane_share_tokens"].values()), 1.0)
        self.assertAlmostEqual(row["lane_share_bytes"]["indic"], 240 / 1200)
        self.assertEqual(row["data_tokens_seen"], 1000.0)
        self.assertNotIn("_batch_counts", row)

    def test_the_keys_ask_the_loader_for_no_hashes(self):
        # Team 1's task 8 (#2039): the keys read only by_pack and by_pack_bytes, so the per-step call asks Team 6's
        # loader for no rows_sha256 / batch_sha256 and the batch is not hashed for them, with the composition log off too.
        loader = CompositionLoader(2, 8)
        stream = mixture_source.MixtureStream(loader, 2, 8)
        for _ in range(2):
            stream.next("cpu")
            stream.composition_row()
        self.assertEqual(loader.hashes, [False, False])

    def test_teams_6_loader_takes_the_hashes_argument(self):
        # The stand-in's composition() matches MixtureLoader's: hashes is a parameter there, on by default (#2039), so
        # composition_row's call does not fail on the real loader.
        if str(mixture_source.TEAM6) not in sys.path:
            sys.path.insert(0, str(mixture_source.TEAM6))
        from dataio.mixture import MixtureLoader
        parameter = inspect.signature(MixtureLoader.composition).parameters.get("hashes")
        self.assertIsNotNone(parameter)
        self.assertIs(parameter.default, True)

    def test_data_tokens_seen_grows_by_each_batch(self):
        stream = mixture_source.MixtureStream(CompositionLoader(2, 8), 2, 8)
        seen = []
        for _ in range(3):
            stream.next("cpu")
            seen.append(stream.composition_row()["data_tokens_seen"])
        self.assertEqual(seen, [1000.0, 2000.0, 3000.0])

    def test_a_skipped_batch_number_is_the_one_described(self):
        loader = CompositionLoader(2, 8)
        stream = mixture_source.MixtureStream(loader, 2, 8)
        stream.add_skip(2)
        stream.next("cpu")
        row = stream.composition_row()
        self.assertEqual(loader.calls[-1][0], 2)
        self.assertEqual(row["data_tokens_seen"], 3000.0)       # batches 0 and 1 were skipped, the data moved past them

    def test_no_keys_without_a_composition_or_with_several_ranks(self):
        plain = mixture_source.MixtureStream(StandInLoader(2, 8), 2, 8)
        plain.next("cpu")
        self.assertEqual(plain.composition_row(), {})
        ranked = CompositionLoader(2, 8)
        ranked.dp_world = 2
        stream = mixture_source.MixtureStream(ranked, 2, 8)
        stream.next("cpu")
        self.assertEqual(stream.composition_row(), {})
        self.assertEqual(ranked.calls, [])

    def test_a_missing_team8_file_stops_the_run_at_the_start(self):
        missing = Path(__file__).resolve().parent / "no-such-dir" / "composition.py"
        with patch.object(mixture_source, "TEAM8_COMPOSITION", missing), patch.object(mixture_source, "_TEAM8", None):
            with self.assertRaises(FileNotFoundError):
                mixture_source.MixtureStream(CompositionLoader(2, 8), 2, 8)
            mixture_source.MixtureStream(StandInLoader(2, 8), 2, 8)   # a loader without composition does not need it


class TrainerTests(unittest.TestCase):
    """The trainer writes the keys into every training row, they do not change the training, and a resumed run
    continues the data position."""

    def run_trainer(self, root, name, loader_cls, *args):
        cfg, byte_rows, _ = fixture()
        cfg["model"].update(ke_max_pos=byte_rows.shape[1], mtp_weight=0.0)
        cfg["run"]["pack"] = True
        artifacts = SimpleNamespace(
            bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16), pos_dim=byte_rows.shape[1],
            bos_id=BOS, pad_id=PAD, encode=lambda text: [ord(c) - ord("a") + 2 for c in text],
            identity=lambda: {}, normalize_input=False,
        )
        val = root / "val.jsonl"
        val.write_text('{"text":"bbbb"}\n', encoding="utf8")
        leak = root / "leak_summary.json"
        leak.write_text(json.dumps(leak_summary(heldout=val.read_bytes())), encoding="utf8")
        out = root / name
        argv = ["train_week2.py", "--config", "fixture.yaml", "--tokenizer", "fixture.json", "--byte-table", "fixture.npz",
                "--mixture-config", "mixture.yaml", "--heldout-data", str(val), "--eval-batch-tokens", "64",
                "--leak-check", str(leak), "--smoke", "--smoke-steps", "6", "--smoke-batch-size", "2", "--out", str(out), *args]
        clock = itertools.count(0, 300)
        with (
            patch.object(sys, "argv", argv),
            patch.object(train_week2, "checkpoint_clock", side_effect=lambda: next(clock)),
            patch.object(train_week2, "load_runtime", return_value=cfg),
            patch.object(train_week2, "Artifacts", return_value=artifacts),
            patch.object(mixture_source, "load_loader", side_effect=lambda path, **kw: loader_cls(2, 8)),
            patch.object(sys, "path", [str(TEAM.parent / "07-infrastructure"), *sys.path]),
            patch.dict(os.environ, {"INTERVAL_S": "600", "V5_RUNS_DIR": str(root / "exit-notes")}),
        ):
            train_week2.main()
        return out

    @staticmethod
    def train_rows(out):
        rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines() if line.strip()]
        return [r for r in rows if "loss_ntp" in r and r.get("step", 0) > 0]

    def test_rows_have_the_keys_and_losses_are_unchanged(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with_keys = self.run_trainer(root, "with", CompositionLoader)
            without = self.run_trainer(root, "without", StandInLoader)
            self.assertEqual((with_keys / "losses.txt").read_bytes(), (without / "losses.txt").read_bytes())
            rows = self.train_rows(with_keys)
            self.assertEqual([r["step"] for r in rows], list(range(1, 7)))
            for r in rows:
                self.assertAlmostEqual(r["indic_share"], 0.08)
                self.assertAlmostEqual(sum(r["lane_share_tokens"].values()), 1.0)
            self.assertEqual([r["data_tokens_seen"] for r in rows], [1000.0 * s for s in range(1, 7)])
            self.assertTrue(all("indic_share" not in r for r in self.train_rows(without)))

    def test_a_resumed_run_continues_the_data_position(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            committed = ["--checkpoint-store", str(root / "store"), "--run-id", "mix"]
            straight = self.run_trainer(root, "straight", CompositionLoader)
            self.run_trainer(root, "first", CompositionLoader, *committed, "--stop-after", "3")
            resumed = self.run_trainer(root, "resumed", CompositionLoader, *committed, "--resume-committed")
            want = {r["step"]: r["data_tokens_seen"] for r in self.train_rows(straight)}
            rows = self.train_rows(resumed)                      # the restored rows of the first attempt, then the new ones
            new = [r for r in rows if r["attempt_id"] == rows[-1]["attempt_id"]]
            self.assertEqual([r["step"] for r in new], [4, 5, 6])
            self.assertEqual([r["data_tokens_seen"] for r in new], [want[s] for s in (4, 5, 6)])


@unittest.skipUnless(os.environ.get("G6_MIXTURE_CONFIG"), "set G6_MIXTURE_CONFIG to run on Team 6's real loader")
class RealLoaderTests(unittest.TestCase):
    def test_keys_agree_with_the_loaders_composition(self):
        path = os.environ["G6_MIXTURE_CONFIG"]
        loader = mixture_source.load_loader(path)
        rows, seq_len = (int(v) for v in mixture_source.load_loader(path).next().shape[::2])
        stream = mixture_source.MixtureStream(loader, rows, seq_len)
        for n in range(3):
            stream.next("cpu")
            row = stream.composition_row()
            line = loader.composition(n)
            self.assertAlmostEqual(sum(row["lane_share_tokens"].values()), 1.0)
            native = sum(t for p, t in line["by_pack"].items()
                         if loader.tables[p].lane == "indic" and not p.endswith("-sangraha-s"))
            self.assertAlmostEqual(row["indic_share"], native / line["tokens"])
            self.assertEqual(row["data_tokens_seen"], float(round(sum(loader.passes(n + 1)[p] * loader.supply[p] for p in loader.packs))))


if __name__ == "__main__":
    unittest.main()
