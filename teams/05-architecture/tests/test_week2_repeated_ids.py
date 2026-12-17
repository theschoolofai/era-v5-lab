"""#2055: an id whose bytes repeat a lower id's counts as that first id (TSAI's ruling, 17 Dec).

The final dictionary has 85,488 such ids (duplicate_rows.tsv), and its encoder writes them (Team 1's audit). The ruling:
each maps to its first id, so a repeated row is never a target and its logit is not computed. Here:

- the mapping is the one duplicate_rows.tsv lists, and there is none for p1536's tables;
- the head with repeated rows gives the loss and the gradients of a head built on the table without them;
- the loader's rows reach the model mapped, and the prior counts a repeat as its first id;
- evaluate() maps the held-out ids itself, so every caller of it gives the score of the first ids;
- a target still written as a repeated id gives an infinite loss, so it stops a run instead of training it wrongly.

    python -m pytest teams/05-architecture/tests/test_week2_repeated_ids.py -q
"""
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_week2  # noqa: E402
from train_week2 import scored_ntp_and_z, scored_ntp_loss  # noqa: E402
from week2 import mixture_source, tst  # noqa: E402
from week2.artifacts import Artifacts, sha256  # noqa: E402
from week2.evaluation import evaluate, token_nll  # noqa: E402
from week2.heldout_shards import HeldoutShardWindows  # noqa: E402
from week2.kas_v2 import KASCodec, KASHead, checkpoint_probe  # noqa: E402
from week2.model import LanguageModel  # noqa: E402
from week2.repeated_ids import first_ids, read_first_ids, to_first_ids  # noqa: E402
from test_mixture_source import PAD, StandInLoader, leak_summary  # noqa: E402
from test_week2_artifacts_plain_table import PIECES, REPEATS, ROWS, write_duplicate_rows, write_plain_table  # noqa: E402
from test_week2_heldout_shards import DICTIONARY, EOS, PINS, PinnedLoader, write_shard  # noqa: E402
from test_week2_model import fixture  # noqa: E402
from tokenizers import Tokenizer, models  # noqa: E402

VOCAB = 31
# later id -> the id it copies; 25 copies 20, which is itself a repeat, so its first id is 3.
COPIES = {20: 3, 21: 4, 22: 5, 24: 10, 25: 20, 30: 2}
FIRST = {20: 3, 21: 4, 22: 5, 24: 10, 25: 3, 30: 2}
COUNTS = [7 + 3 * i for i in range(VOCAB)]


def table():
    """31 rows of 32 byte positions, distinct but for COPIES."""
    rows = np.zeros((VOCAB, 32), dtype=np.uint8)
    lengths = np.array([1 + i % 4 for i in range(VOCAB)], dtype=np.int16)
    for i in range(VOCAB):
        rows[i, :lengths[i]] = [97 + i, 200 - i, 33 + i, 64 + i][:lengths[i]]
    for later, first in COPIES.items():
        rows[later], lengths[later] = rows[first], lengths[first]
    return rows, lengths


def write_counts(path, total):
    n = len(total)
    path.write_text(json.dumps({
        "tokenizer_sha256": "a" * 64, "vocab_size": n, "total": total, "special_ids": [0, 1], "eos_id": 0,
        "summary": {"tokens": sum(total), "ids_seen": n, "ids_zero": 0, "special_ids_seen": 2, "docs": 1},
        "sources": {"fixture": {"sha256": "b" * 64, "bytes": n, "tokens": sum(total), "docs": 1}}}), encoding="utf8")
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "tokenizer_sha256": "a" * 64, "add_eos_per_document": False}


def config(root, total=COUNTS, **model):
    cfg, _, _ = fixture()
    cfg["model"].update(head_mode="kas_v2", ke_max_pos=32, kas_prior=write_counts(Path(root) / "counts.json", total),
                        **model)
    return cfg


def mapped(ids):
    return torch.tensor([FIRST.get(int(i), int(i)) for i in ids.reshape(-1)]).reshape(ids.shape)


class FirstIdsTests(unittest.TestCase):
    def test_each_repeat_maps_to_the_first_id_with_its_bytes(self):
        got = first_ids(*table())
        self.assertEqual(got.dtype, np.int64)
        self.assertEqual({i: int(f) for i, f in enumerate(got) if f != i}, FIRST)
        self.assertTrue(np.array_equal(got[got], got))            # a first id is its own first id

    def test_the_length_counts_and_bytes_past_it_do_not(self):
        rows = np.array([[65, 0], [65, 0], [65, 9]], dtype=np.uint8)
        self.assertEqual(first_ids(rows, [1, 2, 1]).tolist(), [0, 1, 0])   # "A", "A\0", and "A" with a stray byte

    def test_the_real_p1536_tables_have_no_repeat(self):
        """So this rule changes nothing on p1536: no mask, no mapping, and dry run 2's checkpoints score as before."""
        for name in ("raw_table_P32.npz", "raw_table_P64.npz"):
            with np.load(TEAM.parent / "04-ke2/results/tables/p1536-s0" / name, allow_pickle=False) as z:
                self.assertIsNone(first_ids(z["bytes"], z["lengths"]), name)

    def test_artifacts_carry_the_mapping_duplicate_rows_tsv_lists(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            write_plain_table(root / "table", list(ROWS))
            write_duplicate_rows(root / "duplicate_rows.tsv", REPEATS)
            tokenizer = Tokenizer(models.WordLevel(dict(PIECES), unk_token="c"))
            tokenizer.add_special_tokens(["<|begin_of_text|>", "<|pad|>"])
            tokenizer.save(str(root / "tokenizer.json"))
            artifacts = Artifacts(root / "tokenizer.json", root / "table", sha256(root / "tokenizer.json"), len(ROWS),
                                  duplicate_rows=root / "duplicate_rows.tsv", pos_dim=32)
            from_file = read_first_ids(root / "duplicate_rows.tsv", len(ROWS))
        self.assertEqual([(i, int(f)) for i, f in enumerate(artifacts.first_ids) if i != f], REPEATS)
        self.assertTrue(np.array_equal(from_file, artifacts.first_ids))   # the file alone gives the same array

    def test_a_file_whose_pairs_do_not_fit_together_is_refused(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "duplicate_rows.tsv"
            write_duplicate_rows(path, [])
            self.assertIsNone(read_first_ids(path, 10))
            for pairs in ([(5, 5)], [(5, 6)], [(10, 0)], [(5, 0), (5, 1)], [(5, 0), (6, 5)]):
                write_duplicate_rows(path, pairs)
                with self.assertRaisesRegex(ValueError, "first id", msg=pairs):
                    read_first_ids(path, 10)

    def test_the_mapping_gives_back_the_type_it_got(self):
        first = first_ids(*table())
        raw, want = [20, 4, -100, 25, 30], [3, 4, -100, 3, 2]
        self.assertEqual(to_first_ids(raw, first), want)
        self.assertEqual(to_first_ids([], first), [])
        for dtype in (np.int64, np.int32):
            got = to_first_ids(np.array(raw, dtype=dtype), first)
            self.assertEqual((got.tolist(), got.dtype), (want, np.dtype(dtype)))
        got = to_first_ids(np.array([20, 4], dtype=np.uint32), first)     # a shard's ids
        self.assertEqual((got.tolist(), got.dtype), ([3, 4], np.dtype(np.uint32)))
        for dtype in (torch.int64, torch.int32):
            got = to_first_ids(torch.tensor([raw], dtype=dtype), first)
            self.assertEqual((got.tolist(), got.dtype), ([want], dtype))
        self.assertIs(to_first_ids(raw, None), raw)


class HeadTests(unittest.TestCase):
    """The head on the table with repeats against a head on the same table without them."""

    def setUp(self):
        torch.manual_seed(5)
        rows, lengths = table()
        self.kept = torch.tensor([i for i in range(VOCAB) if i not in FIRST])
        codec = KASCodec()
        self.head = KASHead(rows, lengths, 16, codec, tok_dropout=0.0).double()
        self.small = KASHead(rows[self.kept], lengths[self.kept], 16, codec, tok_dropout=0.0).double()
        with torch.no_grad():
            self.head.unigram.copy_(torch.randn(VOCAB))
            for name in ("W_out", "beta", "tok_c"):
                getattr(self.small, name).copy_(getattr(self.head, name))
            for name in ("unigram", "tok_u"):
                getattr(self.small, name).copy_(getattr(self.head, name)[self.kept])
        self.h = torch.randn(40, 16, dtype=torch.float64)
        self.targets = self.kept[torch.randint(0, len(self.kept), (40,))]

    def test_the_small_table_has_no_repeat(self):
        self.assertIsNone(self.small.first_ids)
        self.assertIs(self.small.class_bias(), self.small.unigram)

    def test_a_repeated_id_gets_no_logit_and_the_others_keep_theirs(self):
        logits = self.head(self.h)
        self.assertEqual(logits.shape, (40, VOCAB))
        self.assertTrue(torch.isneginf(logits[:, list(FIRST)]).all())
        torch.testing.assert_close(logits[:, self.kept], self.small(self.h), rtol=0, atol=1e-12)
        self.assertTrue((logits.softmax(-1)[:, list(FIRST)] == 0).all())

    def test_loss_and_gradients_are_those_of_the_table_without_the_repeats(self):
        at = {int(i): n for n, i in enumerate(self.kept)}
        loss = token_nll(self.head(self.h), self.targets).sum()
        small = token_nll(self.small(self.h), torch.tensor([at[int(t)] for t in self.targets])).sum()
        torch.testing.assert_close(loss, small, rtol=1e-6, atol=1e-6)      # token_nll scores in fp32
        loss.backward()
        small.backward()
        for name in ("W_out", "beta", "tok_c"):
            torch.testing.assert_close(getattr(self.head, name).grad, getattr(self.small, name).grad,
                                       rtol=1e-5, atol=1e-6, msg=name)
        for name in ("unigram", "tok_u"):
            grad = getattr(self.head, name).grad
            torch.testing.assert_close(grad[self.kept], getattr(self.small, name).grad, rtol=1e-5, atol=1e-6, msg=name)
            self.assertTrue((grad[list(FIRST)] == 0).all(), name)          # exactly 0, not NaN

    def test_a_target_left_as_a_repeated_id_gives_an_infinite_loss(self):
        self.assertEqual(token_nll(self.head(self.h[:1]), torch.tensor([20])).item(), math.inf)

    def test_the_checkpoint_holds_the_same_tensors(self):
        self.assertEqual({k: tuple(v.shape) for k, v in self.head.state_dict().items()},
                         {"W_out": (16, 2048), "beta": (33,), "unigram": (VOCAB,), "tok_u": (VOCAB, 64), "tok_c": (64, 16)})


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.model = LanguageModel(config(self.root)["model"], *table())
        g = torch.Generator().manual_seed(11)
        self.x = torch.randint(0, VOCAB, (4, 8), generator=g)
        self.y = torch.randint(0, VOCAB, (4, 8), generator=g)
        self.assertTrue(set(FIRST) & set(self.y.reshape(-1).tolist()))      # the raw targets do hold repeated ids
        self.y[0, :2] = -100

    def test_every_training_loss_is_finite_on_mapped_ids_with_finite_gradients(self):
        x, y = (to_first_ids(ids, first_ids(*table())) for ids in (self.x, self.y))
        losses = {
            "one piece": lambda: scored_ntp_loss(self.model, x, y),
            "chunks": lambda: scored_ntp_loss(self.model, x, y, chunk=3),
            "z-loss": lambda: sum(scored_ntp_and_z(self.model, x, y)),
            "z-loss in chunks": lambda: sum(scored_ntp_and_z(self.model, x, y, chunk=3)),
            "bags (TST)": lambda: tst.tst_loss(self.model, x, y, 2),
        }
        for name, loss in losses.items():
            self.model.train().zero_grad(set_to_none=True)
            value = loss()
            value.backward()
            self.assertTrue(torch.isfinite(value), name)
            for p_name, p in self.model.named_parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all(), (name, p_name))

    def test_the_prior_counts_a_repeat_as_its_first_id(self):
        merged = list(COUNTS)
        for later, first in FIRST.items():
            merged[first] += merged[later]
            merged[later] = 0
        values = [math.log(n + 1) - math.log(sum(merged) + VOCAB) for n in merged]
        centered = torch.tensor([v - math.fsum(values) / VOCAB for v in values], dtype=torch.float32)
        torch.testing.assert_close(self.model.head.unigram.detach(), centered, rtol=0, atol=1e-6)
        prior = self.model.prior_identity
        self.assertEqual(prior["tokens"], sum(COUNTS))                      # tokens move, none is lost
        self.assertEqual(prior["tokens_moved_to_first_ids"], sum(COUNTS[i] for i in FIRST))

    def test_without_a_repeat_the_prior_and_its_identity_are_as_before(self):
        rows, lengths = table()
        for later in COPIES:
            rows[later, :4], lengths[later] = [later, 1, 2, 3], 4
        self.assertNotIn("tokens_moved_to_first_ids", LanguageModel(config(self.root)["model"], rows, lengths).prior_identity)

    def test_the_checkpoint_probe_is_finite(self):
        ids = torch.randint(0, VOCAB, (2, 32), generator=torch.Generator().manual_seed(1234))
        self.assertTrue(set(FIRST) & set(ids[:, 1:].reshape(-1).tolist()))  # its random targets do hold repeated ids
        self.assertTrue(math.isfinite(checkpoint_probe(self.model)))


class RowsTests(unittest.TestCase):
    """The loader's rows, as they reach the model."""

    def test_the_loaders_inputs_and_targets_arrive_mapped(self):
        stream = mixture_source.MixtureStream(StandInLoader(2, 8), 2, 8, first_ids=first_ids(*table()))
        seen = set()
        for n in range(40):
            raw = StandInLoader(2, 8).global_batch(n)
            x, y, lengths, doc_ids, pos_ids = stream.next("cpu")
            seen |= set(raw[:, 1].reshape(-1).tolist())
            self.assertTrue(torch.equal(x, mapped(raw[:, 0])))
            self.assertTrue(torch.equal(y, mapped(raw[:, 1])))              # -100 stays -100
            for got, i in ((lengths, 2), (doc_ids, 3), (pos_ids, 4)):
                self.assertTrue(torch.equal(got.long(), raw[:, i]))
        self.assertTrue(set(FIRST) <= seen and -100 in seen)

    def test_rows_the_loader_already_mapped_do_not_change(self):
        ids = mapped(StandInLoader(2, 8).global_batch(0)[:, 1])
        self.assertTrue(torch.equal(to_first_ids(ids, first_ids(*table())), ids))


class MappedLoader(PinnedLoader):
    """A loader that already writes first ids, as Team 6's will."""

    def global_batch(self, n):
        batch = super().global_batch(n)
        for i in (0, 1):
            batch[:, i] = mapped(batch[:, i])
        return batch


class TrainerTests(unittest.TestCase):
    """train_week2.py on a table with repeats, with only the config, Artifacts and the loader replaced."""

    def run_trainer(self, loader=PinnedLoader, with_mapping=True):
        rows, lengths = table()
        docs = [("doc-0", "bbbb", [20, 4, 25]), ("doc-1", "cc", [6, 30])]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = config(root, mtp_weight=0.0)
            cfg["run"]["pack"] = True
            artifacts = SimpleNamespace(bytes=rows, lengths=lengths, pos_dim=32, bos_id=0, pad_id=PAD,
                                        identity=lambda: {}, normalize_input=False)
            if with_mapping:
                artifacts.first_ids = first_ids(rows, lengths)
            val = root / "heldout.jsonl"
            val.write_text("".join(json.dumps({"id": d, "text": t}) + "\n" for d, t, _ in docs), encoding="utf8")
            shards = write_shard(root / "shards", [(d, ids) for d, _, ids in docs],
                                 n_bytes=[int(sum(lengths[i] for i in ids)) for _, _, ids in docs])
            leak = root / "leak_summary.json"
            leak.write_text(json.dumps(leak_summary(heldout=val.read_bytes(), dictionary=DICTIONARY)), encoding="utf8")
            argv = ["train_week2.py", "--config", "fixture.yaml", "--tokenizer", "fixture.json", "--byte-table",
                    "fixture.npz", "--heldout-data", str(val), "--heldout-shards", str(shards), "--eval-batch-tokens",
                    "64", "--smoke", "--smoke-steps", "3", "--smoke-batch-size", "2", "--no-checkpoint", "--out",
                    str(root / "out"), "--mixture-config", "mixture.yaml", "--leak-check", str(leak)]
            with (
                patch.object(sys, "argv", argv),
                patch.object(train_week2, "load_runtime", return_value=copy.deepcopy(cfg)),
                patch.object(train_week2, "Artifacts", return_value=artifacts),
                patch.object(mixture_source, "load_loader", side_effect=lambda path, **kw: loader(2, 8)),
                patch("sys.stderr", new_callable=io.StringIO) as err,
            ):
                try:
                    train_week2.main()
                    stopped = None
                except BaseException as e:
                    stopped = e
            log = root / "out" / "metrics.jsonl"
            return stopped, err.getvalue(), [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []

    @staticmethod
    def losses(rows):
        return [(r.get("step"), r.get("train/ce_loss"), r.get("val/bpb")) for r in rows]

    def test_a_run_trains_and_scores_and_equals_the_run_on_mapped_rows(self):
        stopped, err, raw = self.run_trainer()
        self.assertIsNone(stopped, err)
        stopped, err, premapped = self.run_trainer(loader=MappedLoader)
        self.assertIsNone(stopped, err)
        for i, name in ((1, "train/ce_loss"), (2, "val/bpb")):
            self.assertTrue(any(v[i] is not None for v in self.losses(raw)), name)
        self.assertTrue(all(math.isfinite(n) for v in self.losses(raw) for n in v[1:] if n is not None))
        self.assertEqual(self.losses(raw), self.losses(premapped))

    def test_unmapped_rows_stop_the_run(self):
        stopped, err, _ = self.run_trainer(with_mapping=False)
        self.assertIsNotNone(stopped)
        self.assertRegex(f"{stopped} {err}", "(?i)nonfinite")


class EvaluationTests(unittest.TestCase):
    """evaluate() on held-out shards as the encoder writes them, on both of its paths."""

    DOCS = [("doc-0", "bbbb", [20, 4, 25]), ("doc-1", "cc", [6, 30])]

    def setUp(self):
        torch.manual_seed(3)
        rows, lengths = table()
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.model = LanguageModel(config(root)["model"], rows, lengths)
        text = root / "heldout.jsonl"
        text.write_text("".join(json.dumps({"id": d, "text": t}) + "\n" for d, t, _ in self.DOCS), encoding="utf8")
        artifacts = SimpleNamespace(bos_id=0, pad_id=PAD, lengths=lengths)
        self.windows = {}
        for name, change in (("raw", list), ("mapped", lambda ids: [FIRST.get(i, i) for i in ids])):
            folder = write_shard(root / name, [(d, change(ids)) for d, _, ids in self.DOCS],
                                 n_bytes=[int(sum(lengths[i] for i in ids)) for _, _, ids in self.DOCS])
            self.windows[name] = HeldoutShardWindows(folder, text, artifacts, 8, start_id=EOS, **PINS)

    def score(self, name, **budget):
        """evaluate()'s result, and the inputs the model got."""
        inputs, hidden = [], self.model.hidden

        def record(x, *args, **kwargs):
            inputs.append(x.clone())
            return hidden(x, *args, **kwargs)

        with patch.object(self.model, "hidden", record):
            result = evaluate(self.model, self.windows[name], 2, torch.device("cpu"),
                              lambda: torch.autocast("cpu", enabled=False), **budget)
        return result, inputs

    def test_raw_ids_score_as_their_first_ids(self):
        self.assertEqual([w[:2] for w in self.windows["raw"].windows],
                         [([EOS, 20, 4], [20, 4, 25]), ([EOS, 6], [6, 30])])
        with torch.no_grad():
            self.model.eval()
            nats = sum(token_nll(self.model(torch.tensor([x]), torch.ones(1, len(x), dtype=torch.bool)),
                                 torch.tensor([y])).double().sum().item()
                       for x, y in (([EOS, 3, 4], [3, 4, 3]), ([EOS, 6], [6, 2])))
        for budget in ({}, {"max_batch_tokens": 64, "head_chunk": 2}):
            with self.subTest(budget):
                raw, inputs = self.score("raw", **budget)
                premapped, same_inputs = self.score("mapped", **budget)
                self.assertTrue(math.isfinite(raw["val/bpb"]))
                self.assertEqual(raw, premapped)
                self.assertAlmostEqual(raw["val/nll_nats"], nats, places=4)
                self.assertEqual(len(inputs), len(same_inputs))
                for x, y in zip(inputs, same_inputs):
                    self.assertTrue(torch.equal(x, y))          # the inputs too: the n-gram memory reads raw ids


if __name__ == "__main__":
    unittest.main()
