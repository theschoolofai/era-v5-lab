"""How the KAS v2 model treats units it never saw (or rarely saw) in training: the three methods under test.

``plain``            Team 5's KAS v2 head unchanged. Every unit has its own learned row (``tok_u``) and a count prior.
``bytes_only_rare``  A new unit seen fewer than m times in the training text is scored from its bytes only: its
                     ``tok_u`` row is held at zero (no gradient reaches it), and its prior is the log probability of
                     its base spelling (sum of its pieces' log priors) instead of its own near-zero count (#924, 4).
``backoff``          A new unit seen fewer than m times is written as its base spelling when the text is tokenized,
                     so the model is never asked to predict it (#924, 4). The head itself is unchanged.

In every method the input side needs nothing: KAS builds every unit's input vector from its bytes, seen or not.

``install`` patches Team 5's harness in memory (no file of theirs changes): the trainer's ``Artifacts`` accepts the
unit list's vocabulary size, the model's vocabulary follows the table, and the KAS head and prior follow the method.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

HARNESS = Path(__file__).resolve().parents[3] / "05-architecture" / "harness"
SRC = Path(__file__).resolve().parents[1]
for _p in (HARNESS, SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from week2 import artifacts as artifacts_module  # noqa: E402
from week2 import kas_v2  # noqa: E402
from week2.kas_terms import correction_row_dropout  # noqa: E402
from week2.unigram import load_counts  # noqa: E402

from units.stage2 import Stage2Artifacts  # noqa: E402
from units.unitvocab import UnitVocab, holdout_mask, sha256_file  # noqa: E402

METHODS = ("plain", "bytes_only_rare", "backoff")
# Team 5's classes as shipped, captured once so repeated installs never stack subclasses.
_KAS_HEAD = kas_v2.KASHead
_ARTIFACTS = artifacts_module.Artifacts


class UnitSettings:
    """Everything a run needs to reproduce its unit handling, with hashes for the manifest."""

    def __init__(self, tokenizer, base_tokenizer, counts, method="plain", min_count=1, holdout_frac=0.0,
                 holdout_seed=0):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if type(min_count) is not int or min_count < 1:
            raise ValueError("min_count must be a positive integer")
        self.tokenizer, self.base_tokenizer, self.counts_path = Path(tokenizer), Path(base_tokenizer), Path(counts)
        self.method, self.min_count = method, min_count
        self.holdout_frac, self.holdout_seed = float(holdout_frac), int(holdout_seed)
        self.tokenizer_sha = sha256_file(self.tokenizer)
        self.counts_sha = sha256_file(self.counts_path)
        self.vocab = UnitVocab(self.tokenizer, self.base_tokenizer)
        self.counts = load_counts(
            self.counts_path,
            expected_sha256=self.counts_sha,
            expected_tokenizer_sha256=self.tokenizer_sha,
            expected_vocab_size=self.vocab.vocab_size,
        )
        c = np.asarray(self.counts.counts, dtype=np.int64)
        # Only new units can be rare: base ids keep their usual treatment in every method.
        self.rare = self.vocab.is_new & (c < min_count)
        self.unseen = self.vocab.is_new & (c == 0)
        self.holdout = holdout_mask(self.vocab.vocab_size, self.vocab.base_size, self.holdout_frac, self.holdout_seed)
        if (c[self.holdout] > 0).any():
            raise ValueError("A held-out unit has a training count: count with the same --holdout-frac/--holdout-seed")

    def identity(self):
        return {
            **self.vocab.identity(),
            "method": self.method,
            "min_count": self.min_count,
            "counts_sha256": self.counts_sha,
            "rare_units": int(self.rare.sum()),
            "unseen_units": int(self.unseen.sum()),
            "holdout_frac": self.holdout_frac,
            "holdout_seed": self.holdout_seed,
            "holdout_units": int(self.holdout.sum()),
        }


def prior_values(counts, method, rare, spelling):
    """Additive-one log prior (Team 5's policy), centred; rare units take their spelling's log prior if asked."""
    weights = np.asarray(counts, dtype=np.float64) + 1.0
    logp = np.log(weights) - math.log(math.fsum(weights))
    if method == "bytes_only_rare":
        for tid in np.flatnonzero(rare):
            logp[tid] = math.fsum(logp[i] for i in spelling[int(tid)])
    return logp - logp.mean()


def make_head_class(keep):
    """Team 5's KASHead with a fixed per-row multiplier on tok_u (1 = learned row, 0 = bytes only)."""

    class KASHeadUnits(_KAS_HEAD):
        def __init__(self, rows, lengths, width, codec, tok_dropout=0.05):
            super().__init__(rows, lengths, width, codec, tok_dropout=tok_dropout)
            if keep.shape != (self.out_features,):
                raise ValueError("Row mask size differs from the head's vocabulary")
            self.register_buffer("tok_keep", torch.as_tensor(keep, dtype=torch.float32)[:, None].clone())
            with torch.no_grad():
                self.tok_u.mul_(self.tok_keep)

        def forward(self, hidden):
            # Same computation as KASHead.forward (week2/kas_v2.py), with tok_u * tok_keep. A copy: the test
            # test_units.py::HeadParityTests requires identical logits and gradients to Team 5's head when keep is
            # all ones, so a change in Team 5's head fails that test instead of silently changing the unit arms.
            shape = hidden.shape[:-1]
            with torch.autocast(device_type=hidden.device.type, enabled=False):
                h = hidden.reshape(-1, self.in_features).to(self.W_out.dtype)
                position_scores = (h @ self.W_out).reshape(-1, 64, 32)
                byte_scores = torch.einsum("ncp,bc->npb", position_scores, self.codec.G.to(h.dtype))
                scores = torch.nn.functional.embedding_bag(
                    self.indices, byte_scores.flatten(1).t().contiguous(), self.offsets,
                    mode="sum", per_sample_weights=self.scales.to(h.dtype), include_last_offset=True,
                ).t()
                tok_u = self.tok_u * self.tok_keep.to(self.tok_u.dtype)
                correction = correction_row_dropout(tok_u, probability=self.tok_dropout, training=self.training)
                logits = scores * self.beta[self.lengths] + self.unigram + (h @ self.tok_c.t()) @ correction.t()
            return logits.reshape(*shape, self.out_features)

    return KASHeadUnits


def make_artifacts_class(settings, training=True):
    """Team 5's Artifacts for a unit list: vocabulary from the table, p1536's normalizer kept, optional backoff."""

    base = _ARTIFACTS
    # Units written as their base spelling: rare units under backoff (training and held-out text), and the
    # held-out units in the training text only.
    rewrite = settings.rare.copy() if settings.method == "backoff" else np.zeros_like(settings.rare)
    if training:
        rewrite |= settings.holdout
    rare_ids = set(np.flatnonzero(rewrite).tolist())
    spelling = settings.vocab.spelling
    if settings.vocab.stage2:

        def stage2_factory(tokenizer_path, table_path, expected_tokenizer_sha=None, expected_vocab=None):
            if Path(tokenizer_path).resolve() != settings.tokenizer.resolve():
                raise ValueError("The trainer's tokenizer is not the unit list named for this run")
            art = Stage2Artifacts(tokenizer_path, settings.base_tokenizer, table_path,
                                  expected_sha=settings.tokenizer_sha,
                                  rare_spelling={i: spelling[i] for i in rare_ids})
            plain_identity = art.identity
            art.identity = lambda: {**plain_identity(), "units": settings.identity()}
            return art

        return stage2_factory

    class UnitArtifacts(base):
        def __init__(self, tokenizer_path, table_path, expected_tokenizer_sha=None, expected_vocab=None):
            if Path(tokenizer_path).resolve() != settings.tokenizer.resolve():
                raise ValueError("The trainer's tokenizer is not the unit list named for this run")
            with np.load(table_path, allow_pickle=False) as z:
                vocab = int(z["lengths"].shape[0])
            super().__init__(tokenizer_path, table_path, expected_tokenizer_sha=settings.tokenizer_sha,
                             expected_vocab=vocab)
            self.normalize_input = self.tokenizer.normalizer is not None

        def encode(self, text):
            ids = super().encode(text)
            if not rare_ids:
                return ids
            out = []
            for i in ids:
                out.extend(spelling[i] if i in rare_ids else (i,))
            return out

        def identity(self):
            return {**super().identity(), "units": settings.identity()}

    return UnitArtifacts


def install(settings, train_module=None):
    """Patch the harness for this run. Returns the identity recorded in the run's artifacts.

    The patches are process-wide module globals of Team 5's harness: one process runs one arm (see run_units.py).
    """
    keep = np.ones(settings.vocab.vocab_size, dtype=np.float32)
    if settings.method == "bytes_only_rare":
        keep[settings.rare] = 0.0
    kas_v2.KASHead = make_head_class(keep)

    def initialize_prior(head, _settings):
        values = prior_values(settings.counts.counts, settings.method, settings.rare, settings.vocab.spelling)
        if head.unigram.shape != (len(values),):
            raise ValueError("Prior size differs from the head's vocabulary")
        with torch.no_grad():
            head.unigram.copy_(torch.as_tensor(values, dtype=torch.float32))
        return {**settings.counts.identity(), "policy": "additive_all_ids", "smoothing": 1.0,
                "centering": "subtract_vocabulary_mean", "units": settings.identity()}

    kas_v2.initialize_prior = initialize_prior
    unit_artifacts = make_artifacts_class(settings)
    artifacts_module.Artifacts = unit_artifacts
    if train_module is not None:
        train_module.Artifacts = unit_artifacts
        train_module.TOKENIZER_RELEASES["units"] = settings.tokenizer_sha
        original = train_module.load_runtime

        def load_runtime(arm, runtime=None):
            cfg = original(arm, runtime)
            cfg["model"]["vocab_size"] = settings.vocab.vocab_size
            return cfg

        train_module.load_runtime = load_runtime
    return settings.identity()
