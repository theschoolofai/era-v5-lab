"""Regression tests for Team 7's loader contract checker, not the production loader.

Each test first checks the valid synthetic factory, then injects one defect and
requires its specific diagnostic. Production loader coverage belongs to #991;
these negative controls ensure that checker success is not vacuous. The constant-ID
control exercises the checker strengthened in #1002.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

from dataio.synthetic_loader import SyntheticContractLoader, make_loader

CONTRACT_PATH = Path(__file__).resolve().parents[2] / "07-infrastructure" / "ckpt" / "loader_contract.py"


def _load_contract():
    spec = importlib.util.spec_from_file_location("g6_loader_contract", CONTRACT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


contract = _load_contract()

# The checker compares three batches after add_skip(2), requiring steps >= cut + 5.


def test_checker_rejects_per_rank_state():
    assert contract.check(make_loader, steps=8, cut=2, world=2) == []

    class PerRankState(SyntheticContractLoader):
        def state_dict(self):
            state = super().state_dict()
            state["offset"] += self.rank
            return state

    problems = contract.check(lambda rank, world: PerRankState(rank, world), steps=8, cut=2, world=2)
    assert any("differs between ranks" in problem for problem in problems), problems


def test_checker_rejects_a_consuming_peek():
    assert contract.check(make_loader, steps=8, cut=2, world=2) == []

    class ConsumingPeek(SyntheticContractLoader):
        def next_batch_id(self):
            batch_id = super().next_batch_id()
            self.offset += 1
            return batch_id

    problems = contract.check(lambda rank, world: ConsumingPeek(rank, world), steps=8, cut=2, world=2)
    assert any("changes when called twice" in problem for problem in problems), problems


def test_checker_rejects_a_constant_next_batch_id():
    assert contract.check(make_loader, steps=8, cut=2, world=2) == []

    class ConstantBatchId(SyntheticContractLoader):
        def __init__(self, rank, world):
            super().__init__(rank, world)
            # Correct for batch zero; stale after next(), restore or add_skip().
            self._constant_id = super().next_batch_id()

        def next_batch_id(self):
            return dict(self._constant_id)

    problems = contract.check(ConstantBatchId, steps=8, cut=2, world=2)
    assert any("next_batch_id() did not change after next()" in problem for problem in problems), problems
