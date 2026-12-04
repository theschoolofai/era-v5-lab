"""T04 C16: 96 to 384 expert expansion with optimizer carry (teams/04-ke2/expert_growth/).

Sizes are inputs: KE2_GROWTH_OLD / KE2_GROWTH_NEW (defaults 96 / 384, the real counts), KE2_GROWTH_D_MODEL, KE2_GROWTH_HIDDEN,
KE2_GROWTH_BLOCKS, KE2_GROWTH_STEPS (carried updates in the end-to-end test; default 5 keeps the suite fast, the proof uses 200).
KE2_V5_REVIEW_T05 points at a Team 5 review checkout; without it the pinned optimizer copy (a1591b6) runs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expert_growth"))

import source

pytestmark = pytest.mark.no_kronecker


def test_pinned_source_matches_pin_json():
    root, kind = source.resolve_source(None)
    info = source.source_info(root, kind)
    assert info["matches_pin"], info
    groups, optim = source.load_optim(root)
    assert callable(groups.build_groups) and callable(optim.build_optimizers)
    assert hasattr(optim, "Muon")
