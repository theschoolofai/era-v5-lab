"""Stage 1 lane weights (configs/mixture/weights_stage1.yaml): the mix the Admin gave for the first 1T tokens.

Admin, G6 thread, 4 Dec: code 42 (real code 35, synthetic code 7), code-adjacent 8, math 10, real web text 22,
synthetic text 5, science 5, Indic 8, in percent of the batch. The shard manifests have no synthetic lane, so
synthetic code is inside code and synthetic text inside english (27 = 22 + 5) until synthetic packs are staged.

Run from teams/06-performance: PYTHONPATH=. pytest -q correctness/test_mixture_stage1_weights.py
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from dataio.mixture import loader as ml
from correctness.test_mixture_indic_gate_r2 import SPLIT, _synthetic_corpus

CONFIGS = Path(ml.__file__).resolve().parents[2] / "configs" / "mixture"
DECIDED = {"code": 0.42, "code-adjacent": 0.08, "english": 0.27, "math": 0.10, "science": 0.05}   # of every batch
LANE_PACK = {"code": "code-go", "code-adjacent": "cadj-commits", "english": "en-web", "math": "math-web",
             "science": "sci-pdf"}                                       # one synthetic pack per lane (R2 fixture)


def test_stage1_weights_give_the_decided_mix(tmp_path):
    """Each lane weight is its percent of the batch; through the loader each lane gets exactly that share and the
    Indic entry 8% (v2 split), over all real tokens."""
    weights = yaml.safe_load((CONFIGS / "weights_stage1.yaml").read_text())
    assert weights["lanes"] == {lane: round(100 * s) for lane, s in DECIDED.items()}
    (indic,) = weights["always_on"]
    assert indic["name"] == "indic" and indic["select"] == {"lane": "indic"} and indic["share"] == 0.08
    assert (CONFIGS / indic["split_csv"]).resolve() == SPLIT.resolve()
    assert sum(weights["lanes"].values()) + 100 * indic["share"] == pytest.approx(100)
    _, cfg, packs = _synthetic_corpus(tmp_path, production_lanes=True)
    cfg["weights"] = dict(weights, always_on=[dict(indic, split_csv=str(SPLIT))])   # dict config: absolute path
    loader = ml.MixtureLoader(cfg)
    for lane, pack in LANE_PACK.items():
        assert loader.weights[pack] == pytest.approx(DECIDED[lane], abs=1e-12), lane
    indic_packs = {p for p, (lane, _, _) in packs.items() if lane == "indic"}
    assert set(loader.always_on[0]["packs"]) == indic_packs
    assert sum(loader.weights[p] for p in indic_packs) == pytest.approx(0.08, abs=1e-12)
    assert sum(loader.weights.values()) == pytest.approx(1.0, abs=1e-12)

