"""Unit tests for Study 42 strong-base 3:1 DeltaNet RLVR + Hidden-CFA + Q-Restore."""
from __future__ import annotations

from rlvr_s42 import ARMS_42, build_code_echo_probe


def test_arms_and_code_echo_probe():
    assert len(ARMS_42) == 4
    assert ARMS_42[3].cfa_lambda == 2.0
    held = [("p0", [1, 2, 3, 4]), ("p1", list(range(200)))]
    ids, mask = build_code_echo_probe(held, n_rows=2, seq_len=16, pad_id=0)
    assert ids.shape == (2, 16) and mask.shape == (2, 16)
    assert int(mask[0].sum().item()) == 4
    assert int(mask[1].sum().item()) == 16
