"""CPU check for the fused layer-attention gradient derivation."""

import pytest
import torch

from timing.fused_lattn_oracle import check


@pytest.mark.no_kronecker
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_manual_backward_matches_autograd(dtype):
    result = check(dtype)
    assert result["output_max_abs"] == 0.0
    assert result["gradient_max_abs"] < (2e-6 if dtype == torch.float32 else 2e-2)
