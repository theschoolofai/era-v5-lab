"""#1904: Muon finds the matrices with gradient signal in one batched check, not one host read per matrix.

with_gradient_signal (week2/optim.py) replaces the per-matrix p.grad.count_nonzero() == 0 check in Muon.step. These
tests pin that it keeps exactly the same matrices, in the same order, and that its host reads do not grow with the
number of matrices. The update itself is covered by test_week2_muon_idle.py and test_week2_optim.py.

  cd teams/05-architecture/tests && python -m pytest test_muon_gradient_signal.py -q
"""
from pathlib import Path
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
from week2.optim import with_gradient_signal  # noqa: E402


class HostReads(TorchDispatchMode):
    """Counts aten._local_scalar_dense: every .item(), float(t), int(t) and tensor in an if."""

    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            self.count += 1
        return func(*args, **(kwargs or {}))


def per_matrix(params):
    """The check this replaces: skip a missing gradient and a dense all-zero one."""
    return [p for p in params if p.grad is not None and (p.grad.is_sparse or p.grad.count_nonzero() != 0)]


def matrix(grad):
    p = torch.nn.Parameter(torch.zeros(4, 3, dtype=torch.float32 if grad is None else grad.dtype))
    p.grad = grad
    return p


def mixed():
    nan, inf, tiny, one = torch.zeros(4, 3), torch.zeros(4, 3), torch.zeros(4, 3), torch.zeros(4, 3)
    nan[1, 2], inf[0, 0], tiny[3, 1], one[2, 0] = float("nan"), float("-inf"), 1e-45, 1.0
    empty = torch.nn.Parameter(torch.zeros(0, 3))
    empty.grad = torch.zeros(0, 3)
    sparse_zero = torch.zeros(4, 3).to_sparse()
    return [
        matrix(None), matrix(torch.zeros(4, 3)), matrix(nan), matrix(inf), matrix(tiny), matrix(one), empty,
        matrix(sparse_zero), matrix(torch.randn(4, 3)), matrix(torch.zeros(4, 3, dtype=torch.bfloat16)),
        matrix(one.to(torch.bfloat16)),
    ]


def test_keeps_the_same_matrices_in_the_same_order():
    params = mixed()
    kept = with_gradient_signal(params)
    assert [id(p) for p in kept] == [id(p) for p in per_matrix(params)]
    # None, all-zero, empty and all-zero bf16 are dropped; NaN, -inf, a subnormal, sparse and the rest are kept.
    position = {id(p): i for i, p in enumerate(params)}
    assert [position[id(p)] for p in kept] == [2, 3, 4, 5, 7, 8, 10]


def test_no_gradients_and_all_idle():
    assert with_gradient_signal([]) == []
    assert with_gradient_signal([matrix(None), matrix(torch.zeros(4, 3))]) == []


def host_reads(n):
    params = [matrix(torch.randn(4, 3) if i % 2 else torch.zeros(4, 3)) for i in range(n)]
    with HostReads() as reads:
        kept = with_gradient_signal(params)
    assert len(kept) == n // 2
    return reads.count


def test_host_reads_do_not_grow_with_the_number_of_matrices():
    assert host_reads(4) == host_reads(104)
    # The per-matrix check it replaces read the host once per dense matrix.
    params = [matrix(torch.randn(4, 3)) for _ in range(8)]
    with HostReads() as reads:
        per_matrix(params)
    assert reads.count == 8
