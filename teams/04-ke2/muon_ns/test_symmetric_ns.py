import base64
import hashlib
import io
import json
import re
import statistics
import sys
import zipfile
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "05-architecture/harness"))
from week2 import optim
import symmetric_ns as ns


@pytest.mark.parametrize("shape", [(4, 32, 32), (4, 19, 37), (2, 37, 19)])
@pytest.mark.parametrize("parts", [2, 4])
def test_polynomial(shape, parts):
    x = torch.randn(shape, generator=torch.Generator().manual_seed(1234), dtype=torch.float64)
    x[0].zero_()
    x[1, 0] = x[1, 1]
    before = x.clone()
    actual = ns._iterate(x, parts, optim.NS_COEFFS, 5, 1e-7)
    a, b, c = optim.NS_COEFFS
    flip = shape[1] > shape[2]
    y = x.mT if flip else x
    y = y / (y.flatten(1).norm(dim=1)[:, None, None] + 1e-7)
    for _ in range(5):
        gram = y @ y.mT
        y = a * y + (b * gram + c * (gram @ gram)) @ y
    torch.testing.assert_close(actual, y.mT if flip else y, rtol=1e-10, atol=1e-12)
    assert torch.equal(x, before)


def test_default_and_cpu_fallback():
    assert ns.make_zeropower(optim) is optim.zeropower_batched
    x = torch.ones(2, 7, 13)
    assert torch.equal(ns.make_zeropower(optim, enabled=True)(x), optim.zeropower_batched(x))


def test_evidence():
    report = json.loads((HERE / 'muon-ns-comparison.json').read_text())
    notebook = json.loads((HERE / 'muon_ns_comparison.ipynb').read_text())
    cell = ''.join(notebook['cells'][1]['source'])
    blob = base64.b64decode(re.search(r"b64decode\('([^']+)'", cell)[1])
    assert hashlib.sha256(blob).hexdigest() == report['bundle_sha256']
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        assert archive.read('ns_compare.py') == (HERE / 'ns_compare.py').read_bytes()
    jobs = report['jobs']
    runs = [jobs['cuda' + k] for k in ('0baseline', '1candidate', '2candidate', '3baseline')]
    for run in runs:
        assert run['replay']['equal']
        assert run['replay']['continuous'] == runs[0]['replay']['continuous']
        for key in ('initial', 'first_state', 'check_loss', 'losses'):
            assert run[key] == runs[0][key]
    for shape, parts in ns._PARTS.items():
        key = 'x'.join(map(str, shape))
        assert report['selected'][key] == f'sym{parts}'
        for run in runs[1:3]:
            assert run['first_update_checks'][key]['bit_equal']
    for name, pair in [('baseline', runs[::3]), ('candidate', runs[1:3])]:
        assert statistics.median(pair[0]['samples'] + pair[1]['samples']) == report['cuda'][name + '_ms']
