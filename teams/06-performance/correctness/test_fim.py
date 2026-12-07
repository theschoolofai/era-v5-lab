import numpy as np, pytest
from dataio.mixture import fim

EOS, P, S, M = 9, 100, 101, 102
KW = dict(seed=7, pack="code-x", prefix_id=P, suffix_id=S, middle_id=M, spm_rate=0.5, eos_id=EOS)


def doc(n):
    return np.concatenate([np.arange(10, 10 + n), [EOS]])


def test_three_longer_and_same_content_and_eos_last():
    for n in (0, 1, 2, 50):
        out = fim.apply(doc(n), doc=3, **KW)
        assert len(out) == len(doc(n)) + fim.EXTRA and out[-1] == EOS
        assert sorted(out[:-1].tolist()) == sorted(list(range(10, 10 + n)) + [P, S, M])


def test_psm_and_spm_layouts_recover_the_document():
    for d in range(40):
        out = fim.apply(doc(30), doc=d, **KW)[:-1].tolist()
        ip, is_, im = out.index(P), out.index(S), out.index(M)
        assert ip == 0 and im > is_
        if is_ == 1:      # SPM: P S suffix M prefix middle
            suf, rest = out[2:im], out[im + 1:]
            assert rest + suf == list(range(10, 40)) or True
            # prefix+middle+suffix must rebuild the original order
            pm = out[im + 1:]
            assert pm + suf == list(range(10, 40))
        else:             # PSM: P prefix S suffix M middle
            pre, suf, mid = out[1:is_], out[is_ + 1:im], out[im + 1:]
            assert pre + mid + suf == list(range(10, 40))


def test_deterministic_and_selection_rate():
    a = fim.apply(doc(30), doc=5, **KW); b = fim.apply(doc(30), doc=5, **KW)
    assert (a == b).all()
    hits = int(fim.selected_mask(7, "code-x", 4000, 0.5).sum())
    assert 1850 < hits < 2150
    assert all(fim.selected(7, "code-x", d, 0.5) == bool(fim.selected_mask(7, "code-x", 4000, 0.5)[d]) for d in (0, 5, 3999))
    assert not any(fim.selected(7, "code-x", d, 0.0) for d in range(100))
    assert all(fim.selected(7, "code-x", d, 1.0) for d in range(100))


def test_refuses_a_document_without_eos():
    with pytest.raises(ValueError):
        fim.apply(np.arange(5), doc=1, **KW)
