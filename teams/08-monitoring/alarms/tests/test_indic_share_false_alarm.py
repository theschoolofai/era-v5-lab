"""The synthetic replay behind indic_share's defaults (alarms/indic_share_false_alarm.py, docs/composition_w5.md §3)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indic_share_false_alarm import Batches, false_pages, time_to_page  # noqa: E402

N = 20_000  # the full run in indic_share_false_alarm.log uses 200,000 per mode


def _clean(mode):
    gen = Batches(mode, seed=925)
    gen.calibrate(0.08)
    shares = [gen.share(0.08) for _ in range(N)]
    return gen, shares


def test_both_ways_of_building_batches_average_8_percent():
    for mode in ("packed", "sampled"):
        _, shares = _clean(mode)
        assert abs(sum(shares) / N - 0.08) < 0.002, mode


def test_defaults_have_no_false_pages_and_the_old_ones_do():
    for mode in ("packed", "sampled"):
        _, shares = _clean(mode)
        assert false_pages(shares, window=100, tolerance=0.03) == 0, mode   # the defaults
        assert false_pages(shares, window=50, tolerance=0.01) > 10, mode     # #925's first proposal


def test_defaults_catch_a_lost_or_halved_indic_lane():
    gen, _ = _clean("packed")
    median, paged, trials = time_to_page(gen, 100, 0.03, fault=0.0, trials=5)
    assert paged == trials and median <= 60
    median, paged, trials = time_to_page(gen, 100, 0.03, fault=0.04, trials=5)
    assert paged == trials and median <= 150
