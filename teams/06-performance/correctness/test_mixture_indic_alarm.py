"""Exercise Team 8's Indic alarm with real single-rank mixture batches on CPU."""

from runpy import run_path

import pytest

from correctness.test_mixture_loader import Corpus, Fixed, REPO
from dataio.mixture import MixtureLoader


@pytest.mark.parametrize("native_pct, expect_page", [(6.8, False), (5.6, True)], ids=["healthy", "below-band"])
def test_mixture_stream_drives_indic_alarm(tmp_path, native_pct, expect_page):
    stream_class = run_path(str(REPO / "teams/05-architecture/harness/week2/mixture_source.py"))["MixtureStream"]
    monitor_class = run_path(str(REPO / "teams/08-monitoring/alarms/alarms.py"))["AlarmMonitor"]
    native_pack = "ind-bn-fw2"
    translated_pack = "ind-hi-sangraha-s"
    translated_pct = 1.2
    total_pct = native_pct + translated_pct
    corpus = Corpus(
        tmp_path / "shards",
        packs={
            "en-web": ("english", "en", [100]),
            native_pack: ("indic", "bn", [20]),
            translated_pack: ("indic", "hi", [10]),
        },
        split_rows=[("bn", native_pack, native_pct), ("hi", translated_pack, translated_pct)],
        rng=Fixed([3]),
    )
    # Small fixed-size documents let the loader fit the Indic quota without large packing gaps.
    rows, seq_len = 10, 100
    config = corpus.config(
        rows=rows, seq_len=seq_len, lanes={"english": 1.0}, always_on=corpus.always_on(total_pct / 100)
    )
    monitor = monitor_class()

    alerts, batch_shares = [], []
    translated_seen = 0
    with MixtureLoader(config) as loader:
        stream = stream_class(loader, rows, seq_len)
        for batch in range(monitor.indic_window + 1):
            stream.next("cpu")
            metrics = stream.composition_row()

            # The batch layout records what was packed. Individual batches can vary in their split.
            layout = loader.layout(batch)
            native = int(layout.length[layout.pack == loader.pack_ix[native_pack]].sum())
            translated = int(layout.length[layout.pack == loader.pack_ix[translated_pack]].sum())
            translated_seen += translated
            expected_share = (native + translated) / layout.tokens
            shares = metrics["lane_share_tokens"]
            assert shares.get("indic", 0) == pytest.approx(native / layout.tokens)
            assert shares.get("indic_translated", 0) == pytest.approx(translated / layout.tokens)
            assert metrics["indic_share"] == pytest.approx(expected_share)
            batch_shares.append(expected_share)
            alerts.extend(alert for alert in monitor.step(batch + 1, **metrics) if alert["rule"] == "indic_share")

    assert translated_seen > 0
    first_window_mean = sum(batch_shares[:monitor.indic_window]) / monitor.indic_window
    assert first_window_mean == pytest.approx(total_pct / 100, abs=0.001)
    assert monitor.coverage()["indic_share"]["status"] == "evaluated"
    if expect_page:
        assert [(alert["step"], alert["severity"]) for alert in alerts] == [(monitor.indic_window, "page")]
        assert alerts[0]["value"] == pytest.approx(first_window_mean)
    else:
        assert alerts == []
