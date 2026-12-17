"""part_overdue: a data part that exceeds its time (r1_rules.py, next to data_part_failed and worker_no_event).

Fake stream_v1 stores on disk (state/<part>.json and done/<part>.json, as stream_v1 writes them) and a fake clock.
No network, no GPU.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import pytest

ALARMS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ALARMS))
sys.path.insert(0, str(ALARMS.parent / "clickhouse"))
from load_run_events import alarm_row  # noqa: E402
from r1_rules import RULES, PartOverdueMonitor, Watcher  # noqa: E402

T0 = 1_796_000_000.0
PART = "train/ind-hi-fw2/000_00001.parquet"   # stream_v1 part ids may hold slashes: state/<part>.json is nested


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def put(store, kind, part, **rec):
    p = store / kind / f"{part}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"part": part, **rec}))


def state(store, part, attempt, status, started):
    put(store, "state", part, attempt=attempt, status=status, started=iso(started), error=None)


# Config is an input: the same tests run at the production limit once Team 02 and TSAI set it.
LIMITS = [600.0, 3600.0, 7200.0]


@pytest.mark.parametrize("limit", LIMITS)
def test_a_part_past_its_limit_pages_once(tmp_path, limit):
    store = tmp_path / "store"
    state(store, PART, 1, "downloading", T0)
    w = Watcher(parts=store / "state", part_limit_s=limit)
    assert w.poll(T0 + limit - 1) == []
    state(store, PART, 1, "processed", T0)                 # still the same attempt, at a later stage
    (hit,) = w.poll(T0 + limit)
    assert (hit["rule"], hit["severity"], hit["metric"], hit["attempt"]) == ("part_overdue", "page", PART, 1)
    assert hit["value"] == limit and f"limit {limit:.0f} s" in hit["detail"] and "stage processed" in hit["detail"]
    assert w.poll(T0 + limit + 600) == []                  # once per part and attempt


def test_a_new_attempt_rearms_and_a_finished_or_failed_part_is_not_watched(tmp_path):
    store = tmp_path / "store"
    state(store, PART, 1, "downloading", T0)
    w = Watcher(parts=store / "state", part_limit_s=600)
    assert [h["attempt"] for h in w.poll(T0 + 700)] == [1]
    state(store, PART, 2, "downloading", T0 + 800)          # stream_v1 tried again: a new attempt
    assert w.poll(T0 + 1300) == []
    assert [h["attempt"] for h in w.poll(T0 + 1400)] == [2]
    state(store, "b", 1, "downloading", T0)
    put(store, "state", "b", attempt=1, status="failed", started=iso(T0), error="x")
    state(store, "c", 1, "uploaded", T0)
    put(store, "done", "c", at=iso(T0 + 5), outputs=[], counts={"tokens": 1})
    assert [h["rule"] for h in w.poll(T0 + 5000)] == []      # b failed (data_part_failed's job), c is done


def test_a_done_part_keeps_status_uploaded_but_never_pages(tmp_path):
    """stream_v1 leaves state "uploaded" after the done marker: the done/ folder next to state/ decides."""
    store = tmp_path / "store"
    state(store, PART, 1, "uploaded", T0)
    put(store, "done", PART, at=iso(T0 + 1), outputs=[], pins={}, counts={"tokens": 9})
    assert Watcher(parts=store / "state", part_limit_s=60).poll(T0 + 10_000) == []


def test_a_done_marker_that_lands_later_stops_the_watch(tmp_path):
    store = tmp_path / "store"
    state(store, PART, 1, "uploaded", T0)
    w = Watcher(parts=store / "state", part_limit_s=600)
    assert w.poll(T0 + 100) == []
    put(store, "done", PART, at=iso(T0 + 200), outputs=[])
    assert w.poll(T0 + 5000) == []


def test_parts_are_kept_apart_and_bad_records_are_skipped(tmp_path):
    store = tmp_path / "store"
    state(store, "p1", 1, "downloading", T0)
    state(store, "p2", 1, "downloading", T0 + 500)
    put(store, "state", "p3", attempt=1, status="downloading", started="not a time")
    put(store, "state", "p4", attempt=1, status="downloading")            # no start
    (store / "state" / "p5.json").write_text('{"part": "p5", "sta')        # being written
    hits = Watcher(parts=store / "state", part_limit_s=600).poll(T0 + 700)
    assert [h["metric"] for h in hits] == ["p1"]


@pytest.mark.parametrize("why", ["ran past its deadline of 7200 s", "made no progress for 1800 s (log and output folder did not grow)"])
def test_a_stream_v1_stage_timeout_pages_at_once(tmp_path, why):
    """stream_v1 ended the stage (StageTimeout): page on the first failure, not only when data_part_failed counts two."""
    store = tmp_path / "store"
    put(store, "state", PART, attempt=1, status="failed", started=iso(T0),
        error=f"stage clean {why}; its process group was ended (log 01-clean.log)")
    hits = Watcher(parts=store / "state", part_limit_s=3600).poll(T0 + 10)
    assert [(h["rule"], h["attempt"]) for h in hits] == [("part_overdue", 1)]
    assert f"timed out in stream_v1: stage clean {why.split(' (')[0]}" in hits[0]["detail"]
    put(store, "state", PART, attempt=1, status="failed", started=iso(T0), error=f"stage clean {why}; again")
    assert Watcher(parts=store / "state").part_overdue.observe(
        {"part": PART, "attempt": 1, "status": "failed", "error": "sha256 mismatch"}) == []   # other failures: not this rule


def test_limit_must_be_positive_and_rule_is_listed():
    with pytest.raises(ValueError):
        PartOverdueMonitor(0)
    assert "part_overdue" in RULES


def test_the_hit_loads_into_run_events_with_no_path_or_host(tmp_path):
    store = tmp_path / "store"
    state(store, PART, 3, "downloaded", T0)
    (hit,) = Watcher(parts=store / "state", part_limit_s=60).poll(T0 + 61)
    row = alarm_row(hit, "datarun-x")
    assert (row["event"], row["severity"], row["kind"]) == ("alarm.part_overdue", "page", "alarm")
    detail = json.loads(row["detail"])
    assert detail["metric"] == PART and "attempt 3" in detail["detail"]
    assert str(tmp_path) not in row["detail"]


def test_cli_once_with_parts(tmp_path):
    store = tmp_path / "store"
    state(store, "slow-part", 1, "processed", T0)                         # started long ago
    out = subprocess.run([sys.executable, "-I", str(ALARMS / "r1_rules.py"), "--parts", str(store / "state"),
                          "--part-limit-s", "60", "--once", "--no-notify"], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    (hit,) = [json.loads(x) for x in out.stdout.splitlines()]
    assert (hit["rule"], hit["metric"]) == ("part_overdue", "slow-part")


def test_a_restarted_watcher_with_state_does_not_page_the_same_part_again(tmp_path):
    """--state (#1957): the parts already paged are saved; a new attempt of the same part still pages."""
    store, saved = tmp_path / "store", tmp_path / "watcher_state.json"
    state(store, PART, 1, "downloading", T0)
    assert [h["attempt"] for h in Watcher(parts=store / "state", part_limit_s=600, state=saved).poll(T0 + 700)] == [1]
    again = Watcher(parts=store / "state", part_limit_s=600, state=saved)   # the watcher process restarted
    assert again.poll(T0 + 800) == []
    state(store, PART, 2, "downloading", T0 + 900)
    assert [h["attempt"] for h in again.poll(T0 + 1600)] == [2]
    assert Watcher(parts=store / "state", part_limit_s=600, state=saved).poll(T0 + 1700) == []


def test_a_state_file_from_before_part_overdue_still_loads(tmp_path):
    store, saved = tmp_path / "store", tmp_path / "watcher_state.json"
    Watcher(parts=store / "state", state=saved).poll(T0)
    st = json.loads(saved.read_text())
    st.pop("part_overdue_fired")
    saved.write_text(json.dumps(st))
    state(store, PART, 1, "downloading", T0)
    assert [h["rule"] for h in Watcher(parts=store / "state", part_limit_s=60, state=saved).poll(T0 + 61)] == ["part_overdue"]
