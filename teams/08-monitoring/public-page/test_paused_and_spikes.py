"""M5: the public page tells a paused run from a live one, and marks loss-spike alarms on the training loss chart.

Before this, the page said "Data delayed" only when its own exporter stopped. While the exporter kept running, a run
that had stopped training still showed "Updated 5 s ago" and the same step forever.
"""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exporter
import queries

PAGE = (HERE / 'site' / 'index.html').read_text(encoding='utf8')


def fake(answers):
    """A query function that answers the named queries and returns no rows for the rest."""
    def query(sql, run):
        for key, rows in answers.items():
            if sql == queries.QUERIES[key]:
                return rows
        return []
    return query


def test_new_queries_are_registered_and_read_only_public_tables():
    assert {'last_step_time', 'loss_spikes'} <= set(queries.QUERIES)
    assert 'metrics_raw' in queries.LAST_STEP_TIME and "name = 'loss_ntp'" in queries.LAST_STEP_TIME
    assert 'run_events' in queries.LOSS_SPIKES and "'alarm.spike_score'" in queries.LOSS_SPIKES


def test_exporter_publishes_the_newest_training_step_time():
    data = exporter.build_data('run', 'Test run', query=fake({'last_step_time': [{'last_step_ms': 1797219120000}]}))
    assert data['run']['last_step_time'] == '2026-12-14T03:32:00Z'


def test_no_training_rows_means_no_step_time():
    for rows in ([], [{'last_step_ms': None}]):
        data = exporter.build_data('run', 'Test run', query=fake({'last_step_time': rows}))
        assert 'last_step_time' not in data['run']


def test_exporter_puts_loss_spike_steps_on_the_training_loss_chart_only():
    data = exporter.build_data('run', 'Test run', query=fake({'loss_spikes': [{'step': 500}, {'step': '812'}]}))
    assert data['charts']['training_loss']['markers'] == [500, 812]
    assert all('markers' not in chart for key, chart in data['charts'].items() if key != 'training_loss')


def test_no_spike_alarms_means_an_empty_marker_list():
    data = exporter.build_data('run', 'Test run', query=fake({}))
    assert data['charts']['training_loss']['markers'] == []


def page_function(name):
    match = re.search(r'function ' + name + r'\(.*?\n', PAGE)
    assert match, name + ' is not in site/index.html'
    return match.group(0)


@pytest.mark.skipif(shutil.which('node') is None, reason='node not installed')
@pytest.mark.parametrize('run, minutes, expected', [
    ({'last_step_time': '2026-12-14T09:02:00Z'}, 5, ''),
    ({'last_step_time': '2026-12-14T09:02:00Z'}, 11, 'Paused: no new training step since 14:32 IST'),
    ({'last_step_time': '2026-12-14T09:02:00Z', 'status': 'Restarting'}, 11,
     'Restarting: no new training step since 14:32 IST'),
    ({'last_step_time': '2026-12-14T09:02:00Z', 'status': 'Held'}, 30, 'Held: no new training step since 14:32 IST'),
    ({'last_step_time': '2026-12-14T09:02:00Z', 'status': 'Finished'}, 600, ''),
    ({}, 600, ''),
])
def test_page_pause_text(run, minutes, expected):
    now = 1797238920000 + minutes * 60_000          # 2026-12-14 09:02 UTC plus `minutes`
    script = (page_function('pauseText') + f'process.stdout.write(pauseText({json.dumps(run)}, {now}));')
    out = subprocess.run(['node', '-e', script], capture_output=True, text=True, check=True).stdout
    assert out == expected


def test_page_shows_the_pause_text_in_the_status_pill_and_draws_spike_markers():
    age = page_function('age')
    assert 'pauseText(current&&current.run,Date.now())' in age
    draw = PAGE[PAGE.index('function drawChart'):PAGE.index('function render')]
    assert 'chart.markers' in draw and 'Loss spike alarm at step ' in draw
