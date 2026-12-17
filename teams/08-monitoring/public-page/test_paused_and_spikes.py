"""M5: the public page tells a paused run from a live one, and marks loss-spike alarms on the training loss chart.

Before this, the page said "Data delayed" only when its own exporter stopped. While the exporter kept running, a run
that had stopped training still showed "Updated 5 s ago" and the same step forever.
"""
from datetime import datetime
import json
import os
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


def test_last_step_time_also_reads_the_trainers_step_events():
    """Team 05's own metrics.jsonl has no `time`: the loader stamps its rows 28 Oct 2026 plus the line number, so
    max(time) alone made a live run read "Paused". The trainer's train.step events carry the real time."""
    sql = queries.LAST_STEP_TIME
    assert 'run_events' in sql and "source = 'v5-event'" in sql and "event = 'train.step'" in sql
    assert "name = 'loss_ntp'" in sql and 'UNION ALL' in sql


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


def page_section(start, end):
    _, found_start, remainder = PAGE.partition(start)
    section, found_end, _ = remainder.partition(end)
    assert found_start and found_end, f'Expected page code between {start!r} and {end!r}'
    return start + section


def test_page_shows_the_pause_text_in_the_status_pill_and_draws_spike_markers():
    age = page_function('age')
    assert 'pauseText(current&&current.run,Date.now())' in age
    draw = page_section('function drawChart', 'function render')
    assert 'chart.markers' in draw and 'Loss spike alarm at step ' in draw


@pytest.mark.skipif(shutil.which('node') is None, reason='node not installed')
def test_training_loss_step_filter_includes_bounds_and_supports_reset():
    steps = [0, 30, 60, 90, 120]
    ranges = [[30, 90], [0, 0], [None, 30], [90, None], [200, 300], [None, None]]
    script = page_function('stepInRange') + (
        f'console.log(JSON.stringify({json.dumps(ranges)}.map(range => '
        f'{json.dumps(steps)}.filter(step => stepInRange(step, range)))));'
    )
    out = subprocess.run(['node', '-e', script], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [[30, 60, 90], [0], [0, 30], [90, 120], [], steps]


@pytest.mark.skipif(shutil.which('node') is None, reason='node not installed')
def test_training_loss_form_preserves_the_last_valid_range_and_latest_snapshot():
    controls = page_section('let trainingLossRange=', 'function drawChart')
    render = page_section('function render', 'async function refresh')
    script = '''
const assert = require('node:assert/strict');
const elements = new Map(), handlers = {};
function byId(id) {
    if (!elements.has(id)) elements.set(id, {
        value: '', get valueAsNumber(){return Number(this.value)},
        addEventListener(event,handler){handlers[event]=handler}, replaceChildren(){}, append(){},
    });
    return elements.get(id);
}
const set = (id,value) => { byId(id).textContent = value; };
const el = () => ({append(){}});
const number = String, compact = String, age = () => {};
let current = null, hovering = null, pending = null, lastChart = '', initialAnchorPending = false;
let shown, shownSeries;
const draws = [];
function drawChart(key,chart){draws.push(key);shown=[chart.revision, [...trainingLossRange]];shownSeries=trainingLossSeries.value}
''' + controls + render + '''
const snapshot = revision => ({
    run:{}, tiles:{}, notices:[], charts:{training_loss:{revision}}, composition:{rows:[]},
});
const first = snapshot('first');
function apply(start,end) {
    byId('training-loss-start').value=start;
    byId('training-loss-end').value=end;
    handlers.submit({preventDefault(){}});
}

apply('0','0');
render(first);
assert.deepEqual(shown,['first',[0,0]]);
apply('10','5');
assert.deepEqual(shown,['first',[0,0]]);
assert.match(byId('training-loss-range-status').textContent,/at or before/);
for (const invalid of ['-1','1.5','9007199254740992']) {
    apply(invalid,'');
    assert.deepEqual(shown,['first',[0,0]]);
    assert.match(byId('training-loss-range-status').textContent,/non-negative whole step numbers/);
}
byId('training-loss-range-status').textContent='';
handlers.invalid();
assert.match(byId('training-loss-range-status').textContent,/non-negative whole step numbers/);
assert.deepEqual(shown,['first',[0,0]]);

hovering='training_loss';
render(snapshot('superseded'));
render(first);
apply('5','');
assert.deepEqual(shown,['first',[5,null]]);

hovering='training_loss';
render(snapshot('newest'));
handlers.reset();
assert.deepEqual(shown,['newest',[null,null]]);
assert.equal(byId('training-loss-range-status').textContent,'');

hovering='heldout_loss';
const queued=snapshot('queued');
queued.charts.heldout_loss={revision:'other chart'};
render(queued);
draws.length=0;
apply('10','20');
assert.deepEqual(draws,['training_loss']);
assert.equal(hovering,'heldout_loss');
assert.equal(pending,queued);
byId('training-loss-end').value='25';
render(queued);
assert.equal(byId('training-loss-end').value,'25');

hovering=null;
byId('training-loss-series').value='Each step';
handlers.change();
assert.deepEqual(shown,['queued',[10,20]]);
assert.equal(byId('training-loss-end').value,'25');
render(snapshot('after refresh'));
assert.equal(shownSeries,'Each step');
assert.deepEqual(shown,['after refresh',[10,20]]);
handlers.reset();
assert.equal(shownSeries,'Each step');
assert.deepEqual(shown,['after refresh',[null,null]]);
'''
    out = subprocess.run(['node', '-e', script], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


@pytest.mark.skipif(shutil.which('node') is None, reason='node not installed')
def test_training_loss_single_raw_point_and_sparse_range_markers_are_drawn():
    draw_chart = page_section('function drawChart', 'function render')
    script = '''
const assert = require('node:assert/strict');
const chartObservers = new Map(), nodes = [], messages = [];
const number = String, tick = String, chartValue = (_, value) => String(value);
let trainingLossRange = [5,12];
const trainingLossSeries = {value:''};
const niceStep = () => 1;
function el(tag,cls,text) {
    if(cls==='chart-empty')messages.push(text);
    return {tag, className:cls, textContent:text, clientWidth:440, clientHeight:200, handlers:{},
        append(...children){this.lastChild=children.at(-1)},
        style:{}, prepend(){}, replaceChildren(){}, querySelector(){}, addEventListener(event,handler){this.handlers[event]=handler}};
}
const document={createTextNode:text=>text};
const card=el('div');
card.append=function(child){
    if(!this.heading)this.heading=child;
    if(child.className==='fig')this.figure=child;
};
card.replaceChildren=function(){this.heading=null};
const byId=()=>card;
function svg(tag,attrs){
    const node=Object.assign(el(tag),{attrs});
    nodes.push(node);
    return node;
}
class ResizeObserver { observe(){} disconnect(){} }
''' + page_function('stepInRange') + draw_chart + '''
drawChart('training_loss',{
    title:'Training loss', description:'',
    series:[{name:'Each step',x:[0,10,20],y:[3,2,1]}], markers:[4,5,10,12,13],
});
const points=nodes.filter(node=>node.tag==='circle' && node.attrs.visibility!=='hidden');
assert.equal(points.length,1);
assert.ok(Number.isFinite(points[0].attrs.cx) && Number.isFinite(points[0].attrs.cy));
const markerLabels=()=>nodes.filter(node=>node.tag==='title').map(node=>node.textContent);
const markerX=()=>nodes.filter(node=>node.tag==='line'&&node.attrs.stroke==='var(--live)').map(node=>node.attrs.x1);
assert.deepEqual(markerLabels(),['Loss spike alarm at step 5','Loss spike alarm at step 10','Loss spike alarm at step 12']);
assert.equal(markerX().at(0),54);
assert.equal(markerX().at(-1),426);

nodes.length=0;
trainingLossRange=[40,60];
drawChart('training_loss',{
    title:'Training loss', description:'',
    series:[{name:'Each step',x:[0,100],y:[3,1]}], markers:[39,40,50,60,61],
});
assert.deepEqual(messages,['No loss points in this range']);
assert.equal(nodes.some(node=>node.tag==='polyline'),false);
assert.deepEqual(markerLabels(),['Loss spike alarm at step 40','Loss spike alarm at step 50','Loss spike alarm at step 60']);
assert.deepEqual(markerX(),[54,240,426]);

const chart={
    title:'Training loss', description:'',
    series:[
        {name:'Each step',x:[0,40,60,100],y:[5,4,3,2]},
        {name:'Smoothed',x:[40,60],y:[2,1]},
    ],
    markers:[40,50,60],
};
const lines=()=>nodes.filter(node=>node.tag==='polyline');
for (const [series, latest, count] of [['',1,2],['Each step',3,1],['Smoothed',1,1]]) {
    nodes.length=0;
    trainingLossSeries.value=series;
    drawChart('training_loss',chart);
    assert.equal(lines().length,count);
    assert.equal(lines()[0].attrs.opacity,series===''?.3:1);
    const lastCircle=nodes.find(node=>node.tag==='circle' && node.attrs.visibility!=='hidden');
    assert.equal(!!lastCircle,series!=='Each step');
    assert.equal(card.heading.lastChild.textContent, String(latest));
    assert.equal(typeof card.figure.handlers.pointermove,'function');
    assert.equal(lines()[0].attrs.points.split(' ').length,2);
    assert.deepEqual(markerX(),[54,240,426]);
}
nodes.length=0;
messages.length=0;
drawChart('training_loss',{...chart,series:chart.series.slice(0,1)});
assert.deepEqual(messages,['No smoothed loss points in this range']);
assert.equal(card.heading.lastChild.textContent,'');
assert.equal(card.figure.handlers.pointermove,undefined);
assert.equal(lines().length,0);
assert.deepEqual(markerX(),[54,240,426]);

nodes.length=0;
drawChart('tokens_per_second',{
    title:'Tokens per second', description:'',
    series:[{name:'Each step',x:[10],y:[2]}],
});
assert.equal(nodes.some(node=>node.tag==='circle'&&node.attrs.visibility!=='hidden'),false);
assert.equal(lines().length,1);
assert.equal(lines()[0].attrs.opacity,.3);
'''
    out = subprocess.run(['node', '-e', script], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr

LIVE = os.environ.get('CLICKHOUSE_URL')


def unix_ms(iso):
    return int(datetime.fromisoformat(iso.replace('Z', '+00:00')).timestamp() * 1000)


@pytest.mark.skipif(not LIVE, reason='set CLICKHOUSE_URL to run the query on a live server')
def test_live_a_run_without_row_times_is_timed_by_its_step_events(tmp_path, monkeypatch):
    """On ClickHouse, through the exporter's own read_query: a run loaded from Team 05's own metrics.jsonl (no `time`)
    with its train.step events reads the newest event's time, not the loader's 28 Oct stamp; a run whose rows have a
    time and that has no events reads its newest row, as before; a run whose newest row is later than its newest event
    reads the row."""
    sys.path.insert(0, str(HERE.parent / 'clickhouse'))
    import load_jsonl
    import load_run_events
    monkeypatch.setenv('PUBLIC_CH_USER', 'default')
    monkeypatch.setenv('PUBLIC_CH_PASSWORD', '')
    monkeypatch.setenv('PUBLIC_CH_URL', LIVE.rstrip('/') + '/')
    own, timed, mixed = (f'pytest_paused_{name}_{os.getpid()}' for name in ('own', 'timed', 'mixed'))
    own_rows = [{'step': 0, 'val/bpb': 3.0}] + [{'step': s, 'loss_ntp': 5.0 - s / 10} for s in range(1, 21)]
    timed_rows = [{'step': s, 'time': f'2026-12-15T15:{s:02d}:00.000Z', 'loss_ntp': 4.0} for s in range(1, 6)]
    events = [{'schema': 'v5-event/1', 'time': t, 'run_id': own, 'event': 'train.step', 'step': s, 'loss': 4.0,
               'step_s': 1.0} for s, t in ((10, '2026-12-15T16:00:00.000Z'), (20, '2026-12-15T16:01:00.000Z'))]
    events.append({**events[0], 'run_id': mixed, 'time': '2026-12-15T14:59:00.000Z', 'step': 1})
    for run, rows in ((own, own_rows), (timed, timed_rows), (mixed, timed_rows)):
        path = tmp_path / run / 'metrics.jsonl'
        path.parent.mkdir()
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        load_jsonl.load_source(str(path), run_id_override=run, url=LIVE)
    load_run_events.insert_rows([load_run_events.event_row(e) for e in events], url=LIVE)
    try:
        last = lambda run: int(exporter.read_query(queries.LAST_STEP_TIME, run)[0]['last_step_ms'])
        assert last(own) == unix_ms('2026-12-15T16:01:00Z')     # main: 2026-10-28 00:00:20 UTC, the loader's stamp
        assert last(timed) == unix_ms('2026-12-15T15:05:00Z')
        assert last(mixed) == unix_ms('2026-12-15T15:05:00Z')
    finally:
        for table in ('metrics_raw', 'run_events', 'ingest_manifest'):
            load_jsonl.ch_Exec(f"ALTER TABLE {table} DELETE WHERE run_id IN ('{own}', '{timed}', '{mixed}') "
                               'SETTINGS mutations_sync = 2', url=LIVE)
        for run in (own, timed, mixed):
            load_jsonl.delete_run_rollups(run, url=LIVE)
