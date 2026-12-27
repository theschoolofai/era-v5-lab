"""Live alerting: check the metrics every N seconds and raise new alerts (ADR 0004 §4).

In simple words: evaluate.py writes a report after the fact. This script runs all the time next to the
cluster. Every N seconds it recomputes the metrics from the events; when a metric reaches a new severity it
writes an `alert.fired` event, and, if V5_ALERT_WEBHOOK is set (Team 08's pager or a Slack/Discord webhook),
posts the alert there. HIGH alerts page someone; MEDIUM and LOW only go to the channel.

A count that rises past the highest one already raised alerts again (`unit: count`, `direction: above`): a second
hold of the main run or a second NaN trip is an incident of its own. A count that falls and comes back to the same
value does not, so a flapping value still alerts once. A watcher that restarts starts from the `alert.fired` events
it wrote before (in --events, and in V5_EVENTS_DIR when that is another folder), so it does not send every past
alarm again.

    python metrics/watch.py --events /s3/events --run v5main --nodes 1 --interval-s 600 --every 30

--interval-s is the main run's checkpoint interval (mainrun.sbatch, --checkpoint-interval-s 600). CK-01, CK-02,
CK-08 and CK-14 are measured in it (docs/checkpoint_interval.md); the default, 1800, is the simulation's.
"""
import argparse
import json
import os
import sys
import time
import urllib.request

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common.events import emit, read_all  # noqa: E402
from metrics.evaluate import CATALOG, ORDER, Run, compute, severity  # noqa: E402


def message(alert) -> str:
    """The page a person reads: what, why it matters, what to do, how fast, and where to read more."""
    return (f"[{alert['severity'].upper()}] {alert['id']} {alert['name']}: {alert['value']} {alert['unit']}\n"
            f"Why it matters: {alert['why']}\n"
            f"What to do: {alert['action']}\n"
            f"Respond: {alert['respond']} ({alert['who']}). More: {alert['explain']}")


def post(url, alert):
    """Generic JSON webhook; Slack and Discord accept {"text"/"content": ...}."""
    text = message(alert)
    body = json.dumps({"text": text, "content": text, "alert": alert}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=5)
        return True
    except Exception:  # noqa: BLE001 - a failed page must not stop the watcher; it is retried next round
        return False


def raised_before(events, run) -> dict:
    """metric id -> (highest severity, highest value) of the alert.fired events already written for `run`."""
    state = {}
    for e in events:
        if e.get("event") != "alert.fired" or e.get("run_id") != run or e.get("id") is None:
            continue
        sev, top = state.get(e["id"], (None, None))
        if ORDER.get(e.get("severity"), 0) > ORDER[sev]:
            sev = e["severity"]
        v = e.get("value")
        if isinstance(v, (int, float)) and (top is None or v > top):
            top = v
        state[e["id"]] = (sev, top)
    return state


def is_new(x, sev, v, state) -> bool:
    """A new severity, or a count above the highest count already raised (a new hold, NaN trip, Xid, ...)."""
    if not sev:
        return False
    old, top = state.get(x["id"], (None, None))
    if ORDER[sev] > ORDER[old]:
        return True
    return x.get("unit") == "count" and x.get("direction") == "above" and top is not None and v > top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--run", default="v5main")
    ap.add_argument("--nodes", type=int, default=2)
    ap.add_argument("--interval-s", type=float, default=1800)
    ap.add_argument("--every", type=float, default=30)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    cat = yaml.safe_load(open(CATALOG))
    interval_cost = a.nodes * a.interval_s / 3600     # node-hours in one checkpoint interval
    hook = os.environ.get("V5_ALERT_WEBHOOK")
    state = None        # metric id -> (highest severity, highest value) already raised
    while True:
        ev = read_all(a.events)
        if state is None:
            # On a restart (v5-watch.service: Restart=always), start from the alerts already sent, read where
            # emit() wrote them, so the pager does not get every past alarm again.
            own = os.environ.get("V5_EVENTS_DIR")
            mine = read_all(own) if own and os.path.abspath(own) != os.path.abspath(a.events) else []
            state = raised_before(ev + mine, a.run)
        if ev:
            # the clock, not the last event: a save that hangs writes no more events (CK-21, #1935)
            m, _ = compute(Run(ev, a.run, a.interval_s), a.nodes, a.sim, now=time.time())
            for x in cat["metrics"]:
                v = m.get(x["id"])
                scale = interval_cost if x.get("scale") == "interval_cost" else 1.0
                sev = severity(x, v, scale)
                if is_new(x, sev, v, state):
                    old, top = state.get(x["id"], (None, None))
                    state[x["id"]] = (max(sev, old, key=ORDER.get), v if top is None else max(top, v))
                    alert = {"id": x["id"], "severity": sev, "name": x["name"], "value": round(v, 4),
                             "unit": x["unit"], "area": x["area"], "why": x["why"], "action": x["action"],
                             "respond": cat["severity"][sev]["response"], "who": cat["severity"][sev]["who"],
                             "explain": f"python metrics/explain.py {x['id']}"}
                    delivered = post(hook, alert) if hook else None
                    # run_id is the --run name, not RUN_ID: a restart reads the alerts back by it (raised_before)
                    emit("alert.fired", **alert, run_id=a.run, page=sev == "high", delivered=delivered)
                    print(json.dumps(alert), flush=True)
        if a.once:
            return 0
        time.sleep(a.every)


if __name__ == "__main__":
    sys.exit(main())
