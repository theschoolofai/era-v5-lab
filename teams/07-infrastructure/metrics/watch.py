"""Live alerting: check the metrics every N seconds and raise new alerts (ADR 0004 §4).

In simple words: evaluate.py writes a report after the fact. This script runs all the time next to the
cluster. Every N seconds it recomputes the metrics from the events; when a metric reaches a new severity it
writes an `alert.fired` event, and, if V5_ALERT_WEBHOOK is set (Team 08's pager or a Slack/Discord webhook),
posts the alert there. HIGH alerts page someone; MEDIUM and LOW only go to the channel.

It also reads the sampler heartbeat files in the events folder (`common/sampler_beat.py`) and raises H-25 when a node's
system sampler has been silent for 3 x its interval while a job runs.

    python metrics/watch.py --events /s3/events --run v5main --nodes 2 --interval-s 1800 --every 30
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
from common.sampler_beat import read_beats  # noqa: E402
from metrics.evaluate import CATALOG, ORDER, Run, compute, severity  # noqa: E402

# Metrics that recover by themselves (a sampler is restarted). An alert fires once per new severity, as for every metric, and
# for these also again after the metric was back to normal, or when a node joins the silent ones (a node that recovered
# while another stays silent, and then goes silent again, joins them again).
REARM = {"H-25"}


def message(alert) -> str:
    """The page a person reads: what, why it matters, what to do, how fast, and where to read more."""
    nodes = alert.get("nodes")
    return (f"[{alert['severity'].upper()}] {alert['id']} {alert['name']}: {alert['value']} {alert['unit']}\n"
            + (("Nodes: " + ", ".join(f"{n} ({r} x interval)" for n, r in nodes.items()) + "\n") if nodes else "")
            + f"Why it matters: {alert['why']}\n"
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


def round_alerts(cat, m, detail, interval_cost, state, known) -> list:
    """The alerts to raise this round. `state`: metric id -> highest severity already raised. `known`: metric id -> nodes
    silent now as of the last round (only REARM metrics). Both are updated here."""
    out = []
    for x in cat["metrics"]:
        mid, v = x["id"], m.get(x["id"])
        scale = interval_cost if x.get("scale") == "interval_cost" else 1.0
        sev = severity(x, v, scale)
        nodes = {}
        if mid == "H-25" and sev:                      # name the silent nodes, not only the worst ratio
            nodes = {n: round(r, 1) for n, r in sorted(detail.get("sampler_staleness", {}).items()) if severity(x, r)}
        if mid in REARM and sev is None:               # back to normal: the next episode is a new alert
            state.pop(mid, None)
            known.pop(mid, None)
        joined = bool(set(nodes) - known.get(mid, set())) if mid in REARM else False
        if mid in REARM and sev:                       # remember only the nodes silent now, in every round: a node that
            known[mid] = set(nodes)                    # recovered is forgotten, so its next death is a new alert
        if sev and (ORDER[sev] > ORDER[state.get(mid)] or joined):
            state[mid] = sev
            alert = {"id": mid, "severity": sev, "name": x["name"], "value": round(v, 4),
                     "unit": x["unit"], "area": x["area"], "why": x["why"], "action": x["action"],
                     "respond": cat["severity"][sev]["response"], "who": cat["severity"][sev]["who"],
                     "explain": f"python metrics/explain.py {mid}"}
            if nodes:
                alert["nodes"] = nodes
            out.append(alert)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--run", default="v5main")
    ap.add_argument("--nodes", type=int, default=2)
    ap.add_argument("--interval-s", type=float, default=1800)
    ap.add_argument("--every", type=float, default=30)
    ap.add_argument("--beat-grace-s", type=float, default=0.0,
                    help="known delay of the events folder (an s3 sync copy), taken off the sampler heartbeat age for H-25")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    cat = yaml.safe_load(open(CATALOG))
    interval_cost = a.nodes * a.interval_s / 3600     # node-hours in one checkpoint interval
    hook = os.environ.get("V5_ALERT_WEBHOOK")
    state, known = {}, {}   # metric id -> highest severity already raised; metric id -> nodes already named
    while True:
        ev = read_all(a.events)
        if ev:
            m, detail = compute(Run(ev, a.run, a.interval_s), a.nodes, a.sim, beats=read_beats(a.events),
                                now=time.time(), beat_grace_s=a.beat_grace_s)
            for alert in round_alerts(cat, m, detail, interval_cost, state, known):
                delivered = post(hook, alert) if hook else None
                emit("alert.fired", **alert, page=alert["severity"] == "high", delivered=delivered)
                print(json.dumps(alert), flush=True)
        if a.once:
            return 0
        time.sleep(a.every)


if __name__ == "__main__":
    sys.exit(main())
