"""T3 router balance (#892): the results charts and table, from the committed metrics.

    python teams/05-architecture/lab5/router_balance/charts.py

Reads every arm's metrics.jsonl under jobs/evidence/2026-11-29-router-balance/ (colab-800/ and kaggle-1221/; for an
arm in both, the longer run is used) and writes, in lab5/router_balance/results/:
  busiest_share.svg   each arm's busiest expert share (worst layer) over the run, with TSAI's 31.25% line
  idle_experts.svg    every expert at zero tokens for 50+ steps in a row from step 300, as a bar from first to last step
  heldout_bpb.svg     held-out bits per byte at steps 600, 1,200 and 1,221
  screens.svg         the six early-collapse screens (screen1/, screen2/): highest busiest share, pass or fail
  evenness_per_layer.svg  evenness per layer over time for every arm (TSAI's ask), red below 20%
  results.md          the same numbers as tables
Arms that have not run yet are left out; run it again when they land.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVID = ROOT / "jobs" / "evidence" / "2026-11-29-router-balance"
OUT = Path(__file__).resolve().parent / "results"
LINE, LOAD_EVERY, IDLE_STEPS, LAST = 31.25, 5, 50, 1221

# Fixed order and colour per arm (reference categorical palette, slots 1 to 5; validated), never by rank.
ARMS = [
    ("A0", "A0 control (dry run 2)", "#2a78d6"),
    ("A4b", "A4b sampling + bias, steps 0-200", "#eb6834"),
    ("A6", "A6 #919's guard", "#1baf7a"),
    ("A7", "A7 guard + row mask", "#eda100"),
    ("A4b+A7", "A4b+A7 (candidate)", "#e87ba4"),
]
INK, INK2, GRID, BG = "#1f1f1e", "#5c5b55", "#e4e3de", "#ffffff"


def load(arm):
    best = None
    for sub in ("colab-800", "kaggle-1221"):
        f = EVID / sub / arm / "metrics.jsonl"
        if f.exists():
            rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
            if best is None or rows[-1]["step"] > best[1][-1]["step"]:
                best = (sub, rows)
    return best


def busiest(row):
    return max(max(c) / sum(c) for c in row["expert_load"] if sum(c)) * 100


def idle_runs(seen, lo=300):
    late = [r for r in seen if r["step"] >= lo]
    out = []
    for l in range(len(late[0]["expert_load"])):
        for e in range(len(late[0]["expert_load"][l])):
            start = None
            for i, r in enumerate(late + [None]):
                zero = r is not None and r["expert_load"][l][e] == 0
                if zero and start is None:
                    start = r["step"]
                if not zero and start is not None:
                    end = late[i - 1]["step"]
                    if end - start + LOAD_EVERY >= IDLE_STEPS:
                        out.append((l + 1, e, start, end, r is not None))
                    start = None
    return out


def svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="12" role="img" aria-label="{title}">'
            f'<rect width="{w}" height="{h}" fill="{BG}"/>' + "".join(body) + "</svg>")


def legend(arms, x, y):
    b = []
    for i, (key, label, col) in enumerate(arms):
        yy = y + i * 18
        b.append(f'<line x1="{x}" y1="{yy}" x2="{x + 18}" y2="{yy}" stroke="{col}" stroke-width="3" stroke-linecap="round"/>')
        b.append(f'<text x="{x + 24}" y="{yy + 4}" fill="{INK}">{label}</text>')
    return b


def chart_busiest(data):
    W, H, L, R, T, B = 1000, 380, 52, 300, 40, 44
    pw, ph = W - L - R, H - T - B
    sx = lambda s: L + s / LAST * pw
    sy = lambda v: T + ph - v / 55 * ph
    b = [f'<text x="{L}" y="22" font-size="14" font-weight="600" fill="{INK}">Busiest expert share, worst layer (%), every 5 steps</text>']
    for v in (0, 10, 20, 30, 40, 50):
        b.append(f'<line x1="{L}" x2="{L + pw}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="{GRID}"/>')
        b.append(f'<text x="{L - 8}" y="{sy(v) + 4:.1f}" text-anchor="end" fill="{INK2}">{v}</text>')
    for s in (0, 200, 400, 600, 800, 1000, 1221):
        b.append(f'<text x="{sx(s):.1f}" y="{T + ph + 18}" text-anchor="middle" fill="{INK2}">{s:,}</text>')
    b.append(f'<text x="{L + pw / 2}" y="{H - 6}" text-anchor="middle" fill="{INK2}">training step</text>')
    b.append(f'<line x1="{L}" x2="{L + pw}" y1="{sy(LINE):.1f}" y2="{sy(LINE):.1f}" stroke="{INK}" stroke-dasharray="5 4"/>')
    b.append(f'<text x="{L + pw - 4}" y="{sy(LINE) - 6:.1f}" text-anchor="end" fill="{INK}">31.25%: TSAI\'s fail line (5 &#215; the even share)</text>')
    b.append(f'<line x1="{L}" x2="{L + pw}" y1="{sy(6.25):.1f}" y2="{sy(6.25):.1f}" stroke="{INK2}" stroke-dasharray="2 4"/>')
    b.append(f'<text x="{L + pw - 4}" y="{sy(6.25) - 6:.1f}" text-anchor="end" fill="{INK2}">6.25%: perfectly even</text>')
    b.append(f'<rect x="{sx(0):.1f}" y="{T}" width="{sx(200) - sx(0):.1f}" height="{ph}" fill="#eb6834" opacity="0.06"/>')
    b.append(f'<text x="{sx(100):.1f}" y="{T + 14}" text-anchor="middle" fill="{INK2}">A4b\'s sampling window</text>')
    shown = []
    for key, label, col in ARMS:
        if key not in data:
            continue
        sub, rows = data[key]
        pts = [(r["step"], busiest(r)) for r in rows if "expert_load" in r]
        d = " ".join(f"{sx(s):.1f},{sy(v):.1f}" for s, v in pts)
        b.append(f'<polyline points="{d}" fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round"/>')
        shown.append((key, label + ("" if pts[-1][0] >= 1200 else f" (to {pts[-1][0]})"), col))
    b += legend(shown, L + pw + 20, T + 10)
    return svg(W, H, b, "Busiest expert share over training, per arm")


def chart_idle(data):
    """One band per arm; inside it, one line per idle (layer, expert), so several idle experts never overlap."""
    arms = [(k, l, c) for k, l, c in ARMS if k in data]
    W, L, R, T, line = 1000, 200, 30, 44, 30
    info = []
    for key, label, col in arms:
        seen = [r for r in data[key][1] if "expert_load" in r]
        runs = idle_runs(seen)
        experts = list(dict.fromkeys((l, e) for l, e, *_ in runs)) or [None]
        info.append((key, col, seen[-1]["step"], runs, experts))
    rows_total = sum(len(x[4]) for x in info)
    H = T + line * rows_total + 12 * len(info) + 44
    pw = W - L - R
    sx = lambda s: L + (s - 300) / (LAST - 300) * pw
    bottom = H - 44
    b = [f'<text x="20" y="22" font-size="14" font-weight="600" fill="{INK}">Idle experts: zero tokens for 50+ steps in a row, from step 300</text>']
    for s in (300, 400, 600, 800, 1000, 1221):
        b.append(f'<line x1="{sx(s):.1f}" x2="{sx(s):.1f}" y1="{T - 4}" y2="{bottom}" stroke="{GRID}"/>')
        b.append(f'<text x="{sx(s):.1f}" y="{bottom + 18}" text-anchor="middle" fill="{INK2}">{s:,}</text>')
    b.append(f'<text x="{L + pw / 2}" y="{H - 6}" text-anchor="middle" fill="{INK2}">training step</text>')
    y = T
    for key, col, last, runs, experts in info:
        band = line * len(experts)
        b.append(f'<text x="{L - 10}" y="{y + line / 2 + 4}" text-anchor="end" fill="{INK}">{key} <tspan fill="{INK2}">(to {last:,})</tspan></text>')
        for k, ex in enumerate(experts):
            yy = y + k * line + line / 2
            b.append(f'<line x1="{sx(300):.1f}" x2="{sx(min(last, LAST)):.1f}" y1="{yy}" y2="{yy}" stroke="{GRID}" stroke-width="6" stroke-linecap="round"/>')
            if ex is None:
                b.append(f'<text x="{sx(min(last, LAST)) + 8:.1f}" y="{yy + 4}" fill="{INK2}">none</text>' if last < 1200 else
                         f'<text x="{sx(310):.1f}" y="{yy - 7}" fill="{INK2}">none</text>')
                continue
            parts, x_first = [], None
            for l, e, a, z, back in runs:
                if (l, e) != ex:
                    continue
                x0, x1 = sx(a), sx(z + LOAD_EVERY)
                x_first = x0 if x_first is None else x_first
                b.append(f'<rect x="{x0:.1f}" y="{yy - 6}" width="{max(x1 - x0, 3):.1f}" height="12" rx="4" fill="{col}"/>')
                parts.append(f"{z - a + LOAD_EVERY} steps{', back in use' if back else ' to the end'}")
            b.append(f'<text x="{x_first:.1f}" y="{yy - 9}" fill="{INK}" font-size="11">layer {ex[0]}, expert {ex[1]}: {"; then ".join(parts)}</text>')
        y += band + 12
    return svg(W, H, b, "Idle experts per arm")


def chart_bpb(data):
    steps = (600, 1200, 1221)
    vals = {}
    for key, label, col in ARMS:
        if key in data:
            ev = {r["step"]: r["val/bpb"] for r in data[key][1] if "val/bpb" in r}
            vals[key] = [ev.get(s) for s in steps]
    arms = [(k, l, c) for k, l, c in ARMS if k in vals]
    W, H, L, R, T, B = 1000, 330, 52, 300, 40, 44
    pw, ph = W - L - R, H - T - B
    lo, hi = 1.8, 2.4
    sy = lambda v: T + ph - (v - lo) / (hi - lo) * ph
    gw = pw / len(steps)
    bw = min(34, (gw - 30) / max(len(arms), 1) - 4)
    b = [f'<text x="{L}" y="22" font-size="14" font-weight="600" fill="{INK}">Held-out bits per byte (lower is better), one seed; axis starts at 1.8</text>']
    for v in (1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4):
        b.append(f'<line x1="{L}" x2="{L + pw}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="{GRID}"/>')
        b.append(f'<text x="{L - 8}" y="{sy(v) + 4:.1f}" text-anchor="end" fill="{INK2}">{v:.1f}</text>')
    for j, s in enumerate(steps):
        gx = L + j * gw + 15
        b.append(f'<text x="{gx + (gw - 30) / 2:.1f}" y="{T + ph + 18}" text-anchor="middle" fill="{INK2}">step {s:,}</text>')
        for i, (key, label, col) in enumerate(arms):
            v = vals[key][j]
            x = gx + i * (bw + 4)
            if v is None:
                b.append(f'<text x="{x + bw / 2:.1f}" y="{T + ph - 4}" text-anchor="middle" font-size="10" fill="{INK2}">&#8212;</text>')
                continue
            b.append(f'<rect x="{x:.1f}" y="{sy(v):.1f}" width="{bw:.1f}" height="{T + ph - sy(v):.1f}" rx="4" fill="{col}"/>')
            b.append(f'<text x="{x + bw / 2:.1f}" y="{sy(v) - 5:.1f}" text-anchor="middle" font-size="10" fill="{INK}">{v:.3f}</text>')
    b += legend(arms, L + pw + 20, T + 10)
    return svg(W, H, b, "Held-out bits per byte per arm")


SCREENS = [  # (folder, arm, what changed), in the order they were tried
    ("screen1/gamma_high", "A2", "bias step 0.01 (10x)"),
    ("screen2/gamma_mid", "A2b", "bias step 0.003 (3x)"),
    ("screen1/aux_loss", "A5", "balancing loss 0.001"),
    ("screen2/aux_loss_strong", "A5b", "balancing loss 0.01"),
    ("screen1/sample_window", "A4", "sampled routing, steps 0-200"),
    ("screen2/sample_window_bias", "A4b", "sampled routing + bias, steps 0-200"),
]


def chart_screens():
    W, L, R, T, rowh = 1000, 300, 170, 60, 30
    H = T + rowh * len(SCREENS) + 40
    pw = W - L - R
    sx = lambda v: L + v / 55 * pw
    b = [f'<text x="20" y="22" font-size="14" font-weight="600" fill="{INK}">Early-collapse screens (Colab T4): highest busiest share from step 25 until the screen stopped</text>']
    for v in (0, 10, 20, 30, 40, 50):
        b.append(f'<line x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{T - 4}" y2="{T + rowh * len(SCREENS)}" stroke="{GRID}"/>')
        b.append(f'<text x="{sx(v):.1f}" y="{T + rowh * len(SCREENS) + 18}" text-anchor="middle" fill="{INK2}">{v}%</text>')
    for i, (folder, arm, what) in enumerate(SCREENS):
        f = EVID / folder / "metrics.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        tr = [(r["step"], busiest(r)) for r in rows if "expert_load" in r and r["step"] >= 25]
        pk = max(tr, key=lambda t: t[1])
        fail = next((st for st, v in tr if v > LINE), None)
        y = T + i * rowh
        ok = fail is None
        col = "#eb6834" if ok else "#8a8984"
        b.append(f'<text x="{L - 10}" y="{y + rowh / 2 + 4}" text-anchor="end" fill="{INK}">{arm}: {what}</text>')
        b.append(f'<rect x="{L}" y="{y + 6}" width="{sx(pk[1]) - L:.1f}" height="{rowh - 12}" rx="4" fill="{col}"/>')
        verdict = f"pass to step {tr[-1][0]}" if ok else f"fail at step {fail}"
        b.append(f'<text x="{sx(pk[1]) + 6:.1f}" y="{y + rowh / 2 + 4}" fill="{INK}">{pk[1]:.1f}%: {verdict}</text>')
    b.append(f'<line x1="{sx(LINE):.1f}" x2="{sx(LINE):.1f}" y1="{T - 8}" y2="{T + rowh * len(SCREENS)}" stroke="{INK}" stroke-dasharray="5 4"/>')
    b.append(f'<text x="{sx(LINE) + 4:.1f}" y="{T - 10}" fill="{INK}">31.25% fail line</text>')
    return svg(W, H, b, "Early-collapse screens")


def table(data):
    o = ["# T3 router balance: results table", "",
         "Generated by `python teams/05-architecture/lab5/router_balance/charts.py` from the metrics in "
         "`jobs/evidence/2026-11-29-router-balance/`. One seed (1234), fp32, dry run 2's model and recipe. "
         "Layers counted from 1, experts from 0.", "",
         "| Arm | Run | Reached | Busiest share, highest from step 25 | Last logged step above 31.25% | Idle experts from step 300 (50+ steps at zero) | bpb 600 | bpb 1,200 | bpb 1,221 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for key, label, col in ARMS:
        if key not in data:
            o.append(f"| {label} | not run yet | | | | | | | |")
            continue
        sub, rows = data[key]
        seen = [r for r in rows if "expert_load" in r]
        tr = [(r["step"], busiest(r)) for r in seen if r["step"] >= 25]
        pk = max(tr, key=lambda t: t[1])
        above = [s for s, v in tr if v > LINE]
        runs = idle_runs(seen)
        idle = "; ".join(f"layer {l}, expert {e}: {a} to {z} ({'back in use' if bk else 'to the end'})" for l, e, a, z, bk in runs) or "none"
        ev = {r["step"]: r["val/bpb"] for r in rows if "val/bpb" in r}
        f = lambda s: f"{ev[s]:.3f}" if s in ev else "&#8212;"
        o.append(f"| {label} | {sub} | {seen[-1]['step']:,} | {pk[1]:.1f}% (step {pk[0]}) | {above[-1] if above else '**none**'} | {idle} | {f(600)} | {f(1200)} | {f(1221)} |")
    return "\n".join(o) + "\n"


# Evenness per layer (TSAI's ask: "Report the evenness percentage per layer over time"). Evenness of a layer at a step
# = the even share (6.25% with 16 experts, top-2) / the busiest expert's share, as a percentage: 100% is perfectly even;
# TSAI's fail line, one expert at 5 times the even share (31.25%), is evenness 20%.
EVEN_SHARE, FAIL_EVENNESS = 6.25, 20.0
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]  # light (uneven) to dark (even)
FAIL = "#d03b3b"


def layer_evenness(row):
    """Evenness (%) per layer at one logged step."""
    out = []
    for c in row["expert_load"]:
        total = sum(c)
        out.append(EVEN_SHARE / (max(c) / total * 100) * 100 if total else None)
    return out


def colour(ev):
    if ev is None:
        return "#ffffff"
    if ev < FAIL_EVENNESS:
        return FAIL
    k = min(len(RAMP) - 1, int((ev - FAIL_EVENNESS) / (100 - FAIL_EVENNESS) * len(RAMP)))
    return RAMP[k]


def chart_layers(data):
    """One heat map per arm: layers (rows) by logged step (columns), coloured by evenness; red = below 20% (failed)."""
    arms = [(k, l, c) for k, l, c in ARMS if k in data]
    W, L, R, T = 1000, 120, 30, 50
    cell_h, gap = 9, 34
    n_layers = len(next(r for r in data[arms[0][0]][1] if "expert_load" in r)["expert_load"])
    panel = cell_h * n_layers
    H = T + len(arms) * (panel + gap) + 90
    pw = W - L - R
    sx = lambda st: L + st / LAST * pw
    b = [f'<text x="20" y="22" font-size="14" font-weight="600" fill="{INK}">Evenness per layer over time: even share / busiest share (100% = perfectly even)</text>',
         f'<text x="20" y="40" fill="{INK2}" font-size="12">Red: below 20%, one expert at 5 times the even share or more (TSAI\'s fail line). Layers 1 to 8, top to bottom; one column per logged step (every 5 steps).</text>']
    y = T
    for key, label, col in arms:
        seen = [r for r in data[key][1] if "expert_load" in r]
        b.append(f'<text x="{L - 10}" y="{y + panel / 2 + 4}" text-anchor="end" fill="{INK}">{key}</text>')
        for r in seen:
            x0 = sx(r["step"])
            w = max(sx(r["step"] + LOAD_EVERY) - x0, 1)
            for li, ev in enumerate(layer_evenness(r)):
                b.append(f'<rect x="{x0:.1f}" y="{y + li * cell_h}" width="{w:.2f}" height="{cell_h - 1}" fill="{colour(ev)}"/>')
        last = seen[-1]["step"]
        if last < LAST - 10:
            b.append(f'<text x="{sx(last) + 6:.1f}" y="{y + panel / 2 + 4}" fill="{INK2}" font-size="11">run ends at step {last:,}</text>')
        y += panel + gap
    for st in (0, 200, 400, 600, 800, 1000, 1221):
        b.append(f'<text x="{sx(st):.1f}" y="{y - gap + 18}" text-anchor="middle" fill="{INK2}">{st:,}</text>')
    ly = y - gap + 36
    b.append(f'<text x="{L}" y="{ly + 10}" fill="{INK2}" font-size="12">evenness:</text>')
    x = L + 70
    b.append(f'<rect x="{x}" y="{ly}" width="26" height="12" fill="{FAIL}"/><text x="{x + 32}" y="{ly + 10}" fill="{INK}" font-size="12">below 20% (failed)</text>')
    x += 160
    for k, c in enumerate(RAMP):
        b.append(f'<rect x="{x + k * 26}" y="{ly}" width="26" height="12" fill="{c}"/>')
    b.append(f'<text x="{x}" y="{ly + 26}" fill="{INK2}" font-size="11">20%</text><text x="{x + 26 * len(RAMP)}" y="{ly + 26}" text-anchor="end" fill="{INK2}" font-size="11">100%</text>')
    return svg(W, H, b, "Evenness per layer over time, per arm")


def layer_table(data):
    """Per arm and layer: lowest evenness from step 25 (its step), logged steps below 20% from step 25, mean evenness over the last 200 steps."""
    o = ["", "## Evenness per layer", "",
         "Evenness = the even share (6.25%) / the busiest expert's share; 100% is perfectly even, below 20% fails TSAI's line. "
         "From step 25 (step 0's router is untrained).", ""]
    for key, label, col in ARMS:
        if key not in data:
            continue
        seen = [r for r in data[key][1] if "expert_load" in r]
        last = seen[-1]["step"]
        o += [f"**{label}** (to step {last:,})", "",
              "| Layer | Lowest evenness (step) | Logged steps below 20% | Mean evenness, last 200 steps |", "|---|---|---|---|"]
        for li in range(len(seen[0]["expert_load"])):
            tr = [(r["step"], layer_evenness(r)[li]) for r in seen if r["step"] >= 25]
            tr = [(st, ev) for st, ev in tr if ev is not None]
            lo = min(tr, key=lambda t: t[1])
            below = sum(ev < FAIL_EVENNESS for _, ev in tr)
            tail = [ev for st, ev in tr if st > last - 200]
            o.append(f"| {li + 1} | {lo[1]:.1f}% ({lo[0]}) | {below} | {sum(tail) / len(tail):.1f}% |")
        o.append("")
    return "\n".join(o) + "\n"


if __name__ == "__main__":
    data = {k: d for k, _, _ in ARMS if (d := load(k))}
    OUT.mkdir(exist_ok=True)
    (OUT / "busiest_share.svg").write_text(chart_busiest(data), encoding="utf-8")
    (OUT / "idle_experts.svg").write_text(chart_idle(data), encoding="utf-8")
    (OUT / "heldout_bpb.svg").write_text(chart_bpb(data), encoding="utf-8")
    (OUT / "screens.svg").write_text(chart_screens(), encoding="utf-8")
    (OUT / "evenness_per_layer.svg").write_text(chart_layers(data), encoding="utf-8")
    (OUT / "results.md").write_text(table(data) + layer_table(data), encoding="utf-8")
    print("arms:", {k: (v[0], v[1][-1]["step"]) for k, v in data.items()})
    print("written:", sorted(p.name for p in OUT.iterdir()))
