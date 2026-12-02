"""A8 (#1093): the router gate as a heat map, per seed and arm, in #892's style.

Rows: layers 1 to 8. Columns: every logged step (every 5 steps) from 25 to 1,221.
Colour: the busiest expert's share in that layer. Red = over TSAI's 31.25% line.
Each panel says how many checks (and layer-checks) are over the line, and the last step over it.

Reads the metrics files listed in jobs/evidence/2026-12-01-router-adamw/measures.py (both seeds);
writes results/router_gate_heatmap.svg and prints the counts.
"""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MP = HERE.parents[1] / "jobs" / "evidence" / "2026-12-01-router-adamw" / "measures.py"
spec = importlib.util.spec_from_file_location("measures", MP)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

OUT = HERE / "results"
LINE, EVERY, FROM, LAST = 31.25, 5, 25, 1221
INK, INK2, BG = "#1f1f1e", "#5c5b55", "#ffffff"
# Under the line: a light-to-mid blue ramp from the even share (12.5%) to the line. Over it: two reds.
UNDER = ["#eef4fb", "#d3e4f5", "#b3d0ee", "#8cb8e4", "#5e9bd6"]
OVER_LO, OVER_HI = "#f08a7e", "#c0392b"   # over 31.25%; 40% and over


def colour(s):
    if s > 40:
        return OVER_HI
    if s > LINE:
        return OVER_LO
    k = min(len(UNDER) - 1, max(0, int((s - 12.5) / (LINE - 12.5) * len(UNDER))))
    return UNDER[k]


def shares(row):
    return [M.share(c) * 100 for c in row["expert_load"]]


def panel_rows(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return [r for r in rows if "expert_load" in r and r["step"] >= FROM]


def main():
    # grouped by arm, seed 1234 above seed 1235
    flat = [(seed, arm, p) for seed, runs in M.RUNS.items() for arm, p in runs.items()]
    key = lambda arm: arm.split(" ")[0]
    order = ["A4b+A7", "A4b+A7x", "A4b+A8"]
    panels = [(seed, arm, panel_rows(p)) for k in order for seed, arm, p in flat if key(arm) == k]
    W, L, R, T = 1200, 250, 250, 84
    cell_h, gap, head = 11, 26, 40
    n_layers = len(panels[0][2][0]["expert_load"])
    ph = cell_h * n_layers
    H = T + len(panels) * (ph + gap) + len(order) * head + 60
    pw = W - L - R
    sx = lambda st: L + (st - FROM) / (LAST - FROM) * pw
    b = [f'<text x="20" y="24" font-size="15" font-weight="600" fill="{INK}">The router gate per layer: the busiest expert\'s share, every logged step from 25 to 1,221</text>',
         f'<text x="20" y="44" fill="{INK2}">Red: over TSAI\'s 31.25% line (dark red: 40% and over; 50% is the most with top-2 of 16). Blue: under it.</text>',
         f'<text x="20" y="60" fill="{INK2}">Layers 1 to 8, top to bottom. A4b samples routes for steps 0 to 200, so no arm crosses before step 205. Seed 1234\'s A4b+A7 is #892\'s 29 Nov run; seed 1235 trained all three side by side.</text>']
    y = T
    print("| Seed | Arm | Checks over 31.25% (of 240) | Layer-checks over (of 1,920) | Steps 201-450 | 451-800 | 801-1,221 | Last over |")
    print("|---|---|---|---|---|---|---|---|")
    names = {"A4b+A7": "A4b+A7: guard + row mask (recommended)", "A4b+A7x": "A4b+A7x: guard + exact mask (#892's proposal)",
             "A4b+A8": "A4b+A8: router on AdamW (not proposed)"}
    prev = None
    for seed, arm, rows in panels:
        if key(arm) != prev:
            prev = key(arm)
            if y > T:
                y -= gap / 2
            b.append(f'<line x1="20" y1="{y}" x2="{W - 20}" y2="{y}" stroke="{INK}" stroke-width="1.5"/>')
            b.append(f'<text x="20" y="{y + 20}" font-size="14" font-weight="600" fill="{INK}">{names[prev]}</text>')
            y += head
        over = [r["step"] for r in rows if max(shares(r)) > LINE]
        lay = sum(s > LINE for r in rows for s in shares(r))
        win = [sum(a <= s <= z for s in over) for a, z in ((201, 450), (451, 800), (801, 1221))]
        tot = [sum(a <= r["step"] <= z for r in rows) for a, z in ((201, 450), (451, 800), (801, 1221))]
        last = max(over) if over else None
        print(f"| {seed} | {arm} | {len(over)} | {lay} | {win[0]}/{tot[0]} | {win[1]}/{tot[1]} | {win[2]}/{tot[2]} | {last if last else 'never'} |")
        sub = "#892's 29 Nov run" if "#892" in arm else "side by side" if "1235" in seed else "this PR, 1 Dec"
        b.append(f'<text x="{L - 12}" y="{y + ph / 2 - 3}" text-anchor="end" font-weight="600" fill="{INK}">seed {seed.split()[1]}</text>')
        b.append(f'<text x="{L - 12}" y="{y + ph / 2 + 12}" text-anchor="end" fill="{INK2}" font-size="11">{sub}</text>')
        for li in range(n_layers):
            b.append(f'<text x="{L - 4}" y="{y + li * cell_h + cell_h - 2}" text-anchor="end" fill="{INK2}" font-size="8">{li + 1}</text>')
            # one rect per run of equal colour, to keep the file small
            cols = [(r["step"], colour(shares(r)[li])) for r in rows]
            i = 0
            while i < len(cols):
                j = i
                while j + 1 < len(cols) and cols[j + 1][1] == cols[i][1]:
                    j += 1
                x0, x1 = sx(cols[i][0]), sx(cols[j][0] + EVERY)
                b.append(f'<rect x="{x0:.1f}" y="{y + li * cell_h}" width="{x1 - x0:.1f}" height="{cell_h - 1}" fill="{cols[i][1]}"/>')
                i = j + 1
        if last:
            b.append(f'<line x1="{sx(last + EVERY):.1f}" y1="{y - 3}" x2="{sx(last + EVERY):.1f}" y2="{y + ph + 1}" stroke="{INK}" stroke-width="1" stroke-dasharray="3 2"/>')
        tx = W - R + 12
        b.append(f'<text x="{tx}" y="{y + ph / 2 - 3}" fill="{INK}">{len(over)} of {len(rows)} checks over</text>')
        b.append(f'<text x="{tx}" y="{y + ph / 2 + 12}" fill="{INK2}" font-size="11">last over: {"step " + format(last, ",") if last else "never"}</text>')
        y += ph + gap
    for st in (25, 200, 450, 600, 800, 1000, 1221):
        b.append(f'<text x="{sx(st):.1f}" y="{y - gap + 16}" text-anchor="middle" fill="{INK2}">{st:,}</text>')
    ly = y - gap + 34
    x = L
    for c, t in ((UNDER[0], "12.5% (even)"), (UNDER[-1], "under 31.25%"), (OVER_LO, "31.25% to 40%"), (OVER_HI, "40% and over")):
        b.append(f'<rect x="{x}" y="{ly}" width="22" height="12" fill="{c}"/><text x="{x + 28}" y="{ly + 10}" fill="{INK}">{t}</text>')
        x += 150
    b.append(f'<line x1="{x + 10}" y1="{ly - 2}" x2="{x + 10}" y2="{ly + 14}" stroke="{INK}" stroke-dasharray="3 2"/><text x="{x + 18}" y="{ly + 10}" fill="{INK}">last check over the line</text>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           f'font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="12" role="img" aria-label="Router gate heat map per seed and arm">'
           f'<rect width="{W}" height="{H}" fill="{BG}"/>' + "".join(b) + "</svg>")
    OUT.mkdir(exist_ok=True)
    (OUT / "router_gate_heatmap.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
