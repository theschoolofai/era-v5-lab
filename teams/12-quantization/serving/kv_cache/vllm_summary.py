#!/usr/bin/env python3
"""Summarize modal_vllm_kv.py's two outputs against the bf16 KV cache (`auto`): capacity, speed and drift.

    python vllm_summary.py vllm_capacity_speed.json vllm_drift.json --out results/vllm_summary.json

Speed: the median output tok/s over the timed repeats of each arm, with the min-max spread; speed_change compares
medians, and speed_change_range the slowest and fastest repeat of each arm against the other. Older one-run outputs
(no `runs`) are read as one repeat. All arms must record the same `bench_settings` (prompts, prompt tokens, output
tokens, max_model_len, gpu_memory_utilization); the summary stops if they differ.

--drift-note TEXT adds a top-level `drift_note` to the summary. Use it when the drift input is older than the capacity/speed
input (the 30 Nov speed repeats use the 26 Nov drift run): the note says which run the drift columns come from.

Drift, per document: ΔNLL = mean over positions of (-log p_quant(actual next token)) - (-log p_bf16(actual next token)),
and same top-1 = the share of positions where the rank-1 token is the same. Positions are aligned by index; position 0
has no log-prob and is skipped for every dtype. The summary holds these per-document numbers and counts only (no token
ids), so it can be committed; the two inputs cannot (per-position values on training text).
"""
from __future__ import annotations

import argparse, json, math, statistics
from pathlib import Path

BASE = 'auto'


def drift_rows(base: dict, other: dict) -> list[dict]:
    rows = []
    for b, q in zip(base['docs'], other['docs'], strict=True):
        if len(b['actual']) != len(q['actual']) or len(b['top1']) != len(q['top1']):
            raise SystemExit(f"{other['kv_dtype']}: a document has a different number of positions than {BASE}")
        n = len(b['actual'])
        rows.append(dict(positions=n,
                         dnll=sum(x - y for x, y in zip(b['actual'], q['actual'])) / n,
                         same_top1=sum(x == y for x, y in zip(b['top1'], q['top1'])) / n))
    return rows


def speed(r: dict) -> tuple[float, float, float, int]:
    """(median, min, max, repeats) output tok/s of one arm, from its timed `runs` when present; an older one-run
    output (no `runs`) counts as one repeat. Every run must have generated prompts x max_tokens tokens."""
    b = r['bench']
    runs = b.get('runs')
    if not runs:
        return b['tok_per_s'], b['tok_per_s'], b['tok_per_s'], 1
    settings = r.get('bench_settings')
    if settings and any(x['gen_tokens'] != settings['prompts'] * settings['max_tokens'] for x in runs):
        raise SystemExit(f"{r['kv_dtype']}: a timed run generated a different number of tokens than "
                         f"{settings['prompts']} x {settings['max_tokens']}")
    tps = [x['tok_per_s'] for x in runs]
    return round(statistics.median(tps), 1), min(tps), max(tps), len(tps)


def check_settings(cs: dict) -> dict | None:
    """The bench settings every arm shares, or None for older outputs that did not record them (all or none)."""
    got = {k: r.get('bench_settings') for k, r in cs.items()}
    if all(v is None for v in got.values()):
        return None
    if any(v is None for v in got.values()) or len({json.dumps(v, sort_keys=True) for v in got.values()}) != 1:
        raise SystemExit(f'capacity/speed: arms ran with different bench settings {got}')
    return next(iter(got.values()))


def check_same(rows: list[dict], key: str) -> str:
    """One value of `key` (gpu, vllm) across every arm of both inputs: arms run on different cards do not compare."""
    got = {r.get(key) for r in rows}
    if len(got) != 1:
        raise SystemExit(f'the arms ran with different {key}: {sorted(map(str, got))}')
    return got.pop()


def summarize(capacity_speed: list[dict], drift: list[dict], drift_note: str | None = None) -> dict:
    cs = {r['kv_dtype']: r for r in capacity_speed}
    dr = {r['kv_dtype']: r for r in drift}
    for name, d in (('capacity/speed', cs), ('drift', dr)):
        bad = {k: v['error'] for k, v in d.items() if 'error' in v}
        if bad or BASE not in d:
            raise SystemExit(f'{name}: missing {BASE} or failed dtypes {bad}')
    b = cs[BASE]
    every_arm = list(cs.values()) + list(dr.values())
    out = dict(vllm=check_same(every_arm, 'vllm'), gpu=check_same(every_arm, 'gpu'), chunk=dr[BASE].get('chunk'), base=BASE,
               bench_settings=check_settings(cs),
               **(dict(drift_note=drift_note) if drift_note else {}),   # no note: the summary keeps its earlier shape
               dtypes={})
    bm, bmin, bmax, _ = speed(b)
    for k, r in cs.items():
        m, lo, hi, n = speed(r)
        e = dict(kv_tokens=r['kv_tokens'], kv_ratio=round(r['kv_tokens'] / b['kv_tokens'], 3),
                 tok_per_s=m, tok_per_s_range=[lo, hi], repeats=n, speed_change=round(m / bm - 1, 3),
                 speed_change_range=[round(lo / bmax - 1, 3), round(hi / bmin - 1, 3)])
        if k != BASE and k in dr:
            rows = drift_rows(dr[BASE], dr[k])
            d = [x['dnll'] for x in rows]
            dm = sum(d) / len(d)
            se = math.sqrt(sum((x - dm) ** 2 for x in d) / (len(d) - 1) / len(d)) if len(d) > 1 else None   # across documents
            e['drift'] = dict(docs=len(rows), dnll_mean=round(dm, 5), dnll_se=None if se is None else round(se, 5),
                              docs_worse=sum(x > 0 for x in d),
                              same_top1=round(sum(x['same_top1'] * x['positions'] for x in rows) / sum(x['positions'] for x in rows), 4),
                              per_doc=[dict(dnll=round(x['dnll'], 5), same_top1=round(x['same_top1'], 4)) for x in rows])
        out['dtypes'][k] = e
    return out


def table(s: dict) -> str:
    lines = ['| `--kv-cache-dtype` | KV tokens | vs bf16 | tok/s, median (min–max); vs bf16 (range) | ΔNLL (s.e.) | docs worse | same top-1 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for k, e in s['dtypes'].items():
        d = e.get('drift')
        lo, hi = e['tok_per_s_range']
        clo, chi = e['speed_change_range']
        lines.append(f"| {k} | {e['kv_tokens']:,} | {e['kv_ratio']:.2f}× | {e['tok_per_s']:,} ({lo:,}–{hi:,}); "
                     f"{e['speed_change']:+.0%} ({clo:+.0%} to {chi:+.0%}), n={e['repeats']} | "
                     + (f"{d['dnll_mean']:+.4f} ({'n/a' if d['dnll_se'] is None else format(d['dnll_se'], '.4f')}) | {d['docs_worse']}/{d['docs']} | "
                        f"{100 * d['same_top1']:.1f}% |" if d else '| | |'))
    return '\n'.join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('capacity_speed', type=Path, help="modal_vllm_kv.py run()'s output")
    ap.add_argument('drift', type=Path, help="modal_vllm_kv.py drift()'s output")
    ap.add_argument('--out', type=Path)
    ap.add_argument('--drift-note', help='text for the summary\'s top-level `drift_note`: which run the drift columns are from')
    a = ap.parse_args()
    s = summarize(json.loads(a.capacity_speed.read_text()), json.loads(a.drift.read_text()), a.drift_note)
    print(table(s))
    if a.out:
        a.out.write_text(json.dumps(s, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
