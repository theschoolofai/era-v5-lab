"""T4 (#893), X18: what runs we already have say about clipping, spikes and evaluation wobble (30 Nov).

No training. Dry run 2 (#869) and T3's router-balance runs (#892) all use the recipe T4 proposes to keep (Muon 0.006,
AdamW 0.001, WSD 5% / flat / 10% decay, gradient clip 1.0) on dry run 2's model; only the router settings differ. Per run:
  - clipped steps: how many, how many by step 200 (the warm-up and the early collapse) and after
  - gradient norm before clipping: the largest, the largest after step 200, the median after step 200
  - loss spikes: steps whose training loss is above the mean of the previous 20 steps by more than 0.5 nats
  - held-out wobble: the largest change in held-out bits per byte between two evaluations after step 100

    python teams/05-architecture/lab5/recipe_and_gates/recipe_evidence.py <name>=<metrics.jsonl> ...

Prints a markdown table.
"""
import json
import statistics
import sys

SPIKE = 0.5


def rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def summarize(path):
    r = rows(path)
    t = {x["step"]: x for x in r if "loss_ntp" in x and "gradient_norm" in x}
    steps = sorted(t)
    clip = [s for s in steps if t[s].get("gradient_clipping_applied")]
    g_late = [t[s]["gradient_norm"] for s in steps if s > 200]
    loss = [t[s]["loss_ntp"] for s in steps]
    spikes = [steps[i] for i in range(20, len(steps)) if loss[i] - sum(loss[i - 20:i]) / 20 > SPIKE]
    ev = [(x["step"], x["val/bpb"]) for x in r if "val/bpb" in x]
    ev = sorted(dict(ev).items())
    wob = [abs(b2 - b1) for (s1, b1), (s2, b2) in zip(ev, ev[1:]) if s1 > 100]
    return dict(steps=steps[-1] if steps else 0, clipped=len(clip), clipped_by_200=sum(1 for s in clip if s <= 200),
                clipped_after_200=sum(1 for s in clip if s > 200), last_clip=clip[-1] if clip else None,
                gmax=max((t[s]["gradient_norm"] for s in steps), default=float("nan")),
                gmax_late=max(g_late, default=float("nan")), gmed_late=statistics.median(g_late) if g_late else float("nan"),
                spikes=len(spikes), spike_steps=spikes[:5], evals=len(ev), wobble=max(wob, default=float("nan")))


def main(argv):
    print("| Run | Steps | Clipped (by 200 / after) | Last clipped step | Largest grad norm (after 200) | Median grad norm after 200 | Loss spikes (> 0.5 over the last 20) | Held-out evaluations | Largest change between evaluations after step 100 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for a in argv:
        name, path = a.split("=", 1)
        s = summarize(path)
        print(f"| {name} | {s['steps']} | {s['clipped']} ({s['clipped_by_200']} / {s['clipped_after_200']}) | {s['last_clip']} | "
              f"{s['gmax']:.1f} ({s['gmax_late']:.2f}) | {s['gmed_late']:.2f} | {s['spikes']}{' ' + str(s['spike_steps']) if s['spikes'] else ''} | "
              f"{s['evals']} | {s['wobble']:.3f} |")


if __name__ == "__main__":
    main(sys.argv[1:])
