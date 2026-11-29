# The idle-expert Muon drift exists in Team 6's trainer too, and their own docstring says so

Team 09 / 05, `tanmays369`, 29 Nov 2026. Cross-team finding from the #875 investigation.

## The finding

#875 documents a Muon bug in Team 5's `harness/week2/optim.py`: `step()` skips a parameter only when
`p.grad is None`, so an **all-zero** gradient falls through to `zeropower_batched`, which renormalises by the
gradient norm and returns a full-size orthogonalised update. Measured: 50 zero-gradient steps move a 16×16 parameter
**2.78×** in norm.

**The same shape exists in `teams/06-performance/models/optim.py`** — Team 6's trainer, which is the one the real runs
use:

```python
# teams/06-performance/models/optim.py:331
if p.grad is None:
    continue
if kind == "muon":
    self._muon_step(p, p.grad, self.state[p], group)
```

No `count_nonzero()` check. And `_muon_step` at line 88 has the same `if p.grad is None: return` guard with nothing
for the zero case.

## Why it bites Team 6 specifically

Team 5's model builds the experts as `torch.stack([...])`, so an idle expert always contributes a row of zeros — the
bug fires on the default path.

**Team 6's model does not stack.** `teams/06-performance/models/moe.py` line 6: `experts` is a `ModuleList` of
`ExpertMLP`. With `dispatch="loop"` (the default, `config.py:66`) an expert that gets no tokens receives
`p.grad is None`, and the guard works correctly.

**But `moe.py`'s own docstring, line 19, says exactly where that stops being true:**

> `DISPATCH = {"loop", "sorted", "grouped"}: loop is the reference (default); sorted and grouped pack routes into a
> padded buffer (see their docstrings). **sorted gives idle experts zero gradients where loop leaves None.**`

**So the bug is present in Team 6's trainer on the `sorted` and `grouped` dispatch paths, and absent on `loop`.** The
documentation says so; the optimizer does not act on it. Anyone who switches to `sorted` for speed — which is the
whole reason it exists — silently gets the #875 behaviour on every idle expert, every step.

## What this means for the Lab 5 plan

1. **Any Muon speed comparison on `sorted` or `grouped` is measuring a different optimizer** than the one on `loop`.
   That matters for Adinath's post-#913 bench and for `speed_v1.md`, `kernels_dryrun2.md` and `gate2_proposal.md`,
   all of which discuss `sorted`.
2. **The brief already says router imbalance happens** — "some experts receive 0 to 3 tokens in some layers". So this
   is not a corner case; it is the expected steady state.
3. **It is one condition, in both files.** The guard Udit wrote for #919 is the fix:

    ```python
    if p.grad is None or (not p.grad.is_sparse and p.grad.count_nonzero() == 0):
        continue
    ```

## What I am not claiming

- **I have not measured the magnitude in Team 6's trainer.** I have measured it in #875's harness (2.78× over 50 idle
  steps, 16×16, CPU) and I have read Team 6's code and docstring. The magnitude in a real run depends on how long an
  expert stays idle, which depends on the router. **Not measured, and I will not imply it is.**
- **This is not a claim that Team 6's runs are wrong.** On `loop` they are not affected.
- **It is not my file to change.** Team 6 own `models/optim.py`; the `#913`/`#919` work is Udit's and Adinath's.

## What I would ask

One thing, from whoever owns `teams/06-performance/models/optim.py`: **add the zero-gradient guard to both
`_muon_step` and the `muon` branch of `step()`, and a test on the `sorted` dispatch** that an idle expert does not move.
That is the same fix as #919, in a second file, and it makes the `sorted` speed numbers comparable to `loop`.

If it is better to keep one implementation, the alternative is for Team 6 to import Team 5's optimizer — but that is a
larger decision than this note.

## Evidence

- `teams/06-performance/models/optim.py:88` and `:331` — `p.grad is None` only.
- `teams/06-performance/models/moe.py:19` — *"sorted gives idle experts zero gradients where loop leaves None."*
- `teams/06-performance/models/config.py:66` — `dispatch="loop"` default.
- `#875` — the measurement and the test, 2.78× drift over 50 zero-gradient steps.
- `#919` — the guard, from Udit.
