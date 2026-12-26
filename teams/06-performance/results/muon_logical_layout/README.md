# KASInput layout item 3 (Muon): diagnosis and default-layout check (EXPERIMENTAL)

CPU, fp32, torch 2.15.0. Commands from `teams/06-performance`; `<main>` is a checkout of class main `fed6faa5` (its `teams/06-performance`).

**Diagnosis** (`diagnose_main.log`, `diagnose_main.json`), measured: polar_muon_adamw on main, one fresh-state step on W and on its stored transpose (no flag), 3 seeds.

    python perfkit/muon_layout_probe.py diagnose --big --code-root <main> --json results/muon_logical_layout/diagnose_main.json

| Shape | Row equalization | Step ratio | Direction difference |
|---|---|---|---|
| [16, 32] | on (main) | 1.41421 | 0.139 to 0.154 |
| [16, 32] | off | 1.41421 | 7.8e-6 to 9.7e-6 |
| [4096, 8192] | on (main) | 1.41422 to 1.41424 | 9.75e-3 to 9.85e-3 |
| [4096, 8192] | off | 1.41421 to 1.41424 | 1.40e-4 to 1.42e-4 |

With equalization off, only the max(1, rows/cols)**0.5 scale (sqrt(2)) is left, so the row equalization causes the direction change. The 1.4e-4 at [4096, 8192] with equalization off is fp32 rounding (the Polar iterations multiply in the other order). These are random Gaussian gradients, whose rows have nearly equal norms, so 9.8e-3 is not a bound for real gradients.

**Default layout bit-equal to main** (`hash_main.log`, `hash_branch.log`, `*.json`), measured: no parameter carries logical_transpose; 3 steps of muon and polar_muon_adamw, loop and batched, weight decay 0.1; sha256 of the final weights.

    python perfkit/muon_layout_probe.py hash --code-root <main> --json results/muon_logical_layout/hash_main.json
    python perfkit/muon_layout_probe.py hash --json results/muon_logical_layout/hash_branch.json

The four hashes are the same on main (`models/optim.py` sha256 146d01d3...) and on this branch.

Fix with the flag: `correctness/test_optim_logical_transpose.py` (Q.T equals W bit for bit, CPU fp32).
