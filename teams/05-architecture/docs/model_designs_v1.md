# G5 design task 2 — two sparse model designs

`tanmays369`, 29 Nov 2026. **Approach note**, published before the build, as TSAI asked for on #890.

**The two designs, named up front so a reader knows what this file is about:**

- **A1 — a design example at the 30 B brief.** `d=3072, L=32, E=128, top-8, d_ex=768, head dim 128` →
  **29.73 B total / 2.55 B active (8.6 %)**, 64.6 GB fp32 per GPU with Muon resident, **fits** 8×80 GB.
- **B3 — a design example at the 100 B brief.** `d=4096, L=40, E=256, top-6, d_ex=768, n_head=32, head dim 128` →
  **98.38 B / 4.01 B (4.1 %)**, 167.6 GB resident, **does not fit** 8×80 GB in FP32; needs bf16 and offload.

**Counts verified against `harness/sizing.py` (29 Nov, after @asraj's evidence-list check).** The first version of
this note was wrong, and the evidence list caught it. My script omitted three groups the toolkit counts: the KAS head's
`β + V + 64V + 64d` terms, the two per-block RMSNorms plus the final one, and the router. It also used `V = 152064`
where `sizing.py` uses `131072`.

Corrected, the two now agree **to the parameter**:

| Design | earlier (wrong) | **verified** | `sizing.py` |
|---|---|---|---|
| A1 | 29.71 B / 2.53 B (8.5 %) | **29.73 B / 2.55 B (8.6 %)** | 29,729,754,145 / 2,550,664,225 — identical |
| B3 | 98.33 B / 3.96 B (4.0 %) | **98.38 B / 4.01 B (4.1 %)** | 98,382,319,649 / 4,010,479,649 — identical |

Checked by running both counters on the same shapes and asserting equality on the exact integers, not by comparing
rounded billions. The conclusions are unchanged: **B3 still does not fit 8×80 GB in FP32**, and **B3's 4.1 % is
still outside the brief's 2–3 % active band.**

**Neither is a production size.** The brief asks for a 30 B design and a 100 B design; these are worked examples of
each. **The model size is open and TSAI sets it.** A plan does not name a production scale.

Companion to `model_study_table.md` (§ numbers there are the reference set this builds on).

**Head dim is derived, not chosen.** `model.py` (`GQA.__init__`) sets `self.d = w // self.nh`, so both designs land on
**128** as a consequence of their width and head count, not by preference: A1 is `3072/24`, and B3 is `4096/32`, both 128. An earlier revision of this file said B3 was head dim 64 (98.16–98.85 B depending on the rest of
the shape). **That was wrong and is superseded**: at `n_head=64` B3 would be head dim 64, and switching to 32 costs
0.2 % of parameters and changes no conclusion, so the two designs share an attention shape.

## 1. The two hard constraints, stated first

**Constraint 1 — in FP32, a 100B model does not fit 8×80 GB at all.**
The trainer keeps FP32 parameters and gradients and autocasts the computation. With full ZeRO-3 sharding and
Muon's single 4 B/param buffer:

| Design | total | fp32 resident | fp32 + optimizer offload | bf16 + optimizer offload |
|---|---:|---:|---:|---:|
| **A1** | 29.73 B | **64.6 GB** ✅ | 49.7 GB ✅ | 34.9 GB ✅ |
| **B3** | 98.38 B | **167.6 GB** ❌ | **118.4 GB** ❌ | 69.2 GB ✅ |

**A1 fits as-is. B3 fits only if weights and gradients are bf16 *and* the optimizer state is offloaded to host
memory, which needs 394 GB of CPU RAM** (787 GB with AdamW). Optimizer offload alone is *not* sufficient — the
dtype is the blocker. That has to be settled before B3 is treated as buildable. **Note:** Team 7 has not decided this — their own Lab 5 split lists *"Memory budget + fit more (design 1, 2)"* as **open, to be assigned** (28 Nov 12:03), and no message in G7 mentions fp32 vs bf16. So this is an unowned question, not a Team 7 decision to check.

Maximum that fits 8×80 GB in FP32 with Muon resident, over the 20 GB activation reserve: **about 40 B**
(40 B → 80.0 GB exactly). That supersedes the ~60 B I wrote earlier, which assumed bf16.

**Constraint 2 — 100 B at 2–3 % active has less compute per token than 30 B at 10 %.**
100 B × 2–3 % = **2.0–3.0 B active**; 30 B × 10 % = **3.0 B active**. Design (b) is therefore *not* "a bigger
model" in the compute sense — it is the same per-token cost with 3× the memory. Its only justification is
**stored capacity** (more knowledge at equal FLOPs). That is a legitimate MoE argument, but it must be stated,
because a reviewer will otherwise read (b) as the more expensive model.

---

## 2. Design (a) — ~30 B at 8–10 % active

### The obvious candidate is a copy, so I rejected it

The parameter sweep's only combination that lands exactly on 30 B / 8–10 % with 8-GPU-divisible experts is:
`d=2048, L=48, E=128, k=8, d_ex=768` → 30.17 B / 2.99 B (9.9 %).

That is **Qwen3-30B-A3B to the decimal** (30.21 B / 3.03 B, 10.0 %). Reproducing an existing model is not a
design, so the recommendation is deliberately shaped differently.

### Recommended: **A1 — wider and shallower**

| Field | Value |
|---|---|
| layers | **32** |
| width | **3072** |
| attention | GQA, 24 Q / 4 KV heads, head dim 128 |
| routed experts | **128** (16 per GPU) |
| active experts (top-k) | **8** |
| expert width | 768 |
| shared experts | 0 |
| vocab | 131,072 (p1536) |
| **total / active** | **29.73 B / 2.55 B (8.6 %)** — G5 sizing formula |
| D_crit at W=3072 | 34 → **L/D_crit = 0.93** (just inside) |
| memory/GPU | **64.6 GB fp32 resident** (was 50.1 GB under the wrong bf16 assumption) |

**Why this shape and not Qwen3's:** the Depth Delusion paper's central result is that width should grow ~2.8×
faster than depth (`D* ∝ C^0.12`, `W* ∝ C^0.34`). At equal parameter budget, holding Qwen3's 48 layers at
`d=2048` sits at `L/D_crit = 48/29 = 1.66`, i.e. **66 % past the critical depth**. A1 sits at **0.93** — inside
it. If the paper's finding holds at our scale, A1 should reach a lower loss for the same parameters; if it does
not, that is a publishable negative result and the brief explicitly asks for those.

**One alternative, if A1 fails a smoke test:** (the earlier A2, 64 experts at 1536, is arithmetically identical to A1 — 64×1536 = 128×768 — so it is not a real alternative and is dropped.)

| | shape | total / active | act % | D_crit | L/D_crit | mem/GPU | what it tests |
|---|---|---|---|---|---|---|---|
| **A3** | d=2560, L=40, E=128, k=8, d_ex=768 | 30.86 B / 2.55 B | 8.3 | 32 | 1.27 | 66.3 GB | a middle point between A1 and Qwen3's shape |

**Experts per GPU (constraint: expert count divides evenly over 8):**
`E=64 → 8/GPU`, `E=96 → 12`, `E=128 → 16`, `E=192 → 24`, `E=256 → 32`, `E=384 → 48`, `E=512 → 64`. All three
designs use E ∈ {64, 128}, both divisible.

---

## 3. Design (b) — ~100 B at 2–3 % active

### Recommendation: **B3**, and it needs optimizer offload

| Field | Value |
|---|---|
| layers | **40** |
| width | **4096** |
| attention | GQA, **32 Q / 8 KV heads**, head dim 128 (`n_head=32`, `d // n_head = 128`) |
| routed experts | **256** (32 per GPU) |
| active experts (top-k) | **6** |
| expert width | 768 |
| shared experts | 0 |
| vocab | 131,072 |
| **total / active** | **98.38 B / 4.01 B (4.1 %)** — G5 sizing formula, **head dim 128** (`n_head=32`) |
| D_crit at W=4096 | 39 → **L/D_crit = 1.03** |
| memory/GPU | **167.6 GB fp32 resident** ❌; **118.4 GB with the optimizer offloaded** ❌; **69.2 GB only if weights and grads are bf16** ✅ |
| CPU RAM for optimizer | **394 GB** (Muon) / 787 GB (AdamW) |

### The brief's 2–3 % cannot be met at 100 B without a different trade

Every 100 B combination I could build with this parameterisation lands at **3.6–6.4 % active** (before the KAS
correction; 3.9–6.4 % after it), never inside 2–3 %. The reason is arithmetic: to reach 100 B total at 2.5 % the model needs **2.5 B active**, and with
`d=4096` the embedding + attention alone contribute ~1.0 B of that, leaving very little for experts. Reaching
2–3 % at 100 B requires either a much narrower model with far more experts, or counting the embedding as
inactive.

**So design (b) is presented at 3.9 % active, which is *above* the brief's 2–3 % band — stated rather than hidden.**
If 2–3 % is mandatory, the honest alternative is the Qwen3-Next shape (d=2048, 512 experts, k=10 → 78.5 B /
2.73 B = 3.5 %), which is closer to the target but is again a copy of an existing model. **On the corrected KAS
sizing, B3's active ratio is 4.01 B of 98.38 B.**

| | shape | total / active | act % | D_crit | L/D_crit | FP32 resident per GPU | CPU RAM if offloaded |
|---|---|---|---|---|---|---|---|
| **B3 (recommended)** | d=4096, L=40, E=256, k=6, d_ex=768, **n_head=32, n_kv=8** | 98.38 B / 4.01 B | **4.1** | 39 | 1.03 | **167.6 GB** ❌ | 394 GB |
| B2 | d=3072, L=64, E=256, k=6, d_ex=1024, **n_head=24, n_kv=8** | **156.30 B / 5.31 B** | 3.4 | 34 | 1.88 | 254.5 GB ❌ | 625 GB |
| B1 | d=4096, L=48, E=256, k=6, d_ex=1280, **n_head=32, n_kv=8** | **195.36 B / 6.62 B** | 3.4 | 39 | 1.23 | 313.0 GB ❌ | 781 GB |

B1 and B2 **do not fit even with offload** and are recorded as rejected. Both are now computed with
`harness/sizing.py`, not with my own script — the earlier figures in this table (157.84 / 6.85 and 197.43 / 8.69)
were from that script before its KAS, norms and router terms were corrected, and were wrong by 1–2 B on the total
and 1.5–2 B on the active count.

---

## 4. What has to be true for either design to be built

| Requirement | For (a) | For (b) | Who confirms |
|---|---|---|---|
| 8 × 80 GB node, full ZeRO-3 | ✅ 50 GB/GPU | ✅ 70 GB/GPU with offload | Team 7 |
| Optimizer state offload to host | not needed | **required, 394 GB RAM, and only with bf16 weights+grads** | **unowned** — Team 7's own Lab 5 split lists "Memory budget + fit more (design 1, 2)" as *open, Suresh to assign* (28 Nov 12:03). No dtype decision exists yet. |
| Expert count divisible by 8 | ✅ 16/GPU | ✅ 32/GPU | arithmetic |
| KV cache at 2,048 context | **A1: 2 × 4 KV × 128 × 32 layers = 32,768 values/token (64 KB bf16)**; **B3: 2 × 8 KV × 128 × 40 layers = 81,920 values/token (160 KB bf16)** — values per token across all layers | B3 is 2.5× A1 | Team 9 (memory budget) |
| Packed-row format with document mask | needed by both | needed by both | Team 5 task 1 (Deepjyoti) |
| Token count from corpus-v1 | still unknown | still unknown | Team 1 |

**Note on KV:** the figures above are parameter counts, not decode cost. GQA 24/4 at `d=3072` stores
`2 × 4 × 128 = 1,024` elements per token per layer (same as Qwen3-30B), so (a) has no KV disadvantage versus
the reference. (b) is **32 Q / 8 KV at head dim 128**, so it stores **2 × 8 × 128 = 2,048 values per token per layer**
— 81,920 across 40 layers, 160 KB per token in bf16. At `n_head=64` the head dim would be 64, so the per-layer cache
would **halve**, not double. The long-context claim must
be checked against it.

---

## 5. What I am **not** claiming

- These are **parameter-budget designs, not trained models.** No loss number exists for either. Task 6
  ("architecture discovery at 49M–100M") is what would test the shape claims cheaply, and the A1-vs-Qwen3-shape
  comparison is exactly the experiment to run there.
- The Depth Delusion critical-depth rule is used as a **design prior**, not a law — §3 of the study table shows
  every production MoE is 11–55 layers past it at its own width, so the rule clearly does not extrapolate to MoE
  unchanged. A1 is placed inside it deliberately; that is a bet, and it is falsifiable.
- The head dim is **derived as `d // n_head`** (`model.py`, `GQA.__init__`), not chosen. Both designs land on
  **128**: A1 is `3072 // 24 = 128` and B3 is `4096 // 32 = 128`. An earlier revision of this note said B3
  was head dim 64 (98.85 B); that was wrong and is corrected here — B3 is **98.38 B / 4.01 B**.

---

## 6. How to reproduce every number here

Both tables are produced by one script each, from config files fetched at the pinned Hub revisions. No number in
this note is hand-computed.

```bash
# study table (task 1)
mkdir -p configs-cache
for m in Qwen/Qwen3-30B-A3B Qwen/Qwen3-235B-A22B Qwen/Qwen3-Next-80B-A3B-Thinking \
         deepseek-ai/DeepSeek-V3 deepseek-ai/DeepSeek-V3.2 zai-org/GLM-4.5 \
         MiniMaxAI/MiniMax-M2 moonshotai/Kimi-K2-Instruct; do
  curl -sL "https://huggingface.co/$m/raw/main/config.json" \
       -o "configs-cache/$(echo $m | tr / _).json"
done
python teams/05-architecture/scripts/model_study_table.py configs-cache

# the two designs (task 2)
python teams/05-architecture/scripts/model_design_search.py
```

`model_design_search.py` needs no downloads. Measured on `tanmays369`, Apple M1 Pro, 32 GB, macOS 26.6.2,
Python 3.12.9, 29 Nov 2026: study table reproduces Qwen3-30B-A3B `30.21 B / 3.03 B`, DeepSeek-V3
`671.12 B / 37.64 B`, GLM-4.5 `351.95 B / 32.78 B`. **This is an agreement check, not proof the formula is
right** — the study-table script applies one formula to every model and does not count the untied head, the
routers or MLA, and DeepSeek-V3 lands near 671 B partly because those omissions cancel. `model_study_table.md`
says the same. For anything that matters, use `harness/sizing.py`. Design table reproduces A1 `29.73 B / 2.55 B` (64.6 GB fp32 resident, fits) and B3
`98.38 B / 4.01 B` (167.6 GB resident, 118.4 GB offloaded — does not fit 8×80 GB without bf16).

**Measured vs estimate:** every parameter count and memory figure here is **computed from config**, not measured on
a GPU. The one measured input is the 20 GB activation reserve, which is an assumption, not a measurement.

---

## 7. Deliverable status

| Item | Status |
|---|---|
| Study table (task 1) | ✅ `teams/05-architecture/docs/model_study_table.md` |
| Two designs (task 2) | ✅ this file |
| Experts-per-GPU arithmetic | ✅ §2–3 |
| Memory feasibility | ✅ §1, §4 — **100 B needs bf16 *and* offload (394 GB RAM); in FP32 it does not fit at all** |
| Reproduction commands | ✅ §6 |
| Smoke test at 49M–100M to test the shape | ⬜ task 6, not started — Shivanshu owns task 6 |
| PR to upstream | 🟡 **#906, open (was draft), awaiting Udit's review** |
