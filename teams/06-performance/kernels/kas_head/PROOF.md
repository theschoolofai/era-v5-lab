# KAS v2 Head + Softcapped Cross-Entropy: Mathematical Proof & Gradient Derivation

This document gives the forward mathematics and hand derivation of every gradient for `teams/06-performance/kernels/kas_head/stream.py` (`kas_stream`), mapped line-by-line to the implementation. *(Vaibhav's `v10.py` Triton kernel mapping section is reserved below.)*

---

## 1. Notation & Shapes

| Symbol | Shape | Meaning |
|---|---|---|
| $h \in \mathbb{R}^{N \times d}$ | `[N, d]` | Input hidden states (or concatenated main + MTP hidden states in `kas_head_ce_multi`) |
| $y \in \{-100, 0, \dots, V-1\}^N$ | `[N]` | Target token IDs (`-100` = ignored) |
| $w \in \mathbb{R}_{\ge 0}^N$ | `[N]` | Per-token loss weight: $w_n = \frac{\alpha_k}{|\{i \in \text{head } k : y_i \neq -100\}|}$ if $y_n \neq -100$, else $0$ |
| $W_{\text{out}} \in \mathbb{R}^{d \times (C \cdot P)}$ | `[d, 64*32]` | KAS output projection ($C = 64$ channels, $P = 32$ byte positions) |
| $G \in \mathbb{R}^{B \times C}$ | `[256, 64]` | Frozen KAS byte-codec matrix ($B = 256$ byte values) |
| $Q \in \mathbb{R}^{(P \cdot B) \times d}$ | `[8192, d]` | Cell table: $Q_{p, b, d} = \sum_{c=0}^{C-1} (W_{\text{out}})_{d, c, p}\, G_{b, c}$ |
| $\beta \in \mathbb{R}^{P+1}$ | `[33]` | Learnable per-length scalar |
| $s_{\text{scale}} \in \mathbb{R}^{\sum_v L_v}$ | `[\sum L_v]` | Frozen $1/\sqrt{L_v}$ per-byte scale |
| $\gamma \in \mathbb{R}^{\sum_v L_v}$ | `[\sum L_v]` | Per-byte weight: $\gamma_j = s_{\text{scale}, j} \cdot \beta_{L_{v(j)}}$ |
| $U_{\text{tok}} \in \mathbb{R}^{V \times r}$, $C_{\text{tok}} \in \mathbb{R}^{r \times d}$ | `[V, r]`, `[r, d]` | Low-rank token residual (with optional vocabulary dropout mask $k_v \in \{0,1\}$) |
| $u \in \mathbb{R}^V$ | `[V]` | Unigram bias |
| $c > 0$ (or `None`) | scalar | Softcap value (`15.0` in V4; identity when `None`) |

---

## 2. Forward Pass (`stream.py`)

### 2.1 Cell Table & Per-Byte Weight Build — `stream.py:44-53`
Built **once** per `kas_head_ce_multi` call and shared across the main head and all MTP heads (`stream.py:186`):

$$Q_{p, b, d} = \sum_{c=0}^{C-1} (W_{\text{out}})_{d, c, p}\, G_{b, c} \quad (\text{\texttt{stream.py:50}})$$

$$\gamma_j = s_{\text{scale}, j} \cdot \beta_{L_{v(j)}} \quad (\text{\texttt{stream.py:51-52}})$$

### 2.2 Vocabulary Dropout on $U_{\text{tok}}$ — `stream.py:56-62`
In training mode with $p_{\text{drop}} > 0$ and mask $k \in \{0, 1\}^V$:

$$\tilde{U}_{\text{tok}, v} = U_{\text{tok}, v} \cdot \frac{k_v}{1 - p_{\text{drop}}} \quad (\text{\texttt{stream.py:62}})$$

### 2.3 Chunked Effective Weight $W^{(c)}$ — `stream.py:65-69`
The full vocabulary $V$ is partitioned into contiguous chunks $[v_0, v_1)$ of size $V_c \le \texttt{chunk}$ (`stream.py:127-129`). For each token $v \in [v_0, v_1)$ with byte-cell indices $\{i_j : j \in [\text{off}_v, \text{off}_{v+1})\}$:

$$W^{(c)}_{v - v_0, :} = \sum_{j = \text{off}_v}^{\text{off}_{v+1} - 1} \gamma_j\, Q_{i_j, :} + \tilde{U}_{\text{tok}, v, :}\, C_{\text{tok}} \in \mathbb{R}^{d} \quad (\text{\texttt{stream.py:66-69}})$$

The first term is computed by `F.embedding_bag(..., mode="sum", per_sample_weights=per_byte[b0:b1])` and added to $\tilde{U}_{\text{tok}}[v_0:v_1]\, C_{\text{tok}}$ via `torch.addmm`. Neither the full $[V, d]$ folded matrix nor the full $[N, V]$ logits matrix is ever materialized.

### 2.4 Pre-Cap Logits, Softcap, and Online Log-Sum-Exp — `stream.py:72-80, 123-136`
For chunk $c = [v_0, v_1)$:

$$a^{(c)}_{n, j} = \langle h_n, W^{(c)}_{j, :} \rangle + u_{v_0 + j} \quad (\text{\texttt{stream.py:74, 131}})$$

$$z^{(c)}_{n, j} = \phi(a^{(c)}_{n, j}) = \begin{cases} c \tanh(a^{(c)}_{n, j} / c) & \text{if } c > 0 \\ a^{(c)}_{n, j} & \text{if } c = \text{None} \end{cases} \quad (\text{\texttt{stream.py:75-76}})$$

Online `(max, sum-exp)` recurrence across chunks $c = 1, \dots, K$ (`stream.py:77-78`), initialized at $m^{(0)}_n = -\infty$, $s^{(0)}_n = 0$ (`stream.py:123-125`):

$$m^{(c)}_n = \max\!\left(m^{(c-1)}_n,\; \max_{j} z^{(c)}_{n, j}\right)$$

$$s^{(c)}_n = s^{(c-1)}_n \exp\!\left(m^{(c-1)}_n - m^{(c)}_n\right) + \sum_{j=0}^{V_c - 1} \exp\!\left(z^{(c)}_{n, j} - m^{(c)}_n\right)$$

**Inductive invariant:** $s^{(c)}_n \exp(m^{(c)}_n) = \sum_{v < v_1} \exp(z_{n, v})$. After the final chunk (`stream.py:133`):

$$\text{lse}_n = m^{(K)}_n + \log s^{(K)}_n = \log \sum_{v=0}^{V-1} \exp(z_{n, v})$$

The target logit $z_{n, y_n}$ is captured in the unique chunk where $v_0 \le y_n < v_1$ (`stream.py:79-80, 130`), and the scalar loss (`stream.py:136`) is:

$$L = \sum_{n=0}^{N-1} w_n \left(\text{lse}_n - z_{n, y_n}\right)$$

When all targets are ignored ($y_n = -100\;\forall n$), `valid` is all `False`, so $w_n = 0$ (`stream.py:176, 180`), `lse` is finite, `target` is $0$, and $L = 0$ with zero NaNs.

### 2.5 Target validation (TSAI F1) — `stream.py:177, 181-184`
A target is either `ignore_index` (`-100`) or in $[0, V)$. Anything else raises `ValueError` before the pass. Without the check, a stray $-1$ (the internal "no target" marker, `stream.py:179`) or a $y_n \ge V$ would never fall inside a chunk, so the token would keep its weight $w_n > 0$ with target logit $0$: $L$ would silently gain $w_n\,\text{lse}_n$. Test: `correctness/test_kas_stream.py::test_bad_targets_are_rejected` ($-1$, $-2$, $V$, $500000$).

---

## 3. Backward Pass & Hand Derivation (`stream.py:83-95, 139-166`)

Let $g = \frac{\partial \mathcal{L}}{\partial L}$ be the upstream scalar gradient and define $g_{w, n} = g \cdot w_n$ (`stream.py:151`).

### 3.1 Gradient w.r.t. Softcapped Logits $z_{n, v}$
Differentiating $L = \sum_n w_n \left(\log \sum_v e^{z_{n, v}} - z_{n, y_n}\right)$ with respect to $z_{n, v}$:

$$\frac{\partial \mathcal{L}}{\partial z_{n, v}} = g_{w, n} \left(\frac{e^{z_{n, v}}}{\sum_{v'} e^{z_{n, v'}}} - \mathbb{1}[v = y_n]\right) = g_{w, n} \left(\exp(z_{n, v} - \text{lse}_n) - \mathbb{1}[v = y_n]\right)$$

Using the saved $\text{lse}_n$ (`stream.py:134, 140`), each chunk recomputes $p^{(c)}_{n, j} = \exp(z^{(c)}_{n, j} - \text{lse}_n)$ in one pass with no second normalization (`stream.py:88-92`). When $y_n = -100$, `inside` is `False` (`y` was remapped to `-1` at `stream.py:179`) and $g_{w, n} = 0$, so $\frac{\partial \mathcal{L}}{\partial z_{n, v}} = 0$.

### 3.2 Chain Rule Through Softcap $\phi(a) = c \tanh(a / c)$
Let $t = \tanh(a / c)$. Since $\frac{d}{da}\left[c \tanh(a/c)\right] = c \cdot \frac{1}{c}(1 - \tanh^2(a/c)) = 1 - t^2$:

$$\frac{\partial \mathcal{L}}{\partial a^{(c)}_{n, j}} = \frac{\partial \mathcal{L}}{\partial z^{(c)}_{n, j}} \cdot \begin{cases} 1 - t^2 & \text{if } c > 0 \\ 1 & \text{if } c = \text{None} \end{cases} \quad (\text{\texttt{stream.py:87, 93-94}})$$

Denote this matrix by $P^{(c)} \in \mathbb{R}^{N \times V_c}$ (`p` returned at `stream.py:95`).

### 3.3 Gradient w.r.t. Unigram Bias $u$ — `stream.py:95, 159`
Since $a^{(c)}_{n, j} = \langle h_n, W^{(c)}_{j, :} \rangle + u_{v_0 + j}$:

$$\frac{\partial \mathcal{L}}{\partial u_{v_0 + j}} = \sum_{n=0}^{N-1} P^{(c)}_{n, j} = \texttt{p.sum(0)} \quad (\text{\texttt{stream.py:95, 159}})$$

### 3.4 Gradient w.r.t. Hidden States $h$ — `stream.py:161`
Summing over all vocabulary chunks $c$:

$$\frac{\partial \mathcal{L}}{\partial h} = \sum_{c=1}^{K} P^{(c)}\, W^{(c)} \in \mathbb{R}^{N \times d} \quad (\text{\texttt{stream.py:149, 161}})$$

### 3.5 Gradient w.r.t. Chunk Weight $W^{(c)}$ and Head Parameters — `stream.py:154-164`
For chunk $c$:

$$\frac{\partial \mathcal{L}}{\partial W^{(c)}} = (P^{(c)})^\top h \in \mathbb{R}^{V_c \times d} \quad (\text{\texttt{stream.py:163}})$$

Calling `W.backward(dW_c)` (`stream.py:163`) propagates $\frac{\partial \mathcal{L}}{\partial W^{(c)}}$ through `_chunk_weight` (`stream.py:65-69`) into the detached leaves `(Q, per_byte, tok_u, tok_c)` (`stream.py:146-147`):

1. **Low-rank residual $U_{\text{tok}}$ and $C_{\text{tok}}$:**
   $$\frac{\partial \mathcal{L}}{\partial \tilde{U}_{\text{tok}}[v_0:v_1]} = \frac{\partial \mathcal{L}}{\partial W^{(c)}}\, C_{\text{tok}}^\top, \qquad \frac{\partial \mathcal{L}}{\partial C_{\text{tok}}} = \sum_{c=1}^{K} \tilde{U}_{\text{tok}}[v_0:v_1]^\top \frac{\partial \mathcal{L}}{\partial W^{(c)}}$$
   Autograd outside `_StreamedKASCE` then multiplies by $\frac{k_v}{1 - p_{\text{drop}}}$ (`stream.py:62`) to obtain $\frac{\partial \mathcal{L}}{\partial U_{\text{tok}}}$.

2. **Cell table $Q$ and per-byte weights $\gamma$ (`embedding_bag`, `mode="sum"`):**
   Since $W^{(c)}_{v - v_0, :} = \sum_{j = \text{off}_v}^{\text{off}_{v+1}-1} \gamma_j\, Q_{i_j, :}$:
   $$\frac{\partial \mathcal{L}}{\partial Q_{i, :}} = \sum_{c=1}^{K} \sum_{v \in [v_0, v_1)} \sum_{j \in [\text{off}_v, \text{off}_{v+1}),\; i_j = i} \gamma_j\, \frac{\partial \mathcal{L}}{\partial W^{(c)}_{v - v_0, :}}$$
   $$\frac{\partial \mathcal{L}}{\partial \gamma_j} = \left\langle Q_{i_j, :},\; \frac{\partial \mathcal{L}}{\partial W^{(c)}_{v(j) - v_0, :}} \right\rangle$$

3. **$W_{\text{out}}$ and $\beta$ (via `build_table`, `stream.py:44-53`):**
   Autograd backpropagates $\frac{\partial \mathcal{L}}{\partial Q}$ through `einsum("dcp,bc->pbd", ...)` (`stream.py:50`) and $\frac{\partial \mathcal{L}}{\partial \gamma}$ through `per_byte = scales * beta[lengths_rep]` (`stream.py:51-52`):
   $$\frac{\partial \mathcal{L}}{\partial (W_{\text{out}})_{d, c, p}} = \sum_{b=0}^{B-1} \frac{\partial \mathcal{L}}{\partial Q_{p, b, d}}\, G_{b, c}, \qquad \frac{\partial \mathcal{L}}{\partial \beta_\ell} = \sum_{j : L_{v(j)} = \ell} s_{\text{scale}, j}\, \frac{\partial \mathcal{L}}{\partial \gamma_j}$$

### 3.6 Precision of the gradients (cf. TSAI F3)
With the default `compute_dtype=torch.bfloat16`, the matrix $P^{(c)}$ is cast to bf16 (`stream.py:95`) before the two GEMMs that use it: $dh = P^{(c)} W^{(c)}$ (`stream.py:161`) and $dW^{(c)} = (P^{(c)})^\top h$ (`stream.py:163`). $h$ and $W^{(c)}$ enter the forward GEMM in bf16 too (`stream.py:122, 131`). The accumulations ($m$, $s$, lse, the target logit, $dh$, $du$) stay fp32 (`stream.py:119, 123-125, 142, 149-151`). So the loss is within $10^{-4}$ of fp32 (the CUDA test's gate), but each gradient is only as accurate as a bf16 GEMM: the CUDA test gates them at $3 \times 10^{-2}$ relative (`correctness/test_kas_stream.py::test_compiled_bf16_on_cuda_meets_tsai_gates`), as for `kas_v10`. With `compute_dtype=torch.float64` the whole pass is fp64; the gradcheck uses that.

### 3.7 Determinism Guarantee
No atomic floating-point additions are used:
- Vocabulary chunks execute in fixed ascending order $v_0 = 0, \texttt{chunk}, 2\cdot\texttt{chunk}, \dots$ (`stream.py:127, 152`).
- `F.embedding_bag(..., mode="sum")` backward uses deterministic sort + segmented reduce (only `mode="max"` is non-deterministic in PyTorch).
- Verified bit-for-bit across two separate OS processes: sha256 of the loss and all six gradients (`correctness/test_kas_stream.py::test_determinism_across_two_processes`). On CUDA it runs the compiled bf16 path. It passed on an RTX 5070 Ti and an A100 (the Modal log on #1167); on a CPU-only machine it checks the fp32 path.

---

## 4. Verification Summary (`kas_stream`)
- **Finite-difference `torch.autograd.gradcheck` in `fp64`** on small odd shapes (`V=23, N=11, d=5, chunk=7`: a partial last chunk, one ignored target), over $h$ and all five head parameters, at `atol=1e-8, rtol=1e-6`. With softcap `15.0` it uses the full Jacobian; with `None`, gradcheck's fast mode. `W_out` is scaled so that logits reach $|z| \approx 10$, where the softcap is far from linear: `correctness/test_kas_stream.py::test_gradcheck_fp64_small_odd_shapes`.
- **The gradcheck catches a wrong backward:** with the softcap derivative $1 - t^2$ removed it fails (`test_gradcheck_catches_a_missing_softcap_derivative`). At $|z| \approx 1$ it did not, which is why the logits are scaled.
- **Edge cases:** all targets ignored (`-100`; loss 0, exactly zero gradients), small `N` (`N=7`), a whole ignored 64-token block (`[0:64]`), a whole dropped vocab chunk (`keep[10000:20000] = False`): `correctness/test_kas_stream.py::test_edge_*`. `kas_stream` has no token tiles; the tile cases matter for `kas_v10`.
- **Bad targets** ($-1$, $-2$, $V$, $500000$) raise (§2.5).
- **Cross-process determinism:** `correctness/test_kas_stream.py::test_determinism_across_two_processes`.
- **Rule 6 gradient coverage:** `correctness/test_kas_stream.py::test_gradient_coverage_every_head_parameter`.

---

## 5. `kas_v10` Triton Kernel (`v10.py`) — *(Vaibhav to fill in `v10.py:line` mapping)*
*(Reserved for `v10.py` forward/backward kernel mapping: cell-table build, tiled forward LSE, backward `dL/dh`, fixed-order cell-major reduction for `dQ` / `dper_byte` without atomics, and `d_tok_u` / `d_tok_c` / `d_unigram`.)*
