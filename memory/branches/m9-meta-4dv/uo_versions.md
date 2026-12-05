# UO (unsupervised student optimizer) — versions and their differences (branch m9-meta-4dv, 2026-12-05)

UO = learned update rule x^{k+1} = x^k + Δ_θ, trained without the truth (J-based loss; the L-BFGS teacher may enter
the TRAINING loss only); at inference the learner runs alone. Columns: A x,k / B x,k,obs / C x,∇J,k / D x,∇J,k,obs /
E x,∇J,k,L-BFGS memory. Registry: src/dameta/meta/m9_grid.py (grid v1 = CELLS; grid v2 / v3 = GRID_V2 block, active
when M9_OBS ends with _fg).

## 1. Version list

| version | dates | cells | code path | network | status |
|---|---|---|---|---|---|
| v1 | 2026-11-30 → 12-01 (data _o40, truth-model first guess) | UO-A/B: M5 cell 3 greedy; UO-C/D: unsupervised delta (M5); UO-E not run | A/B `meta_greedy.py`; C/D `meta_b_free.py` | A/B `FreeUpdateNet`; C/D `DirectNet` (hidden 32) | superseded (old data) |
| v2 raw J | 2026-12-02 (data _o40_fg) | UO-A..D | `meta_greedy.py` (loss raw) | `FreeUpdateNet` 2×64 | archived `tmp/archive/m9_uo_rawJ/` (misread: raw J was meant for UR only) |
| v2 hybrid | 2026-12-02 → 12-03 | UO-A..D | `meta_greedy.py` (`episode_hybrid`) | `FreeUpdateNet` 2×64 | A/B current; C/D archived `tmp/archive/m9_v2_free/` |
| UO-C(a) | 2026-12-03 | UO-Ca | v2 hybrid + `greedy.prev_input=true` | `FreeUpdateNet` + d inputs | current row (on the v2 base) |
| v3 | 2026-12-04 | UO-C/D/E | `meta_b_free.py` (`variant=delta`) | C/D `DirectNet` 2×64; E `HistMLPNet` 2×64 | current |
| UO-C(y) | 2026-12-04 → 12-05 | UO-Cy | v2 hybrid + `greedy.prev_input=true greedy.prev_kind=grad_diff` | `FreeUpdateNet` + d inputs | current row (on the v2 base) |

## 2. Loss and training

| version | loss | teacher in training | budget / selection |
|---|---|---|---|
| v1 A/B | greedy ratio J(x − Δ_θ) / J(x), one step ahead | no | 3 epochs, episodes 100 it × 100 cases, best epoch = median J(x^10) |
| v1 C/D, v3 C/D/E | hybrid: 2.5 ⟨g^k, D^{k−1}(θ)⟩ / ⟨g^{k−1}, f^{k−1}⟩ + 0.1 ‖D − (−f)‖² / ‖f‖² + 1e-4 reg (chain rule through the stored previous move) | yes: alignment target f, l_perf denominator, l0 magnitude init | 10 epochs, episodes 20 it × 100 cases, best epoch = q90 J(x^10) over 200 val |
| v2 raw J | J(x − Δ_θ), one step ahead, no normalisation | no | as v2 hybrid |
| v2 hybrid, C(a), C(y) | same hybrid loss as v1 C/D (`episode_hybrid`) | yes: alignment + denominator (no l0) | 10 epochs, episodes 20 it × 100 cases, q90 J(x^10) over 200 val |

The gradient enters the hybrid loss in every column; the network INPUT gets it only in C/D/E (and C(a), C(y)).

## 3. Network input and output law (same MLP body everywhere in v2 / v3: n_layers × [Linear 64 + SiLU] + emb(k))

All inputs are plain concatenation into the MLP; the only embedding is emb(k) = Linear(1→8)·SiLU·Linear(8→8) on
log(1 + k). d = 3 (strong) or 15 (weak, 5 obs). x_std = (x − μ)/σ from the train first guesses; g_std = g / RMS(g)
per block (x0 | η): direction only, the gradient magnitude is removed.

| version | input | width (strong / weak) | output law |
|---|---|---|---|
| A/B (v1, v2) | x_std [, obs] , emb(k) | 11 / 23 (A) | Δ = 0.1 σ_clim · 5 tanh(head/5), absolute, zero-init (untrained = no move) |
| v2 C/D | x_std, g_std [, obs], emb(k) | 14 / 38 (C) | same absolute law |
| UO-C(a) | + previous move s^{k−1} / (0.1 σ_clim) (zero at k = 0) | 17 / 53 | same absolute law |
| UO-C(y) | + y = (g^k − g^{k−1}) / max(RMS g^k, RMS g^{k−1}) per block (zero at k = 0, no flag) | 17 / 53 | same absolute law |
| v1 / v3 C/D (`DirectNet`) | x_std, g_std [, obs], emb(k) | 14 / 38 (C) | v = g_std + head_dir; u_b = exp(l0_b + 10 tanh(head_mag/10)) v_b / RMS(v_b); Δ = −RMS_b(g) u, K = 20 inner sub-steps (state re-evaluated) |
| v3 E (`HistMLPNet`) | x_std, g_std, b/RMS b, asinh(S/RMS b) (10 d), asinh(Y/RMS g) (10 d), flags (10), emb(k) | 87 / 363 | v = b_std + head_dir; same log-magnitude head; Δ = RMS_b(b) u; b = −H g (L-BFGS two-loop over the same memory) |

Memory of v3 E: the 10 most recent own pairs s_i = x^{i+1} − x^i, y_i = g^{i+1} − g^i in fixed slots (oldest → newest,
FIFO); a pair with s·y ≤ 1e-10 |s||y| is zeroed (as L-BFGS), empty slots = zero rows with flag 0. No per-pair encoder,
no attention, no weight sharing across slots.

## 4. Inference safeguards

| version | step size | safeguard | first iteration | cost |
|---|---|---|---|---|
| A/B | absolute (0.1 σ_clim scale) | none | learner | 1 fwd / iter (stopping rule) |
| v2 C/D, C(a), C(y) | absolute, independent of ‖g‖ | none (raw step applied) | learner | 1 grad / iter |
| v1 / v3 C/D | relative to RMS(g), l0 init from teacher | backtrack (reject + halve a move that did not lower J) | learner | 1 grad / iter |
| v3 E | relative to RMS(L-BFGS direction), l0 | backtrack | one strong-Wolfe L-BFGS step (teacher) | 1 grad / iter (+ Wolfe 1st step) |

## 5. Main structural differences

1. **Output law.** v2 / C(a) / C(y) output an ABSOLUTE step in climatological units and must learn the whole update
   from zero; v1 / v3 C/D output a step around −g scaled by RMS(g); v3 E outputs a correction around the L-BFGS
   direction scaled by its RMS (untrained E = fixed-step L-BFGS).
2. **Step scaling with ‖g‖.** g_std is unit-size in every version, so only the gradient-relative laws (v1 / v3) shrink
   the step as g → 0. In v2 / C(a) / C(y) the step does not follow ‖g‖ (only y in C(y) carries a weak relative-size
   signal).
3. **Curvature information.** Only v3 E has (s, y) pairs and the two-loop direction. C(a) has s^{k−1} without y; C(y)
   has y^{k−1} without s; a secant estimate needs both.
4. **Safeguards.** Backtracking + l0 only on the `meta_b_free.py` path (v1 / v3); none on the `meta_greedy.py` path.
5. **Code.** Two learner classes (`GreedyOptimizer` in meta_greedy.py; `DirectDelta` of meta_b_direct.py trained by `train_free_delta` in meta_b_free.py, run by `run_direct`) and three network classes
   (`FreeUpdateNet`, `DirectNet`, `HistMLPNet`) with the same body re-declared in each (a shared body module is
   planned).

## 6. Pooled test results on the _o40_fg data (OSSE strong / OSSE weak / OSE strong / OSE weak; seed 0)

Sources: `tmp/results/m9/m9_full_tables_o40_fg.md` (current), `tmp/archive/m9_v2_free/reports/` (v2 hybrid C/D).
v1 ran on other data (_o40) and v2 raw J has no pooled report: not listed.

| version | IC error | trajectory error | reached 1.01 J*_T |
|---|---|---|---|
| L-BFGS teacher | 2.18 / 2.24 / 3.85 / 2.51 | 9.94 / 10.6 / 13.3 / 12.7 | 1.00 everywhere |
| v2 hybrid UO-A | 50.3 / 535 / 39.2 / 20.2 | 19.3 / 24.2 / 19.3 / 19.0 | 0.04 / 0.05 / 0.12 / 0.08 |
| v2 hybrid UO-B | 28.4 / 38.1 / 17.3 / 20.0 | 19.2 / 19.2 / 20.3 / 21.8 | 0.04 / 0.05 / 0.10 / 0.08 |
| v2 hybrid UO-C | 12.5 / 2.42e3 / 10.6 / 3.46e3 | 16.3 / 12.4 / 16.5 / 15.0 | 0.18 / 0.10 / 0.21 / 0.06 |
| v2 hybrid UO-D | 21.3 / 698 / 9.75 / 2.59e3 | 17.2 / 20.4 / 16.2 / 23.9 | 0.19 / 0.12 / 0.23 / 0.09 |
| UO-C(a) | 21.5 / 1.17e3 / 8.21 / 2.04e3 | 18.2 / 12.9 / 15.6 / 28.7 | 0.16 / 0.14 / 0.32 / 0.02 |
| UO-C(y) | 13.7 / 1.67e3 / 7.94 / 3.09e3 | 15.7 / 13.1 / 14.7 / 20.8 | 0.25 / 0.17 / 0.30 / 0.03 |
| v3 UO-C | 4.03 / 3.87 / 4.29 / 3.66 | 10.7 / 10.9 / 13.6 / 12.8 | 0.20 / 0.29 / 0.22 / 0.22 |
| v3 UO-D | 3.82 / 3.32 / 4.10 / 3.75 | 10.8 / 10.9 / 13.6 / 13.0 | 0.28 / 0.42 / 0.30 / 0.21 |
| v3 UO-E | 4.05 / 3.05 / 4.25 / 3.54 | 10.9 / 10.7 / 13.7 / 13.3 | 0.35 / 0.57 / 0.27 / 0.22 |

Trajectory blow-ups (error > 1e3, left out of the trajectory mean) and diverged cases are counted in the full tables.

## 7. Planned (on return)

Memory ladder on ONE code path (v3 `meta_b_free.py`, gradient-relative law, backtrack), only the memory changes:
v3 UO-C → + y → + one (s, y) pair → + 10 pairs with base −g (no L-BFGS direction) → v3 UO-E. Shared MLP body module
for FreeUpdateNet / DirectNet / HistMLPNet.
