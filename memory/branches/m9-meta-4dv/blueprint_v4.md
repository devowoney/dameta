# M9 grid v4 — refined meta grid (blueprint, pilot 2026-12-07)

Goal: split the meta results into two clear tables per setting.
Table 1 = best training strategy and input for the rollout learner; Table 2 = best meta-learner architecture.

## Settings (one Table 1 + one Table 2 each)

Framework grouping of findings §10 / §11, x strong / weak:
OSSE perfect model (strong only), OSSE approx good / bad, OSE spec good / bad, OSE approx good / bad -> 13 settings.
Test cases: 200 per problem (>= 50, mean ± std, median where tails are heavy).

## Table 1 — rollout learner: input x training strategy

Architecture fixed: rollout (unrolled K = 20, shared 2 x 64 SiLU MLP + emb(k), meta_a / `variant=unroll`).

Rows = input; column groups = training strategy; inside each group the same metric sub-columns.

| input | Reconstruction (SR) | Teacher imitation (SI, new) | Minimise J (UR) |
|---|---|---|---|
| (x) | new | new | new |
| (x, k) | reuse SR-A | new | reuse UR-A |
| (x, k, ∇J) | reuse SR-C | new | reuse UR-C |
| (x, k, ∇J, y^obs) | reuse SR-D | new | reuse UR-D |

Metric sub-columns per group (4): IC error | forecast RMSE | D_est(t0) | cost to 1.01 J*_T [reached].
- IC error: |x0a − x0true| (as report_m9_summary.py).
- Forecast RMSE: estimation-model forecast from x0a vs truth, beyond the window (0–5 TU).
- Physical consistency: ONE metric (pilot: do not blow up the tables) = D_est(t0), distance of x0a to the
  estimation-model attractor (report_m9_phys.py / report_m9_phys_dyn.py cloud), median over cases. Chosen because
  findings §11 (v): it is the safety criterion for learned models (no emulator blow-up below 5, 56 % beyond 10), it
  separates convergent analyses (~1) from the unstable learners (1.6-34), and it needs neither truth nor CLVs.
- Update metric: ONE = cost to 1.01 J*_T [reached fraction] (pilot 2026-12-07: trim update metrics too).

Training strategies:
- SR: loss ‖x0^K − x0_true‖² / std² (grid-v2 definition, unchanged).
- SI (new, pilot 2026-12-07): loss = mean_cases sum_{k active} |Δ_k − Δ_T^k|² / |Δ_T^k|², Δ_k = the FREE-RUNNING
  rollout's own update from its own iterate, Δ_T^k = k-th update of the strong-Wolfe L-BFGS teacher on the same case
  (shared delta-pairs cache), full control (weak: η included), sum over the teacher's active iterations k < K.
  No gradient mismatch (the module outputs only the update; gradient approximation = the local-gradient-estimation
  architecture of Table 2). Differs from SO (teacher-forced, one step from x_T^k). Training only; no teacher at inference.
- UR: raw J(x^K) (grid-v2 definition, unchanged).

Reuse rule (pilot): reuse an existing record only if it has the same structure as the new runs (same unroll net, K,
epochs, selection, seed). Checked 2026-12-07: SR-* / UR-* = `variant=unroll`, unroll.K = 20, hidden 64, n_layers 2,
epochs 30, n_val 200 -> reusable. New cells use exactly this recipe.

New option: unroll.use_k = false for the (x) input (no emb(k); rest unchanged).
New cells per problem (6): SR-x, UR-x, SI-x, SI-xk, SI-xkg, SI-xkgo.

## Naming (pilot 2026-12-07)

Input suffix: -x (x) | -xk (x, k) | -xkg (x, k, ∇J) | -xkgo (x, k, ∇J, y^obs) | -xko (x, k, y^obs) |
-xkgm (+ 10 own L-BFGS (s, y) pairs). UO-C(a) / UO-C(y) (previous move / gradient difference) removed from v4 (pilot).
Modules: SO -> Delta-S (delta supervised), UO -> Delta-H (delta hybrid), SLG-L -> LG-S-local.
Old cell keys (SO-A, UO-C, SR-A, ...) stay as internal keys of the existing records / checkpoints; the v4 tables print
the new names (m9_grid.V4_LABEL). Old -> new: A -> xk, B -> xko, C -> xkg, D -> xkgo, E -> xkgm.

## Table 2 — architecture (best variant of each)

Rows = architecture; inputs and training may differ by architecture (pilot: find the best meta learner).

| architecture | module output / training | candidates |
|---|---|---|
| Rollout | update, K = 20 unrolled, free-running (step 1) | the 12 Table-1 cells |
| Delta supervised (student) | update per iteration, teacher-forced one-step regression of Δ_T, open-ended iterations, safeguards | SO-A, SO-B, SO-C, SO-D, SO-E |
| Delta hybrid [PROVISIONAL] | update per iteration, hybrid loss (J decrease + 0.1 teacher alignment) | UO-A, UO-B, UO-C, UO-D, UO-E |
| Local gradient estimation (supervised) | gradient ĝ; strong-Wolfe L-BFGS makes the update | SLG-L only (pilot): learned 3x3 interval tangent-linear operators A_θ(x_ti) + exact adjoint recursion on the innovations, supervised by the good emulator's one-interval Jacobians; no k input |
| (reference) L-BFGS teacher | — | — |

Delta hybrid (pilot 2026-12-07): current UO cells work badly -> the row is provisional; a separate UO test follows (to be
defined). SO vs SI: same target (teacher update), SO teacher-forced per step (update rule), SI free-running rollout
(trajectory), hence SO is an architecture row of Table 2, SI a training group of Table 1.

Selection (pilot: two criteria = forecast RMSE and computational cost), on VALIDATION cases, never test:
- forecast RMSE as above (median over val cases);
- computational cost = inference model runs per case to the method's own stopping point, fwd + bwd (adjoint counted as
  one run; fwd and bwd also shown separately).
- ONE row per architecture (pilot 2026-12-07): among candidates with cost <= the L-BFGS teacher, the lowest forecast
  RMSE; if none is that cheap, the lowest forecast RMSE overall (flagged).
Table 2 columns: selected variant (input, training) | IC error | forecast RMSE | D_est(t0) | model runs per case
(fwd + bwd).

## Steps

1. Code: unroll.use_k; SI loss (meta_a.py loss `teacher_iter`, teacher iterates from the existing teacher pair cache);
   m9_grid.py cells SR-x / UR-x / SI-x / SI-xk / SI-xkg / SI-xkgo (grid v4 block); report script for Tables 1 / 2 per setting
   (reuses report_m9_summary / report_m9_phys / report_m9_phys_dyn outputs, adds a validation pass for selection).
2. Smoke on HPC (sbatch CPU, E1 | F1-truth strong + weak, tiny budgets).
3. Campaign of the 6 new cells (watchdog tmp/scripts/campaign/m9_campaign.py), then the validation evaluation of the
   Table-2 candidates, then the tables.
