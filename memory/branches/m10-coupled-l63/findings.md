# Findings — branch m10-coupled-l63

# Milestone 10 — Model error, strong / weak 4D-Var and meta-learned solvers on a coupled slow–fast Lorenz-63: grid v5 [2026-12-11]

Scope: the M9 grid-v4 tables (rollout learner by input × training strategy; best meta learner per architecture) on a
coupled slow–fast L63, re-run as **grid v5** after three pilot changes (2026-12-09): (1) the first guess is a forecast
of the problem's **own estimation model** (no longer the truth model); (2) the UR loss is normalised per case,
J(c^K) / J(c^0); (3) only **x and X** (first variable of each subsystem) are observed. This section reports the
impact of model error on 4D-Var and on the meta solutions, and the physical consistency of the analyses; it also
records the answers to the pilot's questions of 2026-12-10/11.

## Summary

- **Model error turns strong 4D-Var's correction against the initial state.** Converged strong-Wolfe L-BFGS reduces
  the IC error of the first guess by 26 % with the perfect model (OSSE, 5.85 → 4.33), by 17 % with a good emulator, by
  0 % with a bad emulator, and **increases** it by 20–34 % in the OSE settings of the F2 family (F2: 8.46 → 11.3).
- **The correction grows, it does not vanish.** With the bad emulator the median correction |x0_a − x_b| is 6.95
  (4.55 good emulator) and J falls to 19 % of J(x_b) (41 % good): the minimiser goes further, towards a minimum that the
  model error has displaced. The IC "0 %" is the mean of E1b getting worse (+0.28, median per case) and E2b better
  (−0.54); 50 % of the cases improve. In OSE F2 only 28 % of the cases improve. Convergence costs more iterations
  (median 24–37 vs 20–22; tails 263–438) but no strong run reaches the 1000-iteration cap.
- **Physical consistency follows the same pattern.** With the perfect / good model the analysis is closer to the truth
  than the first guess in fast energy, tendency direction and local growth rate; with a bad model it is further, even
  where its IC error is unchanged (OSSE bad emulator: ΔE fast 0.265 → 0.362, cos fast 0.909 → 0.857), and much further in
  OSE F2 (ΔE fast 0.316 → 0.781, cos fast 0.729 → 0.623, ΔFTLE 0.508 → 0.692).
- **Weak constraint helps little, because Q is under-identified.** Weak 4D-Var reduces the OSE F2-family IC error by
  4–8 % (F2: 11.3 → 10.4) and the physical distortion by 2–17 % (ΔE fast; F2 0.781 → 0.649), and changes the other
  settings by ≤ 0.1. With x / X observations and B × 4, the χ² ratio is ≤ 1 already at q → 0 for most models, so the
  tuned q is small (plateau picks; one lower-edge pick) and the minimiser still puts most of the misfit into x0.
- **The meta learners' apparent robustness to model error is early stopping, not model-error correction.** The J-based
  learners (rollout UR / SI, LG-S) make a third to two thirds of the teacher's correction (UR 36–65 %, LG-S 33–67 %) and stop at a higher J
  (J(x_a)/J(x_b) 0.28–0.67 vs 0.19–0.25), so they compensate the model error less; they beat the teacher where it
  degrades the first guess, but do not beat the first guess itself in OSE F2 (8.66 vs 8.46). Delta-S hardly moves
  (median correction 0.08–0.23): its IC is the first guess. Delta-H in OSE F2 moves without improving (10 % of cases).
- **Only the truth-trained SR corrects towards the truth** (IC better than x_b in 79–99 % of the cases; OSE F2
  8.46 → 5.17, cos fast 0.831), while barely lowering J or raising it (J(x_a)/J(x_b) up to 1.09). Its training target
  is the true initial state, unavailable in a real OSE; its better IC does not give a better forecast.
- **The forecast is set by the model, not by the analysis.** Forecast RMSE (estimation-model forecast, 5 TU after the
  window) ranges 5.9–13.5 across settings but varies by < 1 between methods within a setting; DA improves on the
  no-DA forecast except, unexpectedly, in the perfect-model OSSE (no DA 5.89 vs 6.15–6.66) — open.

## 1. Methods

**Model and problems.** Coupled slow–fast L63 (L1): fast (x, y, z) and slow (X, Y, Z) L63 subsystems, τ = 0.1,
coupling c = c_z = 0.15, σ 10, ρ 28, β 8/3, RK4 dt 0.01, d = 6 (decisions.md 2026-12-07). Model rectangle: F1 / F2 =
L1 with (σ, ρ, β) × (1 + ε d), ε = 0.03 / 0.18; E1 / E2 good and E1b / E2b bad MLP-tendency emulators of F1 / F2
(screen 2026-12-08). 22 problems in 13 settings: OSSE (truth F1 or F2; estimation model = the truth model [perfect,
strong only], its good emulator or its bad emulator) and OSE (truth L1; F1 = mild misspecification, F2 = strong
misspecification, E1 / E2 good emulators, E1b / E2b bad emulators), each strong and weak.

**4D-Var problem (grid v5).** Window 160 steps (1.6 TU), observations every 40 steps (5 times) of **x and X only**
(p = 10), R = 4 I. First guess x_b = forecast of 50 steps of the **problem's estimation model** from
x_true(t0 − 55) + (0, N(0, 2 I3)) (fast part: timing error; slow part: perturbation), so x_b differs per model. Static
B per model: B = E[d dᵀ] − R with d = y_0 − x_b over the 1000 training cases, y_0 = virtual full observations (all 6
variables, used for B only), eigenvalues floored at 1 % of tr(B)/6, then × 4 in J_b. Weak constraint: model error η_i
at the 4 later observation times, Q = q I, q chosen by χ² on 50 training cases (median 2 J_min / p, p = 10; plateau
rule when the ratio is ≤ 1.05 already at the smallest q). q picks: OSE F1 0.3, F2 1, E1 0.001, E2 1, E1b 0.3, E2b 0.3;
OSSE E1 0.001, E1b 0.3, E2 1e-4 (lower grid edge), E2b 0.1.

**Solvers.** Reference = strong-Wolfe L-BFGS on the exact gradient (teacher; stop when the relative change of J < 1e-6,
cap 1000). Meta learners, trained once (seed 0) on 1000 training cases, selected on 200 validation cases, tested on 200
cases per problem; no truth and no teacher at inference:
- *Rollout* (K = 20 unrolled steps, 2 × 64 SiLU MLP, bounded output): inputs x | (x, k) | (x, k, ∇J) | (x, k, ∇J, y),
  trained by SR (‖x0^K − x0_true‖² / std², needs the truth of the training cases), SI (free-running imitation of the
  teacher's updates) or UR (J(c^K) / J(c^0) per case). The Table-2 row is the cell with the lowest median forecast RMSE
  among those not costlier than the teacher, on a separate selection split.
- *Delta-S* (supervised, teacher-forced one-step regression of the teacher update) and *Delta-H* (inner chain of 10
  sub-steps, one-step performance loss ⟨g^{k+1}, Δ̂^k⟩ / ⟨g^k, f^k⟩ along 20-iteration episodes): direction ×
  log-magnitude output scaled by |∇J|, inputs (x, k, ∇J, y), backtracking safeguard, open-ended iterations.
- *LG-S-local*: a learned 6 × 6 interval tangent-linear operator A_θ(x_{t_i}) = I + MLP (3 × 128) inside the exact
  adjoint recursion λ_i = r_i + A_θᵀ λ_{i+1}, fitted to the good family emulator's one-interval Jacobians at sampled
  states; it drives strong-Wolfe L-BFGS with forward runs only.

**Metrics** (per case, pooled over the problems of a setting; mean ± std over cases). IC error |x0_a − x_true(0)|₂.
Forecast RMSE of the estimation-model forecast from the analysis over leads 1–500 after the window. Physical
consistency with the **true equations** at x0_a vs x_true(0): ΔE fast = |V_f(x0_a) − V_f(x_t)| / std(V_f(x_t)) (fast
L63 energy function), cos fast = cosine of the true fast tendencies, ΔFTLE = error of the 10-step leading finite-time
Lyapunov exponent / its std. Correction |x0_a − x_b|, J(x_a)/J(x_b) and the fraction of cases with a lower IC error
than x_b (medians / fractions, from the records). **No-DA reference** = the first guess x_b scored with the same
metrics.

## 2. Results (test split, 200 cases per problem)

**Table 10.1 — No DA vs converged 4D-Var vs the selected rollout, strong constraint.** IC error and forecast RMSE,
mean ± std. Rollout = Table-2 selection (UR-xk perfect OSSE; SI-xkg OSE F1; UR-xkg otherwise).

| setting | IC: no DA (x_b) | IC: L-BFGS | IC: rollout | fcst: no DA | fcst: L-BFGS | fcst: rollout |
|---|---|---|---|---|---|---|
| OSSE perfect | 5.85 ± 3.00 | **4.33 ± 2.86** | 5.76 ± 3.03 | **5.89 ± 3.35** | 6.66 ± 2.25 | 6.15 ± 3.21 |
| OSSE good emulator | 5.52 ± 3.36 | **4.57 ± 3.30** | 5.03 ± 3.34 | 7.82 ± 3.13 | **7.22 ± 2.52** | 7.39 ± 2.64 |
| OSSE bad emulator | 6.34 ± 4.03 | 6.34 ± 4.03 | **5.79 ± 3.78** | 13.5 ± 2.91 | 11.9 ± 2.63 | **11.8 ± 2.77** |
| OSE spec good (F1) | 4.78 ± 2.22 | 4.26 ± 2.64 | **4.00 ± 1.98** | 6.78 ± 3.08 | **6.63 ± 2.37** | 6.70 ± 2.57 |
| OSE spec bad (F2) | **8.46 ± 7.12** | 11.3 ± 9.06 | 8.66 ± 7.05 | 9.82 ± 2.86 | 9.30 ± 2.33 | **9.22 ± 2.28** |
| OSE approx good (E1, E2) | 6.76 ± 6.13 | 8.24 ± 7.46 | **6.62 ± 6.06** | 8.68 ± 3.04 | 8.34 ± 2.70 | **8.21 ± 2.63** |
| OSE approx bad (E1b, E2b) | 8.23 ± 7.06 | 9.85 ± 8.23 | **7.68 ± 6.80** | 13.4 ± 2.89 | **12.0 ± 2.80** | 12.1 ± 2.78 |

Per problem (strong, teacher): OSSE E1b IC 5.47 → 5.81 (median change +0.28, 44 % of cases improve), E2b 7.20 → 6.87
(−0.54, 56 %); OSE F2 8.46 → 11.26 (+1.91, 28 %), E2 8.80 → 11.93 (+2.46, 22 %), E2b 10.84 → 13.97 (+2.41, 29 %);
F1 / E1 / E1b 4.7–5.6 → 4.3–5.7 (−0.59 to +0.07).

**Table 10.2 — Correction size, J decrease and IC improvement per solver, strong constraint.** Median
|x0_a − x_b|, median J(x_a)/J(x_b), fraction of cases with a lower IC error than x_b.

| setting | L-BFGS | rollout UR-xkg | rollout SI-xkg | LG-S-local | Delta-S | Delta-H | SR-xkg (truth-trained) |
|---|---|---|---|---|---|---|---|
| OSSE perfect | 4.78 / 0.42 / 76 % | 2.24 / 0.56 / 82 % | 2.77 / 0.56 / 92 % | 3.10 / 0.51 / 71 % | 0.23 / 0.84 / 82 % | 3.64 / 0.46 / 76 % | 4.77 / 0.63 / 99 % |
| OSSE good emulator | 4.55 / 0.41 / 68 % | 2.73 / 0.52 / 70 % | 0.91 / 0.72 / 75 % | 2.98 / 0.51 / 61 % | 0.18 / 0.90 / 75 % | 3.73 / 0.46 / 61 % | 4.21 / 0.64 / 93 % |
| OSSE bad emulator | **6.95 / 0.19** / 50 % | 4.49 / 0.28 / 61 % | 3.99 / 0.40 / 72 % | 4.66 / 0.37 / 48 % | 0.15 / 0.96 / 74 % | 6.81 / 0.22 / 45 % | 4.91 / 0.57 / 83 % |
| OSE spec good (F1) | 3.69 / 0.45 / 68 % | 2.30 / 0.53 / 69 % | 2.09 / 0.62 / 80 % | 2.42 / 0.54 / 67 % | 0.23 / 0.84 / 84 % | 2.62 / 0.52 / 62 % | 3.63 / 0.72 / 91 % |
| OSE spec bad (F2) | **7.89 / 0.25 / 28 %** | 2.82 / 0.59 / 43 % | 2.49 / 0.67 / 38 % | 2.57 / 0.43 / 42 % | 0.11 / 0.97 / 64 % | 4.55 / 0.56 / **10 %** | 5.20 / **1.09** / 84 % |
| OSE approx good | 5.29 / 0.33 / 41 % | 2.44 / 0.58 / 53 % | 1.02 / 0.85 / 42 % | 2.43 / 0.53 / 54 % | 0.08 / 0.97 / 62 % | 3.55 / 0.56 / 27 % | 4.49 / 0.91 / 84 % |
| OSE approx bad | **8.28 / 0.19** / 39 % | 4.43 / 0.42 / 64 % | 3.80 / 0.50 / 59 % | 4.80 / 0.40 / 52 % | 0.12 / 0.96 / 67 % | 7.61 / 0.33 / 33 % | 4.81 / 0.79 / 79 % |

Teacher iterations (strong, median [max] over cases): perfect / good-emulator problems 20–22 [100–146]; bad-emulator and
F2-family problems 24–37 [113–438]; no case at the 1000 cap (weak: up to 914, 2 cases at the cap, OSE E2 / E2b).

**Table 10.3 — Physical consistency vs the truth equations, strong constraint.** ΔE fast / cos fast / ΔFTLE, means
(stds in tmp/results/m10v5/m10v5_tables_test.md and findings/fg_reference.md). Lower ΔE, ΔFTLE and higher cos are
better.

| setting | no DA (x_b) | L-BFGS | rollout (selected) | LG-S-local | Delta-H | SR-xkg (truth-trained) |
|---|---|---|---|---|---|---|
| OSSE perfect | 0.355 / 0.877 / 0.356 | **0.267 / 0.908 / 0.229** | 0.353 / 0.878 / 0.336 | 0.302 / 0.888 / 0.272 | 0.288 / 0.888 / 0.231 | 0.043 / 0.994 / 0.038 |
| OSSE good emulator | 0.313 / 0.891 / 0.318 | **0.294 / 0.898 / 0.237** | 0.301 / 0.889 / 0.266 | 0.326 / 0.889 / 0.274 | 0.338 / 0.878 / 0.256 | 0.088 / 0.975 / 0.089 |
| OSSE bad emulator | **0.265 / 0.909 / 0.261** | 0.362 / 0.857 / 0.307 | 0.271 / 0.904 / 0.252 | 0.315 / 0.883 / 0.280 | 0.337 / 0.874 / 0.287 | 0.158 / 0.948 / 0.159 |
| OSE spec good (F1) | 0.293 / 0.917 / 0.251 | 0.236 / 0.913 / 0.216 | **0.227 / 0.931 / 0.195** | 0.270 / 0.911 / 0.217 | 0.257 / 0.905 / 0.210 | 0.057 / 0.977 / 0.080 |
| OSE spec bad (F2) | **0.316 / 0.729 / 0.508** | 0.781 / 0.623 / 0.692 | 0.367 / 0.715 / 0.537 | 0.421 / 0.709 / 0.517 | 0.417 / 0.701 / 0.583 | 0.292 / 0.831 / 0.329 |
| OSE approx good | **0.288 / 0.806 / 0.366** | 0.582 / 0.735 / 0.505 | 0.313 / 0.794 / 0.364 | 0.376 / 0.788 / 0.390 | 0.370 / 0.789 / 0.408 | 0.192 / 0.882 / 0.217 |
| OSE approx bad | **0.300 / 0.773 / 0.370** | 0.687 / 0.686 / 0.558 | 0.323 / 0.767 / 0.376 | 0.386 / 0.752 / 0.362 | 0.448 / 0.732 / 0.455 | 0.277 / 0.861 / 0.258 |

(bold: best among the methods that use no truth.)

**Table 10.4 — Strong vs weak constraint, L-BFGS teacher.** IC error, forecast RMSE, ΔE fast / cos fast, median
correction; q = χ²-tuned weak-constraint variance.

| setting | IC strong → weak | fcst strong → weak | ΔE fast / cos fast strong → weak | correction strong → weak | q |
|---|---|---|---|---|---|
| OSSE good emulator | 4.57 → 4.58 | 7.22 → 7.25 | 0.294 / 0.898 → 0.294 / 0.900 | 4.55 → 4.45 | E1 0.001, E2 1e-4 |
| OSSE bad emulator | 6.34 → 6.43 | 11.9 → 11.8 | 0.362 / 0.857 → 0.372 / 0.846 | 6.95 → 6.85 | E1b 0.3, E2b 0.1 |
| OSE spec good (F1) | 4.26 → 4.16 | 6.63 → 6.65 | 0.236 / 0.913 → 0.241 / 0.918 | 3.69 → 3.48 | 0.3 |
| OSE spec bad (F2) | **11.3 → 10.4** | 9.30 → 9.20 | **0.781 / 0.623 → 0.649 / 0.638** | 7.89 → 6.74 | 1 |
| OSE approx good (E1, E2) | **8.24 → 7.83** | 8.34 → 8.27 | 0.582 / 0.735 → 0.568 / 0.746 | 5.29 → 4.88 | E1 0.001, E2 1 |
| OSE approx bad (E1b, E2b) | **9.85 → 9.43** | 12.0 → 12.0 | 0.687 / 0.686 → 0.628 / 0.707 | 8.28 → 7.73 | 0.3 |

**Table 10.5 — Best meta learner per architecture (Table 2 of the grid), strong.** IC / forecast RMSE / model runs per
case (gradients; LG-S: forward runs incl. line-search trials).

| setting | rollout | Delta-S | Delta-H | LG-S-local | L-BFGS |
|---|---|---|---|---|---|
| OSSE perfect | 5.76 / 6.15 / 0 (UR-xk) | 5.53 / 6.32 / 716 | 4.93 / 6.62 / 895 | 5.02 / 6.60 / 68 | 4.33 / 6.66 / 29 |
| OSSE good emulator | 5.03 / 7.39 / 20 | 5.44 / 7.47 / 818 | 5.29 / 7.32 / 793 | 5.12 / 7.39 / 57 | 4.57 / 7.22 / 31 |
| OSSE bad emulator | 5.79 / 11.8 / 20 | 6.30 / 13.5 / 937 | 6.64 / 11.8 / 657 | 6.42 / 12.5 / 62 | 6.34 / 11.9 / 38 |
| OSE spec good (F1) | 4.00 / 6.70 / 20 (SI-xkg) | 4.69 / 6.27 / 1000 | 4.57 / 6.51 / 955 | 4.50 / 6.58 / 58 | 4.26 / 6.63 / 27 |
| OSE spec bad (F2) | 8.66 / 9.22 / 20 | 8.42 / 9.90 / 932 | 10.3 / 9.30 / 658 | 8.96 / 9.51 / 65 | 11.3 / 9.30 / 63 |
| OSE approx good | 6.62 / 8.21 / 20 | 6.73 / 8.61 / 823 | 7.95 / 8.40 / 726 | 7.02 / 8.34 / 64 | 8.24 / 8.34 / 54 |
| OSE approx bad | 7.68 / 12.1 / 20 | 8.21 / 13.4 / 824 | 10.0 / 12.0 / 441 | 8.24 / 12.5 / 59 | 9.85 / 12.0 / 56 |

Weak-constraint and train-split tables: tmp/results/m10v5/m10v5_tables_{test,train}.md (same layout; weak rows differ
from strong by ≤ 0.1 except as in Table 10.4).

## 3. Analysis

**(i) Model error displaces the minimum of J, and strong 4D-Var attributes the displacement to x0.** In strong
4D-Var the initial state is the only control, so every misfit caused by the model is absorbed by moving x0. The
correction therefore grows with model error (median 4.55 good → 6.95 bad emulator; 7.89–8.28 in the OSE F2 family) and
J is lowered further (to 19–25 % of J(x_b) vs 41–45 %), yet the IC error gains nothing (OSSE bad emulator, 50 % of cases
improve) or is degraded (OSE F2 family, 22–29 % of cases improve; mean +20–34 %). The minimiser does not fail: it
converges, with more iterations (median 24–37 vs 20–22) and heavier tails, to a minimum that is consistent with the
wrong model, not with the truth. Whether some of the slow cases end in a different local minimum than the one
reachable from the truth was not tested (§5).

**(ii) The compensation is physically visible.** With the perfect and good models the converged analysis is the most
physical state available without truth (ΔE fast 0.267 vs 0.355 for x_b, ΔFTLE 0.229 vs 0.356). With a bad model the
compensating correction pushes x0 into states whose fast energy, fast tendency and local instability differ more from
the truth's than the first guess does — already in OSSE with the bad emulator, where the IC error is unchanged
(ΔE 0.265 → 0.362), and strongly in OSE F2 (ΔE 2.5 × the first guess's, cos fast 0.623 vs 0.729). The physical metrics
are therefore not a restatement of the IC error: at equal IC error (OSSE bad emulator: L-BFGS 6.34, LG-S 6.42) the
method with the larger correction is the less physical one (ΔE 0.362 vs 0.315). The analysis is dynamically adapted
to the estimation model, i.e. balanced for the wrong dynamics.

**(iii) IC error and forecast skill decouple under model error.** The forecast RMSE is set mainly by the estimation
model (5.9 perfect to 13.4–13.5 bad emulators), while methods within a setting differ by < 1. In OSE F2 the teacher's
much worse IC (11.3 vs 8.66 rollout) gives the same forecast (9.30 vs 9.22), and SR's near-truth IC (5.17) does not
give a better forecast than UR (Table 1 of the grid: 9.4–9.8 vs 9.2–9.3): with a wrong model, the IC
that serves the model's forecast is a model-consistent one, not the true one. A single metric (IC or forecast) cannot
rank analyses under model error.

**(iv) Weak-constraint 4D-Var is limited by the identification of Q, not by its formulation.** Where q is large (F2,
E2: q = 1) weak 4D-Var transfers part of the misfit to η: the x0 correction shrinks (OSE F2 7.89 → 6.74), the IC error
improves by 8 % and the physical distortion by 17 % (ΔE fast). Where q is small (E1 0.001, OSSE E2 1e-4) weak behaves as
strong. With 2 of 6 variables observed at 5 times and B × 4, the χ² ratio is ≤ 1 already at q → 0 (OSSE E1 0.71, OSSE
E2 0.59), i.e. the observation statistics leave no room for model error and the plateau rule picks a small q; moving
x0 (penalised by the inflated B) remains cheaper than moving η.

**(v) The meta learners mitigate the compensation by stopping early; none corrects model error.** The J-based learners
make a third to two thirds of the teacher's correction (UR 36–65 %, LG-S 33–67 %) and stop at a higher J (UR 0.28–0.59, SI 0.40–0.85, LG-S 0.37–0.54 vs teacher
0.19–0.45). Where converging is harmful (OSE F2 family) this partial minimisation limits the damage — rollout IC 8.66
vs teacher 11.3, physical metrics close to the first guess — but does not improve on the first guess (8.66 vs 8.46;
43 % of cases improve). Where converging is beneficial (perfect / good OSSE) the same early stop costs accuracy (rollout
5.03–5.76 vs teacher 4.33–4.57). The rollout's selection criterion (forecast RMSE at cost ≤ teacher) favours exactly
these partial corrections. Delta-S makes almost no correction (median 0.08–0.23, J(x_a)/J(x_b) 0.84–0.97): its shrunk
teacher-forced steps trigger the stopping rule early (as in M9 §4), so its IC and physics equal the first guess's at
400–1000 gradients per case. Delta-H converges further than the rollouts but, in OSE F2, in a direction that improves
the IC in only 10 % of the cases. LG-S reaches near-teacher J with forward runs only (57–79 per case, independent of
the model error) and sits between the first guess and the teacher in IC and physics.

**(vi) The model error has a systematic, learnable component, which only the truth-supervised learner exploits.** SR
improves the IC in 79–99 % of the cases in every setting (OSE F2 8.46 → 5.17, cos fast 0.729 → 0.831) while barely
lowering J or raising it (J(x_a)/J(x_b) 1.09 in OSE F2): it learns the mapping from the first guess and the observations
to the truth, ignoring the minimum of J. This shows that the information to correct the initial state is in the data;
4D-Var's cost function, built on the wrong model, points elsewhere. SR needs the true initial states of its training
cases and is not usable in a real OSE.

**(vii) Answers to the pilot's questions (2026-12-10/11).** *Does "IC 0 %" mean no correction?* No: it means a large
correction (6.95) whose beneficial and harmful parts cancel on average (E1b +0.28, E2b −0.54). *Does strong 4D-Var
struggle with a bad model?* It needs more iterations and has heavier tails, but it lowers J more, not less: the
difficulty is where the minimum is, not whether it is found (within the 1e-6 stopping rule). *Strong vs weak?* Not
equivalent: weak reduces the x0 compensation by 4–8 % (IC) and 2–17 % (ΔE) in the OSE F2 family and is inactive
elsewhere because the χ²-tuned Q is small.

## 4. Conclusions

1. In strong 4D-Var, model error is absorbed by the initial condition; the larger the model error, the larger and the
   less truthful the correction — with a strongly misspecified model the converged analysis is worse than the first
   guess in IC error (+20–34 %) and in physical consistency (ΔE fast × 2.0–2.5).
2. Weak-constraint 4D-Var could relieve this, but with sparse observations its χ²-tuned Q is too small to matter
   (≤ 8 % IC gain).
3. The meta-learned solvers trained on J are fast (fixed 20 gradients, or 57–79 forward runs without adjoint for LG-S)
   and robust in the sense of making smaller, less harmful corrections; they should be presented as regularised
   approximate solvers, not as model-error-aware analyses.
4. A learned analysis that corrects model error must have an objective that sees it; the truth-supervised SR shows the
   correction is learnable, but its supervision is not available in OSE.

## 5. Limitations

- One training seed per learner; one realisation of the observations per case.
- The OSE "model approximation" settings pool the F1 and F2 families (E1 with E2, E1b with E2b); their averages mix a
  mild and a strong misspecification.
- Forecast RMSE averages leads 1–500 (5 TU), largely past error saturation; it weakly separates analysis methods. The
  perfect-model OSSE result (no-DA forecast 5.89 better than every DA analysis, 6.15–6.66, although the IC error
  improves) is unexplained; a slow / fast split of the forecast error is needed.
- Physical metrics are truth-referenced, evaluated at t0 only, and fast-subsystem only (except FTLE); the
  time-evolving coupled metrics (C1–C4 of the v3 campaign) are not part of the v4 / v5 tables.
- Convergence = relative J change < 1e-6; gradient norms at the analysis and a restart of L-BFGS from the truth (to
  separate a displaced unique minimum from other local minima) were started and cancelled (2026-12-11), not run.
- Missing baselines: L-BFGS truncated at the rollout's budget (20 gradients) or with a validated stopping point, to
  quantify how much of the meta learners' behaviour is early stopping alone.
- The LG-S surrogate is the family's good emulator for every model (a porting assumption, decisions.md 2026-12-08); for
  F1 / F2 / E1b / E2b its Jacobians are not those of the estimation model.
- q for OSSE E2 weak is on the lower edge of the grid (plateau rule).

## 6. Reproducibility

- Grid switch: env `M10_GRID=v5` (default v4 unchanged). Data `tmp/data_cl63v5{,_tF1,_tF2}/` (`src/cl63_gen_data.py v5
  <TRUTH>`: regenerates the v4 recipe, asserts bit-identity, writes the x / X mask, per-model first guess
  `cl63_<split>_seed42_bg_<model>.nc` and B `static_B_seed42_bg_<model>.json`); q `src/cl63_select.py q <TRUTH>` →
  `tmp/results/m10v5/qtune_t{L1,F1,F2}.md`.
- Learners `src/cl63_v4.py` (UR loss `raw_rel` under v5, `src/dameta/coupled/rollout.py`); lists
  `src/scripts/m10v4_lists.py`; campaign `tmp/scripts/campaign/m10v5_campaign.sh` (watchdog job 94924, 2026-12-09 16:45
  → 2026-12-10 19:24; 352 cells, 22 reports, no failure).
- Tables `tmp/results/m10v5/m10v5_tables_{test,train}.md` (`src/cl63_v4_report.py`); per-case CSVs
  `tmp/results/m10v5/cases/`.
- No-DA reference and correction statistics: `tmp/scripts/v5/findings_v5.py` (job 97497) →
  `tmp/results/m10v5/findings/{fg_reference,corrections}.md`. Teacher iteration counts from the records
  (`J_iter`, `grad_cum`).

## 7. Revised metrics: DA badness of the models and balance of the analyses [2026-12-11]

Pilot request (2026-12-11): (1) a measure of how bad an estimation model is *for 4D-Var*, replacing the emulator
label "bad = 2.5× the good one's 20-step error"; (2) physical-consistency metrics that are not a 1-D projection of the
IC error: (i) the fast-stable (shock) part of the analysis error at t0, (ii) the tendency anomaly. Computed post hoc on
the stored grid-v5 records (no DA or learner re-run); the earlier columns ΔE fast / cos fast / ΔFTLE are unchanged
(bit-identical) and now form Table 2b of the grid tables.

### 7.1 Methods

**DA badness** (per (truth, estimation model), test split, 200 cases; every run starts from the TRUE initial state
x_t(0), no analysis involved):
- *χ² at the truth* r_M = 2 J_o(x_t(0); model) / p = mean over the observed values of ((H M^t(x_t(0)) − y) / σ_o)²
  (p = 10: x and X at 5 times). Perfect model ≈ 1 (observation noise only); r_M − 1 = the model-error misfit that
  strong 4D-Var can remove only by moving x0. Split on the observed fast (x) and slow (X) values.
- *m, w*: RMS over the 6 variables of M^t(x_t(0)) − x_t(t), / σ_o, over 20 steps (m) and the 160-step window (w), vs
  the truth of the setting (model_quality.md compared each emulator with its parent model).
- *Valid time*: first time (TU) at which that RMS exceeds σ_o (horizon 11.6 TU).
- *Gradient fidelity*: cos(∇J_o^model, ∇J_o^truth) at the first guess x_b (observation term only; J_b is common).
- *TLM error*: ‖M′_model − M′_truth‖_F / ‖M′_truth‖_F of the 40-step (one observation interval) tangent-linear
  propagators from x_t(0); ΔFTLE 40 = leading 40-step finite-time Lyapunov exponent, model − truth (TU⁻¹).

**Balance of the analysis** (Tables 1 / 2 of the grid; per case, then mean over the cases of the setting):
- *|a6|*: covariant split of the IC error e = x0_a − x_t(0) = e_U + a5 CLV_5 + a6 CLV_6 in the TRUTH dynamics
  (e_U ∈ span BLV_1..4; CLV_5 slow-stable −1.47 / TU, CLV_6 fast-stable −14.5 / TU; unit vectors; BLV / FLV at x_t(0)
  from the stored 1000-step past and 1160-step future). |a6| = the fast-stable part, i.e. the error the fast subsystem
  expels at −14.5 / TU after the analysis (initialization shock). Same units as the IC error; floor 0.
- *a6 share* = |a6| / |e| (fraction of the error that is shock-type; the CLVs are not orthogonal, so it can exceed 1).
- *Tendency anomaly* r_f (M9 P3): f_M(x) = (M_est(x) − x) / dt; r_f = |f_M(x0_a) − f_M(x_nn)| / |f_M(x_nn)|, x_nn = the
  nearest point of the ESTIMATION model's attractor cloud (10⁶ points), on the fast and the slow components.
- *Reference rows*: the same metrics at the first guess ("no DA", x_b) and at the true initial state ("floor",
  x_true).

### 7.2 Results

**Table 10.6 — DA badness of the estimation models (test, 200 cases; mean, except valid time = median).**

| setting | truth | model | r_M | r_M fast (x) / slow (X) | w | w fast / slow | valid time (TU) | cos ∇J_o at x_b | TLM err (40 steps) | ΔFTLE 40 |
|---|---|---|---|---|---|---|---|---|---|---|
| OSSE | F1 / F2 | F1 / F2 (perfect) | 1.02 / 1.02 | 1.01 / 1.03 | 0 | 0 / 0 | never | 1 | 0 | 0 |
| OSSE | F1 | E1 (good) | 1.72 | 2.37 / 1.07 | 0.53 | 0.63 / 0.31 | 1.54 | 0.64 | 0.16 | 0.05 |
| OSSE | F2 | E2 (good) | 1.76 | 2.37 / 1.15 | 0.65 | 0.70 / 0.46 | 1.35 | 0.66 | 0.20 | 0.08 |
| OSSE | F1 | E1b (bad) | 3.63 | 5.27 / 1.99 | 1.51 | 1.42 / 1.31 | 0.65 | 0.40 | 0.35 | 0.16 |
| OSSE | F2 | E2b (bad) | 5.86 | 7.80 / 3.92 | 2.10 | 1.70 / 2.11 | 0.54 | 0.30 | 0.42 | 0.20 |
| OSE | L1 | F1 (mild spec.) | 2.67 | 4.30 / 1.04 | 0.63 | 0.87 / 0.11 | 1.29 | 0.68 | 0.09 | 0.09 |
| OSE | L1 | F2 (strong spec.) | 7.62 | 13.9 / 1.32 | 2.30 | 3.14 / 0.64 | 0.25 | 0.23 | 0.56 | 0.37 |
| OSE | L1 | E1 | 2.52 | 3.98 / 1.07 | 0.81 | 1.05 / 0.30 | 1.05 | 0.56 | 0.21 | 0.13 |
| OSE | L1 | E2 | 8.11 | 14.9 / 1.37 | 2.40 | 3.24 / 0.71 | 0.24 | 0.15 | 0.66 | 0.45 |
| OSE | L1 | E1b | 3.84 | 5.71 / 1.97 | 1.56 | 1.51 / 1.34 | 0.60 | 0.33 | 0.40 | 0.25 |
| OSE | L1 | E2b | 8.99 | 14.7 / 3.25 | 2.89 | 3.35 / 1.87 | 0.22 | 0.11 | 0.82 | 0.56 |

The truth model's own r is 1.02 in every setting (noise reference). Stds and the relative gradient errors are in
tmp/results/m10v5/badness.md; the relative gradient error at x_t is not usable (the true gradient at the truth is
noise-only, ~ 0, and the ratio explodes: 8–393).

**Table 10.7 — Balance of the analyses, strong constraint (test).** |a6| / a6 share / r_f fast, means; Table-2
learners and the reference rows (rollout = Table-2 selection as in Table 10.1).

| setting | no DA (x_b) | L-BFGS | rollout (selected) | LG-S-local | Delta-H | Delta-S | floor (x_true): r_f fast |
|---|---|---|---|---|---|---|---|
| OSSE perfect | 0.21 / 0.03 / 0.073 | 1.60 / 0.40 / 0.284 | 0.76 / 0.11 / 0.121 | 1.22 / 0.27 / 0.212 | 1.47 / 0.32 / 0.257 | 0.49 / 0.10 / 0.119 | 0.071 |
| OSSE good emulator | 0.28 / 0.04 / 0.077 | 1.59 / 0.36 / 0.243 | 1.28 / 0.26 / 0.180 | 1.29 / 0.26 / 0.178 | 1.70 / 0.32 / 0.236 | 0.40 / 0.07 / 0.095 | 0.076 |
| OSSE bad emulator | 0.30 / 0.04 / 0.102 | 1.65 / 0.28 / 0.274 | 0.86 / 0.15 / 0.165 | 1.28 / 0.20 / 0.211 | 1.53 / 0.24 / 0.260 | 0.33 / 0.05 / 0.107 | 0.113 |
| OSE spec good (F1) | 0.14 / 0.03 / 0.076 | 1.40 / 0.36 / 0.228 | 0.98 / 0.25 / 0.158 | 1.05 / 0.24 / 0.181 | 0.98 / 0.23 / 0.196 | 0.18 / 0.04 / 0.081 | 0.081 |
| OSE spec bad (F2) | 0.78 / 0.13 / 0.079 | 3.17 / 0.32 / 0.425 | 1.32 / 0.23 / 0.133 | 1.86 / 0.25 / 0.229 | 1.46 / 0.19 / 0.168 | 0.77 / 0.13 / 0.082 | 0.117 |
| OSE approx good | 0.53 / 0.09 / 0.099 | 2.41 / 0.33 / 0.320 | 1.32 / 0.27 / 0.171 | 1.45 / 0.24 / 0.197 | 1.26 / 0.19 / 0.182 | 0.54 / 0.09 / 0.101 | 0.100 |
| OSE approx bad | 0.65 / 0.08 / 0.106 | 2.69 / 0.32 / 0.380 | 1.06 / 0.17 / 0.155 | 1.66 / 0.21 / 0.241 | 1.82 / 0.20 / 0.275 | 0.67 / 0.08 / 0.110 | 0.130 |

r_f slow (not shown) varies by ≤ 0.09 between methods within a setting and is set by the model: 0.12–0.21 for the
perfect / good / F1 / F2 settings, 0.26–0.37 in the bad-emulator settings, where the floor itself is 0.30–0.32.
Weak-constraint and train-split rows: tmp/results/m10v5/m10v5_tables_{test,train}.md.

### 7.3 How to read the new metrics

- **r_M** is the model's badness in DA units: the misfit at the true state relative to the observation noise.
  A perfect model gives ~1; r_M = 4 means three noise levels of misfit that strong 4D-Var can remove only by moving x0.
  The fast / slow split shows where the model error sits.
- **w / valid time** = how long the model's trajectory from the true state stays within σ_o of the truth (the window
  is 1.6 TU).
- **cos ∇J_o at x_b** = whether the model's adjoint points the minimiser in the right direction (1 = same as the
  truth's; ~0 = unrelated). **TLM error** = how wrong the adjoint itself is over one observation interval.
- **|a6|** = the part of the analysis error along the fast-stable direction. Such an error decays by ~e⁻²³ within
  the window, so the observations hardly constrain it: |a6| measures the part of the correction that the data did not
  constrain, and that the fast subsystem expels as an initialization shock after t0. Compare with the x_b row
  (no DA) and with 0 (truth).
- **a6 share** = the same as a fraction of the IC error; read it with |a6| (a small error can have a large share).
- **r_f fast** = the shock seen in the estimation model's tendency. Read it against the floor (x_true) row, not 0:
  the 6-D attractor cloud has a coarse sampling floor (0.07–0.13). The x_b row sits at or below the floor because
  x_b is a forecast of the estimation model and lies on its attractor. **r_f slow** is dominated by the model (its
  floor is 0.30 for the bad emulators) and does not separate the methods.

### 7.4 Summary

1. **The "bad emulator" is moderately bad; strong misspecification is worse.** The OSSE bad emulators leave 3.6
   (E1b) and 5.9 (E2b) times the observation-noise misfit at the truth (good emulators 1.7–1.8), with a
   gradient direction cos 0.30–0.40 and a valid time of 0.54–0.65 TU; they are the only models with a large slow
   (X) misfit. The OSE F2 family (F2, E2, E2b) leaves 7.6–9.0 times the misfit, with a gradient direction cos
   0.11–0.23 and a valid time of 0.22–0.25 TU. Model badness for DA is therefore not ordered by the emulator label:
   OSE E2 ("good emulator") is worse than either OSSE bad emulator, because it inherits F2's misspecification.
2. **Every 4D-Var correction adds fast-stable error, also with a perfect model.** In the perfect-model OSSE the
   teacher has the lowest IC error (4.33 vs 5.85 for x_b) but raises |a6| from 0.21 to 1.60 (share 0.03 → 0.40) and
   r_f fast from 0.073 to 0.284 (floor 0.071). Lowering J moves x0 also along a direction the observations do not
   see.
3. **Model error amplifies the shock.** In OSE F2 the teacher's |a6| is 3.17 (x_b 0.78) and r_f fast 0.425
   (floor 0.117); in the bad-emulator settings 1.65–2.69 and 0.27–0.38.
4. **The ranking broadly follows the correction size:** teacher > Delta-H ≈ LG-S > rollout > Delta-S ≈ x_b
   (|a6| and r_f fast; the teacher is highest and Delta-S lowest in every setting; rollout ≈ Delta-H in OSE F1 and
   OSE approx good, rollout ≈ LG-S in OSSE good emulator). The meta learners' smaller shock is the counterpart of their smaller correction (§3 v), not
   a better-balanced correction; Delta-S, which hardly moves, scores as the first guess.
5. **The slow subsystem shows no method effect**: r_f slow differs by ≤ 0.09 between methods and is set by the
   estimation model.

### 7.5 Limitations and reproducibility

- The relative gradient error at x_t is ill-posed (see Table 10.6 note); r_f has a sampling floor of the 6-D cloud;
  |a6| is evaluated at t0 only (the decay after t0 is not followed); the "shock = unconstrained direction" reading of
  |a6| is an interpretation, not tested separately (e.g. by J's curvature along CLV_6).
- Code: `src/cl63_badness.py` (badness, docstring = definitions; `run <truth> <model>`, `table`);
  `src/cl63_v4_report.py` (|a6|, a6 share, r_f fast / slow, reference rows, Table 2b; CLV bases cached in
  `tmp/results/m10v5/bases/`); list stage `badness` in `src/scripts/m10v4_lists.py`. Campaign
  `tmp/scripts/campaign/m10v5_metrics1211.sh` (watchdog job 97834; 12 badness + 22 report tasks, no failure).
- Outputs: `tmp/results/m10v5/badness.md`, `tmp/results/m10v5/badness/*.csv`,
  `tmp/results/m10v5/m10v5_tables_{test,train}.md`; the previous tables and per-case CSVs are kept as
  `m10v5_tables_{test,train}_pre1211.md` and `cases_pre1211/` (old columns verified bit-identical, 66 files).

## 8. Grid v5 extensions: trajectory loss, Delta-H memory, Adam, wall-clock cost, model-error tables [2026-12-14]

### 8.1 What was added (decisions.md 2026-12-11 .. 12-13)

- **ST** (rollout, = SR with a trajectory loss): truth state error at t0 and the 4 later obs times (all 6 variables,
  normalised by the train first-guess std), inputs x / xk / xkg / xkgo, same net / K = 20 / budget / selection as SR.
- **Delta-H-xkgm**: Delta-H-xkgo inputs + the learner's own 10 most recent L-BFGS (s, y) pairs, L-BFGS two-loop
  base direction, first iteration = one strong-Wolfe L-BFGS step (M9 UO-E law). xkmo inputs and Delta-S were dropped
  from the grid (archived tmp/archive/m10v5_drop1211/).
- **Adam** replaces Adagrad as the second first-order reference (step size per problem on 100 val cases).
- **Wall-clock cost**: controlled timing run (one case at a time, 1 thread, 8 workers per exclusive node; load check
  ratio 0.96–1.04 against a lone process, J identical), 616 tasks, all 22 problems.
- **Tables**: model-error tables (every rollout input, no selection; pooled OSSE / OSE; strong / weak) and per-truth
  case tables (OSSE truth F1: F1 / E1 / E1b; OSE truth L1: F1 / F2) with time per case. Figures: optimisation curves
  against model runs and against wall-clock time (J / J*_T or raw J, IC error, a6 share).

### 8.2 Results (test split; mean ± std over cases)

1. **ST gives the lower forecast, SR the lower IC error.** With the Table-2 rule (sel-split best input), ST's forecast
   RMSE is below SR's in all 13 settings (OSSE perfect 6.12 vs 6.32; OSSE bad emu S 11.8 vs 13.0; OSE spec bad S
   9.31 vs 9.52), and below or within 0.1 of L-BFGS in all 13. ST's IC error stays at the no-DA level (OSSE
   perfect 5.76, no DA 5.85; OSE spec bad 8.44 vs 8.46), whereas SR's is the lowest of all methods (1.94–5.31).
   The forecast differences (≤ 1.2) are well below the case spread (std 2.3–3.3).
2. **The memory input brings Delta-H close to L-BFGS in IC error, but not in cost.** Delta-H-xkgm reaches L-BFGS's
   IC error (OSSE perfect 4.38 vs 4.33; OSE spec good S 4.27 vs 4.26) and its a6 share (0.398 vs 0.399), with
   36–345 model runs per case against 236–955 for -xkgo; L-BFGS needs 27–111, i.e. xkgm costs 1.1–4.6× L-BFGS.
3. **Wall clock.** One gradient costs ~0.2 s with the physical models and ~0.04 s with the MLP emulators. L-BFGS per
   case: OSSE F1 | F1 10.3 ± 6.7 s (27.7 runs), F1 | E1 2.3 s, F1 | E1b 2.7 s; OSE L1 | F2 23.3 ± 24.1 s (62.6 runs).
   Rollout learners with the gradient input (20 runs): 4.0 s (physical) / 0.80 s (emulator), almost constant over
   cases; without it 1–2 ms. The learners' time advantage is the fixed K = 20 against L-BFGS's 27–63 mean runs.
4. **Imbalance (a6 share) belongs to the minimiser of J, not to L-BFGS.** L-BFGS's a6 share is 0.27–0.40 in every
   setting (no DA 0.03–0.13). Along the iterations (OSSE F1 | F1 strong, median) it rises as J falls for every
   optimiser: L-BFGS 0.28 at J*, Adam 0.26 at J / J* = 1.0001, GD 0.15 and still rising at J / J* = 1.21 (400
   runs). The learners' lower shares (0.04–0.36) go with stopping above J*. Reading: CLV-6 decays at −14.5 / TU
   (e-folding ~7 steps), so only the t0 observation (x, X, σ_o = 2) and the static B constrain it; J is almost flat
   along it. J is not wrong (it is the textbook cost in the perfect-model OSSE), but it contains no balance term.
5. **Strong ≈ weak by construction of Q.** L-BFGS IC error strong vs weak: OSSE good emu 4.57 vs 4.58, bad emu
   6.34 vs 6.43; OSE spec bad 11.3 vs 10.4. The χ² ratio r(q) = median 2 J_min / p (p = 10) is already 0.53–0.98
   at q → 0 for the OSSE emulators (B × 4 absorbs the misfit), so the plateau rule returns the largest q at which
   the fit does not change (OSSE E1 0.001, E2 1e-4, E1b 0.3, E2b 0.1), i.e. η stays near 0. x-only observation
   adds unobserved η components (y, z, Y, Z) that the data do not constrain.

### 8.3 Open

- No DA beats every DA method in forecast in the perfect-model OSSE (5.89 vs 6.12–7.36; F1 only: 5.59 vs 6.45)
  — not explained (§Summary).
- Weak constraint with a Q that lets η act (q above the χ² plateau, oracle Q from the true model error, longer
  window, denser obs, B × 1): design discussed 2026-12-14, not run.
- Time-axis figures share one linear J range; the OSSE panels are squeezed (log J or per-group range to decide).

### 8.4 Reproducibility

- Code: `src/cl63_v4.py` (ST, DH-xkgm, timing mode), `src/scripts/m10v4_lists.py` (stages), `src/cl63_select.py`
  (`lr5`: GD / Adam step size), `src/dameta/coupled/{da,rollout}.py`, `src/dameta/meta/{meta_b_direct,
  learned_gradient}.py` (per-iterate wall clock); `src/cl63_v5_summary.py`, `src/cl63_v5_model_error.py`,
  `src/cl63_v5_case_tables.py` (tables from records, nothing recomputed); `src/fig_m10v5_curves.py`,
  `src/fig_m10v5_time.py` (figures).
- Outputs: `tmp/results/m10v5/{m10v5_tables_test, m10v5_summary_test, m10v5_model_error_test{,_F1},
  m10v5_case_tables_test_strong, lrtune}.md`, timing records `tmp/results/m10v5/timing/`, figures
  `tmp/figs/m10v5_{curves,time}/`.

## 9. When does weak constraint beat strong? Pilot sweep on OSSE truth F1 [2026-12-14]

### 9.1 Method

Strong-Wolfe L-BFGS (Table-2 teacher settings), strong vs weak, on OSSE truth F1, **10 test cases** (pilot size),
models F1 (perfect, control), E1 (good emulator), E1b (bad emulator). From the v5 baseline (window 160, x and X
every 40, B × 4) ONE factor changes: window 320 / 480, obs every 10 steps, all 6 variables observed, B × 1.
Observations regenerated with one shared noise draw (decisions.md 2026-12-14). Weak runs: Q = q I, q ∈ {0.3, 1, 3,
10, 30, 100} per obs interval, and Q_true = the diagonal variance of the true model error per obs interval (oracle).
dIC = paired mean IC(strong) − IC(weak) ± standard error (> 0: weak better). 138 runs, no failure, no diverged
analysis.

### 9.2 Results (dIC at the best q; IC strong → weak)

| configuration | F1 (perfect) | E1 (good emulator) | E1b (bad emulator) |
|---|---|---|---|
| base (L 160) | +0.43 ± 0.47 (q 3) | +0.18 ± 0.18 (q 3) | +0.34 ± 0.43 (q 10) |
| L320 | ≤ −0.03 at every q | +0.40 ± 0.40 (q 0.3); Q_true +0.45 ± 0.41 | **+3.50 ± 0.93** (q 10; 7.38 → 3.87); Q_true +2.99 ± 1.15 |
| L480 | ≤ −0.30 at every q | **+4.77 ± 2.83** (q 3; 9.10 → 4.33); Q_true +4.23 | **+6.53 ± 2.19** (q 1; 11.76 → 5.22); Q_true +6.95 ± 2.60 |
| obs every 10 | ≤ −0.27 | +0.07 ± 0.15 (q 0.3) | +1.06 ± 0.49 (q 3) |
| all 6 observed | ≤ −0.21 | ≤ −0.12 | +0.43 ± 0.26 (q 3) |
| B × 1 | +0.02 ± 0.07 | +0.01 ± 0.13 | +0.11 ± 0.11 |

1. **Window length is the factor.** With the perfect model, strong 4D-Var improves with the window (IC 4.86 → 3.91
   → 3.92) and weak only adds freedom (−0.3 to −1.6). With model error, strong degrades with the window (E1b 3.86 →
   7.38 → 11.76) while weak stays at 3.9–5.2.
2. **At the v5 window (160) weak and strong agree within noise**, whatever q — consistent with §8.2.5. Denser or
   complete observations help weak only with the bad emulator (≤ +1.1); B × 1 changes nothing.
3. **Q_true does as well as the best scalar q** (L320 E1b +2.99 vs +3.50; L480 E1b +6.95 vs +6.53; L320 E1 +0.45
   vs +0.40). The useful q (1–10 with model error) is 10–3000 × the χ² picks (0.001–0.3). The estimated η stays
   below its prior and below η_true (L320 E1b Q_true: 0.67 vs 1.50).
4. **Cost**: weak needs 2–6 × the model runs of strong (L320 E1b: 197 vs 50; L480: 360 vs 112).

### 9.3 Limitations

- 10 cases: standard errors 0.4–2.8; the table orders configurations, it does not establish effect sizes.
- Strong L480 E1 (IC 9.10 ± 9.27) has a few cases in a poor local minimum of the long window; part of weak's gain
  there may be escaping those minima rather than absorbing model error.
- The best q is a truth-informed choice; Q_true is an oracle (truth trajectory). Neither is available in an OSE
  without the truth; a truth-free Q estimate is still open.
- One weak L480 q = 100 run has a blown-up forecast (fcst mean 3.5e5) that the x0-only divergence rule of the pilot
  did not flag; the forecast check was added afterwards (pilot records not re-flagged).

### 9.4 Next (decisions.md 2026-12-14)

Grid L320: strong vs weak Q_true on the 22 v5 problems, 50 test cases — set up (tmp/lists/m10v5_wl320.txt), not run.

Reproducibility: `src/cl63_v5_weak_sweep.py` (`lists` / `run` / `report`; `grid` / `report_grid` for L320); records
`tmp/results/m10v5/weak_sweep/<cfg>/<truth>/`, table `tmp/results/m10v5/weak_sweep.md`; list
`tmp/lists/m10v5_wsweep.txt`; logs `tmp/logs/m10v5/wsweep/` (10 Slurm jobs 102882–102891).

## 10. Grid L320: strong vs weak (Q_true) on the 22 problems, with coupled consistency C1 / C2 [2026-12-15]

### 10.1 Method

v5 problem with a **320-step window** (obs of x, X every 40, R = 4 I, static B × 4, own-model first guess), shared
obs-noise draw; strong-Wolfe L-BFGS strong on the 12 (truth, model) pairs, weak with the oracle Q_true (diagonal
variance of the true model error per obs interval) on the 10 pairs with model error; **50 test cases**; 3 diverged
cases (OSE L1 | F1 strong, L1 | F2 strong and weak) left out. dIC = paired IC(strong) − IC(weak) ± standard error.

**Covariant Lyapunov vectors (CLVs).** A small error evolves as δx(t+1) = J δx(t); CLV v_i is the direction, carried
by the flow, along which an error grows or decays at the Lyapunov rate λ_i: e = Σ a_i v_i, a_i(t) ≈ a_i(0) e^{λ_i t}.
They are not orthogonal and depend on the state. Coupled L63 (L1): λ = +0.87 (fast unstable), +0.095 (slow
unstable), ≈ 0 (two neutral, shifts along the flow), **−1.47 (CLV 5, slow-stable, e-fold 0.68 TU)**, **−14.5 (CLV 6,
fast-stable, e-fold 0.07 TU)**. An error along CLV 5 / 6 points off the attractor; the dynamics expels it (initialization
shock), and the observations barely constrain CLV 6. Error along CLV 5 / 6 = imbalance of the analysis.

**C1 (off-attractor error per subsystem).** e(t) = M_est^t(x0_a) − x_t(t) (IC only), decomposed on the truth CLVs at
x_t(t): e(t) = Σ_{i≤4} c_i b_i + a5 v5 + a6 v6 (b_i = BLV; v6 = FLV_6; v5 = span(BLV_1..5) ∩ span(FLV_5..6));
|a5| slow, |a6| fast, t = 0 and 40. Truth = 0; x_b small (a model forecast lies on an attractor).

**C2 (cross-subsystem transfer).** With x = (u fast, v slow) and r(t) = M_est^t(u_t, v_t):
slow→fast(t) = ‖P_f M_est^t(u_t, v_a) − P_f r(t)‖, fast→slow(t) = ‖P_s M_est^t(u_a, v_t) − P_s r(t)‖,
t = 40, 160, 320. The reference r removes the model's own error: only the transferred IC error remains.

### 10.2 Results (mean over 50 cases)

**IC error: weak (Q_true) beats strong in all 10 model-error problems.**

| problem | strong | weak | dIC | runs strong / weak |
|---|---|---|---|---|
| OSSE F1 \| E1 | 4.08 | 3.78 | +0.30 ± 0.18 | 49 / 137 |
| OSSE F2 \| E2 | 5.03 | 4.53 | +0.50 ± 0.20 | 52 / 137 |
| OSE L1 \| F1 | 4.78 | 4.26 | +0.60 ± 0.14 | 36 / 155 |
| OSE L1 \| E1 | 5.96 | 4.60 | +1.36 ± 0.45 | 46 / 124 |
| OSE L1 \| F2 | 11.70 | 9.32 | +2.14 ± 1.00 | 73 / 446 |
| OSE L1 \| E1b | 8.45 | 5.73 | +2.72 ± 0.48 | 84 / 200 |
| OSE L1 \| E2 | 12.26 | 9.38 | +2.88 ± 0.87 | 82 / 428 |
| OSSE F1 \| E1b | 8.70 | 5.20 | +3.50 ± 0.55 | 74 / 191 |
| OSSE F2 \| E2b | 9.76 | 5.82 | +3.94 ± 0.60 | 63 / 197 |
| OSE L1 \| E2b | 14.37 | 9.71 | +4.67 ± 0.81 | 129 / 418 |

Perfect model (strong only): F1 | F1 3.32, F2 | F2 4.00. Forecast RMSE changes by −0.7 to +0.9 (not systematically).

**C1 / C2, bad-emulator problems (x_b → strong → weak):**

| problem | \|a5(0)\| | \|a5(40)\| | \|a6(0)\| | slow→fast (40) |
|---|---|---|---|---|
| OSSE F1 \| E1b | 1.94 → 3.35 → 1.74 | 2.07 → 2.86 → 1.58 | 0.18 → 1.87 → 1.42 | 0.66 → 1.23 → 0.64 |
| OSSE F2 \| E2b | 1.77 → 4.01 → 1.59 | 2.60 → 2.93 → 1.07 | 0.27 → 2.34 → 1.45 | 0.86 → 1.10 → 0.45 |
| OSE L1 \| E1b | 1.65 → 4.24 → 2.19 | 2.20 → 2.92 → 1.46 | 0.57 → 1.90 → 1.07 | 0.66 → 0.76 → 0.47 |
| OSE L1 \| E2b | 1.59 → 4.70 → 2.19 | 2.65 → 3.13 → 1.32 | 1.13 → 4.37 → 2.24 | 0.77 → 1.65 → 0.64 |

1. **Strong 4D-Var under model error puts the misfit into the slow IC, off the attractor.** |a5(0)| rises to 2–3 ×
   x_b in the four bad-emulator problems and stays high at t = 40; the wrong slow state then forces the fast
   subsystem (slow→fast at t = 40 up to 2 × x_b). With the perfect model or the good emulators, |a5| stays near x_b
   (0.8–1.5) and slow→fast is at or below x_b.
2. **Weak with Q_true moves that misfit into η**: |a5| back to the x_b level (or below at t = 40) and slow→fast
   below x_b.
3. **The fast imbalance |a6| comes from J itself**: strong raises it in every problem, perfect model included
   (F1 | F1 0.13 → 1.81; F2 | F2 0.23 → 1.81). Weak lowers the model-error part (OSE F2 family 3.9–4.4 → 2.0–2.2) but
   stays 2–10 × x_b.
4. **Fast→slow transfer is small** (0.1–0.7 at t = 40) and similar for every row (weak coupling c = 0.15, scale
   separation τ = 0.1). At t = 160 / 320 C2 is dominated by chaotic growth (std ≥ mean) and does not separate the
   methods.

### 10.3 Limitations

- Q_true is an oracle (truth trajectory); the gain of a truth-free Q is not measured here.
- CLV decomposition is linear theory; IC errors of 4–14 are not small against the attractor (~20), so a5 / a6 are a
  linear diagnosis, to be compared between methods on the same cases rather than read as physical amplitudes.
- 50 cases; C1 / C2 spreads are of the order of the means: the pattern is consistent over the four bad-emulator
  problems, not significant for each alone. Weak costs 2.4–6 × the model runs of strong.

### 10.4 Reproducibility

`src/cl63_v5_weak_sweep.py` (`grid` -> tmp/lists/m10v5_wl320.txt, `run ... --grid`, `report_grid`; `coupled()`,
`bases_at()`); records `tmp/results/m10v5/weak_l320/<truth>/`, table `tmp/results/m10v5/weak_l320_test.md`, t = 40
bases `tmp/results/m10v5/bases/<truth>_test_t40.npz`; Slurm jobs 102941–102951 (11 nodes), logs `tmp/logs/m10v5/wl320/`.

## 11. Grid v6: window 320, oracle Q_true, coupled consistency C1 / C2 [2026-12-17]

### 11.1 Method (decisions.md 2026-12-15)

The 22 v5 problems with the new assimilation setting: **window 320** (3.2 TU; obs of x, X every 40 steps, 9 times;
R = 4 I, static B per model × 4, own-model first guess, UR loss J / J(c⁰)), strong for every (truth, model) pair and
weak with the **oracle diagonal Q_true** (variance of the true model error per obs interval, first 200 train cases)
for the 10 pairs with model error. Full v5 learner set: rollouts SR / ST / SI / UR × 4 inputs, Delta-H-xkgo,
Delta-H-xkgm, LG-S-local, the L-BFGS teacher (+ GD / Adam, figures only). **Meta learners and teacher pairs trained on
200 train / 50 val cases; every cell scored on 20 test cases** (40 when two problems are pooled). New Table 4: C1
(‖a5‖ slow-stable, ‖a6‖ fast-stable CLV part of e(t) = M_est^t(x₀) − x_t(t), t = 0, 40) and C2 (cross-subsystem
transfer, t = 40, 160, 320). 748 + 44 + 22 tasks, no failure, no diverged / blown-up case.

### 11.2 Results (test split; means, std in the tables)

| setting | L-BFGS IC / fcst | best other IC (method) | no DA IC / fcst | teacher ‖a5‖ / ‖a6‖ t0 (no DA) | teacher slow→fast 40 (no DA) |
|---|---|---|---|---|---|
| OSSE perfect, strong | **3.11** / **6.04** | 4.18 (DH-xkgm) | 6.16 / 8.95 | 0.77 / 1.31 (0.78 / 0.17) | 0.10 (0.20) |
| OSSE good emu, strong | **3.98** / **7.23** | 5.06 (SI-xkgo) | 5.54 / 9.73 | 1.04 / 1.42 (0.91 / 0.22) | 0.21 (0.20) |
| OSSE good emu, weak | **4.09** / **7.10** | 5.06 (DH-xkgm) | 5.54 / 9.73 | 1.10 / 1.37 | 0.20 |
| OSSE bad emu, strong | 10.7 / **12.6** | **6.31** (SI-xkg) | 6.24 / 13.2 | 3.92 / 3.02 (1.78 / 0.23) | 1.23 (0.91) |
| OSSE bad emu, weak | 6.01 / **12.2** | **5.52** (LG-S-local) | 6.24 / 13.2 | 1.84 / 1.55 | 0.79 |
| OSE F1, strong | **4.04** / **7.17** | 4.69 (LG-S-local) | 5.10 / 7.93 | 1.06 / 1.37 (1.07 / 0.22) | 0.13 (0.26) |
| OSE F1, weak | **3.75** / **7.28** | 4.79 (LG-S-local) | 5.10 / 7.93 | 0.98 / 1.22 | 0.13 |
| OSE F2, strong | 13.6 / 9.61 | **11.0** (ST-xk; DH-xkgm fcst 9.02) | 10.7 / 10.3 | 2.03 / 4.94 (1.03 / 1.05) | 0.30 (0.32) |
| OSE F2, weak | 12.0 / **8.88** | **10.6** (LG-S-local) | 10.7 / 10.3 | 1.63 / 3.08 | 0.19 |
| OSE good emus, strong | 9.75 / **8.43** | **8.18** (LG-S-local) | 8.72 / 9.80 | 2.24 / 2.91 (1.29 / 0.88) | 0.41 (0.32) |
| OSE good emus, weak | **7.81** / **8.20** | 8.30 (LG-S-local) | 8.72 / 9.80 | 1.46 / 2.15 | 0.37 |
| OSE bad emus, strong | 13.1 / **12.7** | **10.7** (ST-xkg) | 10.5 / 13.9 | 4.81 / 3.59 (1.65 / 1.34) | 1.09 (0.85) |
| OSE bad emus, weak | **9.27** / **11.7** | 9.65 (LG-S-local) | 10.5 / 13.9 | 3.08 / 2.67 | 0.60 |

Model runs per case: L-BFGS 50–707; rollouts 20 (0 for the -x / -xk inputs, no gradient); LG-S-local 31–74 (forward
runs only, a different cost unit); Delta-H-xkgm 63–549; Delta-H-xkgo 700–1000.

### 11.3 Summary (pilot statements, revised against the tables, 2026-12-17)

1. **L-BFGS gives the best forecast almost everywhere and the best IC only when model error is small.** Best (or
   tied) forecast RMSE in 12 / 13 settings (exception OSE F2 strong: Delta-H-xkgm 9.02 vs 9.61); best IC with the
   perfect model, the good OSSE emulator, OSE F1 and OSE good emulators weak. With large model error and the strong
   constraint its IC is the worst of all methods and above no DA (OSSE bad 10.7 vs 6.24; OSE F2 13.6 vs 10.7; OSE bad
   13.1 vs 10.5; OSE good emulators 9.75 vs 8.72).
2. **L-BFGS creates a fast imbalance in every setting and, under model error with the strong constraint, puts the misfit
   into the slow IC, which then forces the fast subsystem.**
   - ‖a6‖ t0 (fast imbalance): largest for the teacher in every setting, perfect model included (1.2–4.9 vs no DA
     0.17–1.34), not removed by the weak constraint: J does not constrain the fast-stable direction (decisions.md
     2026-12-15, C1 interpretation).
   - ‖a5‖ t0 (slow aliasing): at the no-DA level with the perfect model (0.77 vs 0.78), 2–3 × no DA under model error
     with the strong constraint (OSSE bad 3.92 vs 1.78; OSE bad 4.81 vs 1.65), reduced by weak Q_true (1.84; 3.08).
   - **Reading of slow→fast forcing (C2)**: the fast error at t created ONLY by the slow IC error, carried through the
     coupling (estimation model from (true fast, analysed slow) minus from the true state). It scales with the whole
     slow IC error, so it is not a balance measure: below no DA when the analysis improves the slow state (perfect
     model 0.10 vs 0.20); above no DA when the slow IC carries aliased model error (OSSE bad strong 1.23 vs 0.91, OSE
     bad strong 1.09 vs 0.85, OSE good emulators strong 0.41 vs 0.32); weak Q_true brings it back to or below no DA
     (0.79, 0.60). It is the dynamical consequence of a5, read at t = 40; at t = 160 / 320 chaotic growth dominates.
3. **Under large model error the strong-constraint J minimum degrades the IC; the forecast gain remains and weak 4D-Var
   with a good Q recovers the IC.** Forecast: teacher still best (OSSE bad 12.6 vs no DA 13.2; OSE bad 12.7 vs 13.9).
   Weak Q_true: OSE bad emulators IC 9.27 (best of the setting), OSSE bad 6.01 (< no DA 6.24). The degradation belongs to
   the strong-constraint J minimum, not to L-BFGS: any solver that reaches it inherits it.
4. **Meta learners are 3–35 × cheaper, but mostly because they stay close to the first guess.** Rollouts (20 runs)
   leave the IC near no DA (perfect model 5.81 vs no DA 6.16 vs teacher 3.11) and forecast worse than the teacher
   everywhere; their low ‖a6‖ and their better IC than the teacher under large model error come from staying near
   x_b, where doing nothing is equally good (under-correction, not consistency). Delta-H-xkgo is not cheaper (700–1000
   runs). Delta-H-xkgm is cheaper than the teacher in OSE F2 strong (84 vs 213), OSE F2 weak (69 vs 707) and OSE good
   emulators weak (130 vs 306) at similar or better IC but mostly worse forecast; LG-S-local is cheap and competitive
   on OSSE bad weak (IC 5.52 best, fcst 12.7 vs 12.2). In v6 no meta learner reaches L-BFGS accuracy at lower cost
   (M9 objective) except Delta-H-xkgm / LG-S-local in a few settings.

### 11.4 Limitations

- **20 cases per problem** (pilot choice, below the ≥ 50 rule): std ≈ mean (e.g. OSE bad IC 13.1 ± 7.55); differences
  below ~1 IC unit are within noise in the OSE settings. Robust: the teacher's ‖a6‖ everywhere, the strong-constraint IC
  degradation under large model error, the teacher's forecast lead, rollouts staying near x_b.
- **200 training cases**: may cause the rollouts' under-correction; v6 cannot separate this from the window / Q change
  (needs a training-size ablation).
- Q_true is an oracle; LG-S-local runs count forward runs only; C1 is linear CLV theory on IC errors of 4–14 (compare
  methods on the same cases); the floor row has ‖a5‖, ‖a6‖ ≠ 0 at t = 40 by definition (estimation model from x_true).

### 11.5 Reproducibility

Env `M10_GRID=v6`. Data `src/cl63_gen_data.py v6` -> tmp/data_cl63v6{,_tF1,_tF2} (q_true_seed42.json); learners
`src/cl63_v4.py` (Budget v6 200 / 50 / 20); report `src/cl63_v4_report.py` (C1 / C2, Table 4; shared
`dameta.coupled.phys.coupled_consistency`); digest `src/cl63_v6_digest.py`. Launchers tmp/scripts/campaign/
m10v6_campaign.sh (data, smoke, pairs) + m10v6_night.sh (cells + lrtune in one stage, 16 tasks per job; list
m10v6_night_list.py); watchdog jobs 103303 / 104165 / 104382 / 104403 / 104462. Tables tmp/results/m10v6/
m10v6_tables_{test,train}.md, digest m10v6_digest_test.md, GD / Adam picks lrtune.md; logs tmp/logs/m10v6/.
