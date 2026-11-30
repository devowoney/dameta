# Findings — branch m8-classic-4dv

## Background- and model-error covariances of the 4D-Var experiments (2026-11-26)

### 1. Assimilation problem
Each estimation model m ∈ {F1, F2, E1, E2} (resolvent M_m over one step Δt = 0.01; F = physical L63 with misspecified
parameters, E = MLP emulator trained on F trajectories; the truth L1 never enters the assimilation) solves, for every
case, an initial-condition (IC) estimation problem over a window of L = 160 steps (1.6 TU) with observations every
K = 20 steps, i.e. at t_i = iK, i = 0, …, N (N = 8, 9 observation times):

    y_i = H x_true(t_i) + ε_i,      ε_i ~ N(0, R),   R = σ_o² I,   σ_o² = 4,
    H = I_3 (full) or H = [1 0 0] (x only).

Strong constraint (control x_0 ∈ ℝ³):

    J_s(x_0) = ½ (x_0 − x_b)ᵀ B̃_m⁻¹ (x_0 − x_b) + ½ Σ_{i=0}^{N} (H x_i − y_i)ᵀ R⁻¹ (H x_i − y_i),
    x_{k+1} = M_m(x_k).

Weak constraint (control (x_0, η_1, …, η_N) ∈ ℝ^{3(N+1)} = ℝ²⁷): a model-error increment η_i is added to the state at
each observation time t_i (i ≥ 1) after the K-step propagation, x_{t_i} = M_m^K(x_{t_{i−1}}) + η_i, and

    J_w(x_0, η) = J_s-terms on that trajectory + ½ Σ_{i=1}^{N} η_iᵀ Q_m⁻¹ η_i.

The background term uses an inflated covariance B̃_m = λ B_m with λ = 4 (deliberately weakened background so that
the model-dependent observation term shapes the cost geometry). First guess x_b: the 50-step (0.5 TU) forecast of
model m valid at t_0 − 5 steps and used as the state at t_0 (forecast error of the model plus a timing error).

### 2. Background-error covariance B_m (static, truth-free)
B_m is one fixed 3×3 matrix per estimation model, identical for every case and window (no flow dependence). It is
estimated from the innovations at t_0 on the training set (n = 1000 cases), which requires only observations and
first guesses:

    d = y_0 − x_b,        E[d dᵀ] = B + R   (background and observation errors mutually independent),
    B_m = (1/n) Σ_c d_c d_cᵀ − R.

The second moment (not the centred covariance) is used, so a systematic first-guess bias is counted as background
error (same convention as Q_m). Positive definiteness is enforced by flooring the eigenvalues at 1 % of tr(B_m)/3;
the floor was not active for any model. Full-state observations at t_0 are used for the estimation also when the
experiment assimilates x only (B_m is a property of the model's first guess, estimated once offline).

| model | B_m (rows x, y, z) | √diag (x, y, z) | corr (xy, xz, yz) | eigenvalues | mean d (x, y, z) |
|---|---|---|---|---|---|
| F1 | [3.22 4.09 −0.26; 4.09 9.98 −0.96; −0.26 −0.96 9.49] | 1.79, 3.16, 3.08 | 0.72, −0.05, −0.10 | 1.29, 9.15, 12.25 | −0.12, −0.19, −0.12 |
| F2 | [19.90 28.92 −1.60; 28.92 49.65 −1.31; −1.60 −1.31 51.54] | 4.46, 7.05, 7.18 | 0.92, −0.05, −0.03 | 2.24, 51.31, 67.54 | 0.06, 0.14, −3.91 |
| E1 | [3.26 3.84 −0.11; 3.84 9.76 −0.66; −0.11 −0.66 11.07] | 1.80, 3.12, 3.33 | 0.68, −0.02, −0.06 | 1.47, 10.62, 11.99 | −0.04, −0.10, −0.28 |
| E2 | [19.66 27.67 −2.16; 27.67 47.58 −1.02; −2.16 −1.02 54.12] | 4.43, 6.90, 7.36 | 0.90, −0.07, −0.02 | 2.59, 53.78, 64.99 | 0.12, 0.18, −3.97 |

Consistency check (uses the truth; diagnostic only, never used in the estimation): χ² = eᵀ B_m⁻¹ e with
e = x_b − x_true(t_0), expected mean 3 for a calibrated B.

| model | χ² train | χ² val | χ² test | χ² test_ood |
|---|---|---|---|---|
| F1 | 3.16 | 3.21 | 3.43 | 1.33 |
| F2 | 3.05 | 3.09 | 2.97 | 1.29 |
| E1 | 3.16 | 4.16 | 3.77 | 1.48 |
| E2 | 3.04 | 3.13 | 3.18 | 1.43 |

Properties: (i) B_m is ≈ 6× larger in variance for the strongly misspecified models (F2, E2) than for the mild ones
(F1, E1), and the emulators inherit the B of their teacher; (ii) x–y errors are strongly correlated (0.7 for F1/E1,
0.9 for F2/E2), z is nearly uncorrelated with x and y; (iii) for F2/E2 the z first guess is biased (mean innovation
≈ −3.9), which the second-moment estimate absorbs into the z variance; (iv) B_m is calibrated in distribution
(χ² 3.0–3.8) and conservative on the held-out region (test_ood, χ² 1.3–1.5).

Replaced specification (for the record): B_h = α B_ens + (1 − α) s² I with B_ens the case-specific covariance of 10
time-lagged forecasts started from true past states and (α, s²) fitted by maximum likelihood of the t_0 innovations.
It was flow-dependent, used the truth history through the ensemble initial states, B_ens was nearly rank one
(≈ 95 % of its variance in one direction, χ² ≈ 7–10), and (α, s²) were unstable (grid-edge solutions; near-tied
likelihood optima for F2/E2 that changed with the observation-noise realisation).

### 3. Model-error covariance Q_m (per-model, diagonal)
Q_m is the covariance of the error accumulated by model m over one observation interval (K = 20 steps) when started
from the true state, estimated on the training set over all intervals of the window (n = 1000 cases × 8 intervals =
8000 samples):

    e_{c,i} = M_m^K( x_true(t_{i−1}) ) − x_true(t_i),
    Q_m = diag( E[e_x²], E[e_y²], E[e_z²] )        (second moment, bias included).

Q_m therefore matches the actual per-interval model-error magnitude of each model and each variable (an oracle
specification, standard in twin experiments; it uses the truth, whereas B_m does not). Off-diagonal terms are
neglected.

| model | Q_m diag (x, y, z) | √Q_m (x, y, z) | mean e (x, y, z) | std e (x, y, z) |
|---|---|---|---|---|
| F1 | 0.083, 0.182, 0.244 | 0.29, 0.43, 0.49 | −0.00, −0.01, 0.34 | 0.29, 0.43, 0.36 |
| F2 | 3.325, 6.996, 10.399 | 1.82, 2.65, 3.23 | −0.03, −0.03, 2.34 | 1.82, 2.65, 2.22 |
| E1 | 0.140, 0.346, 0.405 | 0.37, 0.59, 0.64 | −0.00, −0.01, 0.33 | 0.37, 0.59, 0.55 |
| E2 | 3.279, 7.195, 9.760 | 1.81, 2.68, 3.12 | −0.04, −0.09, 2.23 | 1.81, 2.68, 2.19 |

Properties: (i) the model error of the strongly misspecified models (F2, E2) is ≈ 6× larger in standard deviation
than that of the mild ones (F1, E1), and each emulator's error is close to its teacher's; (ii) the z component carries
a systematic drift (+2.2 to +2.3 per interval for F2/E2, +0.3 for F1/E1) that the second-moment Q includes; (iii)
relative to the observation noise (σ_o = 2), the per-interval model error is ≈ 0.15–0.3 σ_o for F1/E1 and
≈ 0.9–1.6 σ_o for F2/E2.

Replaced specification (for the record): Q = σ_q² I with σ_q = 0.1 for every model. On the 1.6-TU / K = 20 set-up
it was 4–30× smaller than the actual model error, the analysed increments stayed at |η| ≈ 0.01 (≈ 100× below the
model error) and the weak-constraint analysis coincided with the strong-constraint one.

### 4. Implementation and reproducibility
- B_m: src/estimate_b.py → tmp/data/static_B_seed42.json; loaded by `load_static_background`
  (src/dameta/data/background.py); runner flag `background_cov: static` (src/configs/fourdvar_v2.yaml), inflation
  `cost.b_infl: 4`.
- Q_m: src/estimate_q.py → tmp/data/model_q_seed42.json; `CostConfig.q_var`, `FourDVarCost.jq`
  (src/dameta/da/cost.py); runner flag `cost.q: model`.
- Data: D1 v3 (tmp/data; window 160, obs every 20, σ_o² = 4, first-guess time shift 5 steps), seed 42, train split
  for both estimations; result files record `background_cov`, `B_info`, `b_infl`, `q_var`.

---

## M8-R — Isolated impacts of model misspecification and model approximation on strong- and weak-constraint 4D-Var (experiment definition, 2026-11-27)

**Status.** The experiment is defined, implemented and checked for feasibility on a 10-case validation smoke run:
120 / 120 runs completed, with one diverged case (F1, weak, x-only, GD, truth L1). **The 200-case test has not been
run, so no result is reported in this section.** The M8 configuration above (each model with its own first guess and
B, oracle Q) is kept as the control experiment.

### 1. Objective and design

The aim is to measure, separately, how two kinds of dynamical-model error change (a) the geometry of the 4D-Var cost
function and (b) the quality of its solution, under strong and weak constraint.

- **Misspecification (L1 → F1, F2).** The model is physically consistent but has wrong parameters. Its trajectory is
  biased, but its tangent-linear model and adjoint are exact for the model actually used, so the error mainly moves
  the minimum of J.
- **Approximation (F1 → E1, F2 → E2).** A learned emulator replaces its physical teacher. It can follow the teacher's
  trajectory closely while having a different Jacobian, so it can also distort the gradient and the curvature of J.

**Model rectangle** (src/configs/models.yaml):

| model | definition | parameters / architecture |
|---|---|---|
| L1 | Lorenz-63, RK4, Δt = 0.01 | θ_L = (σ, ρ, β) = (10, 28, 8/3) |
| F1 | L63 with θ = θ_L ⊙ (1 + ε₁ d), d = (1, 1, 1)/√3 | ε₁ = 0.03 → θ = (10.173, 28.485, 2.713) |
| F2 | same, ε₂ = 0.18 | θ = (11.039, 30.910, 2.944) |
| E1 / E2 | MLP tendency + RK4, trained on F1 / F2 trajectories | 10 training initial conditions, 1 hidden layer × 8 (SiLU) |

Model error over one observation interval, relative to σ_o (m7 screen): L1→F1 0.155, L1→F2 0.958, F1→E1 0.142,
F2→E2 0.126. The mild physical step (L1→F1) and the emulator steps are therefore of comparable size. This allows a
direct comparison of a physics error and an emulator error of the same magnitude.

**Twin experiments.** In every comparison, the imperfect model and a perfect-model reference assimilate the same
observations of the same truth, start from the same first guess and use the same B. Only the dynamics inside the cost
differ. The degradation is the paired per-case difference Δ = metric(model) − metric(reference).

| stage | truth = observations | shared first guess / B | strong | weak (Q = q_m I) | question |
|---|---|---|---|---|---|
| A1 misspecification | L1 | L1 lagged forecast | **L1 (ref.)**, F1, F2 | F1, F2 | cost of wrong physics |
| A2 approximation, isolated | F1 | F1 lagged forecast | **F1 (ref.)**, E1 | E1 | cost of the emulator alone |
| A2 approximation, isolated | F2 | F2 lagged forecast | **F2 (ref.)**, E2 | E2 | same, with a strongly misspecified teacher |
| B approximation, realistic | L1 | L1 lagged forecast | E1, E2 (vs F1, F2, L1) | E1, E2 | emulator cost on real data |

- **Stage A2.** The teacher is the truth, so the emulator error is isolated, and the data lie in the emulator's
  training distribution.
- **Stage B (real-life setting).** The emulator error adds to the teacher's misspecification, and the data (L1
  trajectories) lie mildly outside the emulator's training distribution. Comparing the approximation increment
  E_k − F_k in stage B (L1 observations) with the same increment in stage A2 (F_k observations) measures how the two
  errors interact.
- **Reference.** The perfect-model reference runs with strong constraint only: with a perfect model Q = 0, and the
  weak problem reduces to the strong one. Weak-constraint runs of the imperfect models are compared with this strong
  reference.

### 2. Assimilation problem

Window L = 160 steps (1.6 TU). Observations every K = 20 steps (t_i = iK, i = 0, …, 8, so nine observation times).
Forecast of 500 steps (5 TU) beyond the window.

    y_i = H x_true(t_i) + ε_i,   ε_i ~ N(0, R),   R = σ_o² I,   σ_o² = 4,   H = I_3 (full) or [1 0 0] (x only).

Strong constraint (control x_0 ∈ ℝ³), with x_{k+1} = M_m(x_k):

    J_s(x_0) = ½ (x_0 − x_b)ᵀ (λB)⁻¹ (x_0 − x_b) + ½ Σ_{i=0}^{8} (H x_{t_i} − y_i)ᵀ R⁻¹ (H x_{t_i} − y_i).

Weak constraint (control (x_0, η_1, …, η_8) ∈ ℝ²⁷), with x_{t_i} = M_m^K(x_{t_{i−1}}) + η_i:

    J_w = the J_s terms on that trajectory + ½ Σ_{i=1}^{8} η_iᵀ Q_m⁻¹ η_i.

λ = 4 (b_infl): the background term is deliberately weakened, so that the model-dependent observation term shapes the
landscape.

### 3. First guess x_b (shared by all models of a truth)

x_b is the truth model's time-lagged forecast at lead 0.5 TU (50 steps). It starts from the true state, is valid at
t_0 − 5 steps, and is used as the state at t_0. Because the forecasting model is the truth model itself,

    x_b = x_true(t_0 − 5 Δt)      (verified: max |x_b − x_true(t_0 − 5)| = 0 on every split).

The first-guess error is therefore a pure timing error, independent of the estimation model. Median
|x_b − x_true(t_0)| on the test split: 2.77 (truth L1), 2.92 (F1), 3.26 (F2). All models of a truth (reference, F and
E) start from this x_b.

### 4. Background-error covariance B (static, truth-free, shared)

B is one fixed 3×3 matrix per truth, the same for every case and every estimation model. It is estimated from the
innovations at t_0 on the training set (n = 1000 cases):

    d = y_0 − x_b,   E[d dᵀ] = B + R   ⇒   B = (1/n) Σ_c d_c d_cᵀ − R.

- **Second moment:** a first-guess bias counts as background error.
- **Positive definiteness:** eigenvalues are floored at 1 % of tr B / 3; the floor was not active.
- **Inputs:** only observations and first guesses are used.

Calibration check (diagnostic only, uses the truth): χ² = eᵀ B⁻¹ e, with e = x_b − x_true(t_0); the expected mean is 3.

| truth (x_b) | B (rows x, y, z) | √diag (x, y, z) | corr (xy, xz, yz) | eigenvalues | mean d | χ² train / val / test / test_ood |
|---|---|---|---|---|---|---|
| L1 | [4.55 5.40 −0.38; 5.40 14.09 −1.49; −0.38 −1.49 14.79] | 2.13, 3.75, 3.85 | 0.67, −0.05, −0.10 | 2.11, 13.92, 17.40 | −0.14, −0.26, 0.71 | 3.10 / 3.09 / 3.30 / 0.96 |
| F1 | [5.65 6.38 0.05; 6.38 13.15 0.45; 0.05 0.45 16.11] | 2.38, 3.63, 4.01 | 0.74, 0.01, 0.03 | 2.00, 15.92, 16.99 | −0.04, 0.07, 0.50 | 3.16 / 3.56 / 3.71 / 0.94 |
| F2 | [7.42 8.33 −0.53; 8.33 18.46 1.11; −0.53 1.11 24.84] | 2.72, 4.30, 4.98 | 0.71, −0.04, 0.05 | 2.90, 22.70, 25.13 | −0.03, 0.15, 1.09 | 3.14 / 2.98 / 3.39 / 0.85 |

B is calibrated in distribution (χ² 3.0–3.7) and conservative in the held-out region (χ² ≈ 0.9). The x and y errors
are correlated (≈ 0.7), as expected for a timing error along the attractor. F2's larger attractor (ρ = 30.9) gives a
larger B. The cost uses λB = 4B.

### 5. Model-error covariance Q (truth-free, χ²-tuned scalar per model)

Q_m = q_m I, with q_m chosen per (truth, model) from the consistency of the weak-constraint minimum. For a consistent
linear-Gaussian system, E[2 J_min] = p, the number of scalar observations (full: p = 9 × 3 = 27).

**Procedure.** The tuning uses 50 training cases, full observations, weak-constraint L-BFGS, and the shared x_b and
λB above. The q grid spans 10^[−3, 2] in steps of 0.25 decade, extended to 10³ for the L1-truth models. For each q:

    r(q) = median over cases of 2 J_min(q) / p,     q_m = argmin_q |log r(q)|.

**Rules, fixed before the choice:**
- The **median** is used, not the mean. On the L1-truth problems, a minority of cases end in local minima with
  2 J_min / p ≫ 1, which made the mean non-monotone in q (spread 2–4 × the mean).
- **Plateau rule:** if |r(q_min) − 1| ≤ 5 % already at the smallest q, the χ² criterion cannot detect the model error.
  q_m is then the largest q with r(q) ≥ 0.95, i.e. the most model error the data tolerate.

The same q_m is used for x-only observations. No truth enters the choice.

| truth | model | q_m | √q_m | median r(q_m) | mean ± std r(q_m) | r at q = 10⁻³ | rule |
|---|---|---|---|---|---|---|---|
| L1 | F1 | 0.1 | 0.32 | 0.97 | 1.65 ± 3.46 | 1.00 | plateau |
| L1 | F2 | 3.16 | 1.78 | 1.06 | 4.15 ± 6.13 | 3.53 | crossing |
| L1 | E1 | 0.056 | 0.24 | 1.00 | 1.71 ± 3.50 | 1.07 | crossing |
| L1 | E2 | 3.16 | 1.78 | 1.06 | 3.84 ± 6.58 | 3.27 | crossing |
| F1 | E1 | 0.18 | 0.42 | 1.02 | 1.38 ± 2.70 | 1.07 | crossing |
| F2 | E2 | 0.032 | 0.18 | 0.95 | 1.04 ± 0.54 | 0.99 | plateau |

Properties of the tuning:
1. **Strong misspecification is clearly detected.** Without Q, F2 and E2 on L1 data are inconsistent (median
   2 J_min / p ≈ 3.3–3.5 at q → 0). They get q ≈ 3.2, i.e. √q ≈ 1.8 ≈ 0.9 σ_o, the order of their one-interval model
   error.
2. **Mild errors are barely visible.** For F1 and E1 on L1, E1 on F1, and E2 on F2, the median ratio is already within
   7 % of 1 with no Q. At this observation noise the χ² test hardly sees the model error, and q_m only marks how much
   model error the data tolerate.
3. **Local minima dominate a minority of cases.** The mean exceeds the median throughout the L1-truth problems; those
   cases are governed by local minima, not by Gaussian misfit.

The oracle diagonal Q of the M8 control (one-interval errors started from the truth) is replaced.

### 6. Optimizers

GD, Adagrad, Adam, and L-BFGS (strong-Wolfe line search, lr 1). The learning rates are those selected for the M8
control (tmp/results/m8/selected_lr.json, per model × scheme × observation pattern × optimizer), with no new tuning.
The references reuse a model's rates: L1 uses those of F1, and each F_k uses its own. max_iter 1000, tolerance 1e-6.

### 7. Diagnostics

**Geometry.** The exact Hessian of J with respect to the full control is computed by double backward, at every
iterate and at the analysis (src/dameta/eval/landscape.py). From it:
- λ_min(H), λ_max(H), the number of negative eigenvalues, and κ_H = λ_max / λ_min (only when H is positive definite);
- the share of iterates with a non-positive-definite Hessian, i.e. the non-convex regions crossed by the optimizer;
- cos(x_true(0) − x_0^k, −∇_{x_0} J): whether the descent direction points toward the truth;
- J on the coordinate planes x–y, x–z and y–z through each model's L-BFGS analysis, for one shared case (weak: η fixed
  at the analysed η_a).

**Solution.**
- |x_a(0) − x_true(0)| (sol_deg);
- mean |x_a(t) − x_true(t)| over the window plus the 5-TU forecast, run with the estimation model (traj_deg);
- forecast RMSE at 1 TU;
- gradient evaluations to convergence, and the number of diverged cases.

**Degradation** (paired per case, mean ± std over cases):
- misspecification: F_k − L1 (stage A1);
- approximation, isolated: E_k − F_k on F_k data (A2);
- approximation, realistic: E_k − F_k on L1 data, and the total E_k − L1 (B);
- interaction: [E_k − F_k]_B − [E_k − F_k]_A2. Stages A2 and B have different truths, so this is a difference of
  distributions, not a paired difference.

### 8. Run matrix and reproducibility

There are 120 runs, each × {full, x-only} × {GD, Adagrad, Adam, L-BFGS}:
- truth L1: L1 strong; F1, F2, E1 and E2 strong and weak;
- truth F1: F1 strong; E1 strong and weak;
- truth F2: F2 strong; E2 strong and weak.

The test split has 200 cases (smoke: 10 validation cases).

- **Data:** src/gen_data_v2.py, with `truth_model=f1|f2` (out_dir tmp/data_tF1 | tmp/data_tF2), and
  `backgrounds_only=true background.registry_models=[l1]` on tmp/data. Commands are in
  src/scripts/lists/m8r_gendata.txt; seed 42.
- **B:** src/estimate_b.py `--models l1 | f1 | f2` → <data>/static_B_seed42.json.
- **Q:** src/scripts/m8_lists.py `qtune` and `qtune_extra` → src/select_q.py → <data>/q_chi2_seed42.json and
  tmp/results/m8r/qtune.md.
- **Runs:** m8_lists `rect_smoke` / `rect`, i.e. run_4dvar_v2 with `data_dir`, `background=<truth model>`,
  `background_cov=static`, `cost.q=null cost.sigma_q=√q_m` and `landscape_iter=true` →
  tmp/results/m8r/<smoke|test>/<truth>/<model>/.
- **Report and figures:** src/report_rect_4dv.py and src/fig_rect_4dv.py → tmp/results/m8r/rect_<sub>.{md,csv},
  rect_<sub>_delta.csv, and tmp/figs/m8r_{land,geom}_*.

## Model rectangle — quantitative model quality and the bad emulator (2026-11-28)

### 1. Purpose
The rectangle varies two kinds of model error: physical misspecification (L1 → F1 → F2: wrong L63 parameters) and
emulator approximation (F → E: an MLP surrogate of F). To compare both axes on one scale, every model's error is
measured against a reference model in units of the observation-error standard deviation σ_o. Two numbers are used: a
local one (one observation interval) and a window one (the whole assimilation window).

### 2. Definitions
Notation: M = the model being assessed, M_ref = its reference, M^n = n steps of M (RK4, Δt = 0.01). Reference:
- the teacher (F1 or F2) for an emulator: approximation error alone;
- L1 for any model: total error (approximation + misspecification). For F1 / F2 the two coincide.
Assimilation setting of M8: window 1.6 TU (160 steps), observations every n_o = 20 steps at t_k = k n_o,
k = 0..K−1 with K = 9, σ_o² = 4, full observations H = I.

**Local (one-interval) error m.** From true states x on the truth trajectories,
    δ(x) = M^{n_o}(x) − M_ref^{n_o}(x),
    m(M; M_ref) = (1/σ_o) · √( (1/3) Σ_{v∈{x,y,z}} Var_x[δ_v(x)] ).
- Samples x: the true states at the first K−1 = 8 observation times of each window, pooled over the 200 test cases
  (1600 samples).
- Var is the pooled variance, so a constant bias is not counted. This is the same statistic as the pre-registered ε
  screen of F1 / F2 and the m_h screen of the emulators (branch m7), on the current data.
- Meaning: the size of the model error that enters the weak-constraint 4D-Var each observation interval (its
  natural Q scale), relative to the observation noise.

**Window error w.** Both models run freely from the true initial state x0 of case i:
    e_k = M^{t_k}(x0) − M_ref^{t_k}(x0),   k = 0..K−1,
    w_i(M; M_ref) = (1/σ_o) · √( (1/(3K)) Σ_k |e_k|² ),
reported as mean ± std over the 200 test cases. The sum includes t_0, where e_0 = 0.
- Link to the 4D-Var cost: with y_k = x_true(t_k) + ε_k, ε_k ~ N(0, σ_o² I), and M_ref = the truth model,
      J_o(x0) = ½ Σ_k |y_k − M^{t_k}(x0)|² / σ_o²   ⇒   E[2 J_o(x0_true)] = p (1 + w²),   p = 3K = 27.
  So w² is the excess normalised observation misfit that the model produces from the true state. Strong-constraint
  4D-Var must absorb it by moving x0 away from the truth. w < 1: the model error over the window is below the
  observation noise. w > 1: it is detectable from the observations of one window.
- Unlike m, w includes the chaotic growth of the error over the window, and bias.

Both are computed by src/model_quality.py (test split, D1 v2, seed 42).

### 3. Results for the rectangle (test, 200 cases)

| model | definition | setting | ref | m vs ref | w vs ref | m vs L1 | w vs L1 | share w_L1 > 1 |
|---|---|---|---|---|---|---|---|---|
| L1 | L63, θ_L = (10, 28, 8/3) | — | — | 0 | 0 | 0 | 0 | 0 |
| F1 | θ_L ⊙ (1 + ε d), ε = 0.03, d = (1,1,1)/√3 | (10.1732, 28.4850, 2.7129), +1.73 % each | L1 | 0.180 | 1.33 ± 1.48 | 0.180 | 1.33 ± 1.48 | 0.40 |
| F2 | same, ε = 0.18 | (11.0392, 30.9098, 2.9438), +10.39 % each | L1 | 1.125 | 4.22 ± 1.65 | 1.125 | 4.22 ± 1.65 | 0.99 |
| E1 (good) | MLP tendency + RK4, teacher F1 | 10 train ICs, MLP 1 × 8, 10 000 steps | F1 | 0.170 | 0.97 ± 0.88 | 0.250 | 1.73 ± 1.30 | 0.70 |
| E2 (good) | same, teacher F2 | same | F2 | 0.167 | 0.86 ± 1.01 | 1.123 | 4.34 ± 1.56 | 1.00 |
| E1b (bad) | same, teacher F1 | 1 train IC, MLP 1 × 6, 5 000 steps | F1 | 0.442 | 2.45 ± 1.41 | 0.480 | 2.36 ± 1.28 | 0.86 |
| E2b (bad) | same, teacher F2 | same | F2 | 0.695 | 3.58 ± 1.74 | 1.302 | 4.23 ± 1.51 | 1.00 |

All seven models are stable over 20 TU (50 test ICs, |x| < 100). On the current data F1 / F2 have m = 0.180 / 1.125;
the screen values 0.155 / 0.958 (m7) were on the earlier data (window 1.1 TU, obs every 10 steps, σ_o² = 2).
Source: tmp/results/models/quality_test_rect.{json,md}, rectangle_table.md (job 84592).

### 4. Bad emulator: definition and selection
- Target (pilot): about 3 × the good emulator's error vs its teacher, i.e. m ≈ 0.45 (good 0.17), or w ≈ 3
  (good ≈ 0.9).
- Candidates: the good recipe (multi-step rollout loss, 1 → 10-step curriculum, Adam 1e-3 → 1e-5 cosine, best
  validation checkpoint) degraded by 1 training IC, one hidden layer, width 2–6 and 1 000–10 000 training steps;
  16 new emulators (8 per teacher) plus the earlier d1w6d1, d3w4d1 and d3w6d1.
- Screen (tmp/results/models/quality_test_badscreen.md), m / w vs teacher:

| setting | E1: m | E1: w | E2: m | E2: w | note |
|---|---|---|---|---|---|
| d1w6d1 (10k steps, previous bad) | 0.330 | 1.88 | 0.358 | 1.84 | |
| d1w6d1s5000 (5k steps) | 0.442 | 2.45 | 0.695 | 3.58 | **picked** |
| d1w5d1 | 0.393 | 2.51 | 0.609 | 3.67 | |
| d1w6d1s3000 | 0.601 | 2.75 | 0.844 | 3.76 | |
| d1w6d1s2000 | 0.950 | 3.15 | 1.141 | 3.80 | |
| d1w3d1, d1w4d1 | 1.6–2.7 | 5.0–6.1 | | | too degraded |
| d1w2d1, d1w6d1s1000 (F1), d3w4d1 (F1) | | | | | unstable over 20 TU |

- Pick (pilot, after the screen and the diagnostic figures tmp/figs/m8emu_*_d1w6d1s5000.png): d1w6d1s5000 for both
  teachers (one setting for F1 and F2, as for the good emulators). It meets the m target
  on F1 (0.44); on F2 the same setting gives m = 0.70.
- Diagnostics vs teacher (fig_emulator_ics): one-interval |error| / σ_o median (95 %) E1b 0.56 (1.40), E2b 0.72 (2.22)
  vs good 0.22 (0.57) / 0.23 (0.56); median |error| at 1.6 TU from the same test IC E1b 10.2, E2b 17.3 vs good 3.7 /
  3.0.
- Files: tmp/emulators/e{1,2}_d1w6d1s5000.pt; src/configs/models.yaml e1b / e2b.

### 5. Consequences for M8-R
- Q re-tuned for E1b / E2b with the same χ² rule (92 runs, select_q): truth L1 0.316 / 3.16 (unchanged), truth F1
  E1b 1.0 (was 0.562), truth F2 E2b 0.562 (was 0.1); no edge pick, no diverged case.
- Smoke rerun (64 runs, 10 val cases): 0 diverged; tmp/results/m8r/rect_smoke.{md,csv}; README rows updated.
- Previous bad-emulator (d1w6d1) results archived in tmp/results/m8r_d1w6d1/, tmp/figs/m8r_d1w6d1/,
  <data>/q_chi2_seed42_d1w6d1.json.

## M8-R — Geometry of the 4D-Var cost under model misspecification and model approximation (smoke, 2026-11-29)

### 1. Objective
The earlier landscape diagnostics are the Hessian spectrum at the analysis (λ_min, κ_H), the share of non-positive-definite
iterates, and cos(x_true − x_k, −∇J). They measure how hard the cost is to optimize, not how its geometry changes. In
the strong constraint, λ_min(H) ≈ 0.34 for every model: the t₀ observation and the background add the same floor
R⁻¹ + B⁻¹ (≈ 0.25 + 0.01–0.12) to every Hessian. κ_H is then a rescaled λ_max, and the cosine mixes the location of
the minimum with the optimization path. This section measures the geometry of the cost J_M of each model directly. It
compares J_M with the perfect-model cost J_ref of the same truth (same observations, first guess x_b and B) and
separates three properties: where the minimum is (a), the local shape at the minimum (b), and the shape over the
region that contains the problem (c).

### 2. Method
**Cost as a function of the initial condition.** All quantities refer to J as a function of x₀ ∈ ℝ³.
- Strong: J_M(x₀).
- Weak: the reduced cost J_M^red(x₀) = min_η J_M(x₀, η). η*(x₀) is re-optimized at every evaluated point (batched
  Levenberg-Marquardt Newton with the exact Hessian; |∇_η J| < 10⁻⁷ at the analyses). Its Hessian is the Schur complement
  H_red = H_xx − H_xη H_ηη⁻¹ H_ηx of the full 27 × 27 Hessian (exact by the implicit-function theorem at η*).
- Reference: J_ref = the truth model, strong constraint (Q = 0).
- Analyses x_a^M, x_a^ref: the L-BFGS analyses of the smoke run (full observations), not re-fitted.
- Rebuilt costs reproduce the recorded J(x_a): to machine precision in the strong runs; within 10⁻⁴ (relative) for
  most weak runs, where re-optimizing η can only lower J.

**(a) Location and level of the minimum**
- Shift d² = Δᵀ H_ref(x_a^ref) Δ, with Δ = x_a^M − x_a^ref. This is the displacement of the minimum in the
  analysis-error metric of the perfect model (H_ref⁻¹ ≈ analysis-error covariance). d² > χ²₃,0.95 = 7.81 means the model
  moves the minimum by more than the analysis uncertainty.
- Truth penalty 2[J_M(x_true) − J_M(x_a^M)]. For a consistent cost it is of order χ²₃ (≈ 3).
- Misfit 2J_M(x_a^M)/p, p = 27 scalar observations (1 = noise level).

**(b) Local shape at the minimum (3 × 3 Hessian H of J or J^red)**
- Floor-free dynamical Hessian H_dyn = H − B⁻¹ − R⁻¹ (t₀ observation).
- Affine-invariant distance D(A, B) = ‖log eig(B^{−1/2} A B^{−1/2})‖₂. D(H_M(x_a^M), H_ref(x_a^ref)) = D_tot
  (0 = same bowl; log 2 = 0.69 = one principal axis twice as stiff).
- Valley rotation: angle between the soft axes (λ_min eigenvectors) of the two Hessians.
- Model-point decomposition:
  - D_model = D(H_M(x_a^ref), H_ref(x_a^ref)): the model's effect, evaluated at the same point;
  - D_point = D(H_M(x_a^M), H_M(x_a^ref)): the effect of evaluating at the moved minimum;
  - D is a metric, so D_tot ≤ D_model + D_point.
- Nonlinearity ‖H − H_GN‖_F / ‖H‖_F: the share of the Hessian due to the curvature of the model (second-order adjoint
  term). H_GN = B⁻¹ + J_rᵀ J_r is the Gauss-Newton Hessian; in the weak constraint both are reduced by the Schur complement.

**(c) Geometry over a fixed region**
- Region per case and truth: the ball around x_b in the B metric with radius 1.25 × the largest B-distance from x_b of
  x_true and of every analysis of that truth (all models, both schemes). The same 200 uniformly drawn points are used
  for every model of a truth.
- Non-convex volume: the share of the region where H (strong) or H_red (weak) is not positive definite.
- Multimodality: 32 Newton minimizations from x₀ ~ N(x_b, B) (weak: η = 0). Converged x₀ within 0.1 count as one
  minimum. Reported: the number of distinct minima, and the share of starts that reach the lowest one.
- Quadraticity along x_a → x_true: ρ(s) = [J(x_a + sΔ) − J(x_a)] / (½ s² Δᵀ H Δ), Δ = x_true − x_a, s ∈ {0.1, …, 1}.
  - ρ(1) = 1: the bowl at the minimum predicts J at the truth.
  - ρ(1) ≪ 1: J flattens before the truth (a bent valley).

**Setting.** 10 validation cases. Window 1.6 TU, 9 full observations, R = 4I, static B per truth (used as 4B),
χ²-tuned scalar Q. Medians over cases are reported; IQRs are in tmp/results/m8r_geom/geom_smoke_table.md.

### 3. Results

**Table 1. Strong constraint (median of 10 cases).** Grad. = gradients to converge (L-BFGS); path = share of iterates
with a non-PD Hessian; d² = shift; pen. = truth penalty; NL = nonlinearity share; ncv = non-convex volume;
min. = distinct minima; ρ = quadraticity at the truth.

| stage | model / truth | grad. | path | d² | pen. | misfit | D_tot | valley [°] | NL | ncv | min. | ρ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | L1 / L1 | 14.5 | 0.04 | 0 | 1.9 | 0.89 | 0 | 0 | 0.08 | 0.61 | 6 | 0.96 |
| A1 | F1 / L1 | 16.0 | 0.00 | 10.5 | 15.8 | 0.88 | 0.71 | 1.5 | 0.05 | 0.62 | 5 | 0.78 |
| A1 | F2 / L1 | 18.0 | 0.06 | 135 | 65.1 | 2.42 | 4.22 | 7.4 | 0.39 | 0.67 | 6 | 0.13 |
| ref | F1 / F1 | 17.5 | 0.07 | 0 | 3.0 | 0.92 | 0 | 0 | 0.06 | 0.77 | 5 | 1.04 |
| A2 | E1 / F1 | 18.5 | 0.07 | 11.0 | 19.9 | 0.91 | 1.81 | 8.1 | 0.08 | 0.78 | 5 | 0.84 |
| A2 | E1b / F1 | 24.5 | 0.17 | 173 | 163 | 1.22 | 4.27 | 20.0 | 0.13 | 0.76 | 5.5 | 0.57 |
| ref | F2 / F2 | 22.0 | 0.16 | 0 | 2.3 | 0.86 | 0 | 0 | 0.04 | 0.84 | 5.5 | 0.71 |
| A2 | E2 / F2 | 25.0 | 0.16 | 7.5 | 8.1 | 0.87 | 4.11 | 7.7 | 0.07 | 0.86 | 5.5 | 0.89 |
| A2 | E2b / F2 | 26.5 | 0.35 | 146 | 18.4 | 1.04 | 8.14 | 24.4 | 0.10 | 0.89 | 6.5 | 0.62 |
| B | E1 / L1 | 15.5 | 0.07 | 34.6 | 65.0 | 0.92 | 2.09 | 11.0 | 0.08 | 0.65 | 6 | 0.60 |
| B | E1b / L1 | 18.5 | 0.19 | 81.4 | 75.7 | 0.92 | 4.47 | 21.9 | 0.10 | 0.86 | 5 | 0.33 |
| B | E2 / L1 | 20.0 | 0.12 | 629 | 221 | 2.44 | 4.29 | 11.3 | 0.40 | 0.70 | 8 | 0.15 |
| B | E2b / L1 | 19.0 | 0.14 | 864 | 184 | 2.73 | 5.00 | 35.1 | 0.41 | 0.79 | 7 | 0.11 |

**Table 2. Weak constraint (reduced cost; reference = strong perfect model).** Columns as in Table 1.

| stage | model / truth | grad. | path | d² | pen. | misfit | D_tot | valley [°] | NL | ncv | min. | ρ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | F1 / L1 | 26.5 | 0.02 | 10.2 | 3.4 | 0.85 | 2.93 | 1.8 | 0.04 | 0.32 | 5.5 | 0.96 |
| A1 | F2 / L1 | 74.5 | 0.27 | 166 | 4.0 | 0.91 | 5.11 | 33.0 | 0.11 | 0.10 | 2.5 | 1.01 |
| A2 | E1 / F1 | 40.0 | 0.06 | 15.9 | 2.4 | 0.83 | 3.47 | 8.3 | 0.04 | 0.28 | 5 | 1.00 |
| A2 | E1b / F1 | 54.0 | 0.19 | 296 | 3.4 | 0.88 | 4.78 | 20.7 | 0.06 | 0.24 | 5 | 0.97 |
| A2 | E2 / F2 | 39.5 | 0.15 | 15.5 | 1.5 | 0.86 | 3.86 | 7.4 | 0.02 | 0.59 | 6 | 0.96 |
| A2 | E2b / F2 | 44.5 | 0.26 | 231 | 2.0 | 0.98 | 6.10 | 26.1 | 0.02 | 0.64 | 6.5 | 0.95 |
| B | E1 / L1 | 27.5 | 0.05 | 29.4 | 8.8 | 0.89 | 2.56 | 10.2 | 0.03 | 0.35 | 6 | 0.86 |
| B | E1b / L1 | 41.0 | 0.15 | 56.9 | 4.6 | 0.85 | 4.62 | 29.2 | 0.05 | 0.27 | 5.5 | 0.86 |
| B | E2 / L1 | 70.5 | 0.29 | 140 | 3.0 | 0.92 | 5.14 | 41.1 | 0.10 | 0.06 | 2.5 | 1.01 |
| B | E2b / L1 | 80.5 | 0.40 | 223 | 3.2 | 0.91 | 5.25 | 56.6 | 0.11 | 0.12 | 3.5 | 0.95 |

Further results (all cells):
- Every smoke analysis is the lowest of the 32 multistart minima (median per cell).
- λ_min(H_dyn) = 0.00–0.04 in every cell, including the references. Along the soft axis the dynamics add almost no
  curvature, so that axis is held by the floor B⁻¹ + R⁻¹ alone.
- Model-point decomposition (strong):
  - D_model is undefined in 5–10 of 10 cases per model, because H_M(x_a^ref) is not positive definite: the reference
    minimum lies in a non-convex part of J_M.
  - Where defined: F1/L1 0.32 vs D_point 0.25; F2/L1 4.41 vs 2.76; E1/F1 3.16 vs 1.66; E2/F2 3.55 vs 1.20.
- Model-point decomposition (weak): D_point = 0.26–0.94 for every model, against D_model = 2.0–5.8.

Figure: tmp/figs/m8r_geom_dashboard_smoke.{png,pdf} (rows: optimization hardness, (a), (b), (c)).

### 4. Findings
1. **Model error changes the problem being solved, not the difficulty of solving it.** In the strong constraint,
   L-BFGS converges in 15–27 gradients in every cell (perfect models 15–22). Each analysis is the global minimum of
   its own cost among 32 starts. In the strong constraint, the share of the region where the cost is non-convex
   (0.61–0.89) and the number of minima (5–8) are of the same order for every model of a truth; they belong to the
   problem (a 1.6-TU window, longer than the decorrelation time), not to the model error.
2. **Physical misspecification moves the minimum and bends the valley (A1).**
   - The mild error F1 leaves the minimum within the analysis uncertainty (d² = 10.5 ≈ χ²₃,0.95) and keeps the bowl
     (D_tot 0.71, valley rotation 1.5°).
   - The strong error F2 moves the minimum by d² = 135. The truth becomes inconsistent with the cost (penalty 65 vs
     1.9), and the misfit at the minimum is 2.4 times the noise level. The bowl is quadratic only near the minimum
     (ρ = 0.13 at the truth), and 39 % of the Hessian comes from the model's curvature (perfect model: 8 %).
   - The minimum therefore sits in a curved valley away from the truth, while the local convexity seen by the
     optimizer is unchanged (non-PD path share 0.06; λ_min of the full Hessian at its floor).
3. **Emulator approximation alone: the minimum moves like the physical error of the same size, and the valley
   rotates (A2).**
   - The good emulators move the minimum as much as F1 does on L1 (d² 7.5–11). The bad emulators move it as much as
     F2 does (146–173), although their one-interval error vs the teacher is 0.44 σ_o against 1.13 σ_o for F2
     (see "Model rectangle — quantitative model quality").
   - Approximation rotates the valley more than misspecification of a similar shift: 8° for the good emulators,
     20–24° for the bad ones, against 7° for F2.
   - It also shortens the quadratic range (ρ 0.57–0.62 vs 0.71–1.04 for the teachers) and lengthens the non-convex
     part of the optimization path (bad emulators 0.17 / 0.35 vs teachers 0.07 / 0.16).
   - It leaves the non-convex volume of the region almost unchanged (F1 0.77 → E1 0.78, E1b 0.76; F2 0.84 → E2 0.86,
     E2b 0.89).
   - So approximation error changes the geometry locally (orientation, curvature along the path), not globally.
4. **Both errors together roughly add (B).**
   - The displacement is set by the physical error (E2, E2b on L1: d² 629 / 864; misfit 2.4–2.7; ρ 0.11–0.15;
     nonlinearity 0.40–0.41, as for F2).
   - The bad emulator adds the rotation (35° for E2b vs 7° for F2).
   - With the mild physical error, the emulator dominates: E1b/L1 d² 81, rotation 22°.
5. **The weak constraint turns the shift into a convex, softer cost.**
   - With the χ²-tuned Q, the truth is consistent again (penalty 1.5–8.8), the misfit is at the noise level
     (0.83–0.98), and the reduced cost is quadratic up to the truth (ρ 0.86–1.01).
   - It is markedly more convex: non-convex volume 0.06–0.64 vs 0.62–0.89, and 2.5–3.5 instead of 6–8 minima for
     the F2 family on L1.
   - The shift of the minimum is not reduced (d² 10–296).
   - The soft axis rotates strongly when the physical error is large (F2/L1 33°, E2/L1 41°, E2b/L1 57°), and
     optimization costs 1.6–4.2 times more gradients. Weak-constraint L-BFGS on the 27-D control is the harder optimization
     of a geometrically simpler (reduced) problem.
   - The shape change is due to the model, not to the moved point (D_point ≤ 0.94 ≪ D_model).
6. **The usual landscape scalars cannot separate these effects.** λ_min(H) is fixed by the floor B⁻¹ + R⁻¹, and the
   dynamics add no curvature along the soft axis (λ_min(H_dyn) ≈ 0 in every cell). κ_H follows λ_max and is
   heavy-tailed. The non-PD share and the gradient count change little in the strong constraint. The quantities
   that separate misspecification from approximation are:
   - the shift of the minimum in the reference metric, and the truth penalty;
   - the rotation of the soft axis;
   - the nonlinearity share;
   - the quadratic range ρ.

### 5. Limitations
- Smoke only: 10 validation cases, below the ≥ 50-case standard. Medians are given, and the IQRs are wide (several
  metrics span an order of magnitude). The findings are trends to confirm on the 200-case test.
- Full observations only; the x-only pattern was not analysed.
- Weak D_tot, D_model and the valley rotation compare the weak reduced Hessian with the strong perfect-model Hessian.
  They include the softening due to Q itself (F1/L1: D_tot 2.93 weak vs 0.71 strong). Weak − strong differences of
  the same model isolate the effect of the scheme.
- D_model is undefined in most strong cases (non-PD H_M at x_a^ref); its median is over the defined cases only.
- E2b weak on L1, case 9: the smoke analysis is not converged in η (re-optimizing η lowers J by 34 %). Its (a)/(b)
  values are taken off the minimum. L1/F2 weak case 2: 0.3 %.
- The multistarts and the η solves use a Newton probe that maps the cost; basins are not those of L-BFGS.
- Region size depends on the farthest analysis of the truth, so its non-convex volume is comparable across the
  models of one truth, not across truths.

### 6. Reproducibility
- Code:
  - src/geom_rect_4dv.py: diagnostics (a)–(c), per (truth, model, scheme);
  - src/fig_geom_rect_4dv.py: dashboard figure and median table.
- Inputs: smoke records tmp/results/m8r/smoke/ of the m8-classic-4dv worktree (L-BFGS, full obs, validation, seed 42).
  The costs are rebuilt from the configuration stored in each record.
- Runs: src/scripts/lists/m8r_geom_smoke.txt (23 lines), sbatch jobs 85166–85171 (CPU only, one thread per line). The
  strong cells take 2–10 min and the weak cells 12–48 min.
- Outputs:
  - tmp/results/m8r_geom/smoke/<truth>_<model>_<scheme>.nc (per case);
  - tmp/results/m8r_geom/geom_smoke_table.md (median [IQR]);
  - tmp/results/m8r_geom/geom_smoke.md (reading guide);
  - tmp/figs/m8r_geom_dashboard_smoke.{png,pdf}.
- Fixed settings:
  - 200 region points per case, seed 1000 × truth index + case;
  - 32 starts, seed 7 + 1000 × truth index;
  - cluster tolerance 0.1;
  - η solved when |∇_η J| < 10⁻⁵ (region) and < 10⁻⁷ (analyses).

## M8-R — Observation gap: 9 vs 5 observations in the 1.6-TU window (smoke, 2026-11-30 / 12-01)

### 1. Objective
- Test one change of the M8-R configuration: observations every 40 steps (5 times: t = 0, 40, 80, 120, 160) instead of
  every 20 steps (9 times), with the window (1.6 TU), R = 4 I, first guess, static B, optimizers and learning rates
  unchanged.
- Questions: (i) is the strong-constraint 4D-Var cost harder to minimize with fewer observations; (ii) is the impact of
  model misspecification and model approximation on the analysis larger with 5 observations; (iii) do the B inflation
  and the model-error covariance Q, both chosen on the 9-observation problem, have to be re-chosen?

### 2. Method
- **Data.** The 5-observation data are the 9-observation data with every other observation time removed
  (src/make_obs_gap.py): same truth trajectories, same noise realizations at the kept times, same shared first guess x_b
  (truth model, 0.5-TU lagged forecast valid at t₀ − 5 steps). Truths L1, F1 and F2 (stages A1, A2, B of M8-R).
- **Background covariance.** B is estimated from the t₀ innovations only, B = E[d dᵀ] − R with d = y(t₀) − x_b
  (src/estimate_b.py). The t₀ observation and x_b are unchanged, so B is identical for both observation gaps and is not
  re-estimated. The first guess is not cycled, so its error does not depend on the observation density.
- **Smoke matrix.** The full M8-R smoke (13 truth–model pairs; strong and weak; GD, Adagrad, Adam, L-BFGS; full and
  x-only observations; 10 validation cases; 184 runs) was repeated with 5 observations.
- **Q re-tuning.** Each η now covers 40 steps instead of 20, so the 20-step Q is too small. Q = q I was re-tuned by the
  same χ² rule (median over 50 training cases of 2 J_min / p closest to 1, plateau rule 5 %; weak L-BFGS, full obs;
  q grid 10⁻³–10², and to 10³ for truth L1; 234 runs). The weak smoke (80 runs) was rerun with the new Q.
- **B inflation.** L-BFGS with B × b, b ∈ {1, 4, 16} (b = 4 is the M8-R default), strong and weak, full and x-only,
  10 validation cases, at both observation gaps (2 × 138 runs).
- **Global minimum of the strong cost** (src/global_min_4dv.py). For each case, J(x₀) is evaluated on a 61³ grid over a box
  containing x_b, the L-BFGS analysis x_a and x_true (margin 4, half-width ≥ 6). The 30 lowest grid local minima
  (26-neighbour), x_a and x_true are refined with L-BFGS-B (exact gradient), and minima closer than 10⁻³ are merged.
  Recorded per case: number of local minima, global minimum x*, whether x_a lies in the basin of x*, and whether
  L-BFGS stopped before a stationary point (J(x_a) more than 1 % above the minimum reached from x_a). Model-error
  impact without optimizer effects: |x*_model − x*_ref| and err(x*_model) − err(x*_ref), ref = perfect model of the
  truth, per case. Strong constraint, full observations, all 13 pairs, both gaps, b ∈ {1, 4, 16}.
- IC error = |x_a(0) − x_true(0)|; fc1 = forecast RMSE 1 TU after the window, forecast with the estimation model.
  Values: mean ± std over the 10 cases unless stated.

### 3. Results

**3.1 Strong 4D-Var, L-BFGS, full observations (B × 4).**

| truth | model | IC error, 9 obs | IC error, 5 obs | fc1, 9 obs | fc1, 5 obs | gradients 9 → 5 |
|---|---|---|---|---|---|---|
| L1 | L1 | 1.31 ± 0.74 | 1.39 ± 0.71 | 0.91 ± 0.87 | 1.11 ± 0.91 | 22 → 23 |
| L1 | F1 | 1.82 ± 0.73 | 2.09 ± 1.30 | 1.72 ± 1.15 | 2.60 ± 2.19 | 25 → 18 |
| L1 | F2 | 5.58 ± 3.32 | 4.76 ± 2.79 | 8.86 ± 4.87 | 9.12 ± 5.06 | 20 → 31 |
| L1 | E1 | 2.55 ± 0.98 | 3.06 ± 1.74 | 2.41 ± 1.50 | 4.25 ± 3.32 | 22 → 19 |
| L1 | E2 | 6.06 ± 3.29 | 5.64 ± 2.66 | 9.28 ± 5.83 | 10.24 ± 5.25 | 26 → 29 |
| L1 | E1b | 3.22 ± 1.19 | 3.81 ± 2.15 | 3.15 ± 1.51 | 4.55 ± 3.90 | 23 → 20 |
| L1 | E2b | 6.71 ± 3.52 | 5.28 ± 3.05 | 8.37 ± 5.15 | 8.22 ± 4.59 | 22 → 22 |
| F1 | F1 | 1.51 ± 0.68 | 1.70 ± 0.68 | 3.31 ± 4.56 | 3.45 ± 5.39 | 21 → 22 |
| F1 | E1 | 1.65 ± 0.74 | 1.79 ± 0.89 | 5.24 ± 6.82 | 4.47 ± 6.42 | 21 → 19 |
| F1 | E1b | 2.64 ± 0.76 | 2.83 ± 1.17 | 7.07 ± 6.47 | 6.34 ± 6.09 | 27 → 26 |
| F2 | F2 | 1.43 ± 0.70 | 1.72 ± 0.76 | 4.73 ± 6.18 | 7.16 ± 9.58 | 27 → 22 |
| F2 | E2 | 1.45 ± 0.70 | 1.76 ± 0.68 | 5.46 ± 6.07 | 7.79 ± 9.04 | 28 → 24 |
| F2 | E2b | 2.02 ± 1.56 | 2.08 ± 1.28 | 7.32 ± 7.89 | 6.77 ± 9.25 | 29 → 30 |

No run diverged (184/184 at 5 observations). The mean first-guess error is 4.14 (truth L1), 6.33 (F1) and 7.01 (F2).

**3.2 Global minimum of the strong cost (full observations, B × 4).**

| truth | model | # local minima, 9 → 5 | L-BFGS in global basin, 9 → 5 | IC error of x*, 9 → 5 | \|x*_m − x*_ref\|, 9 → 5 |
|---|---|---|---|---|---|
| L1 | L1 | 1.5 → 2.1 | 10/10 → 10/10 | 1.31 → 1.39 | — |
| L1 | F1 | 2.0 → 2.3 | 10/10 → 9/10 | 1.82 → 1.77 | 0.82 → 0.73 |
| L1 | F2 | 2.2 → 2.6 | 8/10 → 9/10 | 5.43 → 4.60 | 4.72 → 3.99 |
| L1 | E1 | 1.9 → 2.3 | 10/10 → 8/10 | 2.55 → 2.45 | 1.75 → 1.61 |
| L1 | E2 | 1.7 → 2.4 | 9/10 → 6/10 | 5.95 → 5.09 | 5.33 → 4.54 |
| L1 | E1b | 2.0 → 2.4 | 10/10 → 8/10 | 3.22 → 3.01 | 2.79 → 2.53 |
| L1 | E2b | 2.0 → 2.8 | 8/10 → 7/10 | 6.18 → 5.23 | 5.76 → 5.01 |
| F1 | F1 | 1.7 → 1.8 | 10/10 → 10/10 | 1.51 → 1.69 | — |
| F1 | E1 | 1.6 → 1.9 | 10/10 → 10/10 | 1.65 → 1.79 | 0.97 → 0.91 |
| F1 | E1b | 1.6 → 1.6 | 10/10 → 10/10 | 2.64 → 2.83 | 2.43 → 2.27 |
| F2 | F2 | 1.9 → 2.3 | 10/10 → 10/10 | 1.43 → 1.72 | — |
| F2 | E2 | 1.6 → 2.4 | 10/10 → 10/10 | 1.45 → 1.76 | 0.64 → 0.65 |
| F2 | E2b | 1.8 → 1.9 | 8/10 → 10/10 | 1.97 → 2.08 | 1.84 → 1.58 |

At 9 observations, three of the L1-truth misses are L-BFGS runs stopped before a stationary point (F2: 2, E2b: 1), not
convergence to a secondary minimum; at 5 observations no run stopped short. Case 4 (median first-guess error, shown in
tmp/figs/m8r_geom_L1_strong_o40): at 5 observations E2 converges to a secondary minimum (J = 95.7 vs J* = 20.3); the
other models reach x*.

**3.3 Q re-tuned for the 40-step gap.**

| truth | model | q (20-step gap) | q (40-step gap) | median 2 J_min / p |
|---|---|---|---|---|
| L1 | F1 / F2 / E1 | 0.1 / 3.16 / 0.056 | 0.056 (plateau) / 10 / 0.18 (plateau) | 0.95 / 0.94 / 0.96 |
| L1 | E2 / E1b / E2b | 3.16 / 0.32 / 3.16 | 5.62 / 0.56 / 10 | 1.11 / 1.01 / 0.94 |
| F1 | E1 / E1b | 0.18 / 1.0 | 0.001 (lower edge) / 0.32 | 0.94 / 1.02 |
| F2 | E2 / E2b | 0.032 / 0.056 | 0.001 (lower edge) / 0.032 (plateau) | 0.85 / 0.96 |

For E1/F1 and E2/F2 the ratio is below 1 and flat down to q = 10⁻³: the χ² test detects no model error, so a grid
extension would not move the pick and the weak constraint reduces to the strong one.

Weak 4D-Var, L-BFGS, full observations, IC error (fc1):

| truth | model | 9 obs | 5 obs, 20-step Q | 5 obs, re-tuned Q |
|---|---|---|---|---|
| L1 | F1 | 1.77 (1.46) | 2.02 (2.56) | 2.05 (2.57) |
| L1 | F2 | 2.41 (5.00) | 4.03 (6.46) | 3.58 (6.18) |
| L1 | E1 | 2.38 (2.17) | 2.77 (3.71) | 2.75 (3.67) |
| L1 | E2 | 2.43 (5.49) | 3.11 (7.47) | 2.95 (7.52) |
| L1 | E1b | 2.68 (2.27) | 3.08 (3.80) | 2.87 (3.86) |
| L1 | E2b | 2.63 (7.21) | 3.08 (8.83) | 2.93 (8.54) |
| F1 | E1 / E1b | 1.57 / 2.00 | 1.78 / 2.30 | 1.79 / 2.32 |
| F2 | E2 / E2b | 1.61 / 2.21 | 1.78 / 2.14 | 1.76 / 2.17 |

**3.4 B inflation at 5 observations** (L-BFGS, re-tuned Q; mean IC error for B × 1 / 4 / 16).

| truth, obs | strong | weak |
|---|---|---|
| L1, full | L1 1.33 / 1.39 / 1.60; F2 4.57 / 4.76 / 4.93; E2 4.70 / 5.64 / 6.62; E2b 5.01 / 5.28 / 5.46 | F2 3.36 / 3.59 / 3.78; E2 2.86 / 2.95 / 3.13; E2b 2.83 / 2.93 / 3.08 |
| L1, x-only | L1 2.87 / 3.29 / 4.16; F2 5.79 / 7.06 / 13.23; E2 6.63 / 7.22 / 10.30 | F2 3.83 / 4.21 / 4.96; E2b 3.88 / 4.74 / 6.15 |
| F1 / F2, full | F1 1.84 / 1.70 / 1.81; F2 1.87 / 1.72 / 1.72 | E1b 2.72 / 2.33 / 2.25; E2 1.89 / 1.76 / 1.75 |

fc1 and the share of iterates with a non-positive-definite Hessian change little with b. No run diverged (138/138).

**3.5 Global minimum vs B inflation** (strong, full observations; mean over the models of the truth group).

| truth | obs | B × 1 | B × 4 | B × 16 |
|---|---|---|---|---|
| L1 | 9 | 2.00 minima, L-BFGS at x* 91 % | 1.90, 93 % | 1.97, 89 % |
| L1 | 5 | 2.43, 84 % | 2.41, 81 % | 2.40, 83 % |
| F1 + F2 | 9 | 1.75, 97 % | 1.70, 97 % | 1.73, 98 % |
| F1 + F2 | 5 | 2.22, 100 % | 1.98, 100 % | 1.88, 100 % |

Per model, E2 on truth L1 at 5 observations has the lowest success rate at every b (6–7/10). The IC error of x* rises
slightly with b for every model (e.g. L1/F2, 5 obs: 4.44 / 4.60 / 4.76).

### 4. Findings
1. **Fewer observations make the strong 4D-Var cost harder to minimize.**
   - Halving the observation times increases the number of local minima at every B inflation: by 0.4–0.5 per case on
     truth L1, and by 0.47 / 0.28 / 0.15 (B × 1 / 4 / 16) on truths F1 and F2 (§3.5).
   - On truth L1 the L-BFGS analysis reaches the global minimum less often (about 90 % → 83 %), most strongly for the
     F2-family emulators (E2 9/10 → 6/10, E1 and E1b 10/10 → 8/10).
   - The curvature at the analysis does not show this: κ_H and the non-PD share at the analysis decrease. These are
     local quantities at the point where L-BFGS stopped and do not detect a secondary minimum.
2. **With 5 observations the model-error impact on the initial condition is smaller, not larger.**
   - At the global minimum, the model-induced shift |x*_model − x*_ref| decreases by 8–16 % for every L1-truth model
     (F2 4.72 → 3.99, E2 5.33 → 4.54, E2b 5.76 → 5.01) and is unchanged for the emulators of F1 and F2 (§3.2).
   - For F2, E2 and E2b on L1 the IC error therefore decreases (F2 5.43 → 4.60 at x*), but it stays above the
     first-guess error (4.14): these analyses are worse than the first guess at both gaps. With 15 instead of 27 scalar
     observations, J_b weighs relatively more and holds x₀ nearer x_b, which limits how much the misspecified dynamics
     can displace x₀.
   - The larger model-error impact seen in the L-BFGS table at 5 observations (e.g. E1/L1: IC 3.06 vs 2.45 at x*) is an
     optimization effect: it comes from analyses in secondary minima.
3. **The forecast degrades with fewer observations.** fc1 increases for most models at 5 observations, including the
   perfect model (L1 0.91 → 1.11, F2 reference 4.73 → 7.16) (§3.1).
4. **Q must be re-tuned when the observation gap changes; B need not be re-estimated.**
   - B depends only on the t₀ innovations, which are unchanged.
   - The χ²-optimal q grows for the large-error models on truth L1 (F2 and E2b 3.16 → 10, E2 3.16 → 5.62), consistent
     with model error accumulated over 40 instead of 20 steps.
   - With the re-tuned Q the weak analysis improves where the model error is large (F2/L1 IC 4.03 → 3.58). Weak
     4D-Var at 5 observations remains worse than at 9 observations for every L1-truth model.
5. **B inflation does not offset the loss of observations.**
   - The number of local minima depends little on b at 9 observations. At 5 observations it is flat on truth L1 and
     decreases with b on truths F1/F2 (2.22 → 1.88), so a tighter B (b = 1) does not make the cost more convex.
   - The L-BFGS success rate does not depend on b.
   - On truth L1 the IC error increases monotonically with b for every model and both schemes, most strongly with x-only
     observations (F2 strong 5.79 → 13.23).

### 5. Limitations
- Smoke only: 10 validation cases, below the ≥ 50-case standard. Differences of about one case or 0.2 local minima are
  within case-to-case variability. The increase in the number of minima with 5 observations is present for all b and
  both truth groups (smallest on F1/F2 at B × 16, +0.15); the b effects are not consistent.
- The global-minimum search covers the strong constraint and full observations only; the weak control (15–27
  dimensions) is not searchable on a grid, and x-only observations were not searched. Forecasts from x* were not
  computed.
- The grid search is restricted to a box around x_b, x_a and x_true; minima outside it are not counted.
- Learning rates of GD, Adagrad and Adam were not re-tuned for 5 observations.

### 6. Reproducibility
- Data: python src/make_obs_gap.py --k 2 --suffix _o40 → tmp/data_o40, tmp/data_tF1_o40, tmp/data_tF2_o40. The
  20-step Q is kept as q_chi2_seed42_o20tuned.json in each folder.
- Lists (src/scripts/m8_lists.py, option --suffix _o40):
  - rect_smoke 23 --suffix _o40 (smoke); rect_smoke 1 --suffix _o40 --weak-only (weak rerun);
  - qtune 20 --suffix _o40 and qtune_extra 1 --suffix _o40, then python src/select_q.py --suffix _o40;
  - rect_binfl 1 [--suffix _o40] (B inflation).
- Global minimum: python src/global_min_4dv.py <record .nc> <out .json>; summaries python src/report_global_min.py
  [binfl].
- Jobs (CPU only): smoke 85318–85340, report 85341; global minimum (B × 4) 86688–86713; Q tuning 86781–86804,
  select_q 86806; B inflation + weak rerun (5 obs) 86813–86841, report 86842; B inflation (9 obs) 86952–86969; global
  minimum vs b: 52 jobs from 86970 (87006, 87016 moved to sl-mee-br-208).
- Outputs:
  - tmp/results/m8r/smoke_o40/, rect_smoke_o40.{md,csv} (re-tuned Q), rect_smoke_o40_qo20.{md,csv} and
    smoke_o40_qo20/ (20-step Q);
  - tmp/results/m8r/qtune_o40/, qtune_o40.md;
  - tmp/results/m8r/binfl_o40/, binfl_o40.md; tmp/results/m8r/binfl/ (9 obs);
  - tmp/results/m8r/globalmin/{smoke, smoke_o40, binfl, binfl_o40}/, global_min.md, global_min_binfl.md;
  - figures tmp/figs/m8r_obsgap_{full,x_only}, m8r_binfl_o40_{full,x_only}, m8r_globalmin_binfl,
    m8r_scheme_case4_o40, m8r_{land,geom}_*_o40.
