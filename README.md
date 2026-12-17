# dameta — 4D-Var under model error on a coupled slow–fast Lorenz-63, and learning to optimize it

Initial-condition estimation by 4D-Var on a **coupled slow–fast Lorenz-63** (6 variables), with a controlled set of
imperfect models (physical misspecification and neural emulators). Two questions: (1) how does model error change
strong- and weak-constraint 4D-Var, its analysis and the dynamical consistency of that analysis, and (2) can a
meta-learned optimizer, trained once and run with no teacher and no truth at inference, replace the classical solver?

Current configuration: **grid v6** (branch `m10-coupled-l63`, 2026-12-17). Window 3.2 TU, observations of x and X
every 40 steps, weak constraint with the true model-error covariance, coupled-consistency metrics C1 / C2.
Earlier studies on the single L63 are listed in §5.

---

## 1. Models

### 1.1 Coupled slow–fast L63 (truth L1)

A fast L63 $(x, y, z)$ coupled to a slow L63 $(X, Y, Z)$ (Peña & Kalnay 2004 type, symmetric form):

```math
\begin{aligned}
\dot x &= \sigma (y - x) - c\,S X,          &\qquad \dot X &= \tau \sigma (Y - X) - c\,x,\\
\dot y &= \rho x - y - x z + c\,S Y,        &       \dot Y &= \tau \rho X - \tau Y - \tau S X Z + c\,y,\\
\dot z &= x y - \beta z + c_z Z,            &       \dot Z &= \tau S X Y - \tau \beta Z - c_z z .
\end{aligned}
```

Left: fast subsystem; right: slow subsystem. The coupling terms carry $c$ and $c_z$.

$\sigma = 10$, $\rho = 28$, $\beta = 8/3$, time-scale ratio $\tau = 0.1$, amplitude ratio $S = 1$, coupling $c = c_z = 0.15$ (weak);
RK4, Δt = 0.01, float64. State (x, y, z, X, Y, Z); fast = first three, slow = last three.

| model | Lyapunov spectrum (TU⁻¹) | e-folding time of the ACF, x / X (TU) | ACF z / Z (TU) |
|---|---|---|---|
| L1 | 0.869, 0.095, 0.014, −0.021, −1.474, −14.52 | 0.31 / 3.08 | 0.15 / 1.26 |
| F1 | 0.861, 0.085, −0.008, 0.002, −1.488, −14.73 | 0.31 / 2.75 | 0.15 / 1.11 |
| F2 | 0.964, 0.074, 0.006, 0.013, −1.613, −15.93 | 0.27 / 2.78 | 0.13 / 1.09 |

20 trajectories × 500 TU after a 50-TU spin-up; all three bounded. Exponents: fast unstable (+0.87), slow unstable
(+0.095), two neutral, **slow-stable (−1.47, CLV 5)** and **fast-stable (−14.5, CLV 6)**. The two stable directions
are used by the C1 metric (§3).

### 1.2 The model rectangle

```
            L1 = truth of the OSE
             │  (physical misspecification)
            F1 ──(emulator approximation)──▶ E1 (good) ──▶ E1b (bad)
             │  (physical misspecification)
            F2 ──(emulator approximation)──▶ E2 (good) ──▶ E2b (bad)
```

| model | definition | m vs L1 | w vs L1 |
|---|---|---|---|
| **L1** | truth: coupled L63 above | 0 | 0 |
| **F1** | L1 with σ, ρ, β biased by **+1.7 %** (10.17, 28.48, 2.713) | 0.072 | 1.31 ± 0.85 |
| **F2** | L1 with σ, ρ, β biased by **+10.4 %** (11.04, 30.91, 2.944) | 0.453 | 3.28 ± 0.65 |
| **E1** | good emulator of F1 | 0.103 | 1.63 ± 0.86 |
| **E2** | good emulator of F2 | 0.465 | 3.41 ± 0.70 |
| **E1b** | bad emulator of F1 | 0.176 | 3.18 ± 1.04 |
| **E2b** | bad emulator of F2 | 0.497 | 4.65 ± 1.05 |

m / w = RMS error over the 6 variables against L1, from the true state, accumulated over 20 steps (m) or the 3.2-TU
window (w, mean ± std), / σ_o (σ_o = 2); 200 test cases. Bias = (σ, ρ, β) × (1 + ε d), d = (1, 1, 1)/√3, ε = 3 % / 18 %,
the same in both subsystems (τ, S, c, c_z unchanged). Emulators: MLP tendency (1 hidden layer × 24, SiLU) + RK4,
trained on 10 trajectories of the teacher, 10 000 steps (good) or 3 000 steps (bad). Registry
`src/configs/cl63_models.yaml`, picks `tmp/emulators_cl63/selected.json`.

### 1.3 Butterflies

Fast attractor (x, z) and slow attractor (X, Z) of each model, 1000 TU after a 20-TU spin-up from the same state.
F2 and its emulators have a larger fast attractor. The bad emulators keep a fast butterfly but distort the slow one.

![Attractors](docs/figures/cl63_attractor.png)

**Same initial condition.** x(t) and X(t) of every model from the true state of L1 test case 0. Grey: L1. Shaded:
the 3.2-TU assimilation window.

![Same IC](docs/figures/cl63_same_ic.png)

**Two initial conditions 10⁻³ apart.** Each model is run from x₀ and from x₀ + 10⁻³ (1, …, 1)/√6. The plot shows the
fast (top) and slow (bottom) distance between the two runs (log), for test cases 0 and 1. One example per case, no
statistics.

![Two ICs](docs/figures/cl63_twin_ic.png)

### 1.4 Error growth

Ensemble centred on the true past state: members = M^τ(x_true(t₀ − τ) + ε), ε ~ N(0, 2 I₆), τ = 0.5 TU, 200 test
windows × 10 members. Error = member − the model's own unperturbed forecast M^τ(x_true(t₀ − τ)). Median RMS error per
subsystem. Dotted line: saturation √(2σ²) (L1 climatological variance per variable).

![Ensemble error growth](docs/figures/cl63_error_growth.png)

**Decorrelation time.** Per run and subsystem s: ρ_s(t) = 1 − |d_s(t)|² / (2 Σ_{v∈s} σ_v²), d = member − own
control. T_dec = first lead with ρ_s < 0.5, in TU after t₀ (horizon 11.6 TU; "> 11.6" = not reached).

| model | T_dec fast: median [5 %, 95 %] | T_dec slow: median [5 %, 95 %] |
|---|---|---|
| L1 (truth) | 0.78 [0.00, 4.02] | > 11.6 [2.71, > 11.6] |
| F1 | 0.78 [0.00, 3.87] | > 11.6 [2.57, > 11.6] |
| F2 | 0.74 [0.00, 3.41] | 10.93 [2.12, > 11.6] |
| E1 | 0.73 [0.00, 3.62] | > 11.6 [2.56, > 11.6] |
| E2 | 0.72 [0.00, 3.34] | 9.53 [2.07, > 11.6] |
| E1b | 0.77 [0.00, 4.00] | 10.02 [2.24, > 11.6] |
| E2b | 0.76 [0.00, 4.00] | 9.16 [2.33, > 11.6] |

## 2. 4D-Var under model error

### 2.1 Problem (grid v6)

Window L = 320 steps (3.2 TU); observations of **x and X** (the first variable of each subsystem) every 40 steps,
9 times (t = 0, 40, …, 320); R = σ_o² I, σ_o² = 4.

**Strong constraint** (control $x_0 \in \mathbb{R}^6$):

```math
J(x_0) = \tfrac12 (x_0 - x_b)^\top B^{-1} (x_0 - x_b)
       + \tfrac12 \sum_{i=0}^{8} \big(y_i - H\,\mathcal{M}_{0 \to t_i}(x_0)\big)^\top R^{-1} \big(y_i - H\,\mathcal{M}_{0 \to t_i}(x_0)\big),
\qquad t_i = 40\,i .
```

**Weak constraint** (control $(x_0, \eta_1, \dots, \eta_8) \in \mathbb{R}^{54}$), model error added at each
observation time:

```math
x(t_i) = \mathcal{M}^{40}\big(x(t_{i-1})\big) + \eta_i, \qquad
J(x_0, \eta) = \tfrac12 \lVert x_0 - x_b \rVert^2_{B^{-1}}
              + \tfrac12 \sum_{i=0}^{8} \lVert y_i - H\,x(t_i) \rVert^2_{R^{-1}}
              + \tfrac12 \sum_{i=1}^{8} \lVert \eta_i \rVert^2_{Q^{-1}} .
```

$H$ selects $x$ and $X$; $R = \sigma_o^2 I$, $\sigma_o^2 = 4$.

| item | setting |
|---|---|
| estimation model M | the problem's model (L1, F1, F2, E1, E2, E1b, E2b); the truth generates the observations |
| first guess x_b | 50-step forecast **of the estimation model** from x_true(t₀ − 55) + (0, N(0, 2 I₃)), used at t₀: fast part = 5-step timing error + model error, slow part = perturbation + model error |
| B | static 6 × 6 per model, truth-free: B = E[d dᵀ] − R, d = virtual full observation at t₀ − x_b (training cases), eigenvalues floored at 1 % of tr(B)/6, used as 4B |
| Q | **oracle Q_true** = diag of the mean η_true² per 40-step interval, η_true,i = x_true(t_i) − M^{40}(x_true(t_{i−1})), first 200 training cases per (truth, model). Weak runs only where the model is imperfect |
| solver | strong-Wolfe L-BFGS on the exact gradient (the reference, "teacher"); stop when the relative change of J < 10⁻⁶, at most 1000 iterations |
| cases | 20 test cases per problem (40 when two problems are pooled in a setting). A diverged analysis (non-finite or \|x₀\| > 10³) would be replaced by x_b; none occurred |

**Twin settings.** Observations, first-guess recipe, B rule and Q rule are the same in every setting. Only the
truth and the estimation model change.

| setting | truth (obs) | estimation model | isolates | constraints |
|---|---|---|---|---|
| OSSE perfect | F1 / F2 | F1 / F2 | DA error without model error | strong |
| OSSE good / bad emulator | F1 / F2 | E1, E1b / E2, E2b | emulator approximation alone | strong, weak |
| OSE spec good / bad | L1 | F1 / F2 | physical misspecification | strong, weak |
| OSE approx good / bad | L1 | E1, E2 / E1b, E2b | approximation + misspecification | strong, weak |

12 (truth, model) pairs give 22 problems: 12 strong and 10 weak. Pooled in pairs, they form the 13 settings of §3–4.

### 2.2 The scheme on one case

OSSE truth F1, test case 11 (the case with the median strong − weak IC-error gain of E1b among the 20). Each model
assimilates the same 9 observations (○, x top, X bottom). The plot shows each model's strong (blue) and weak (orange)
L-BFGS analysis over the window and the forecast after it. Dashed: the model's free run from its own first guess.
Black: truth. In the weak analysis η_i adds a jump at each observation time. Panel titles give the IC error
|x₀ − x_true(0)|.

![4D-Var scheme, one case](docs/figures/cl63_4dv_scheme.png)

### 2.3 Impact of model error: strong vs weak

Means over the 20 test cases of each (truth, model) pair (L-BFGS). Grey: no DA (the first guess); blue: strong;
orange: weak (Q_true).

![Strong vs weak per problem](docs/figures/cl63_4dv_impact.png)

**Table 2.1 — L-BFGS, strong vs weak, per (truth, model) pair** (mean ± std over 20 test cases; IC error, forecast
RMSE and model runs are defined in §3).

| setting | truth | model | IC: no DA | IC: strong | IC: weak | fcst: no DA | fcst: strong | fcst: weak | runs: strong | runs: weak |
|---|---|---|---|---|---|---|---|---|---|---|
| OSSE | F1 | F1 | 6.31 ± 2.63 | 3.24 ± 1.67 | — | 8.35 ± 4.04 | 5.84 ± 1.55 | — | 55.7 ± 22 | — |
| OSSE | F1 | E1 | 5.72 ± 2.58 | 4.27 ± 2.48 | 4.06 ± 1.8 | 8.98 ± 3.16 | 6.47 ± 1.9 | 6.52 ± 1.92 | 69.7 ± 33.4 | 164 ± 66 |
| OSSE | F1 | E1b | 6.09 ± 3.09 | 9.41 ± 6.06 | 5.46 ± 1.77 | 12.8 ± 2.84 | 11.7 ± 2.98 | 11.3 ± 2.54 | 70.4 ± 30.5 | 216 ± 167 |
| OSSE | F2 | F2 | 6.01 ± 2.58 | 2.98 ± 1.31 | — | 9.55 ± 3.75 | 6.25 ± 2.09 | — | 97.4 ± 117 | — |
| OSSE | F2 | E2 | 5.37 ± 2.35 | 3.69 ± 1.85 | 4.11 ± 2.04 | 10.5 ± 3.51 | 7.98 ± 2.9 | 7.67 ± 2.54 | 81.5 ± 103 | 177 ± 93.8 |
| OSSE | F2 | E2b | 6.39 ± 3.03 | 11.9 ± 6.2 | 6.55 ± 3.55 | 13.7 ± 2.13 | 13.4 ± 2.63 | 13.1 ± 2.3 | 112 ± 79.2 | 293 ± 179 |
| OSE | L1 | F1 | 5.1 ± 2.23 | 4.04 ± 1.86 | 3.75 ± 1.55 | 7.93 ± 3.72 | 7.17 ± 1.9 | 7.28 ± 2.24 | 50.2 ± 24 | 195 ± 80.2 |
| OSE | L1 | F2 | 10.7 ± 7.8 | 13.6 ± 7.64 | 12 ± 8.39 | 10.3 ± 3.35 | 9.61 ± 2.68 | 8.88 ± 2.35 | 213 ± 310 | 707 ± 408 |
| OSE | L1 | E1 | 5.98 ± 4.33 | 5.11 ± 1.88 | 4.98 ± 3.87 | 8.63 ± 3.08 | 7.69 ± 2.3 | 7.77 ± 2.43 | 59 ± 46.9 | 151 ± 82.8 |
| OSE | L1 | E2 | 11.5 ± 8.45 | 14.4 ± 10.3 | 10.6 ± 6.85 | 11 ± 3.08 | 9.17 ± 2.94 | 8.63 ± 1.32 | 108 ± 100 | 461 ± 307 |
| OSE | L1 | E1b | 7.22 ± 5.44 | 9.64 ± 4.67 | 6.34 ± 4.28 | 12.9 ± 2.36 | 11.9 ± 2.58 | 10.5 ± 2.95 | 85.5 ± 53.6 | 232 ± 108 |
| OSE | L1 | E2b | 13.8 ± 7.62 | 16.6 ± 8.27 | 12.2 ± 7.18 | 14.8 ± 2.25 | 13.6 ± 1.76 | 12.9 ± 2.46 | 262 ± 367 | 579 ± 396 |

- With the perfect model, strong 4D-Var halves the first-guess IC error (OSSE F1 | F1 6.31 → 3.24, F2 | F2 6.01 → 2.98).
- With a good emulator or mild misspecification (F1 | E1, F2 | E2, L1 | F1, L1 | E1), strong still improves the IC.
  Weak is within one std of strong.
- With large model error (bad emulators, the F2 family in the OSE), the strong-constraint minimum is **worse than the
  first guess** in IC error in all six such pairs (e.g. OSSE F1 | E1b 6.09 → 9.41, OSE L1 | E2b 13.8 → 16.6). Weak
  with Q_true brings it back to about the first guess or below (5.46, 12.2) in five of them. The exception is OSE
  L1 | F2: weak 12.0 vs no DA 10.7. In every pair the strong forecast RMSE is below the no-DA forecast.
- Weak costs 2.2–4.3 × the model runs of strong.

### 2.4 Model error changes the landscape of J

Strong-constraint J on one plane of the 6-D initial-state space. OSSE truth F1, test case 11 (the case of §2.2). The
plane passes through x_true(0) and is spanned by the directions to the F1 (perfect model) and E1b (bad emulator)
L-BFGS analyses, so both lie exactly in it; the E1 analysis is projected (1.3 off-plane). Every panel shares the plane
and the colour scale. Each J uses its own first guess, B and model, and the same observations. Top: J of F1, E1, E1b
with the truth (★) and the model's analysis (●). Bottom: J of the three models along the segments truth → E1b analysis
(left) and truth → F1 analysis (right).

![J landscape under model error](docs/figures/cl63_4dv_landscape.png)

- With F1 and E1, the deep valley of J passes through the truth: J(x_true) = 10 and 12.
- With E1b the valley moves away from the truth: E1b's J is 63 at x_true and 18 at its analysis, 7.4 away. The left
  profile shows the minima of F1 / E1 next to the truth (s ≈ 0–0.2) and the E1b minimum near its analysis (s ≈ 0.8–1).
- The 3.2-TU window makes J rugged with several valleys. On this case the perfect-model L-BFGS run also stops in a
  secondary valley (J(x_a) = 52 > J(x_true) = 10, IC error 2.32), so not every distance between analysis and truth
  is caused by model error.

One case only. The L-BFGS analyses were re-run for this case and match the stored records within 0.03.

## 3. Metrics and results

### 3.1 Definitions

All metrics are per test case, then mean ± std over the cases of a setting. Reference rows: **no DA** = the first
guess x_b scored with the same metrics.

| metric | definition |
|---|---|
| **IC error** | \|x₀ᵃ − x_true(0)\|₂ over the 6 variables |
| **fcst RMSE** | forecast of the **estimation model** from the end of the analysed window (η included for weak), RMS over the 6 variables against the truth, averaged over leads 1–500 (5 TU) after the window |
| **‖a5‖, ‖a6‖ (C1)** | covariant split of e(t) = M_est^t(x₀ᵃ) − x_true(t) (IC only, no η) on the **truth** covariant Lyapunov vectors at x_true(t): e = Σ_{i≤4} c_i b_i + a5 v5 + a6 v6, with b_i = backward Lyapunov vectors 1–4 (unstable + neutral), v5 = CLV 5 (slow-stable, −1.47 TU⁻¹, e-fold 0.68 TU), v6 = CLV 6 (fast-stable, −14.5 TU⁻¹, e-fold 0.07 TU). Unit vectors; t = 0 and 40. Truth = 0 |
| **slow→fast, fast→slow (C2)** | cross-subsystem transfer of the IC error, with x = (u fast, v slow) and r(t) = M_est^t(u_t, v_t) (estimation model from the true state): slow→fast(t) = ‖P_fast M_est^t(u_t, v_a) − P_fast r(t)‖, fast→slow(t) = ‖P_slow M_est^t(u_a, v_t) − P_slow r(t)‖, t = 40 (also 160, 320 in the full tables). The reference r removes the model's own error, so only the transferred IC error remains |
| **model runs** | forward + adjoint model runs per case (gradients; the line-search trials included for L-BFGS) |

**Reading C1.** Errors along CLV 5 / 6 point off the attractor (Kaplan–Yorke dimension of L1 ≈ 4.65 in 6-D: the
attractor fills CLV 1–4, CLV 5 only partly, CLV 6 not at all). The dynamics expels them after t₀, so they barely show
in the forecast RMSE. Observations constrain CLV 6 almost not at all: J is nearly flat along it. ‖a6‖ = fast imbalance
of the analysis (initialization shock). ‖a5‖ above its perfect-model level = model error aliased into the slow IC by
the strong-constraint minimum. The split is linear theory on IC errors of 3–14 (attractor size ~20), so compare
methods on the same cases rather than reading the values as physical amplitudes.

**Reading C2.** slow→fast(40) is the fast error at t = 40 created only by the slow IC error through the coupling. It
scales with the whole slow IC error. It is the dynamical consequence of a5 at t = 40. At t = 160 / 320 chaotic growth
dominates (std ≥ mean).

### 3.2 Results — no DA vs L-BFGS strong vs weak

**Table 3.1 — per setting** (mean ± std over the pooled test cases: 40 for two-problem settings, 20 for OSE F1 / F2).

| setting | method | IC error | fcst RMSE | ‖a5‖ t0 | ‖a6‖ t0 | ‖a5‖ t40 | ‖a6‖ t40 | slow→fast 40 | fast→slow 40 | model runs |
|---|---|---|---|---|---|---|---|---|---|---|
| OSSE perfect | no DA (x_b) | 6.16 ± 2.61 | 8.95 ± 3.94 | 0.782 ± 0.656 | 0.165 ± 0.175 | 0.439 ± 0.43 | 0.182 ± 0.299 | 0.197 ± 0.235 | 0.138 ± 0.0393 | · |
|  | L-BFGS strong | 3.11 ± 1.51 | 6.04 ± 1.85 | 0.767 ± 0.583 | 1.31 ± 1.08 | 0.419 ± 0.361 | 0.0448 ± 0.132 | 0.101 ± 0.143 | 0.0442 ± 0.0375 | 76.5 ± 86.8 |
| OSSE good emulator | no DA (x_b) | 5.54 ± 2.47 | 9.73 ± 3.42 | 0.911 ± 0.936 | 0.216 ± 0.199 | 0.711 ± 0.678 | 0.322 ± 0.964 | 0.197 ± 0.186 | 0.143 ± 0.103 | · |
|  | L-BFGS strong | 3.98 ± 2.21 | 7.23 ± 2.57 | 1.04 ± 0.826 | 1.42 ± 1.07 | 0.86 ± 0.737 | 0.164 ± 0.233 | 0.205 ± 0.265 | 0.109 ± 0.0888 | 75.6 ± 76.8 |
|  | L-BFGS weak (Q_true) | 4.09 ± 1.93 | 7.1 ± 2.33 | 1.1 ± 0.89 | 1.37 ± 1.09 | 0.868 ± 0.785 | 0.161 ± 0.222 | 0.197 ± 0.235 | 0.115 ± 0.0975 | 170 ± 81.4 |
| OSSE bad emulator | no DA (x_b) | 6.24 ± 3.06 | 13.2 ± 2.55 | 1.78 ± 1.71 | 0.228 ± 0.227 | 2.31 ± 2.63 | 0.208 ± 0.206 | 0.907 ± 1.35 | 0.163 ± 0.138 | · |
|  | L-BFGS strong | 10.7 ± 6.26 | 12.6 ± 2.93 | 3.92 ± 2.82 | 3.02 ± 3.57 | 3.24 ± 3.23 | 0.469 ± 1.32 | 1.23 ± 1.86 | 0.367 ± 0.796 | 91.3 ± 63.6 |
|  | L-BFGS weak (Q_true) | 6.01 ± 2.86 | 12.2 ± 2.59 | 1.84 ± 1.92 | 1.55 ± 1.49 | 1.43 ± 1.63 | 0.211 ± 0.226 | 0.794 ± 1.27 | 0.171 ± 0.0829 | 254 ± 178 |
| OSE spec good (F1) | no DA (x_b) | 5.1 ± 2.23 | 7.93 ± 3.72 | 1.07 ± 1.15 | 0.22 ± 0.47 | 0.89 ± 0.971 | 1.16 ± 2.62 | 0.257 ± 0.379 | 0.241 ± 0.368 | · |
|  | L-BFGS strong | 4.04 ± 1.86 | 7.17 ± 1.9 | 1.06 ± 0.928 | 1.37 ± 1.06 | 0.673 ± 0.737 | 0.312 ± 0.861 | 0.127 ± 0.181 | 0.134 ± 0.228 | 50.2 ± 24 |
|  | L-BFGS weak (Q_true) | 3.75 ± 1.55 | 7.28 ± 2.24 | 0.978 ± 0.909 | 1.22 ± 1.23 | 0.625 ± 0.72 | 0.291 ± 0.86 | 0.131 ± 0.204 | 0.126 ± 0.229 | 195 ± 80.2 |
| OSE spec bad (F2) | no DA (x_b) | 10.7 ± 7.8 | 10.3 ± 3.35 | 1.03 ± 1.07 | 1.05 ± 1.12 | 0.805 ± 0.668 | 1.47 ± 2.02 | 0.317 ± 0.551 | 0.431 ± 0.441 | · |
|  | L-BFGS strong | 13.6 ± 7.64 | 9.61 ± 2.68 | 2.03 ± 1.79 | 4.94 ± 6.04 | 1.73 ± 1.38 | 2.01 ± 2.77 | 0.3 ± 0.505 | 0.505 ± 0.421 | 213 ± 310 |
|  | L-BFGS weak (Q_true) | 12 ± 8.39 | 8.88 ± 2.35 | 1.63 ± 1.29 | 3.08 ± 3.83 | 1.41 ± 1.04 | 1.88 ± 3.4 | 0.189 ± 0.255 | 0.522 ± 0.481 | 707 ± 408 |
| OSE approx good (E1, E2) | no DA (x_b) | 8.72 ± 7.25 | 9.8 ± 3.3 | 1.29 ± 1.99 | 0.881 ± 1.6 | 0.762 ± 0.729 | 1.07 ± 1.63 | 0.323 ± 0.437 | 0.405 ± 0.471 | · |
|  | L-BFGS strong | 9.75 ± 8.76 | 8.43 ± 2.74 | 2.24 ± 3.84 | 2.91 ± 2.98 | 1.42 ± 2.01 | 1.32 ± 2.32 | 0.408 ± 0.533 | 0.499 ± 0.565 | 83.5 ± 82.1 |
|  | L-BFGS weak (Q_true) | 7.81 ± 6.24 | 8.2 ± 2 | 1.46 ± 1.28 | 2.15 ± 2.12 | 1.39 ± 2.04 | 1.28 ± 2.71 | 0.368 ± 0.534 | 0.428 ± 0.582 | 306 ± 273 |
| OSE approx bad (E1b, E2b) | no DA (x_b) | 10.5 ± 7.39 | 13.9 ± 2.49 | 1.65 ± 1.44 | 1.34 ± 3.57 | 3.23 ± 5.11 | 1.82 ± 3.4 | 0.848 ± 1.09 | 0.48 ± 0.546 | · |
|  | L-BFGS strong | 13.1 ± 7.55 | 12.7 ± 2.38 | 4.81 ± 5.74 | 3.59 ± 4.21 | 3.18 ± 3.44 | 1.48 ± 2.75 | 1.09 ± 1.78 | 0.506 ± 0.53 | 174 ± 277 |
|  | L-BFGS weak (Q_true) | 9.27 ± 6.6 | 11.7 ± 2.97 | 3.08 ± 4.26 | 2.67 ± 2.49 | 1.86 ± 1.86 | 1.95 ± 3.82 | 0.603 ± 0.994 | 0.585 ± 0.865 | 405 ± 338 |

Full tables (every learner, train split, t = 160 / 320, truth-referenced ΔE / cos / ΔFTLE columns):
`tmp/results/m10v6/m10v6_tables_{test,train}.md` and per case `tmp/results/m10v6/cases/` in the m10 worktree.

## 4. Meta learners: rollout grid (x, xk, xkg, xkgo) × (ST, UR, SI)

### 4.1 Definition

A rollout learner replaces the classical solver by K = 20 learned updates, starting from the first guess:

```
c⁰ = (x_b, η = 0),   c^{m+1} = c^m − Δ_m,   Δ_m = 0.1 · s_c ⊙ U_θ(inputs_m, emb(m)),   m = 0 … 19
```

U_θ = MLP 2 × 64 SiLU + embedding of the step index, zero-initialised head, output bounded at 5; s_c = std of the
training first guesses (η block: σ_q = √mean(Q_true)). The output after 20 steps is the analysis. **At inference
there is no teacher and no truth.** Δ is the learned update.

| input | features of U_θ at step m | model runs / case |
|---|---|---|
| **-x** | standardised control c^m | 0 |
| **-xk** | c^m, step index k | 0 |
| **-xkg** | c^m, k, ∇J(c^m) (block-normalised; first order: the gradient is data) | 20 |
| **-xkgo** | c^m, k, ∇J(c^m), observations y (standardised, with the mask) | 20 |

| training | loss (mean over training cases) | needs |
|---|---|---|
| **ST** (state trajectory) | Σ_{t ∈ {0, 40, …, 320}} mean_v ((x^K(t) − x_true(t)) / s)², x^K(t) = estimation-model window trajectory from c^K (η included if weak) | truth of the training cases |
| **UR** (unsupervised) | J(c^K) / J(c⁰) per case | observations only |
| **SI** (supervised imitation) | Σ_k \|Δ_k − Δ_T^k\|² / Σ_k \|Δ_T^k\|², Δ_T^k = k-th update of the L-BFGS teacher on the same case, the rollout free-running | teacher runs on the training cases |

One learner per (problem, input, training): seed 0, Adam (lr 10⁻³, batch 100), 30 epochs, trained on **200 training cases**, best epoch on
50 validation cases, scored on the 20 test cases of §2. Learners, teacher and metrics are on the same cases as Table 3.1.

### 4.2 Results

**Table 4.1 — IC error and forecast RMSE** (mean ± std over the pooled test cases). *L-BFGS* = the teacher with the
same constraint; *no DA* = first guess.

| setting | input | ST: IC | ST: fcst | UR: IC | UR: fcst | SI: IC | SI: fcst |
|---|---|---|---|---|---|---|---|
| OSSE perfect, strong | -x | 6.19 ± 2.58 | 8.97 ± 3.97 | 6.17 ± 2.59 | 9 ± 4.19 | 5.38 ± 2.52 | 9.02 ± 3.45 |
|  | -xk | 6.2 ± 2.6 | 9.1 ± 4.15 | 6.17 ± 2.59 | 9.07 ± 3.9 | 5.63 ± 2.7 | 9.07 ± 3.76 |
|  | -xkg | 6.05 ± 2.64 | 6.85 ± 2.34 | 5.81 ± 2.68 | 7.07 ± 2.63 | 5.44 ± 2.83 | 7.66 ± 2.7 |
|  | -xkgo | 6.04 ± 2.56 | 7.1 ± 2.68 | 5.86 ± 2.69 | 6.57 ± 2.5 | 5.76 ± 2.94 | 7.89 ± 2.67 |
| | *L-BFGS* | 3.11 ± 1.51 | 6.04 ± 1.85 | 3.11 ± 1.51 | 6.04 ± 1.85 | 3.11 ± 1.51 | 6.04 ± 1.85 |
| | *no DA* | 6.16 ± 2.61 | 8.95 ± 3.94 | 6.16 ± 2.61 | 8.95 ± 3.94 | 6.16 ± 2.61 | 8.95 ± 3.94 |
| OSSE good emulator, strong | -x | 5.54 ± 2.43 | 9.55 ± 3.68 | 5.53 ± 2.43 | 9.38 ± 3.55 | 4.94 ± 2.28 | 9.29 ± 3.56 |
|  | -xk | 5.63 ± 2.45 | 9.59 ± 3.31 | 5.59 ± 2.44 | 9.46 ± 3.31 | 5.11 ± 2.36 | 9.45 ± 3.75 |
|  | -xkg | 5.5 ± 2.58 | 8.06 ± 3.12 | 5.44 ± 2.47 | 7.86 ± 3.01 | 5.02 ± 2.5 | 7.94 ± 2.74 |
|  | -xkgo | 5.4 ± 2.47 | 8.37 ± 2.65 | 5.35 ± 2.49 | 7.87 ± 2.91 | 5.06 ± 2.57 | 7.99 ± 3.13 |
| | *L-BFGS* | 3.98 ± 2.21 | 7.23 ± 2.57 | 3.98 ± 2.21 | 7.23 ± 2.57 | 3.98 ± 2.21 | 7.23 ± 2.57 |
| | *no DA* | 5.54 ± 2.47 | 9.73 ± 3.42 | 5.54 ± 2.47 | 9.73 ± 3.42 | 5.54 ± 2.47 | 9.73 ± 3.42 |
| OSSE good emulator, weak | -x | 5.62 ± 2.39 | 9.73 ± 3.68 | 5.53 ± 2.47 | 9.74 ± 3.66 | 5.43 ± 2.46 | 9.55 ± 3.55 |
|  | -xk | 5.64 ± 2.43 | 9.93 ± 3.49 | 5.53 ± 2.46 | 9.61 ± 3.59 | 5.44 ± 2.45 | 9.54 ± 2.97 |
|  | -xkg | 5.43 ± 2.41 | 7.53 ± 2.55 | 5.29 ± 2.51 | 7.84 ± 2.5 | 5.2 ± 2.56 | 8.01 ± 2.87 |
|  | -xkgo | 5.38 ± 2.5 | 7.71 ± 2.48 | 5.32 ± 2.51 | 7.61 ± 2.63 | 5.19 ± 2.61 | 7.81 ± 2.73 |
| | *L-BFGS* | 4.09 ± 1.93 | 7.1 ± 2.33 | 4.09 ± 1.93 | 7.1 ± 2.33 | 4.09 ± 1.93 | 7.1 ± 2.33 |
| | *no DA* | 5.54 ± 2.47 | 9.73 ± 3.42 | 5.54 ± 2.47 | 9.73 ± 3.42 | 5.54 ± 2.47 | 9.73 ± 3.42 |
| OSSE bad emulator, strong | -x | 6.54 ± 3.28 | 14.1 ± 2.56 | 6.28 ± 3.06 | 13 ± 2.67 | 6.03 ± 2.88 | 13.6 ± 2.57 |
|  | -xk | 6.41 ± 3.2 | 13.9 ± 2.54 | 6.24 ± 3.11 | 13 ± 2.56 | 6.16 ± 2.96 | 13.6 ± 2.72 |
|  | -xkg | 6.84 ± 3.15 | 12.8 ± 2.85 | 6.5 ± 3.13 | 12.9 ± 2.93 | 6.31 ± 3.01 | 13.4 ± 2.87 |
|  | -xkgo | 7.78 ± 3.16 | 13.1 ± 3.09 | 6.72 ± 3.05 | 13.2 ± 2.87 | 6.43 ± 3.04 | 13.4 ± 2.54 |
| | *L-BFGS* | 10.7 ± 6.26 | 12.6 ± 2.93 | 10.7 ± 6.26 | 12.6 ± 2.93 | 10.7 ± 6.26 | 12.6 ± 2.93 |
| | *no DA* | 6.24 ± 3.06 | 13.2 ± 2.55 | 6.24 ± 3.06 | 13.2 ± 2.55 | 6.24 ± 3.06 | 13.2 ± 2.55 |
| OSSE bad emulator, weak | -x | 6.48 ± 3.23 | 13.8 ± 2.72 | 6.2 ± 3.07 | 13 ± 2.45 | 6.1 ± 3.05 | 13.3 ± 2.88 |
|  | -xk | 6.55 ± 3.34 | 13.4 ± 2.47 | 6.31 ± 3.17 | 13.7 ± 2.21 | 6.13 ± 3.07 | 13.5 ± 2.74 |
|  | -xkg | 6.77 ± 2.99 | 12.8 ± 3.01 | 6.51 ± 2.89 | 12.8 ± 3.08 | 5.98 ± 2.95 | 12.8 ± 3.17 |
|  | -xkgo | 6.92 ± 3.16 | 12.5 ± 3.08 | 6.55 ± 3.02 | 13 ± 2.92 | 5.92 ± 2.9 | 13 ± 2.53 |
| | *L-BFGS* | 6.01 ± 2.86 | 12.2 ± 2.59 | 6.01 ± 2.86 | 12.2 ± 2.59 | 6.01 ± 2.86 | 12.2 ± 2.59 |
| | *no DA* | 6.24 ± 3.06 | 13.2 ± 2.55 | 6.24 ± 3.06 | 13.2 ± 2.55 | 6.24 ± 3.06 | 13.2 ± 2.55 |
| OSE spec good (F1), strong | -x | 5.05 ± 2.22 | 7.9 ± 3.81 | 5.07 ± 2.2 | 8.41 ± 3.59 | 5.07 ± 2.25 | 8.64 ± 3.62 |
|  | -xk | 5.36 ± 2.35 | 8.89 ± 3.56 | 5.1 ± 2.27 | 8.35 ± 3.83 | 5.09 ± 2.25 | 8.82 ± 3.59 |
|  | -xkg | 5.07 ± 2.28 | 8.17 ± 3.35 | 4.95 ± 2.17 | 8.05 ± 3.76 | 4.89 ± 2.12 | 8.29 ± 3.66 |
|  | -xkgo | 5.08 ± 2.11 | 7.79 ± 3.33 | 4.93 ± 2.17 | 7.9 ± 3.1 | 4.84 ± 2.12 | 8.55 ± 3.51 |
| | *L-BFGS* | 4.04 ± 1.86 | 7.17 ± 1.9 | 4.04 ± 1.86 | 7.17 ± 1.9 | 4.04 ± 1.86 | 7.17 ± 1.9 |
| | *no DA* | 5.1 ± 2.23 | 7.93 ± 3.72 | 5.1 ± 2.23 | 7.93 ± 3.72 | 5.1 ± 2.23 | 7.93 ± 3.72 |
| OSE spec good (F1), weak | -x | 5.33 ± 2.26 | 8.28 ± 3.9 | 5.1 ± 2.26 | 8.59 ± 3.6 | 5.09 ± 2.25 | 8.33 ± 3.38 |
|  | -xk | 5.19 ± 2.28 | 8.61 ± 3.43 | 5.11 ± 2.22 | 8.18 ± 3.69 | 5.09 ± 2.25 | 8.42 ± 3.35 |
|  | -xkg | 5.17 ± 2.14 | 8.33 ± 3.19 | 4.8 ± 2.16 | 7.5 ± 3.17 | 4.81 ± 2.12 | 8.15 ± 3.67 |
|  | -xkgo | 5.07 ± 2.11 | 7.57 ± 2.8 | 4.89 ± 2.15 | 7.71 ± 3.35 | 4.83 ± 2.09 | 7.74 ± 3.16 |
| | *L-BFGS* | 3.75 ± 1.55 | 7.28 ± 2.24 | 3.75 ± 1.55 | 7.28 ± 2.24 | 3.75 ± 1.55 | 7.28 ± 2.24 |
| | *no DA* | 5.1 ± 2.23 | 7.93 ± 3.72 | 5.1 ± 2.23 | 7.93 ± 3.72 | 5.1 ± 2.23 | 7.93 ± 3.72 |
| OSE spec bad (F2), strong | -x | 12.5 ± 7.82 | 8.93 ± 2.99 | 11.9 ± 7.51 | 9.61 ± 2.96 | 10.8 ± 7.8 | 10.7 ± 3.21 |
|  | -xk | 11 ± 7.23 | 9.67 ± 3.32 | 10.8 ± 7.8 | 10.6 ± 3.5 | 10.7 ± 7.78 | 10.5 ± 3.34 |
|  | -xkg | 10.8 ± 7.65 | 10 ± 3.38 | 10.9 ± 7.71 | 10.2 ± 3.5 | 10.8 ± 7.8 | 9.59 ± 2.91 |
|  | -xkgo | 11.2 ± 7.65 | 9.66 ± 3.38 | 10.9 ± 7.69 | 9.47 ± 3.02 | 10.7 ± 7.72 | 9.6 ± 3.43 |
| | *L-BFGS* | 13.6 ± 7.64 | 9.61 ± 2.68 | 13.6 ± 7.64 | 9.61 ± 2.68 | 13.6 ± 7.64 | 9.61 ± 2.68 |
| | *no DA* | 10.7 ± 7.8 | 10.3 ± 3.35 | 10.7 ± 7.8 | 10.3 ± 3.35 | 10.7 ± 7.8 | 10.3 ± 3.35 |
| OSE spec bad (F2), weak | -x | 11.4 ± 7.61 | 9.95 ± 3.21 | 10.8 ± 7.62 | 9.87 ± 3.51 | 10.6 ± 7.7 | 10.2 ± 3.52 |
|  | -xk | 11 ± 7.61 | 9.93 ± 3.54 | 11 ± 7.64 | 9.88 ± 3.24 | 10.6 ± 7.74 | 10.3 ± 3.03 |
|  | -xkg | 10.9 ± 7.75 | 9.68 ± 3.44 | 10.8 ± 7.85 | 9.43 ± 3.27 | 10.6 ± 7.7 | 9.98 ± 3.6 |
|  | -xkgo | 10.8 ± 7.76 | 8.95 ± 2.72 | 10.8 ± 7.83 | 9.82 ± 3.34 | 10.6 ± 7.75 | 9.62 ± 3.06 |
| | *L-BFGS* | 12 ± 8.39 | 8.88 ± 2.35 | 12 ± 8.39 | 8.88 ± 2.35 | 12 ± 8.39 | 8.88 ± 2.35 |
| | *no DA* | 10.7 ± 7.8 | 10.3 ± 3.35 | 10.7 ± 7.8 | 10.3 ± 3.35 | 10.7 ± 7.8 | 10.3 ± 3.35 |
| OSE approx good (E1, E2), strong | -x | 8.87 ± 7.14 | 9.46 ± 3.29 | 8.73 ± 7.14 | 9.96 ± 3.51 | 8.73 ± 7.29 | 9.7 ± 3.24 |
|  | -xk | 8.8 ± 7.3 | 9.86 ± 3.62 | 8.62 ± 7.14 | 9.82 ± 3.52 | 8.73 ± 7.29 | 9.77 ± 3.02 |
|  | -xkg | 8.77 ± 7.16 | 9.27 ± 3.15 | 8.66 ± 7.21 | 9.35 ± 2.92 | 8.63 ± 7.28 | 9.23 ± 2.96 |
|  | -xkgo | 8.81 ± 7.28 | 9.8 ± 3.3 | 8.64 ± 7.26 | 9.45 ± 3.14 | 8.59 ± 7.26 | 9.57 ± 3.07 |
| | *L-BFGS* | 9.75 ± 8.76 | 8.43 ± 2.74 | 9.75 ± 8.76 | 8.43 ± 2.74 | 9.75 ± 8.76 | 8.43 ± 2.74 |
| | *no DA* | 8.72 ± 7.25 | 9.8 ± 3.3 | 8.72 ± 7.25 | 9.8 ± 3.3 | 8.72 ± 7.25 | 9.8 ± 3.3 |
| OSE approx good (E1, E2), weak | -x | 8.43 ± 7.01 | 9.91 ± 3.33 | 8.77 ± 7.33 | 10 ± 3.68 | 8.72 ± 7.27 | 9.51 ± 3.24 |
|  | -xk | 8.84 ± 7.25 | 9.59 ± 3.37 | 8.62 ± 7.22 | 10.1 ± 3.6 | 8.72 ± 7.27 | 9.43 ± 3.17 |
|  | -xkg | 8.73 ± 7.26 | 8.92 ± 2.84 | 8.62 ± 7.29 | 9.23 ± 3.03 | 8.64 ± 7.24 | 9.05 ± 2.84 |
|  | -xkgo | 8.68 ± 7.32 | 8.77 ± 2.27 | 8.71 ± 7.28 | 8.81 ± 2.69 | 8.67 ± 7.23 | 9.54 ± 3.08 |
| | *L-BFGS* | 7.81 ± 6.24 | 8.2 ± 2 | 7.81 ± 6.24 | 8.2 ± 2 | 7.81 ± 6.24 | 8.2 ± 2 |
| | *no DA* | 8.72 ± 7.25 | 9.8 ± 3.3 | 8.72 ± 7.25 | 9.8 ± 3.3 | 8.72 ± 7.25 | 9.8 ± 3.3 |
| OSE approx bad (E1b, E2b), strong | -x | 10.8 ± 7.37 | 13.3 ± 2.5 | 10.5 ± 7.36 | 13.8 ± 2.45 | 10.2 ± 7.46 | 13.9 ± 2.45 |
|  | -xk | 11.2 ± 7.36 | 13.8 ± 2.24 | 10.6 ± 7.39 | 13.8 ± 2.32 | 10.4 ± 7.41 | 13.8 ± 2.23 |
|  | -xkg | 10.7 ± 7.43 | 13.3 ± 2.52 | 10.5 ± 7.45 | 13.4 ± 2.56 | 10.3 ± 7.49 | 13.5 ± 2.37 |
|  | -xkgo | 11.3 ± 7.22 | 14.1 ± 2.33 | 10.5 ± 7.37 | 13.9 ± 2.3 | 10.4 ± 7.43 | 13.8 ± 2.34 |
| | *L-BFGS* | 13.1 ± 7.55 | 12.7 ± 2.38 | 13.1 ± 7.55 | 12.7 ± 2.38 | 13.1 ± 7.55 | 12.7 ± 2.38 |
| | *no DA* | 10.5 ± 7.39 | 13.9 ± 2.49 | 10.5 ± 7.39 | 13.9 ± 2.49 | 10.5 ± 7.39 | 13.9 ± 2.49 |
| OSE approx bad (E1b, E2b), weak | -x | 10.7 ± 7.39 | 13.5 ± 2.33 | 10.6 ± 7.42 | 13.6 ± 2.33 | 10.3 ± 7.38 | 13.6 ± 2.48 |
|  | -xk | 10.8 ± 7.32 | 13.4 ± 2.52 | 10.5 ± 7.38 | 13.4 ± 2.39 | 10.3 ± 7.37 | 13.6 ± 2.4 |
|  | -xkg | 10.5 ± 7.2 | 12.9 ± 3.13 | 10.4 ± 7.4 | 12.5 ± 2.7 | 10.2 ± 7.55 | 13.3 ± 2.67 |
|  | -xkgo | 10.6 ± 7.35 | 13.3 ± 2.78 | 10.5 ± 7.31 | 12.6 ± 2.94 | 10.1 ± 7.56 | 13.6 ± 2.6 |
| | *L-BFGS* | 9.27 ± 6.6 | 11.7 ± 2.97 | 9.27 ± 6.6 | 11.7 ± 2.97 | 9.27 ± 6.6 | 11.7 ± 2.97 |
| | *no DA* | 10.5 ± 7.39 | 13.9 ± 2.49 | 10.5 ± 7.39 | 13.9 ± 2.49 | 10.5 ± 7.39 | 13.9 ± 2.49 |

**Table 4.2 — coupled consistency C1 at t₀: ‖a5‖ (slow-stable) and ‖a6‖ (fast-stable)** (mean ± std).

| setting | input | ST: ‖a5‖ t0 | ST: ‖a6‖ t0 | UR: ‖a5‖ t0 | UR: ‖a6‖ t0 | SI: ‖a5‖ t0 | SI: ‖a6‖ t0 |
|---|---|---|---|---|---|---|---|
| OSSE perfect, strong | -x | 0.738 ± 0.551 | 0.172 ± 0.165 | 0.732 ± 0.605 | 0.179 ± 0.19 | 0.811 ± 0.792 | 1.08 ± 0.764 |
|  | -xk | 0.783 ± 0.613 | 0.188 ± 0.188 | 0.71 ± 0.547 | 0.187 ± 0.197 | 0.812 ± 0.773 | 1.12 ± 0.809 |
|  | -xkg | 0.683 ± 0.897 | 0.243 ± 0.204 | 0.69 ± 0.773 | 0.289 ± 0.255 | 0.796 ± 0.765 | 0.955 ± 0.783 |
|  | -xkgo | 0.814 ± 0.844 | 0.23 ± 0.201 | 0.7 ± 0.739 | 0.244 ± 0.223 | 0.848 ± 0.841 | 0.978 ± 0.749 |
| | *L-BFGS* | 0.767 ± 0.583 | 1.31 ± 1.08 | 0.767 ± 0.583 | 1.31 ± 1.08 | 0.767 ± 0.583 | 1.31 ± 1.08 |
| | *no DA* | 0.782 ± 0.656 | 0.165 ± 0.175 | 0.782 ± 0.656 | 0.165 ± 0.175 | 0.782 ± 0.656 | 0.165 ± 0.175 |
| OSSE good emulator, strong | -x | 0.933 ± 0.952 | 0.262 ± 0.218 | 0.84 ± 0.601 | 0.254 ± 0.233 | 0.878 ± 0.859 | 0.674 ± 0.598 |
|  | -xk | 1.09 ± 1.3 | 0.358 ± 0.266 | 0.971 ± 1.09 | 0.261 ± 0.253 | 0.865 ± 0.884 | 0.723 ± 0.68 |
|  | -xkg | 1.05 ± 1.1 | 0.288 ± 0.237 | 0.984 ± 1.16 | 0.347 ± 0.273 | 0.905 ± 0.819 | 0.673 ± 0.658 |
|  | -xkgo | 1.08 ± 1.27 | 0.306 ± 0.27 | 0.916 ± 1.1 | 0.294 ± 0.244 | 0.906 ± 0.964 | 0.716 ± 0.635 |
| | *L-BFGS* | 1.04 ± 0.826 | 1.42 ± 1.07 | 1.04 ± 0.826 | 1.42 ± 1.07 | 1.04 ± 0.826 | 1.42 ± 1.07 |
| | *no DA* | 0.911 ± 0.936 | 0.216 ± 0.199 | 0.911 ± 0.936 | 0.216 ± 0.199 | 0.911 ± 0.936 | 0.216 ± 0.199 |
| OSSE good emulator, weak | -x | 1.1 ± 1.18 | 0.252 ± 0.232 | 0.915 ± 0.962 | 0.24 ± 0.21 | 0.903 ± 0.942 | 0.381 ± 0.407 |
|  | -xk | 1.03 ± 1.1 | 0.291 ± 0.217 | 0.906 ± 0.9 | 0.213 ± 0.21 | 0.921 ± 0.919 | 0.366 ± 0.415 |
|  | -xkg | 0.873 ± 1.03 | 0.259 ± 0.218 | 0.809 ± 0.97 | 0.273 ± 0.234 | 0.896 ± 0.911 | 0.349 ± 0.371 |
|  | -xkgo | 1.03 ± 1.16 | 0.323 ± 0.25 | 1 ± 1.08 | 0.277 ± 0.209 | 0.932 ± 0.989 | 0.446 ± 0.41 |
| | *L-BFGS* | 1.1 ± 0.89 | 1.37 ± 1.09 | 1.1 ± 0.89 | 1.37 ± 1.09 | 1.1 ± 0.89 | 1.37 ± 1.09 |
| | *no DA* | 0.911 ± 0.936 | 0.216 ± 0.199 | 0.911 ± 0.936 | 0.216 ± 0.199 | 0.911 ± 0.936 | 0.216 ± 0.199 |
| OSSE bad emulator, strong | -x | 2.49 ± 2.75 | 0.471 ± 0.537 | 1.89 ± 1.84 | 0.33 ± 0.248 | 1.99 ± 2.23 | 0.332 ± 0.381 |
|  | -xk | 2.53 ± 3.25 | 0.283 ± 0.198 | 1.9 ± 2.06 | 0.223 ± 0.217 | 2.01 ± 2.28 | 0.318 ± 0.361 |
|  | -xkg | 3.24 ± 2.81 | 0.369 ± 0.339 | 2.34 ± 2.23 | 0.248 ± 0.28 | 2.46 ± 2.55 | 0.332 ± 0.32 |
|  | -xkgo | 4.56 ± 2.86 | 0.429 ± 0.39 | 3.06 ± 2.17 | 0.349 ± 0.29 | 3.05 ± 2.58 | 0.48 ± 0.505 |
| | *L-BFGS* | 3.92 ± 2.82 | 3.02 ± 3.57 | 3.92 ± 2.82 | 3.02 ± 3.57 | 3.92 ± 2.82 | 3.02 ± 3.57 |
| | *no DA* | 1.78 ± 1.71 | 0.228 ± 0.227 | 1.78 ± 1.71 | 0.228 ± 0.227 | 1.78 ± 1.71 | 0.228 ± 0.227 |
| OSSE bad emulator, weak | -x | 2.41 ± 3.04 | 0.408 ± 0.308 | 1.79 ± 1.85 | 0.27 ± 0.263 | 1.62 ± 1.84 | 0.247 ± 0.229 |
|  | -xk | 2.67 ± 3.16 | 0.48 ± 0.354 | 2.03 ± 2.22 | 0.221 ± 0.252 | 1.63 ± 1.85 | 0.243 ± 0.239 |
|  | -xkg | 3.25 ± 2.19 | 0.427 ± 0.338 | 2.55 ± 2.08 | 0.266 ± 0.235 | 1.92 ± 1.88 | 0.233 ± 0.193 |
|  | -xkgo | 3.49 ± 2.41 | 0.551 ± 0.464 | 2.67 ± 2.18 | 0.26 ± 0.218 | 2 ± 1.89 | 0.236 ± 0.2 |
| | *L-BFGS* | 1.84 ± 1.92 | 1.55 ± 1.49 | 1.84 ± 1.92 | 1.55 ± 1.49 | 1.84 ± 1.92 | 1.55 ± 1.49 |
| | *no DA* | 1.78 ± 1.71 | 0.228 ± 0.227 | 1.78 ± 1.71 | 0.228 ± 0.227 | 1.78 ± 1.71 | 0.228 ± 0.227 |
| OSE spec good (F1), strong | -x | 0.954 ± 0.755 | 0.167 ± 0.272 | 0.982 ± 0.692 | 0.227 ± 0.245 | 1.04 ± 1.04 | 0.191 ± 0.334 |
|  | -xk | 1.09 ± 0.996 | 0.314 ± 0.415 | 1.06 ± 1.08 | 0.193 ± 0.406 | 1.07 ± 1.13 | 0.196 ± 0.388 |
|  | -xkg | 0.962 ± 0.91 | 0.251 ± 0.469 | 0.99 ± 0.99 | 0.319 ± 0.452 | 0.87 ± 0.785 | 0.657 ± 0.616 |
|  | -xkgo | 1.13 ± 0.923 | 0.217 ± 0.418 | 1.03 ± 0.94 | 0.264 ± 0.489 | 0.973 ± 0.847 | 0.622 ± 0.554 |
| | *L-BFGS* | 1.06 ± 0.928 | 1.37 ± 1.06 | 1.06 ± 0.928 | 1.37 ± 1.06 | 1.06 ± 0.928 | 1.37 ± 1.06 |
| | *no DA* | 1.07 ± 1.15 | 0.22 ± 0.47 | 1.07 ± 1.15 | 0.22 ± 0.47 | 1.07 ± 1.15 | 0.22 ± 0.47 |
| OSE spec good (F1), weak | -x | 1.08 ± 0.893 | 0.18 ± 0.364 | 1.05 ± 1.03 | 0.192 ± 0.372 | 1.05 ± 1.06 | 0.195 ± 0.413 |
|  | -xk | 1.07 ± 0.757 | 0.339 ± 0.265 | 1.14 ± 1.26 | 0.189 ± 0.349 | 1.05 ± 1.05 | 0.196 ± 0.403 |
|  | -xkg | 1.26 ± 1.15 | 0.208 ± 0.409 | 0.998 ± 1.06 | 0.268 ± 0.415 | 0.992 ± 1.08 | 0.463 ± 0.607 |
|  | -xkgo | 1.08 ± 0.953 | 0.256 ± 0.481 | 0.921 ± 0.822 | 0.333 ± 0.264 | 0.986 ± 1.15 | 0.444 ± 0.634 |
| | *L-BFGS* | 0.978 ± 0.909 | 1.22 ± 1.23 | 0.978 ± 0.909 | 1.22 ± 1.23 | 0.978 ± 0.909 | 1.22 ± 1.23 |
| | *no DA* | 1.07 ± 1.15 | 0.22 ± 0.47 | 1.07 ± 1.15 | 0.22 ± 0.47 | 1.07 ± 1.15 | 0.22 ± 0.47 |
| OSE spec bad (F2), strong | -x | 3.13 ± 3.08 | 1.25 ± 1.22 | 1.79 ± 1.63 | 1.51 ± 1.92 | 1.02 ± 0.901 | 1.19 ± 1.26 |
|  | -xk | 2.76 ± 2.79 | 0.967 ± 0.97 | 1.03 ± 1.02 | 1.08 ± 1.16 | 1.1 ± 0.973 | 1.18 ± 1.2 |
|  | -xkg | 2.13 ± 2.03 | 0.949 ± 1.05 | 1.56 ± 1.17 | 1.15 ± 1.3 | 1.11 ± 1.08 | 1.22 ± 1.37 |
|  | -xkgo | 2.01 ± 1.56 | 1.12 ± 1.16 | 1.66 ± 1.35 | 1.05 ± 1.12 | 1.22 ± 1.14 | 1.01 ± 0.961 |
| | *L-BFGS* | 2.03 ± 1.79 | 4.94 ± 6.04 | 2.03 ± 1.79 | 4.94 ± 6.04 | 2.03 ± 1.79 | 4.94 ± 6.04 |
| | *no DA* | 1.03 ± 1.07 | 1.05 ± 1.12 | 1.03 ± 1.07 | 1.05 ± 1.12 | 1.03 ± 1.07 | 1.05 ± 1.12 |
| OSE spec bad (F2), weak | -x | 2.01 ± 1.72 | 1.18 ± 1.27 | 1.54 ± 1.3 | 1.1 ± 1.12 | 1.01 ± 0.891 | 1.08 ± 1.05 |
|  | -xk | 1.67 ± 1.46 | 1.07 ± 1.06 | 1.61 ± 1.45 | 1.37 ± 1.27 | 0.988 ± 0.859 | 1.11 ± 1.09 |
|  | -xkg | 1.36 ± 1.09 | 1.12 ± 1.16 | 1.04 ± 0.874 | 1.1 ± 1.16 | 1.09 ± 0.967 | 1.11 ± 1.08 |
|  | -xkgo | 1.15 ± 1 | 1.12 ± 1.1 | 1.3 ± 0.924 | 1.09 ± 1.13 | 1.08 ± 1.1 | 1.12 ± 1.08 |
| | *L-BFGS* | 1.63 ± 1.29 | 3.08 ± 3.83 | 1.63 ± 1.29 | 3.08 ± 3.83 | 1.63 ± 1.29 | 3.08 ± 3.83 |
| | *no DA* | 1.03 ± 1.07 | 1.05 ± 1.12 | 1.03 ± 1.07 | 1.05 ± 1.12 | 1.03 ± 1.07 | 1.05 ± 1.12 |
| OSE approx good (E1, E2), strong | -x | 1.6 ± 1.88 | 0.965 ± 1.62 | 1.36 ± 1.8 | 0.871 ± 1.68 | 1.3 ± 2.06 | 0.867 ± 1.52 |
|  | -xk | 1.26 ± 1.38 | 0.997 ± 1.4 | 1.29 ± 1.68 | 0.818 ± 1.52 | 1.29 ± 1.99 | 0.878 ± 1.57 |
|  | -xkg | 1.4 ± 1.57 | 1.01 ± 1.56 | 1.39 ± 2.17 | 0.913 ± 1.67 | 1.26 ± 1.82 | 1.09 ± 1.59 |
|  | -xkgo | 1.3 ± 1.3 | 0.924 ± 1.58 | 1.34 ± 2.08 | 0.921 ± 1.63 | 1.32 ± 1.83 | 1.07 ± 1.53 |
| | *L-BFGS* | 2.24 ± 3.84 | 2.91 ± 2.98 | 2.24 ± 3.84 | 2.91 ± 2.98 | 2.24 ± 3.84 | 2.91 ± 2.98 |
| | *no DA* | 1.29 ± 1.99 | 0.881 ± 1.6 | 1.29 ± 1.99 | 0.881 ± 1.6 | 1.29 ± 1.99 | 0.881 ± 1.6 |
| OSE approx good (E1, E2), weak | -x | 1.28 ± 1.41 | 0.816 ± 1.33 | 1.27 ± 1.7 | 0.876 ± 1.55 | 1.29 ± 1.99 | 0.889 ± 1.58 |
|  | -xk | 1.45 ± 2.11 | 0.956 ± 1.54 | 1.3 ± 2.02 | 0.843 ± 1.56 | 1.29 ± 1.99 | 0.891 ± 1.59 |
|  | -xkg | 1.4 ± 1.47 | 0.898 ± 1.47 | 1.32 ± 1.91 | 0.884 ± 1.56 | 1.26 ± 1.9 | 0.94 ± 1.55 |
|  | -xkgo | 1.22 ± 1.27 | 0.943 ± 1.6 | 1.37 ± 1.85 | 0.847 ± 1.57 | 1.31 ± 1.99 | 0.95 ± 1.66 |
| | *L-BFGS* | 1.46 ± 1.28 | 2.15 ± 2.12 | 1.46 ± 1.28 | 2.15 ± 2.12 | 1.46 ± 1.28 | 2.15 ± 2.12 |
| | *no DA* | 1.29 ± 1.99 | 0.881 ± 1.6 | 1.29 ± 1.99 | 0.881 ± 1.6 | 1.29 ± 1.99 | 0.881 ± 1.6 |
| OSE approx bad (E1b, E2b), strong | -x | 2.63 ± 2.96 | 1.57 ± 3.95 | 1.88 ± 2.31 | 1.45 ± 3.71 | 1.73 ± 1.5 | 1.5 ± 3.21 |
|  | -xk | 3.56 ± 6.2 | 1.46 ± 3.65 | 1.68 ± 1.17 | 1.34 ± 3.58 | 1.54 ± 1.05 | 1.44 ± 3.32 |
|  | -xkg | 2.99 ± 2.83 | 1.34 ± 3.6 | 2.5 ± 2.64 | 1.37 ± 3.62 | 1.85 ± 1.73 | 1.51 ± 3.59 |
|  | -xkgo | 3.75 ± 3.26 | 1.27 ± 3.41 | 2.5 ± 2.86 | 1.38 ± 3.7 | 2.33 ± 3.08 | 1.45 ± 3.51 |
| | *L-BFGS* | 4.81 ± 5.74 | 3.59 ± 4.21 | 4.81 ± 5.74 | 3.59 ± 4.21 | 4.81 ± 5.74 | 3.59 ± 4.21 |
| | *no DA* | 1.65 ± 1.44 | 1.34 ± 3.57 | 1.65 ± 1.44 | 1.34 ± 3.57 | 1.65 ± 1.44 | 1.34 ± 3.57 |
| OSE approx bad (E1b, E2b), weak | -x | 2.01 ± 2.78 | 1.48 ± 3.72 | 1.64 ± 1.17 | 1.37 ± 3.55 | 1.2 ± 0.786 | 1.4 ± 3.51 |
|  | -xk | 2.44 ± 3.56 | 1.54 ± 3.66 | 1.59 ± 1.11 | 1.31 ± 3.52 | 1.24 ± 0.797 | 1.4 ± 3.53 |
|  | -xkg | 2.9 ± 3.02 | 1.3 ± 3.28 | 2.43 ± 3 | 1.43 ± 3.61 | 1.89 ± 2.32 | 1.35 ± 3.59 |
|  | -xkgo | 2.61 ± 2.48 | 1.38 ± 3.46 | 2.4 ± 2.75 | 1.34 ± 3.34 | 1.95 ± 2.7 | 1.38 ± 3.71 |
| | *L-BFGS* | 3.08 ± 4.26 | 2.67 ± 2.49 | 3.08 ± 4.26 | 2.67 ± 2.49 | 3.08 ± 4.26 | 2.67 ± 2.49 |
| | *no DA* | 1.65 ± 1.44 | 1.34 ± 3.57 | 1.65 ± 1.44 | 1.34 ± 3.57 | 1.65 ± 1.44 | 1.34 ± 3.57 |

Other architectures of the v6 grid (Delta-H-xkgo / -xkgm, LG-S-local), the SR rollout and the selected-rollout
tables: `tmp/results/m10v6/m10v6_tables_test.md` (m10 worktree).

## 5. Earlier milestones (details in `memory/findings.md` and `memory/branches/<branch>/findings.md`)

| branch | content |
|---|---|
| `main` (M1) | L63 + RK4, data generator, TL / adjoint and gradient checks |
| `m2-classical-4dvar` | classical 4D-Var with the exact model; Adagrad 70 vs GD 261 gradients to 1 % of J\* |
| `m3-emulator` | 4D-Var through an emulator; a degraded emulator loses the gradient direction near the minimum |
| `m4-meta-b` | Meta-B learned optimizer: 7.4× fewer gradients than Adagrad, forecast +10 % |
| `m5-meta-grid` | meta grid under model error; adjoint-structured learned gradient ×2.3–2.9 wall-clock at equal quality |
| `m6-ice-table` | IC-estimation table: learned optimizers and an adjoint-free learned gradient under model error, OSSE training, OSE transfer |
| `m7-model-rectangle` | L63 model rectangle (F1, F2, E1, E2), emulator degradation screen, ensemble error growth |
| `m8-classic-4dv` | bad emulators E1b / E2b; classical 4D-Var on the L63 rectangle, static B, χ²-tuned Q, Hessian diagnostics, local minima |
| `m9-meta-4dv` | meta grid v1–v4 on L63: rollout inputs × training, Delta-S / Delta-H, LG-S, vs the L-BFGS teacher |
| `m10-coupled-l63` | coupled slow–fast L63, model rectangle, grids v4–v6 (this README) |

## 6. Repository

```
src/dameta/coupled/    cl63.py (model), emulator.py, da.py (cost nx = 6, problem set-up, L-BFGS loop),
                       rollout.py (ST / UR / SI rollout, inputs x / xk / xkg / xkgo), phys.py (Lyapunov bases, CLVs,
                       coupled_consistency C1 / C2)
src/dameta/meta/       learned optimizers (rollout network, Delta-H, learned gradient); nx-generic
src/dameta/da/         cost.py (strong / weak), fourdvar.py, gradients.py
src/                   cl63_gen_data.py, cl63_emulators.py, cl63_select.py, cl63_v4.py (learners, grid v4–v6),
                       cl63_v4_report.py (tables), cl63_v6_digest.py, fig_readme_cl63.py (README figures / tables)
src/configs/           cl63_models.yaml (coupled rectangle), models.yaml (L63 rectangle)
memory/                constitution, decisions, findings (main + memory/branches/<branch>/)
docs/figures/          figures of this README (cl63_*.png; the other files belong to the earlier L63 README)
```

Environment: conda env `oceanai` (`environment.yaml`). Outputs go to `tmp/` (git-ignored). Every run goes through
Slurm (CPU only).

Reproduce grid v6 (`export M10_GRID=v6`): data `python src/cl63_gen_data.py v6 <TRUTH>` (→ `tmp/data_cl63v6{,_tF1,_tF2}`,
incl. `q_true_seed42.json`); learners and teacher `src/cl63_v4.py` (lists from `src/scripts/m10v4_lists.py`); tables
`python src/cl63_v4_report.py` (→ `tmp/results/m10v6/m10v6_tables_{test,train}.md`, `cases/`).
README figures and tables: `PYTHONPATH=src python src/fig_readme_cl63.py <part> --root <worktree with tmp/data_cl63v6*,
tmp/emulators_cl63, tmp/results/m10v6> --out docs/figures --tab <dir>`, part ∈ {attractor, sameic, twin, growth,
scheme, impact, landscape, tables}.

## License

See [LICENSE](LICENSE).
