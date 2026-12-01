# dameta — 4D-Var under model error, and learning to optimize it

Initial-condition estimation by 4D-Var on Lorenz-63 (L63), with a controlled set of imperfect models.
Two questions: (1) how do **physical misspecification** and **emulator approximation** change the 4D-Var cost and its
solution, and (2) can a learned optimizer learn the geometry of that cost (earlier milestones, §4)?

---

## 1. Models: the model rectangle (branches `m7-model-rectangle`, `m8-classic-4dv`)

```
            F1 ──(emulator approximation)──▶ E1 (good), E1b (bad)      L1 = truth (observations, evaluation, reference)
            │  (physical misspecification)    │
            F2 ──(emulator approximation)──▶ E2 (good), E2b (bad)
```

Each false model has two emulators: a good one (E1 / E2, alias E1g / E2g) and a bad one (E1b / E2b).
Registry: `src/configs/models.yaml`.

| model | definition | ref | m vs ref | w vs ref | m vs L1 | w vs L1 |
|---|---|---|---|---|---|---|
| **L1** | L63, σ = 10, ρ = 28, β = 8/3; RK4, Δt = 0.01, float64 | — | — | — | 0 | 0 |
| **F1** | L63 with θ = θ_L ⊙ (1 + ε d), d = (1,1,1)/√3, ε = 3 % → (10.17, 28.48, 2.713) | L1 | 0.180 | 1.33 ± 1.48 | 0.180 | 1.33 ± 1.48 |
| **F2** | same direction, ε = 18 % → (11.04, 30.91, 2.944) | L1 | 1.125 | 4.22 ± 1.65 | 1.125 | 4.22 ± 1.65 |
| **E1** | MLP tendency (1 hidden layer × 8, SiLU) + RK4, 10 F1 training trajectories, 10k steps (`e1_d10w8d1`) | F1 | 0.170 | 0.97 ± 0.88 | 0.250 | 1.73 ± 1.30 |
| **E2** | same setting, teacher F2 (`e2_d10w8d1`) | F2 | 0.167 | 0.86 ± 1.01 | 1.123 | 4.34 ± 1.56 |
| **E1b** | MLP tendency (1 hidden layer × 6, SiLU) + RK4, 1 F1 training trajectory, 5k steps (`e1_d1w6d1s5000`) | F1 | 0.442 | 2.45 ± 1.41 | 0.480 | 2.36 ± 1.28 |
| **E2b** | same, teacher F2, 8k steps (`e2_d1w6d1s8000`) | F2 | 0.437 | 2.21 ± 1.45 | 1.192 | 4.20 ± 1.58 |

m = RMS error accumulated over 20 steps (0.2 TU) from the true state; w = RMS error over the 1.6-TU
window from the true x₀ (mean ± std over cases); both / σ_o (σ_o = 2), 200 test cases. Ref = the model's own
reference (L1 for F, the teacher for E). All seven models are stable over 20 TU. Sources: `src/model_quality.py`,
`tmp/results/models/rectangle_table.md` in the m8 worktree.

Selection: ε and the good-emulator setting were pre-registered on the m7 screen (F1 ≈ 0.15 σ_o, F2 ≈ 1 σ_o,
good emulators ≈ F1), so the mild physical step and the good-emulator step are of similar size. The bad emulators
target m ≈ 0.45 σ_o or w ≈ 3 σ_o vs the teacher (about 3× the good ones).

All models keep the butterfly attractor; F2 (and E2, E2b) has a visibly larger one.

![Attractors](docs/figures/models_attractor.png)

Panels below are laid out as the rectangle: columns physics | good emulator | bad emulator, rows L1 | F1 family
(F1, E1, E1b) | F2 family (F2, E2, E2b).

**Same initial condition.** x(t) of every model from the true state of test case 0; grey: L1 (truth), light line:
the emulator's teacher F. From the same state, the models leave the truth inside or just after the 1.6-TU
assimilation window.

![Same IC](docs/figures/models_same_ic.png)

**Two initial conditions 10⁻³ apart.** One example per test case (no statistics): each model is run from x₀ and from
x₀ + 10⁻³ (1, 1, 1)/√3. Top: x component of both runs (solid / dashed); strip: 3-D distance |x(t) − x'(t)| (log),
grey: L1. Test cases 0 and 1.

![Two ICs, test case 0](docs/figures/models_twin_ic_case0.png)

![Two ICs, test case 1](docs/figures/models_twin_ic_case1.png)

## 2. Error growth (branches `m7-model-rectangle`, `m8-classic-4dv`)

Ensemble centred on the true past state: members = M^τ(x_true(t₀ − τ) + ε), ε ~ N(0, 2 I), τ = 0.5 TU; error =
member − the model's own unperturbed forecast M^τ(x_true(t₀ − τ)) (the truth is not the reference of the error, but
it is the centre of the ensemble). (a) 200 windows × 10 members, median per model. (b) one window (test case 0) ×
2000 members on the rectangle grid; fine lines = members, bold = median of the panel model, dashed = L1 median. The
imperfect models grow errors like the truth and saturate after ~3–4 TU. Shaded: the 1.6-TU assimilation window; the
σ_o line is the m7 perturbation level (σ² = 2).

![Ensemble error growth](docs/figures/models_error_growth.png)

**Decorrelation and the assimilation window.** Same runs as above (d = member − own control). Two measures of how
long a member keeps the memory of its control:

- distance-based, per run: ρ(t) = 1 − |d(t)|² / (2 Σ_v σ_v²), σ_v² = L1 climatological variance (1 = member equals
  control, 0 = two independent climate states; ρ = 0.5 ⇔ RMS error = saturation / √2);
- Pearson across runs: ρ_P(t) = Σ_v Cov(member_v, control_v) / √(Σ_v Var member_v · Σ_v Var control_v), with a 95 %
  window-bootstrap CI.

Decorrelation time T_dec = first lead with ρ < 0.5.

| model | T_dec, 200 windows: median [5 %, 95 %] | T_dec, one window (case 0): median [5 %, 95 %] | Pearson T_dec [95 % CI] |
|---|---|---|---|
| L1 | 1.15 [0.00, 4.75] | 2.06 [0.71, 3.07] | 0.74 [0.67, 0.87] |
| F1 | 1.12 [0.00, 4.65] | 2.55 [0.70, 4.33] | 0.75 [0.66, 1.16] |
| F2 | 1.01 [0.00, 4.56] | 4.10 [1.72, 5.49] | 0.63 [0.57, 1.07] |
| E1 | 1.06 [0.00, 4.79] | 2.40 [0.62, 4.10] | 0.70 [0.64, 0.80] |
| E2 | 0.98 [0.00, 4.26] | 4.46 [1.61, 6.33] | 0.62 [0.56, 1.05] |
| E1b | 0.95 [0.00, 4.69] | 2.28 [0.58, 3.99] | 0.64 [0.61, 0.68] |
| E2b | 0.89 [0.00, 3.72] | 3.04 [1.02, 4.64] | 0.58 [0.54, 0.79] |

Times in TU. **Window choice:** for every model, the median per-run decorrelation time over the 200 windows
(0.89–1.15 TU) and the Pearson decorrelation time (0.58–0.75 TU) are shorter than the 1.6-TU window (dotted line in
(c)). An error inside the window therefore does not stay a small linear perturbation: it loses half its memory of the
control before the end of the window, so the window spans the nonlinear regime in which the models differ. The one
window of case 0 decorrelates later (2.1–4.5 TU) and shows the spread between windows.

![Decorrelation](docs/figures/models_decorr.png)

## 3. 4D-Var on the model rectangle (branch `m8-classic-4dv`, experiment M8-R)

**Problem.** Window 1.6 TU (160 steps), observations every 40 steps (5 times: t = 0, 40, 80, 120, 160 steps),
R = 4 I, H = I (full) or x only. Strong constraint: control x₀ ∈ ℝ³. Weak constraint: control (x₀, η₁…η₄) ∈ ℝ¹⁵ with
J_q = ½ Σ ηᵢᵀ Q⁻¹ ηᵢ, one η per 40-step interval.

**Observation configuration (default since 2026-12-01).** The 5-observation data are the earlier 9-observation data
(every 20 steps) with every other observation time removed (`src/make_obs_gap.py --k 2 --suffix _o40`): same truth
trajectories, same noise realizations at the kept times, same first guess. B depends only on the t₀ innovations and is
unchanged; Q was re-tuned for the 40-step gap. The 9-observation results and the comparison of both gaps are in
`memory/branches/m8-classic-4dv/findings.md` (section "Observation gap").

| item | setting |
|---|---|
| first guess x_b | truth model's 0.5-TU lagged forecast valid at t₀ − 5 steps, **shared** by all models of a truth (pure timing error) |
| B | static 3×3 per truth, truth-free: B = E[d dᵀ] − R from t₀ innovations (1000 train cases), used as 4B |
| Q | q_m I per (truth, model), χ²-tuned for the 40-step gap: median 2J_min / p = 1 (truth-free) |
| optimizers | GD, Adagrad, Adam, L-BFGS (strong-Wolfe); ≤ 1000 iterations, tol 10⁻⁶ |
| diagnostics | exact Hessian at every iterate (λ_min, κ_H, non-PD share), cos(x_true − x₀ᵏ, −∇J), J on coordinate planes |

**Twin stages.** Imperfect model and perfect-model reference use the same observations, x_b and B. Only the dynamics
inside J differ.

| stage | truth = obs | reference (strong) | tested (strong + weak) | isolates |
|---|---|---|---|---|
| A1 | L1 | L1 | F1, F2 | misspecification |
| A2 | F1 / F2 | F1 / F2 | E1, E1b / E2, E2b | emulator approximation alone |
| B | L1 | L1 | E1, E2, E1b, E2b | approximation + misspecification |

E1 / E2 = good emulators (E1g / E2g); E1b / E2b = bad emulators (1 training IC, MLP 1 × 6; 5000 training steps for E1b, `e1_d1w6d1s5000`, 8000 for E2b, `e2_d1w6d1s8000`), same
configuration (shared first guess and B, χ²-tuned Q, E1 / E2 learning rates).

**The scheme on one case** (truth L1, strong, L-BFGS, full obs, validation case 4). Each model assimilates the same
5 observations (○) from the same first guess. Thick line: 4D-Var analysis over the window, then its forecast. Dashed:
the same model's free forecast from the first guess (no assimilation). Black: truth. Top-right of each panel: error at
t₀ (first guess → analysis) and forecast error 1 TU after the window. The first guess is the truth 5 steps late, so
the free L1 run follows the truth with a small lag.

![4D-Var scheme, one case](docs/figures/m8r_scheme_case4.png)

**Results: smoke run, 10 validation cases (mean ± std), L-BFGS, full observations.** The 200-case test has not been
run yet.

| stage | truth | model | IC error, strong | IC error, weak | fc RMSE 1 TU, strong | fc RMSE 1 TU, weak | gradients (strong) |
|---|---|---|---|---|---|---|---|
| ref | L1 | L1 | 1.39 ± 0.71 | — | 1.11 ± 0.91 | — | 23 |
| A1 | L1 | F1 | 2.09 ± 1.3 | 2.05 ± 1.3 | 2.60 ± 2.2 | 2.57 ± 2.3 | 18 |
| A1 | L1 | F2 | 4.76 ± 2.8 | 3.58 ± 2.7 | 9.12 ± 5.1 | 6.18 ± 3.0 | 31 |
| B | L1 | E1 | 3.06 ± 1.7 | 2.75 ± 1.5 | 4.25 ± 3.3 | 3.67 ± 2.8 | 19 |
| B | L1 | E2 | 5.64 ± 2.7 | 2.95 ± 1.7 | 10.2 ± 5.3 | 7.52 ± 4.5 | 29 |
| B | L1 | E1b | 3.81 ± 2.1 | 2.87 ± 1.1 | 4.55 ± 3.9 | 3.86 ± 3.6 | 20 |
| B | L1 | E2b | 5.28 ± 3.0 | 2.93 ± 1.6 | 8.22 ± 4.6 | 8.54 ± 4.3 | 22 |
| ref | F1 | F1 | 1.70 ± 0.68 | — | 3.45 ± 5.4 | — | 22 |
| A2 | F1 | E1 | 1.79 ± 0.89 | 1.79 ± 0.89 | 4.47 ± 6.4 | 4.48 ± 6.4 | 19 |
| A2 | F1 | E1b | 2.83 ± 1.2 | 2.32 ± 1.0 | 6.34 ± 6.1 | 5.51 ± 6.6 | 26 |
| ref | F2 | F2 | 1.72 ± 0.76 | — | 7.16 ± 9.6 | — | 22 |
| A2 | F2 | E2 | 1.76 ± 0.68 | 1.76 ± 0.68 | 7.79 ± 9.0 | 7.80 ± 9.1 | 24 |
| A2 | F2 | E2b | 2.08 ± 1.3 | 2.17 ± 1.5 | 6.77 ± 9.3 | 7.88 ± 9.8 | 30 |

IC error = |x_a(0) − x_true(0)|; forecasts are run with the estimation model. Weak constraint with the Q re-tuned for
the 40-step gap. All tables (all optimizers, x-only, paired Δ): `tmp/results/m8r/rect_smoke_o40.md` in the m8
worktree.

**Cost geometry (truth L1, full obs, L-BFGS).** Left box: strong; right box (light): weak.

![Hessian and gradient diagnostics](docs/figures/m8r_land_L1_full.png)

**Cost landscape, one case (truth L1, strong).** J on the coordinate planes through each model's analysis, with the
L-BFGS path, first guess (■), analysis (●) and truth (★).

![Cost landscapes](docs/figures/m8r_geom_L1_strong.png)

**Local minima of the strong cost (all truths, full obs, 10 validation cases).** For each case, J(x₀) is evaluated on a
61³ grid over a box containing x_b, the L-BFGS analysis and x_true; the lowest grid minima, the analysis and x_true are
refined with L-BFGS-B, giving the local minima and the global minimum x* (`src/global_min_4dv.py`, m8 worktree).
(a) number of local minima per case; (b) cases whose L-BFGS analysis lies in the basin of x* (solid) or in a secondary
minimum (hatched); (c) IC error of x* (○) and, for trapped cases, of the L-BFGS analysis (×, joined to its x*).

![Local minima](docs/figures/m8r_globalmin.png)

## 4. Earlier milestones (D1 v1/v2 settings, details in `memory/findings.md`)

| branch | content |
|---|---|
| `main` (M1) | L63 + RK4, data generator, TL/adjoint and gradient checks |
| `m2-classical-4dvar` | classical 4D-Var with the exact model; Adagrad 70 vs GD 261 gradients to 1 % of J\* |
| `m3-emulator` | 4D-Var through an emulator; a degraded emulator loses the gradient direction near the minimum |
| `m4-meta-b` | Meta-B learned optimizer: 7.4× fewer gradients than Adagrad, forecast +10 % |
| `m5-meta-grid` | meta grid under model error; adjoint-structured learned gradient (cell 8a) ×2.3–2.9 wall-clock at equal quality; no learner beats L-BFGS |
| `m7-model-rectangle` | five-model rectangle, emulator degradation screen, ensemble error growth (§1–2) |
| `m8-classic-4dv` | bad emulators E1b / E2b (§1); classical 4D-Var on the rectangle, static B, χ²-tuned Q, Hessian diagnostics (§3); observation gap 20 → 40 steps (default) |

## 5. Repository

```
src/dameta/dynamics/   l63.py, emulator.py, models.py (rectangle registry; src/configs/models.yaml)
src/dameta/data/       generate_v2.py, background.py (lagged first guess, static B)
src/dameta/da/         cost.py (strong / weak / BPE), fourdvar.py, gradients.py
src/dameta/meta/       learned optimizers (M4–M5)
src/dameta/eval/       landscape.py (Hessian diagnostics), lyapunov.py
src/                   run_4dvar_v2.py, estimate_b.py, select_q.py, report_rect_4dv.py, fig_rect_4dv.py,
                       fig_models.py, fig_readme_models.py, fig_readme_4dvar.py, fig_readme_globalmin.py
src/scripts/           SLURM wrappers and command lists
memory/                constitution, decisions, findings (main + memory/branches/<branch>/)
docs/figures/          figures of this README
```

Environment: conda env `oceanai` (`environment.yaml`). Outputs go to `tmp/` (git-ignored).
Reproduce the model figures: `python src/fig_readme_models.py --data-root <worktree with tmp/data, tmp/emulators>` (m8: 1.6-TU window data)
(same IC, two ICs) and `python src/fig_models.py --data-root <same worktree> --n-fixed 2000 --window-tu 1.6` (error growth and decorrelation,
`tmp/figs/fig_models_{growth,decorr}.png`).
Reproduce the 4D-Var data and figures (5 obs): `python src/make_obs_gap.py --k 2 --suffix _o40` (→ `tmp/data_o40`,
`tmp/data_tF{1,2}_o40`), runs from `src/scripts/m8_lists.py ... --suffix _o40`, then
`python src/fig_readme_4dvar.py --suffix _o40` (scheme figure) and `python src/fig_rect_4dv.py smoke_o40` (`tmp/figs/m8r_{land,geom}_*_o40`);
local minima: `python src/global_min_4dv.py <record .nc> <out .json>` per (truth, model) (m8), then
`python src/fig_readme_globalmin.py --data-root <m8 worktree>` (→ `docs/figures/m8r_globalmin.png`).

## License

See [LICENSE](LICENSE).
