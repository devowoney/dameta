# M9 meta-learning tables — OSE, 5 obs (every 40 steps: t = 0, 40, 80, 120, 160)

OSE — truth = L1 (real system). SR is trained on the L1 truth (cheating, flagged); every other row uses the truth only in the metrics.

Teacher = strong-Wolfe L-BFGS (lr 1). Learners trained per (truth, model, scheme) on the 1000 train ICs, best epoch on val, input standardised by the train first guesses; one training seed (seed 0; seeds 1-2 later for selected cells); test = 200 cases. · = pending.

## Main table — learned update rule (meta module outputs the update)

**Cell map** — variant (origin) · inference cost per analysis

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| **SO** supervised student optimizer — min ‖Δ − Δ̂‖ (teacher update, truth-free) | `student_free` (new (meta_student_free.py)) · 1 fwd / iter | `student_free` (new) · 1 fwd / iter | `delta_exact` (delta_exact (M5/M6), no history) · 1 grad / iter | `delta_exact` (delta_exact + obs (M5 dev)) · 1 grad / iter |
| **SR** supervised rollout meta — min ‖x̂₀ᴷ − x₀ᵗʳᵘᵉ‖ (truth, train cases) | `unroll` (new loss (meta_a.py state)) · 0 model calls | `unroll` (new loss) · 0 model calls | `unroll` (new loss) · 20 grad | `unroll` (new loss) · 20 grad |
| **UO** unsupervised student optimizer — min J (Δ chain rule) | `greedy` (M5 cell 3 (greedy J ratio)) · 1 fwd / iter | `greedy` (M5 cell 3 + obs) · 1 fwd / iter | `delta` (unsupervised delta (M5), no history) · 1 grad / iter | `delta` (unsupervised delta + obs) · 1 grad / iter |
| **UR** unsupervised rollout meta — min J(xᴷ) | `unroll` (M5 cell 7) · 0 model calls | `unroll` (M5 cell 7 + obs) · 0 model calls | `unroll` (M5 cell 5 (Meta-A)) · 20 grad | `unroll` (M5 cell 5 + obs) · 20 grad |

Deferred column (further step, like the LG table): E: x, ∇J, k, L-BFGS memory.

## LG table — learned gradient, DEFERRED until the main table is finished

Meta module outputs ĝ ≈ ∇J (learned adjoint); a classical step rule makes the update: x^{k+1} = x^k − step(ĝ^k), GD lr ĝ; Adagrad; L-BFGS α_k H_k ĝ (H from (s, Δĝ) pairs, Wolfe line search on J of the forward run). 2 × 2 = supervision (SLG / ULG) × target (G global gradient / L local adjoint: one-interval tangent-linear action Aᵢᵀλ + exact adjoint recursion). lr = M8 per-model selection; learner trained once per seed, applied frozen with every step rule. Cost: EX in gradients (g), LG in forward runs (f, no adjoint).

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| **EX** exact adjoint ∇J (classical 4D-Var, reference) | reference (run with the main table) | reference (run with the main table) | reference (run with the main table) |
| **SLG-G** supervised, global: ĝ = G_θ(x, k) regresses the exact ∇J (M4 learner) | deferred | deferred | deferred |
| **SLG-L** supervised, local: A_θ(x_tᵢ) matches the emulator one-interval Jacobian; adjoint recursion (cell 8a) | deferred | deferred | deferred |
| **ULG-G** unsupervised, global: ĝ trained so its step lowers J, min J(x − step(ĝ)) / J(x)  [to implement] | to implement, deferred | to implement, deferred | to implement, deferred |
| **ULG-L** unsupervised (self-sup.), local: A_θ fitted to forward perturbations Mᵢ(x + δ) − Mᵢ(x)  [to implement] | to implement, deferred | to implement, deferred | to implement, deferred |

## Tables per problem

### truth L1, model F1, strong, full, test

**Main — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — forecast RMSE at 1 TU (estimation model)**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — forecast RMSE at 1 TU (estimation model)**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

### truth L1, model F1, weak, full, test

**Main — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — forecast RMSE at 1 TU (estimation model)**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — forecast RMSE at 1 TU (estimation model)**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

### truth L1, model F2, strong, full, test

**Main — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — forecast RMSE at 1 TU (estimation model)**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — forecast RMSE at 1 TU (estimation model)**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

### truth L1, model F2, weak, full, test

**Main — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — forecast RMSE at 1 TU (estimation model)**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — forecast RMSE at 1 TU (estimation model)**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

### truth L1, model E1, strong, full, test

**Main — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — forecast RMSE at 1 TU (estimation model)**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — forecast RMSE at 1 TU (estimation model)**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

### truth L1, model E1, weak, full, test

**Main — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — forecast RMSE at 1 TU (estimation model)**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — forecast RMSE at 1 TU (estimation model)**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

### truth L1, model E2, strong, full, test

**Main — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — forecast RMSE at 1 TU (estimation model)**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — forecast RMSE at 1 TU (estimation model)**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

### truth L1, model E2, weak, full, test

**Main — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — forecast RMSE at 1 TU (estimation model)**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — forecast RMSE at 1 TU (estimation model)**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

### truth L1, model E1B, strong, full, test

**Main — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — forecast RMSE at 1 TU (estimation model)**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — forecast RMSE at 1 TU (estimation model)**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

### truth L1, model E1B, weak, full, test

**Main — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — forecast RMSE at 1 TU (estimation model)**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — forecast RMSE at 1 TU (estimation model)**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

### truth L1, model E2B, strong, full, test

**Main — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — forecast RMSE at 1 TU (estimation model)**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — forecast RMSE at 1 TU (estimation model)**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

### truth L1, model E2B, weak, full, test

**Main — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — forecast RMSE at 1 TU (estimation model)**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — forecast RMSE at 1 TU (estimation model)**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

**Main — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | A: x, k | B: x, k, obs | C: x, ∇J, k | D: x, ∇J, k, obs |
|---|---|---|---|---|
| first guess | · | | | |
| classical GD | · | | | |
| classical Adagrad | · | | | |
| classical Adam | · | | | |
| classical L-BFGS (teacher) | · | | | |
| SO | · | · | · | · |
| SR (cheating: L1 truth) | · | · | · | · |
| UO | · | · | · | · |
| UR | · | · | · | · |

**LG (deferred: after the main table) — model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | GD | Adagrad | L-BFGS (Wolfe) |
|---|---|---|---|
| EX | · | · | · |
| SLG-G | · | · | · |
| SLG-L | · | · | · |
| ULG-G | to implement | to implement | to implement |
| ULG-L | to implement | to implement | to implement |

## Hierarchy (DEFERRED: cells selected after the inference results) — frozen learner of model A applied with model B (same truth, data, scheme)

### target F2 ← sources F1 — truth L1, strong, full, test

**IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | own (F2) | from F1 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**forecast RMSE at 1 TU (estimation model)**

| row | own (F2) | from F1 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | own (F2) | from F1 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

### target F2 ← sources F1 — truth L1, weak, full, test

**IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | own (F2) | from F1 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**forecast RMSE at 1 TU (estimation model)**

| row | own (F2) | from F1 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | own (F2) | from F1 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

### target F1 ← sources F2 — truth L1, strong, full, test

**IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | own (F1) | from F2 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**forecast RMSE at 1 TU (estimation model)**

| row | own (F1) | from F2 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | own (F1) | from F2 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

### target F1 ← sources F2 — truth L1, weak, full, test

**IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | own (F1) | from F2 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**forecast RMSE at 1 TU (estimation model)**

| row | own (F1) | from F2 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | own (F1) | from F2 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

### target E2 ← sources E1 — truth L1, strong, full, test

**IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | own (E2) | from E1 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**forecast RMSE at 1 TU (estimation model)**

| row | own (E2) | from E1 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | own (E2) | from E1 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

### target E2 ← sources E1 — truth L1, weak, full, test

**IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | own (E2) | from E1 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**forecast RMSE at 1 TU (estimation model)**

| row | own (E2) | from E1 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | own (E2) | from E1 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

### target E1 ← sources E2 — truth L1, strong, full, test

**IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | own (E1) | from E2 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**forecast RMSE at 1 TU (estimation model)**

| row | own (E1) | from E2 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | own (E1) | from E2 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

### target E1 ← sources E2 — truth L1, weak, full, test

**IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | own (E1) | from E2 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**forecast RMSE at 1 TU (estimation model)**

| row | own (E1) | from E2 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | own (E1) | from E2 |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

### target E2B ← sources E1B — truth L1, strong, full, test

**IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | own (E2B) | from E1B |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**forecast RMSE at 1 TU (estimation model)**

| row | own (E2B) | from E1B |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | own (E2B) | from E1B |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

### target E2B ← sources E1B — truth L1, weak, full, test

**IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | own (E2B) | from E1B |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**forecast RMSE at 1 TU (estimation model)**

| row | own (E2B) | from E1B |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | own (E2B) | from E1B |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

### target E1B ← sources E2B — truth L1, strong, full, test

**IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | own (E1B) | from E2B |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**forecast RMSE at 1 TU (estimation model)**

| row | own (E1B) | from E2B |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | own (E1B) | from E2B |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

### target E1B ← sources E2B — truth L1, weak, full, test

**IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|**

| row | own (E1B) | from E2B |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**forecast RMSE at 1 TU (estimation model)**

| row | own (E1B) | from E2B |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

**model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]**

| row | own (E1B) | from E2B |
|---|---|---|
| SO-A | · | · |
| SO-B | · | · |
| SO-C | · | · |
| SO-D | · | · |
| SR-A | · | · |
| SR-B | · | · |
| SR-C | · | · |
| SR-D | · | · |
| UO-A | · | · |
| UO-B | · | · |
| UO-C | · | · |
| UO-D | · | · |
| UR-A | · | · |
| UR-B | · | · |
| UR-C | · | · |
| UR-D | · | · |

