"""
M9 meta-learning grid (branch m9-meta-4dv, pilot 2026-11-30) — the SINGLE registry of the table cells, used by the
command-list generator (src/scripts/m9_lists.py) and the report (src/report_m9.py).

MAIN TABLE — the meta module outputs the UPDATE (learned update rule):
  ROWS = supervision x type (pilot's 2 x 2):
    SO  supervised   student optimizer   min |Delta - Delta_hat|^2 / |Delta|^2 (teacher update; truth-free)
    SR  supervised   rollout meta        min |x0^K - x0_true|^2 / std^2      (truth of the train cases; 4DVarNet-like)
    UO  unsupervised student optimizer   min J, delta version (chain rule through the previous move)
    UR  unsupervised rollout meta        min J(x^K) / J(x^0)
  COLUMNS = learner input (x = running control, k = iteration; never the first guess):
    A  x, k                    B  x, k, obs                C  x, grad J, k
    D  x, grad J, k, obs       E  x, grad J, k, L-BFGS memory (10 most recent own (s, y) pairs; base = L-BFGS direction)
  "obs" = the case observations y (standardised, masked) + mask (+ times for the student).
  Each cell -> (variant, Hydra overrides, inference cost unit, reuse note). Teacher = strong-Wolfe L-BFGS (lr 1) for
  every row (training pairs, align target, delta magnitude init); at inference only the learner runs.
  Hyper-parameters: the M6 ICE-table recipes, changed only where the input column requires it.

LG TABLE (DEFERRED until the main table is finished; pilot 2026-11-30) — the meta module
outputs a GRADIENT g_hat ~ grad J (learned adjoint); a CLASSICAL step rule turns it into the update:
  ROWS = gradient source:   EX exact adjoint (reference); SLG-G, SLG-L, ULG-G, ULG-L (2 x 2, see LG_ROWS)
                            SLG-G g_hat = G_theta(x, k)                          (M4 supervised regressor)
                            SLG-L learned 3x3 interval TL operators A_theta(x_ti) + exact adjoint recursion on the
                                  innovations of one forward run (M5 cell 8a / M6 cell 4; no k input)
  COLUMNS = step rule:      GD  x - lr g_hat  |  Adagrad  |  L-BFGS (strong Wolfe: H_k from (s, g_hat differences),
                            line search on J from the forward run); lr = the M8 per-model selection.
  Each LG learner is trained ONCE per seed (L-BFGS teacher data) and applied FROZEN with every step rule.
"""

import os

ROWS = {
    "SO": "supervised student optimizer — min ‖Δ − Δ̂‖ (teacher update, truth-free)",
    "SR": "supervised rollout meta — min ‖x̂₀ᴷ − x₀ᵗʳᵘᵉ‖ (truth, train cases)",
    "UO": "unsupervised student optimizer — min J (Δ chain rule)",
    "UR": "unsupervised rollout meta — min J(xᴷ)",
}
COLUMNS = {"A": "x, k", "B": "x, k, obs", "C": "x, ∇J, k", "D": "x, ∇J, k, obs"}       # active (first table)
DEFERRED_COLUMNS = {"E": "x, ∇J, k, L-BFGS memory"}   # pilot 2026-11-30: further step, like the LG table
SEED_KEY = {"student_free": "student_free.seed", "delta_exact": "delta_exact.seed", "unroll": "unroll.seed",
            "greedy": "greedy.seed", "delta": "delta.train_seed", "supervised": "supervised.seed",
            "learned_grad": "learned_grad.seed"}
K_ROLL = 20                                       # rollout budget (M5/M6 default; sweep {5, 10, 20, 50} later)

# ---- per-variant base recipes (M6 ICE table, src/scripts/ice_meta_v2.sh, minus what the input column sets) --------
_DELTA_EXACT = ("variant=delta_exact delta_exact.hidden=32 delta_exact.batch_size=64 delta_exact.train_loss=logmean "
                "delta_exact.select=logmean delta_exact.epochs=30 delta_exact.safeguard=backtrack")
_DELTA_FREE = ("variant=delta delta.output=free net.hidden=32 delta.safeguard=backtrack delta.w_perf_delta=2.5 "
               "delta.w_align=0.1 delta.meta_lr=1e-3 delta.n_epochs=10 delta.batch=100 delta.episode_iters=20 "
               "delta.select_epoch=true delta.select_k=10 delta.select_n_val=200")
_UNROLL = f"variant=unroll unroll.K={K_ROLL} unroll.epochs=30 unroll.n_val=200"
_HIST_DE = "delta_exact.hist_m=10 delta_exact.base=lbfgs delta_exact.first_step=teacher"
_HIST_DF = "delta.hist_m=10 delta.base=lbfgs delta.first_step=teacher"
_HIST_UR = "unroll.base=lbfgs unroll.safeguard=backtrack"


def _roll(loss: str, col: str) -> str:
    grad = "false" if col in "AB" else "true"
    obs = "true" if col in "BD" else "false"
    hist = f" {_HIST_UR}" if col == "E" else ""
    return f"{_UNROLL} unroll.loss={loss} unroll.use_grad={grad} unroll.obs_input={obs}{hist}"


# cell -> (variant, overrides, inference cost, origin)
CELLS = {
    # SO: supervised student optimizer (teacher update)
    "SO-A": ("student_free", "variant=student_free", "1 fwd / iter", "new (meta_student_free.py)"),
    "SO-B": ("student_free", "variant=student_free student_free.obs_input=true", "1 fwd / iter", "new"),
    "SO-C": ("delta_exact", _DELTA_EXACT, "1 grad / iter", "delta_exact (M5/M6), no history"),
    "SO-D": ("delta_exact", f"{_DELTA_EXACT} delta_exact.obs_input=true delta_exact.obs_feat=y", "1 grad / iter",
             "delta_exact + obs (M5 dev)"),
    "SO-E": ("delta_exact", f"{_DELTA_EXACT} {_HIST_DE}", "1 grad / iter (+ Wolfe 1st step)",
             "M6 cell 1 input (offline, horizon 1)"),
    # SR: supervised rollout meta (truth reconstruction) — new loss on the M5/M6 rollout
    "SR-A": ("unroll", _roll("state", "A"), "0 model calls", "new loss (meta_a.py state)"),
    "SR-B": ("unroll", _roll("state", "B"), "0 model calls", "new loss"),
    "SR-C": ("unroll", _roll("state", "C"), f"{K_ROLL} grad", "new loss"),
    "SR-D": ("unroll", _roll("state", "D"), f"{K_ROLL} grad", "new loss"),
    "SR-E": ("unroll", _roll("state", "E"), f"{K_ROLL} grad", "new loss, M6 cell 3 base"),
    # UO: unsupervised student optimizer (J, delta)
    "UO-A": ("greedy", "variant=greedy", "1 fwd / iter", "M5 cell 3 (greedy J ratio)"),
    "UO-B": ("greedy", "variant=greedy greedy.obs_input=true", "1 fwd / iter", "M5 cell 3 + obs"),
    "UO-C": ("delta", _DELTA_FREE, "1 grad / iter", "unsupervised delta (M5), no history"),
    "UO-D": ("delta", f"{_DELTA_FREE} delta.obs_input=true", "1 grad / iter", "unsupervised delta + obs"),
    "UO-E": ("delta", f"{_DELTA_FREE} {_HIST_DF}", "1 grad / iter (+ Wolfe 1st step)", "M6 cell 2"),
    # UR: unsupervised rollout meta (J(x^K))
    "UR-A": ("unroll", _roll("final", "A"), "0 model calls", "M5 cell 7"),
    "UR-B": ("unroll", _roll("final", "B"), "0 model calls", "M5 cell 7 + obs"),
    "UR-C": ("unroll", _roll("final", "C"), f"{K_ROLL} grad", "M5 cell 5 (Meta-A)"),
    "UR-D": ("unroll", _roll("final", "D"), f"{K_ROLL} grad", "M5 cell 5 + obs"),
    "UR-E": ("unroll", _roll("final", "E"), f"{K_ROLL} grad", "M6 cell 3 input (loss final, not sum)"),
}
# ---- GRID v2 (pilot 2026-12-02), active when M9_OBS ends with "_fg" (imperfect-model first guess data) ------------
# ONE architecture for every cell: the free-update network (FreeUpdateNet, 2 x 64 SiLU MLP, Delta = 0.1 std U,
# |U| <= 5, zero-initialised head); rows differ only by loss / training data / inference loop:
#   SO  supervised student: teacher pairs, relative MSE to the teacher update; C/D: + g_std input (student_free)
#   SR  supervised rollout: |x0^K - x0_true|^2 / std^2 (unchanged)
#   UO  unsupervised student, HYBRID loss (M5 / M6 unsupervised delta): J decrease through the previous move (chain
#       rule) + 0.1 x alignment to the teacher step (training only) + reg; C/D: + g_std input. (Raw J one step ahead
#       tried first, 2026-12-02: archived in tmp/archive/m9_uo_rawJ.)
#   UR  unsupervised rollout: RAW J(x^K) (no J(x^0) normalisation)
GRID_V2 = os.environ.get("M9_OBS", "_o40").endswith("_fg")
if GRID_V2:
    _SF = "variant=student_free"
    # UO = hybrid unsupervised-delta loss (pilot 2026-12-02) with the M5 / M6 UO budget: 10 epochs, episodes of
    # 20 iterations on 100 cases, best epoch = q90 of J(x^10) over 200 val cases
    _GR = ("variant=greedy greedy.loss=hybrid greedy.n_epochs=10 greedy.episode_iters=20 greedy.batch=100 "
           "greedy.n_val=200 greedy.select_k=10 greedy.select_stat=q90")
    # 2026-12-04 (pilot: "one structure" = the ML MODULE, not the algorithm). Every cell uses the same backbone
    # (2 x 64 SiLU MLP + emb(k), as FreeUpdateNet); the algorithms of M6 / grid v1 come back where a gradient exists:
    #   SO-C/D/E  delta_exact (gradient-relative step, l0 = median teacher step, backtrack; E: own L-BFGS memory
    #             flattened into the MLP input, base = L-BFGS two-loop direction, first step = one Wolfe step)
    #   UO-C/D/E  unsupervised delta of M6 cell 2 / grid v1 (hybrid loss, gradient-relative step, l0, K = 20 inner
    #             chain (not used with memory, as M6 cell 2), backtrack; E = M6 cell 2 with the shared backbone)
    #   SR-*      state loss |x0^K - x0_true|^2 / std^2 (unchanged, grid v2 records);  UR-* = SR with loss J
    #   SO-A/B, UO-A/B (no gradient: the gradient-relative law does not apply) unchanged.
    # Superseded grid-v2 records of these cells: tmp/archive/m9_v2_free/.
    _DE64 = _DELTA_EXACT.replace("delta_exact.hidden=32", "delta_exact.hidden=64 delta_exact.n_layers=2")
    _DF64 = _DELTA_FREE.replace("net.hidden=32", "net.hidden=64 net.n_layers=2")
    CELLS.update({
        "SO-C": ("delta_exact", _DE64, "1 grad / iter", "v3: delta_exact, shared MLP"),
        "SO-D": ("delta_exact", f"{_DE64} delta_exact.obs_input=true delta_exact.obs_feat=y", "1 grad / iter",
                 "v3: delta_exact + obs, shared MLP"),
        "SO-E": ("delta_exact", f"{_DE64} {_HIST_DE} delta_exact.hist_arch=mlp", "1 grad / iter (+ Wolfe 1st step)",
                 "v3: M6 cell 1 law (offline, horizon 1), shared MLP"),
        "UO-A": ("greedy", _GR, "1 fwd / iter", "v2: hybrid UO"),
        "UO-B": ("greedy", f"{_GR} greedy.obs_input=true", "1 fwd / iter", "v2: hybrid UO + obs"),
        "UO-C": ("delta", _DF64, "1 grad / iter", "v3: unsupervised delta (M6 cell 2 law, no memory), shared MLP"),
        "UO-D": ("delta", f"{_DF64} delta.obs_input=true", "1 grad / iter", "v3: unsupervised delta + obs, shared MLP"),
        "UO-E": ("delta", f"{_DF64} {_HIST_DF} delta.hist_arch=mlp", "1 grad / iter (+ Wolfe 1st step)",
                 "v3: M6 cell 2, shared MLP"),
        # SR: state loss only (pilot 2026-12-04: back to the older SR; the state + obs-misfit variant, loss state_obs,
        # is kept in meta_a.py, its records in tmp/archive/m9_v3_srobs/)
        # UO-C(a) (pilot 2026-12-03): UO-C + the learner's OWN previous update x^k - x^{k-1} as input (detached data,
        # like the gradient; no (s, y) memory, no L-BFGS base, not column E). Selected explicitly (stage cells / train_eval
        # with 4th argument UO-Ca); "Ca" is not a column letter, so it is in neither ACTIVE_CELLS nor DEFERRED_CELLS.
        "UO-Ca": ("greedy", f"{_GR} greedy.use_grad=true greedy.prev_input=true", "1 grad / iter",
                  "v2: hybrid UO + grad + previous update"),
        # UO-C(y) (pilot 2026-12-04): as UO-C(a), but the extra input is the gradient difference y = g^k - g^{k-1}
        # (instead of the previous move); same base, loss, budget and seed. Selected explicitly (4th argument UO-Cy).
        "UO-Cy": ("greedy", f"{_GR} greedy.use_grad=true greedy.prev_input=true greedy.prev_kind=grad_diff",
                  "1 grad / iter", "v2: hybrid UO + grad + gradient difference"),
        **{f"UR-{c}": ("unroll", _roll("raw", c), "0 model calls" if c in "AB" else f"{K_ROLL} grad", "v2: raw J(x^K)")
           for c in "ABCD"},
    })

# ---- GRID v4 (pilot 2026-12-07; memory/branches/m9-meta-4dv/blueprint_v4.md) -----------------------------------
# Table 1 = ROLLOUT only (unroll, K = 20, shared 2 x 64 SiLU MLP), rows = input, column groups = training strategy:
#   SR  min |x0^K - x0_true|^2 / std^2 (existing records)
#   SI  NEW: sum_k |Delta_k - Delta_T^k|^2 / |Delta_T^k|^2 (free-running rollout vs the teacher's updates)
#   UR  min raw J(x^K) (existing records)
# Input suffix (pilot 2026-12-07): -x (x) | -xk (x, k) | -xkg (x, k, grad J) | -xkgo (x, k, grad J, obs) | -xko (x, k,
# obs) | -xkgm (+ 10 own L-BFGS (s, y) pairs). (UO-C(a) / UO-C(y) removed from v4, pilot 2026-12-07.)
# Delta modules: SO -> Delta-S (supervised), UO -> Delta-H (hybrid). Keys of cells that already have records /
# checkpoints stay unchanged (file names); V4_LABEL = display name of the v4 tables. New v4 cells use the new names.
# Table 2 = architecture, best variant of each on validation (forecast RMSE, cost).
V4_INPUTS = {"x": "(x)", "xk": "(x, k)", "xkg": "(x, k, ∇J)", "xkgo": "(x, k, ∇J, yᵒᵇˢ)"}
V4_STRATEGIES = {"SR": "reconstruction error ‖x̂₀ᴷ − x₀ᵗʳᵘᵉ‖²", "SI": "teacher imitation Σₖ ‖Δₖ − Δₖ_T‖² / ‖Δₖ_T‖²",
                 "UR": "minimise J(xᴷ)"}
_OLD_SUFFIX = {"A": "xk", "B": "xko", "C": "xkg", "D": "xkgo", "E": "xkgm"}
_OLD_ROW = {"SR": "SR", "UR": "UR", "SO": "Delta-S", "UO": "Delta-H"}
V4_NEW_CELLS = ["SR-x", "UR-x", "SI-x", "SI-xk", "SI-xkg", "SI-xkgo", "DH-xkgo"]
V4_LABEL = {f"{r}-{c}": f"{_OLD_ROW[r]}-{x}" for r in _OLD_ROW for c, x in _OLD_SUFFIX.items()}
V4_LABEL.update({"SLG-L": "LG-S-local", **{c: c for c in V4_NEW_CELLS}, "DH-xkgo": "Delta-H-xkgo"})
_NEW_TO_OLD = {x: c for c, x in _OLD_SUFFIX.items()}
# Table 1: (strategy, input suffix) -> internal cell key
V4_T1 = {(r, x): (f"{r}-{x}" if r == "SI" or x == "x" else f"{r}-{_NEW_TO_OLD[x]}")
         for r in V4_STRATEGIES for x in V4_INPUTS}
# pilot 2026-12-07: Delta-S and Delta-H tested at -xkgo only
V4_ARCH = {"rollout": list(V4_T1.values()),
           "delta supervised (Delta-S)": ["SO-D"],
           "delta hybrid (Delta-H)": ["DH-xkgo"],          # pilot 2026-12-07: T = 10, perf loss only (not UO-D)
           # pilot 2026-12-07: only the learned 3 x 3 interval tangent-linear operators A_theta(x_ti) (SLG-L)
           "local gradient estimation (LG-S)": ["SLG-L"]}
# candidates with existing checkpoints (same structure, reused; pilot): frozen inference on sel + train only
V4_REUSE = [c for c in V4_T1.values() if c not in V4_NEW_CELLS] + ["SO-D"]
V4_SLOW_FIRST = ["DH-xkgo", "SLG-L", "SI-xkgo", "SI-xkg"]     # campaign order (pilot: slowest first), then the rest
if GRID_V2:
    _NOK = " unroll.use_k=false"
    CELLS.update({
        "SR-x": ("unroll", _roll("state", "A") + _NOK, "0 model calls", "v4: SR, input (x)"),
        "UR-x": ("unroll", _roll("raw", "A") + _NOK, "0 model calls", "v4: UR, input (x)"),
        "SI-x": ("unroll", _roll("teacher_iter", "A") + _NOK, "0 model calls", "v4: SI (teacher updates), input (x)"),
        "SI-xk": ("unroll", _roll("teacher_iter", "A"), "0 model calls", "v4: SI, input (x, k)"),
        "SI-xkg": ("unroll", _roll("teacher_iter", "C"), f"{K_ROLL} grad", "v4: SI, input (x, k, grad J)"),
        "SI-xkgo": ("unroll", _roll("teacher_iter", "D"), f"{K_ROLL} grad", "v4: SI, input (x, k, grad J, obs)"),
        # Delta-H v4 (pilot 2026-12-07): UO-D with inner chain T = 10 and the PERF loss only (no align, no reg): the
        # gradient of the later iterate g^{k+1} goes through the stored graph of the move Delta^k(theta) (delta chain
        # rule) so that the move made at step k lowers J. Teacher only in the l_perf denominator and the l0 init.
        "DH-xkgo": ("delta", _DF64.replace("delta.w_align=0.1", "delta.w_align=0")
                    + " delta.obs_input=true delta.K=10 delta.lambda_reg=0", "1 grad / iter",
                    "v4: Delta-H, T = 10, perf loss only"),
    })

# cells of the active columns (first table, 16 cells); column E cells stay defined for the further step
ACTIVE_CELLS = [c for c in CELLS if c.split("-")[1] in COLUMNS]   # v4 cells: no single-letter column, explicit only
DEFERRED_CELLS = [c for c in CELLS if c.split("-")[1] in DEFERRED_COLUMNS]

# ---- LG table: gradient source x step rule ---------------------------------------------------------------------
# LG = 2 x 2 (pilot 2026-11-30): supervision {SLG supervised, ULG unsupervised} x target {G global gradient,
# L local adjoint = one-interval tangent-linear action A_i^T lambda + exact adjoint recursion}. DEFERRED: run after the
# main table is finished (pilot). SLG-L will be rewritten matrix-free (V_theta(x_ti, lambda) ~ A_i^T lambda, local)
# before its runs; ULG-G / ULG-L are not implemented yet.
LG_ROWS = {
    "EX": "exact adjoint ∇J (classical 4D-Var, reference)",
    "SLG-G": "supervised, global: ĝ = G_θ(x, k) regresses the exact ∇J (M4 learner)",
    "SLG-L": "supervised, local: A_θ(x_tᵢ) matches the emulator one-interval Jacobian; adjoint recursion (cell 8a)",
    "ULG-G": "unsupervised, global: ĝ trained so its step lowers J, min J(x − step(ĝ)) / J(x)  [to implement]",
    "ULG-L": "unsupervised (self-sup.), local: A_θ fitted to forward perturbations Mᵢ(x + δ) − Mᵢ(x)  [to implement]",
}
# implemented learner -> (variant, Hydra overrides); trained once (method lbfgs_wolfe), frozen with every step rule
LG_LEARNERS = {
    "SLG-G": ("supervised", "variant=supervised supervised.driver=learned_grad diag_true_grad=true"),
    "SLG-L": ("learned_grad", "variant=learned_grad learned_grad.arch=adjoint learned_grad.data=sampled "
              "learned_grad.loss=jacobian learned_grad.traj_stride=0 learned_grad.n_val_ic=200 diag_true_grad=true"),
}
LG_STEPS = {"gd": "GD", "adagrad": "Adagrad", "lbfgs_wolfe": "L-BFGS (Wolfe)"}
LR_MODEL = {"l1": "f1", "e1b": "e1", "e2b": "e2"}   # models without their own M8 lr sweep (as src/scripts/m8_lists.py)


def step_lr(sel: dict, model: str, con: str, pat: str, method: str) -> float:
    """Learning rate of a step rule: M8 per-model selection (tmp/results/m8/selected_lr.json); L-BFGS: 1."""
    return 1.0 if method == "lbfgs_wolfe" else float(sel[f"{LR_MODEL.get(model, model)}/{con}/{pat}/{method}"])


# family's GOOD emulator = Jacobian supervision of LG-B (no adjoint of an F model is used)
SURROGATE = {"f1": "e1_d10w8d1", "e1": "e1_d10w8d1", "e1b": "e1_d10w8d1",
             "f2": "e2_d10w8d1", "e2": "e2_d10w8d1", "e2b": "e2_d10w8d1"}


def lg_overrides(learner: str, model: str, seed: int) -> str:
    variant, ov = LG_LEARNERS[learner]
    ov = f"{ov} {SEED_KEY[variant]}={seed}"
    if variant == "learned_grad":
        ov += f" learned_grad.surrogate_emulator={SURROGATE[model]}"
    return ov


def cell_overrides(cell: str, model: str, seed: int, pairs_cache: str) -> str:
    """Hydra overrides of one cell for one estimation model and training seed."""
    variant, ov, _, _ = CELLS[cell]
    ov = f"{ov} {SEED_KEY[variant]}={seed}"
    if variant in ("delta_exact", "delta", "student_free"):          # teacher pairs shared across cells and seeds
        ov += f" {variant}.pairs_cache={pairs_cache}"
    if variant == "unroll" and "teacher_iter" in ov:                # M9 SI: teacher updates from the same cache
        ov += f" unroll.pairs_cache={pairs_cache}"
    return ov
