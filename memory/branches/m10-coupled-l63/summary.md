# Summary — branch m10-coupled-l63 (state 2026-12-09)

Goal: physical consistency of the IC correction by classical 4D-Var (GD, L-BFGS; strong / weak) and by the meta
learners on a coupled slow-fast L63 (6 variables). Base: m9-meta-4dv 7c4ad0f. Detail: progress.md (log),
decisions.md (design choices + deviations from M9).

## Toy model and DA set-up
- Coupled L63: fast (x, y, z) + slow (X, Y, Z), tau 0.1, S 1, c = c_z 0.15, RK4 dt 0.01. Lyapunov (L1)
  0.87, 0.095, 0.014, -0.02, -1.47, -14.5 /TU. CLV5 purely slow, CLV6 purely fast (fast-stable).
- Models: truths L1 (OSE), F1 / F2 (OSSE); emulators E1, E1b (of F1), E2, E2b (of F2); registry
  src/configs/cl63_models.yaml.
- 4D-Var: window 160 steps, obs every 40 (5 times), H = I on all 6 variables, R = 4I, static B (climatological, from
  train innovations) x 4, Q = qI tuned by chi2.
- First guess: 50-step forecast of the TRUTH model from x_true(t0 - 55) perturbed on the slow part only
  (N(0, 2)), valid at t0 - 5 (5-step time lag).
- Pilot questions open (2026-12-09), not yet decided: first guess should not start from the truth (M9 v4 used an
  imperfect-model forecast); observations possibly partial (e.g. x only). Changing either = regenerate data and
  rerun B, q, teacher, learners, report.

## Stages done (all on HPC, CPU only, under the watchdog)
1. Classical M10 grid (campaigns v1-v4): 13 problems x GD / L-BFGS / SR / UR, 200 test cases; table groups
   1-3 (IC / forecast / cost), 4 (coupled consistency C1-C4, CLV split a5 / a6), 5 (truth-referenced physics).
   Tables: tmp/results/m10/m10_tables.md.
2. M9 grid v4 on coupled L63: 13 settings (OSSE perfect / good emu / bad emu; OSE spec good F1 / bad F2, approx
   good E1+E2 / bad E1b+E2b; strong + weak except OSSE perfect) = 22 problems. Table 1: rollout 4 inputs
   (x / xk / xkg / xkgo) x SR / SI / UR; Table 2: best rollout (sel split), Delta-S-xkgo, Delta-H-xkgo, LG-S-local,
   L-BFGS teacher. Physical columns: dE fast, cos fast, dFTLE (replace D_est). Done 2026-12-09, 352 cells, no
   traceback. Tables: tmp/results/m10v4/m10v4_tables_{test,train}.md; per case tmp/results/m10v4/cases/.

## Physical columns (v4), all vs the truth with the TRUE equations, at t0
- dE fast = |V(x_a) - V(x_t)| / std_cases V(x_t), V = x^2 + y^2 + (z - sigma - rho)^2 (energy shell).
- cos fast = cos(f(x_a), f(x_t)) on (x, y, z) (flow direction).
- dFTLE = |FTLE10(x_a) - FTLE10(x_t)| / std_cases (leading 10-step FTLE, full 6-D; local error growth).

## Code map
- src/dameta/coupled/: cl63.py (model), emulator.py, da.py (CostD nx = 6, TRUTH_DIRS, truth_params), rollout.py
  (SR / SI / UR, inputs x / xk / xkg / xkgo), phys.py (clouds, BLV / FLV / CLV, energy, FTLE, relaxation).
- Shared M9 modules made nx-generic (default 3, L63 bit-identical: 180 tensors): meta_b_direct, meta_b_free,
  learned_gradient, meta_a, da_utils_obs.
- Drivers: src/cl63_gen_data.py, cl63_emulators.py, cl63_select.py, cl63_run.py, cl63_report.py (classical grid),
  cl63_v4.py + cl63_v4_report.py (grid v4). Lists: tmp/scripts/m10_lists.py (classical; moved from src/scripts 2026-12-11), m10v4_lists.py (v4).
  Test: src/tests/test_cl63.py.
- Campaign (tmp/, not versioned): watchdog tmp/scripts/campaign/m10_campaign.py; m10_campaign_v4.sh (classical
  report), m10v4_qtune.sh, m10v4_campaign.sh; tmp/scripts/m10v4_data.sh, m10v4_regress.{py,sh}, m10v4_smoke.sh.
  Superseded / one-off scripts removed 2026-12-09 (src/scripts/m10_job.sh = copy of sb_parallel.sh; old campaign
  v1-v3 wrappers; one-off check scripts). 22 old M4-M6 Slurm scripts moved to tmp/scripts/legacy/ (pilot);
  src/scripts keeps m8_lists.py, m9_lists.py (imported by select_q.py / report_m9.py), sb_parallel.sh, m10 lists.

## Rules in force
- Git is the pilot's; max 12 Slurm jobs in total incl. the watchdog (--max-jobs <= 11); no findings written.
