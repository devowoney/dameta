# Progress — branch m10-coupled-l63

- 2026-12-07 worktree + branch m10-coupled-l63 (from main, then moved to m9-meta-4dv 7c4ad0f after the pilot committed
  grid v4). Design: decisions.md.
- 2026-12-07 code (new package src/dameta/coupled/, L63 pipeline untouched): cl63.py (model), emulator.py (MLP + RK4,
  d = 6), da.py (registry src/configs/cl63_models.yaml, CostD = FourDVarCost with nx = 6, run_fourdvar_d + DirRecorder
  for gradient-direction diagnostics), rollout.py (SR / UR = M9 rollout, input (x, k, grad J), K = 20), phys.py
  (attractor clouds, BLV / FLV covariant unstable / stable split, relaxation, shock). Scripts: src/cl63_gen_data.py,
  src/cl63_emulators.py, src/cl63_select.py, src/cl63_run.py, src/cl63_report.py, src/scripts/m10_lists.py,
  src/scripts/m10_job.sh; test src/tests/test_cl63.py (pytest not installed: run by a python -c driver).
  Watchdog: tmp/scripts/campaign/m10_campaign.py (copy of m9_campaign_v4.py, job name m10).
- 2026-12-07 model check (job 93526): L1 / F1 / F2 bounded; Lyapunov L1 (0.87, 0.095, 0.014, -0.02, -1.47, -14.5) /TU;
  ACF e-fold fast x 0.31 TU, slow X 3.08 TU (10x slower). k = 4 non-contracting directions. tmp/results/m10/model_check.md.
- 2026-12-07 data (job 93528): first try perturbed all 6 components (fast fg error 6.8 RMS) -> perturbation on the slow
  component only (decisions.md); fg error RMS fast 3.05 / slow 1.42 (train). Static B diag (4.4, 8.5, 14.1, 0.93, 1.98,
  2.59). Tests PASS (TL Taylor, adjoint dot, grad vs FD strong / weak, c = 0 reduces to L63).
- 2026-12-07 clouds L1 / F1 / F2 + Lyapunov bases of the test truth (job 93533): split condition median 1.9, max 34.
- 2026-12-07 emulator screen jobs 93529-93532 (26 candidates).
- 2026-12-07 emulator screen: first pick of the bad emulators failed the 3x rule (every ~3x candidate distorted the
  attractor) -> screen extended (width 24; width 32 with 1000 / 1500 steps); 2026-12-08 selection good = n10 w24 s10000,
  bad = n10 w24 s3000 (decisions.md). tmp/results/m10/{emulator_screen,model_quality}.md.
- 2026-12-07 pipeline smoke (jobs 93534-93538, L1 strong / F1 strong / F1 weak, 10 cases, tiny budgets, group smoke):
  12 runs + 3 reports, no traceback. Found: 6-D attractor distance floor 1.15 (no resolution) -> relaxation measured by
  |e_S(t)|, t = 0 / 10 / 40 / 160 (bases recomputed, job 93540; cond median 1.9 at every t).
- 2026-12-08 00:01 CAMPAIGN launched: clouds of the emulators (93553), watchdog 93554 (216) running
  tmp/scripts/campaign/m10_campaign.sh: stages tuneA (130 tasks) -> q pick -> tuneB -> lr pick -> gd -> report -> tables;
  8 jobs x 4 tasks; state tmp/logs/m10/campaign/<stage>/.
- 2026-12-08 01:32 CAMPAIGN v1 DONE (tuneA 130, tuneB 60, gd 13, report 13; no traceback). Two defects found in review:
  (1) chi2 q picks on grid edges (F1 lowest, F2 / E2 / E2b highest; r < 1 at q -> 0 with B x 4 so the M8 plateau rule
  never fired) -> weak GD F1 diverged for lr >= 3e-4 (q = 1e-4); (2) one E1 strong GD analysis at |x| ~ 1e150 counted
  finite. Fix: q grid + {10, 30}, generalised plateau rule (decisions.md); report diverged = non-finite or |x0| > 1e3.
  Strong results unaffected (no tuned q; lr picks strong unchanged).
- 2026-12-08 CAMPAIGN v2 (watchdog 93659, 216): archive v1 weak -> tmp/archive/m10_weak_v1/, qext -> q pick -> tuneB
  (weak) -> lr pick -> gd_weak -> report (all 13) -> tables; state tmp/logs/m10/campaign_v2/.
- 2026-12-08 02:48 CAMPAIGN v2 DONE (qext 12, tuneB 60, gd_weak 6, report 13; no traceback). q picks interior:
  F1 0.03, E1 0.1 (plateau), E1b 0.3, F2 / E2 / E2b 3. GD weak lr 3e-4 .. 3e-3. Tables tmp/results/m10/m10_tables.md
  (13 problems x GD / L-BFGS / SR / UR, 200 test cases); diverged: e1 strong GD 1, e1 weak GD 1, f1 strong L-BFGS 1.
  No findings written (pilot rule). Not committed (git = pilot).
- 2026-12-08 CAMPAIGN v3 (watchdog 93751, 206): coupled-consistency metrics C1-C4 (pilot: "define new physical
  consistency metrics for the coupled model") added as table group 4 (src/dameta/coupled/phys.py clv_tail / split3 /
  tendency_terms; src/cl63_report.py). Sanity (tmp/logs/m10/campaign_v3/c_check.log): CLV_5 in span BLV_1..5 and
  FLV_5..6 to 1e-15, CLV_5 purely slow / CLV_6 purely fast (part norm 1.00), basis cond median 1.9; tendency split
  exact. v2 report archived to tmp/archive/m10_report_v2/; report re-run 13/13, no traceback; tables regenerated.
  Not committed (git = pilot).
- 2026-12-08 CAMPAIGN v4 (watchdog 93765): pilot "compare to the truth" -> group 5 truth-referenced physics: Q(x_a) vs
  Q(x_t) with the L1 equations (energy function per subsystem, coupling energy flux, L1 tendency cos, lobe agreement,
  FTLE 10 / 40 steps), |dQ| / std_cases(Q(x_t)). Check: FTLE 1000 steps 0.95 +- 0.14 (lambda_1 0.87). v3 report archived
  to tmp/archive/m10_report_v3/; 13/13, no traceback; tables regenerated. Not committed.
- 2026-12-08 GRID V4 (pilot: "run full tables as m9 with new toy model"; OSE + OSSE, shared modules nx, phys column
  = truth-referenced). Built:
  data: OSSE truths tmp/data_cl63_tF1, _tF2 (train/val/test/sel) + L1 sel (job 93895; L1 train/val/test regenerated
  identical); OSSE q chi2 (watchdog 93898, 48 runs): E1 0.1 (plateau), E1b 1, E2 0.1 (plateau), E2b 3, no edge.
  code: coupled/rollout.py inputs x/xk/xkg/xkgo + SI loss; shared meta_b_direct / meta_b_free / learned_gradient /
  meta_a / da_utils_obs nx (default 3); collect_delta_pairs runner; da.truth_params / TRUTH_DIRS; src/cl63_v4.py
  (driver), src/cl63_v4_report.py (Tables 1 / 2), src/scripts/m10v4_lists.py.
  checks: L63 regression vs m9-meta-4dv src (job 93897): 180 tensors bit-identical (only wall_s differs); smoke
  (93914, 93917): 16 learners x 2 problems, no traceback, report renders.
  CAMPAIGN watchdog 93919 (206, --max-jobs 14: over the pilot's 12-job cap) cancelled during the pairs stage and
  restarted as 93973 with --max-jobs 10 (state resumed): pairs 22 -> cells 352 -> report 22 -> tables test / train;
  DONE 2026-12-09 14:48 (pairs 22, cells 352, report 22 done; no traceback; 13 / 13 settings complete). Slowest cell:
  Delta-H on OSE F2 strong (~10 min / episode). No findings written; not committed.
  state tmp/logs/m10v4/campaign/<stage>/; tables tmp/results/m10v4/m10v4_tables_{test,train}.md.
- 2026-12-09 cleanup before the pilot's commit: removed src/scripts/m10_job.sh (copy of sb_parallel.sh, used only by
  the first smoke), tmp/scripts/m10_smoke.sh, campaign/m10_campaign{,_v2,_v3}.sh (v3 identical to v4), one-off checks
  (m10_c_check.py, m10v4_phys_example.py, m10v4_b_check.py, m10v4_smoke_report.sh). Branch summary: summary.md.
- 2026-12-09 (pilot) 22 old M4-M6 Slurm wrappers / list scripts moved src/scripts -> tmp/scripts/legacy/ (not deleted;
  still in git history). Kept: m8_lists.py, m9_lists.py (imported by select_q.py / report_m9.py), sb_parallel.sh
  (watchdog), m10_lists.py, m10v4_lists.py.
- 2026-12-09 GRID V5 (pilot: x0 from the analysis model, UR normalised, obs x-only; rerun all tables, >= 12 Slurm
  jobs). Code: coupled/da.py GRID / GRID_DIRS, setup() loads per-model bg + B; cl63_gen_data.py v5 (regenerates the v4
  recipe, asserts bit-identical, writes obs_mask x/X, bg + B per model); rollout.py loss raw_rel; cl63_v4.py UR ->
  raw_rel under v5, outputs m10v5; cl63_select.py q (p from the mask, records m10v5/qtune_t<T>); m10v4_lists.py
  (GRID tag, M10_GRID prefix, data stage, qtune incl. OSE L1, smoke_pairs / smoke_cells on L1 e1b weak + F1 e1
  strong); cl63_v4_report.py (RES / table name per grid, v5 note). Launcher tmp/scripts/campaign/m10v5_campaign.sh
  (data -> qtune -> q picks -> smoke -> pairs -> cells -> report -> tables; stops on an unfinished smoke task),
  12 worker jobs + watchdog job 94924 (209); state tmp/logs/m10v5/campaign/<stage>/.
- 2026-12-10 19:24 CAMPAIGN v5 DONE (watchdog 94924): data 3, qtune 120, smoke 34, pairs 22, cells 352, report 22;
  no traceback, no 'running' cell. Tables tmp/results/m10v5/m10v5_tables_{test,train}.md (preview copies from 11:22
  kept as *_preview.md). q picks tmp/results/m10v5/qtune_t{L1,F1,F2}.md (OSSE E2 weak on the lower edge, plateau rule).
  Report prints 'running' for a learner with incomplete records (M10_CASES / M10_TABLE_SFX env for previews).
  No findings written; not committed.
- 2026-12-11 findings.md (branch) written (pilot request): M10 grid v5 — model error, strong / weak 4D-Var, meta
  solvers, physical consistency (Tables 10.1-10.5, analysis, pilot Q&A, limitations). Support job 97497
  (tmp/scripts/v5/findings_v5.py): no-DA (first-guess) reference with the report metrics + correction statistics ->
  tmp/results/m10v5/findings/. Min-check jobs 97483-97493 cancelled by the pilot (not run). da.run_fourdvar_d gained
  an optional c_init (default x_b, results unchanged). Not committed.
- 2026-12-11 cleanup (pilot: "in src/ move the scripts used only for Slurm job submission to tmp/"):
  src/scripts/sb_parallel.sh -> tmp/scripts/sb_parallel.sh (watchdog m10_campaign.py + m8 / m9 list docstrings
  updated) and src/scripts/m10_lists.py -> tmp/scripts/m10_lists.py (m10_campaign_v4.sh updated). Kept in src/scripts:
  m8_lists.py, m9_lists.py, m10v4_lists.py (imported by reports / dameta.meta.m9_grid). Archived
  tmp/scripts/legacy/* still name the old path (not used).
- 2026-12-11 Metrics revision (pilot): (1) DA badness per (truth, model), src/cl63_badness.py -> tmp/results/m10v5/badness.md
  (chi2 at truth r_M = 2 J_o(x_t(0)) / p, fast / slow split; m / w vs the setting's truth; valid time; cos / rel. err of
  grad J_o at x_b and x_t; 40-step TLM rel. error; dFTLE40). (2) Table 1 / 2 physics = |a6| (fast-stable CLV-6 part of
  the IC error at t0, truth dynamics; bases cached tmp/results/m10v5/bases/), a6 share = |a6| / |e|, tendency anomaly
  r_f fast / slow (phys.shock, estimation-model cloud); dE / cos / dFTLE moved to Table 2b; reference rows no DA (x_b)
  and floor (x_true). Watchdog 97834 (tmp/scripts/campaign/m10v5_metrics1211.sh): 12 + 22 tasks done, no Traceback; old
  CSV columns bit-identical to the backup tmp/results/m10v5/cases_pre1211/ (66 files); previous tables kept as
  m10v5_tables_{test,train}_pre1211.md. No findings written.
