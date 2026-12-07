# Progress — branch m9-meta-4dv

- 2026-11-30: worktree created (branch m9-meta-4dv from main 0a32aa5). Existing meta code mapped to the pilot's 2x2
  rows (+ learned-∇J row), input as column; decisions.md. No code or jobs yet.
- 2026-11-30: Framework built (pilot: "build the framework, give me an expecting table, not run the smoke").
  New: src/dameta/meta/m9_grid.py (cell registry), src/dameta/meta/meta_student_free.py, src/configs/m9.yaml,
  src/m9_pairs.py, src/scripts/m9_lists.py, src/report_m9.py. Modified: meta_a.py (loss state / state_sum),
  learned_gradient.py (learned_ghat: full-gradient learners), meta_b_sup.py (full_grad), run_meta_b.py
  (student_free variant, truth to the rollout fit, supervised.driver=learned_grad). Data / emulators copied from the
  m8 worktree into tmp/. Checks (login node, no run): py_compile OK; Hydra compose + dataclass build OK for all 22
  cells; lists headline = 2 pairs + 4 ref + 132 cell lines (22 cells × 3 seeds × F1/E1). Expected table:
  expected_table.md (tmp/results/m9/m9_table_headline.md). NOT run: smoke, unit tests, any training.
- 2026-11-30: LG split into its own table (m9_grid LG_ROWS / LG_LEARNERS / LG_STEPS; m9_lists stage `lg`; ref stage now
  exact-adjoint GD / Adagrad / L-BFGS; report_m9 prints both tables). Headline lists: 2 pairs + 12 ref + 120 cells +
  12 lg lines. Compose check OK (20 cells + 6 LG learner × step). expected_table.md refreshed. Still nothing run.
- 2026-11-30: Two-truth bottom-up design (decisions.md). run_meta_b ctrl_stats flag (m9: first_guess); m9_lists rewritten
  (scopes osse / ose, test only, stage transfer); report_m9 rewritten (per-scope main + LG tables, hierarchy tables).
  Lists: osse 10 pairs / 30 ref / 600 cells / 60 lg / 352 transfer lines; ose 12 / 36 / 720 / 72 / 264.
  expected_table_{osse,ose}.md (replace expected_table.md). Not launched (pilot: "before launch").
- 2026-11-30: LG made a deferred 2 × 2 (SLG / ULG × G / L) in m9_grid / report; lists split (transfer = main cells; lg,
  lg_transfer deferred). First-table lists: osse 10 pairs / 30 ref / 600 cells / 320 transfer lines (= 960 frozen
  runs, 3 seeds per line); ose 12 / 36 / 720 / 240 (720). Compose check 0 bad. expected_table_{osse,ose}.md final.
- 2026-11-30: Reduced first table: m9_grid ACTIVE_CELLS (A–D) / DEFERRED_CELLS (E); m9_lists stages cells (active),
  cells_e / transfer (selected cells) / lg / lg_transfer deferred; report A–D + deferred note; new
  src/scripts/m9_launch.sh (pairs 2 jobs + ref 3 jobs now, cells 12 jobs afterok pairs; round-robin nodes, 12 GB/run).
  Lists: osse 10 pairs / 30 ref / 480 cells; ose 12 / 36 / 576. Not launched.
- 2026-11-30: One seed per cell (CELL_SEEDS = (0,); stage cells_seeds for 1–2 on selected cells), ref = GD / Adagrad /
  Adam / L-BFGS (REF_METHODS), report reference rows ×4, launch script resized (2 / 2 / 8 jobs). Lists: osse 10 / 40 /
  160, ose 12 / 48 / 192. Not launched.
- 2026-12-01: Switched M9 to 5 obs: copied the M8 _o40 data (3 folders), m9_lists OBS / grp() (data folders, records,
  learners, teacher pairs, logs tagged _o40), m9.yaml data_dir tmp/data_o40, report reads <truth>_o40 and writes
  m9_table_<scope>_o40.md, launch job names tagged. Checks: 5-obs problem built for L1/f1 strong + weak and F2/e2b weak
  (5 cases: n_obs 5, weak d 15, chi2 sigma_q, finite J / grad); compose 0 bad; lists osse 10 / 40 / 160, ose 12 / 48 /
  192 (all paths _o40). expected_table_{osse,ose}_o40.md replace the 9-obs copies. Not launched.
- 2026-12-01 01:15: LAUNCHED 5-obs OSSE (pilot "yes, launch OSSE"): pairs 87240 (215), 87241 (213); ref 87242 (215),
  87243 (213); cells 87244-87251 (210, 211, 212, 214, 208, 215, 213, 215), afterany pairs. Job table
  tmp/logs/m9/jobs_osse_o40.tsv. m9_launch.sh rewritten (node chosen in the parent shell, job table, cells afterany);
  new src/scripts/m9_monitor.sh (pending > 20 min -> resubmit on the freest node + patch dependencies; stuck run logs
  > 120 min -> alert; systematic failure -> alert; OSSE done -> launch OSE on nodes >= 130 GB free). Monitor started
  01:19 in the background (log tmp/logs/m9/monitor.log), scopes osse then ose.
- 2026-12-01 02:18: monitor exited (code 5) on a FALSE "OSSE done": the SLURM controller became unreachable (squeue /
  sinfo "Unable to contact slurm controller"), empty squeue read as "no jobs". Actual OSSE state: pairs 87240/41, ref
  87242/43 and cells 87244/45/48/49/50/51 COMPLETED; 87246 (SO-C + UO-C lines) still running; 87247 FAILED (exit 123):
  all 10 UO-D runs crashed, KeyError 'obs' in DirectDelta.init_magnitude (unsupervised Δ + obs_input: teacher pairs
  not prepared before the magnitude init; existing bug, never run before). Fixed in run_meta_b.py (prepare_pairs when
  hist_m OR obs_input); fix checked on the cached F1_o40 E1 strong pairs (init OK, 20339 pairs, d_obs 35).
  Monitor hardened: one squeue snapshot per cycle, a failed squeue skips the cycle; next-scope launch retries sinfo
  2 h; summary counts each run log once; stage rerun. New src/scripts/m9_rerun.sh (waits for the controller, submits a
  failed-lines list as stage rerun into the job table). 02:20: background chain m9_rerun.sh osse
  src/scripts/lists/m9_rerun_osse_0.txt (10 UO-D lines) -> m9_monitor.sh osse ose; waiting for the controller.
- 2026-12-01 09:20: OSSE (5 obs) COMPLETE. Rerun 87272 (10 UO-D lines, fixed code) on 216 02:23-07:46 COMPLETED; 87246
  (SO-C + UO-C lines) COMPLETED 07:32 (5 h 52 min). The background chain (rerun -> monitor) was stopped when the
  session ended after 02:23, so OSE was NOT launched. Per-run check (all ref + cell runs and pairs): 10/10 teacher
  caches present, 200/200 ref + cell runs with a clean log and a test record (200 cases each, 0 diverged, 0 NaN).
  87247 stays FAILED in sacct (its UO-D lines; SO-D lines of that job are fine) — superseded by the rerun.
- 2026-12-01 09:18: LAUNCHED 5-obs OSE (pilot "launch OSE with the monitor, and fill the OSSE table"): pairs 87431 (215),
  87432 (213); ref 87433 (211), 87434 (210); cells 87435-87442 (212, 214, 216, 215, 213, 211, 210, 215), afterany
  pairs; cell lists now cell-major with UO-C / UO-D first (3 slow runs per job, first wave; OSSE had all of them in one
  job). Monitor (scope ose) in the background from 09:19, log tmp/logs/m9/monitor.log.
- 2026-12-01 09:30: OSSE table filled: tmp/results/m9/m9_table_osse_o40.md (python src/report_m9.py osse). Report
  fixes: cost cell "not reached [0.00]" when no case reaches 1.01 J* (was "·" = pending); divergence = non-finite
  final J, shown "(div k/N)", statistics over non-diverged cases. Strict scan (src: job tmp check_finite.py) of the
  200 OSSE records: only classical GD diverges — weak E1|F1-truth and weak E2|F2-truth 200/200 (eta -> 1e152, J inf;
  the two problems with chi2 q = 0.001 at the grid edge: J_q curvature 1/q = 1000, GD lr 0.003 from the 9-obs M8
  selection -> lr x curvature = 3 > 2), strong E1b|F1 3/200, strong E2|F2 1/200, strong / weak E2b|F2 1/200 each.
  The record flag `diverged` misses it (tests a finite control only; known M8 gap). Meta cells and L-BFGS: 0.
- 2026-12-01 ~10:30: Pilot asked for TRAINING performance per row (SO / SR / UO / UR). A train-split re-run (stage
  train_eval in m9_lists: frozen learners + L-BFGS on 200 train cases, jobs 87497-87500) was submitted then CANCELLED at
  the pilot's request ("don't rerun all, take examples from the trained learners"; no record written). New
  src/report_m9_train.py builds the tables from the stored training histories only (attrs train_info) ->
  tmp/results/m9/m9_train_osse_o40.md (160 learner lines; SO imitation error, SR state loss / normalised RMS IC error,
  UO episode J start -> end + val score, UR J ratio; + a note on which of the 3 pilot questions the histories can
  answer: 1 = UO / UR only, 2 = none, 3 = SR only). OSE kept running (pilot "keep ose runs behind"): ref done,
  pairs 87432 running, cells waiting; monitor alive.
- 2026-12-01: Case-by-case training check (pilot "run 10 train cases for SO-C, SO-D, UO-C, UO-D"): m9_lists
  train_eval takes M9_NTRAIN and a cell selection; job 87513 (208, 50 runs = 4 cells + L-BFGS teacher on the first
  10 train cases of the 10 OSSE problems) COMPLETED 7 min 44 s, 0 errors, 50 records <exp>_train.nc.
  report_m9_train.py section "Case by case on train cases" (acceleration: runs to 1.01 J*_teacher; minima: final J
  lower / within 1 % / higher, lower in another basin; model error: IC / trajectory / true-model J vs teacher) ->
  tmp/results/m9/m9_train_osse_o40.md.
- 2026-12-01: Pilot asked for two summary tables (every meta module: IC error, trajectory error, cost, teacher ref;
  training cases / inference). Job 87573 (208): the 12 remaining cells on the first 10 train cases of the 10 OSSE
  problems, COMPLETED 10 min, 0 errors -> 160/160 cell train records. New src/report_m9_summary.py ->
  tmp/results/m9/m9_summary_osse_o40.md (pooled over problems; cost = runs to 1.01 J*_teacher [reached]; diverged
  (non-finite J) and trajectory blow-ups (traj. error > 1e3, UO-A/B) excluded and counted).
- 2026-12-01: report_m9_summary.py: computational-cost columns (pilot): fwd / bwd (adjoint) runs per case to the method's
  own stopping point (grad_cum or n_grad_evals = 1 fwd + 1 bwd each, line search incl.; + n_fwd_evals for forward-only
  learners) and wall ms / case (record wall_s / cases; implementation-dependent: L-BFGS line search per case vs
  batched rollouts; greedy runner's timer includes a diagnostic gradient per iteration, flagged ‡).
- 2026-12-01: Cost accounting checked in the code (pilot: "confirm before E"). fwd / bwd = DYNAMICAL-model runs needed at
  inference (meta-module passes never counted; no meta backward at inference): run_direct (SO/UO-C/D) 1 fwd + 1 adjoint
  per iteration because grad J is the meta INPUT (same run gives J for the stopping rule), clean timer; run_greedy
  (SO/UO-A/B) 1 fwd per iteration for the STOPPING RULE only (0 with a fixed budget) + 1 diagnostic gradient / iteration
  inside the timer; run_meta_a (SR/UR) C/D 20 + 20, A/B 0 + 0 but 1 diagnostic gradient / step inside the timer (wall
  inflated, previously NOT flagged -> fixed: ‡ now also on SR/UR-A/B). Counts in the summary tables were correct.
- 2026-12-01: findings.md written (pilot request): M9 OSSE 5-obs scientific summary (methods, inference + training-case tables, cost accounting, SO / SR / UO / UR analysis, limitations, reproducibility). OSE not included (running).
- 2026-12-01 14:34: LAUNCHED column E for SO only (pilot "launch column E (teacher specific) only for SO"): SO-E =
  delta_exact + own L-BFGS memory (hist_m 10, base lbfgs, first_step teacher), seed 0, 10 OSSE problems (5 obs), test
  inference. m9_lists.py cells_e now takes a cell selection (`m9_lists.py cells_e osse 5 SO-E`). Jobs 87623-87627
  (208, 212, 213, 211, 214; 2 runs each), job table tmp/logs/m9/jobs_osse_o40_cells_e.tsv. All 10 runs training at
  14:36, no error. UO-E / UR-E not launched (pilot discussion: UR-E base = L-BFGS direction of the learner's OWN moves,
  no teacher needed; UO-E uses the teacher for the first step / align / magnitude init). SR-E on hold (first-guess
  shortcut).
- 2026-12-01: SO-E (87623-87627) COMPLETED, 10/10 test records. Job 87644 (213): SO-E on the first 10 train cases of
  the 10 OSSE problems, COMPLETED 26 s, 10 records. Pilot step-by-step check (Q1 train cost, Q2 inference cost, Q2-2
  gradient-free direction vs teacher, Q3 E1 vs E1b): new src/report_m9_steps.py (offline, stored histories) ->
  tmp/results/m9/m9_steps_osse_o40.md (teacher-equivalent cost, gap at 5/10/20/40 gradients, path geometry, direction
  cosines vs teacher / truth, F1-family per problem). E column added: report_m9.py per-problem tables show A-E (SR/UO/UR-E
  "not run"), report_m9_summary.py adds the SO-E row (both regenerated).
- 2026-12-01 ~16:30 CURRENT STATE (snapshot):
  * OSSE (5 obs): COMPLETE — pairs, ref (GD / Adagrad / Adam / L-BFGS), 16 cells A–D (seed 0), SO-E (seed 0); test
    (200 cases / problem) + first 10 train cases / problem for every cell and the teacher. Reports: m9_table_osse_o40.md
    (per problem, columns A–E; SR/UO/UR-E "not run"), m9_summary_osse_o40.md (pooled, + SO-E row),
    m9_train_osse_o40.md, m9_steps_osse_o40.md (Q1 / Q2 / Q2-2 / Q3 step-by-step check). findings.md §7 = check +
    conclusions discussed with the pilot.
  * OSE (5 obs): RUNNING — cells 87437 (216), 87438 (215), 87441 (210), 87442 (215) at ~5 h 50 min; 188 / 240 test
    records written (ref + pairs done). Monitor launched 09:19 (resubmitted 87440 -> 87512 at 10:29). OSE tables not
    filled yet (python src/report_m9.py ose; report_m9_summary.py ose).
  * Not run / deferred: UO-E, UR-E, SR-E (column E only for SO); LG table; hierarchy transfer; seeds 1–2.
  * Pending pilot choice (proposed checks): (1) untrained SO-E rule (epoch -1 = L-BFGS direction, median step, no
    line search) on the test split, ~10 min CPU — separates learning from line-search removal; (2) Q3 for E2 vs E2b
    (existing records) and OSE replication; (3) seeds 1–2 for SO-E and UR-C/D.
  * Git: nothing committed (git is user-only). New/changed this session: src/report_m9_steps.py (new),
    src/report_m9.py + src/report_m9_summary.py (E column), src/scripts/lists/m9_train_eval_e_osse_0.txt.
- 2026-12-01 19:12: OSE (5 obs) COMPLETE (87437/87438/87441/87442/87512 COMPLETED, 240/240 test records). Tables
  generated: tmp/results/m9/m9_table_ose_o40.md (per problem), m9_summary_ose_o40.md (pooled inference, 2400 cases/row).
  OSE training-case table and SO-E row empty (train_eval / column E not run for OSE).
- 2026-12-01: report_m9_summary.py takes an optional 2nd arg strong|weak (pool one constraint only; output
  m9_summary_<scope><OBS>_<con>.md). Generated m9_summary_osse_o40_weak.md (4 problems) and m9_summary_ose_o40_weak.md
  (6 problems; training-case table empty: OSE train_eval not run).
- 2026-12-01: strong-only pooled tables generated: m9_summary_osse_o40_strong.md (6 problems), m9_summary_ose_o40_strong.md (6 problems, train table empty).
- 2026-12-01: first-guess check (data_o40 / data_tF1_o40 / data_tF2_o40, train + test): x0_b == x_true(t0-5) exactly (max diff 0) in every case; background = truth model forecast of the true state (tau_b 50, time_shift 5). |x0_b - x_true(t0)| mean 5.1-6.3.
- 2026-12-02 PAUSED (user: will commit, then come back). Redesign agreed, NOT implemented yet:
  * first guess = imperfect-model forecast of the true past state (L1 truth <- F1, F1 truth <- E1, F2 truth <- E2;
    tau_b 50, time_shift 5), shared by every model; new data dirs tmp/data*_o40_fg; static B + Q (chi2) re-estimated;
    classical refs, teacher pairs, 16 cells, train-eval on 10 train cases all re-run (OSSE + OSE).
  * one architecture for all 16 cells: FreeUpdateNet 2x64 (SO-C/D -> student_free + grad input; UO-A..D -> greedy
    one-step RAW J, grad input for C/D, no teacher align); UR loss = raw J(x^K) (no J(x^0) normalisation); SR unchanged.
  * watchdog campaign script (stateful, restartable, retries failed/preempted lines, never exits on transient errors);
    nodes 206, 208-216 (205 drained, 207 avoided), >12 jobs OK at night.
  * stashed (not in src): tmp/stash_m9_fg/m9_fg_data.py (data builder), tmp/stash_m9_fg/estimate_b.patch (skip missing
    test_ood split). Restore: mv tmp/stash_m9_fg/m9_fg_data.py src/ && git apply tmp/stash_m9_fg/estimate_b.patch
  * src/scripts/lists/m9_*.txt (33 used lists) deleted on user request (regenerable with src/scripts/m9_lists.py).
- 2026-12-02 ~00:30 GRID v2 CAMPAIGN LAUNCHED (M9_OBS=_o40_fg, M9_NTRAIN=10), watchdog job 87893 (sl-mee-br-213),
  state tmp/logs/m9/campaign_v2/{state.json,watchdog.log}; results tmp/results/m9/{L1,F1,F2}_o40_fg/.
  * data: src/m9_fg_data.py -> tmp/data{,_tF1,_tF2}_o40_fg (first guess F1 / E1 / E2 forecast; |x_b - x_true(t0)|
    mean 4.2 / 5.2 / 5.8 test; static B chi2 ~3 on train). Q: m9_lists qtune (234 weak L-BFGS runs, 50 train cases)
    -> select_q.py --suffix _o40_fg (run by the watchdog) -> weak lines generated after.
  * code: grid v2 in m9_grid.py (active when M9_OBS ends with _fg): SO-C/D student_free + use_grad; UO-A..D greedy
    loss raw (+ use_grad C/D); UR loss raw; SR unchanged. meta_greedy.py (use_grad, loss raw, grad_cum),
    meta_student_free.py (grad input), meta_a.py (loss raw), configs meta_b.yaml / m9.yaml (new fields),
    m9_lists.py (TRUTH first-guess model per suffix, qtune stage, schemes() fixed to the truth model),
    report_m9.py (gradient units for grad-input greedy), report_m9_summary.py (‡ only A/B), select_q.py (label),
    estimate_b.py (skip missing split). Watchdog: src/scripts/m9_campaign.{py,sh}.
  * smoke (job 87892, 8 cells x test + train reload, tiny budgets): all OK.
- 2026-12-02 02:59 GRID v2 CAMPAIGN DONE: 1070/1070 tasks done, 0 failed (31 pending-resubmits on 215, no run retry).
  select_q: EDGE picks q = 0.001 for L1/F1 and F2/E2 (lower grid edge). Reports (M9_OBS=_o40_fg):
  tmp/results/m9/m9_summary_{ose,osse}_o40_fg{,_strong,_weak}.md, m9_table_{ose,osse}_o40_fg.md.
- 2026-12-02 ~08:45 UO RE-RUN (pilot: "UO is the hybrid of supervised learned optimizer and unsupervised J
  minimising"; raw J for UO was a misread of the pilot's intent, raw J was for UR only). UO-A..D now loss=hybrid on the
  shared FreeUpdateNet (meta_greedy.episode_hybrid: 2.5 <g^k, D^{k-1}>/<g^{k-1}, f^{k-1}> + 0.1 |D - (-f)|^2/|f|^2 +
  1e-4 reg, teacher strong-Wolfe L-BFGS training only; budget 10 epochs x episodes 20 it x 100 cases, best epoch q90
  J(x^10) over 200 val). Dropped vs the old delta UO: l0 magnitude init, inner sub-step chain. Gradient enters the loss
  for all columns, the input only for C/D. Raw-J UO archived: tmp/archive/m9_uo_rawJ/. Smoke 88157 OK (16 runs).
  Campaign v2_uo: watchdog job 88158, tmp/logs/m9/campaign_v2_uo/ (only the 176 UO tasks are open).
- 2026-12-03 02:17 UO HYBRID RE-RUN DONE (campaign v2_uo, 1070/1070). 46 UO train-eval lines first failed on
  sl-mee-br-209 ("python: command not found", 91 jobs, env not reachable on that node) -> watchdog now detects node
  env failures (node skipped 2 h, attempt not counted); 209 excluded, lines re-run OK. Reports regenerated
  (m9_summary_*_o40_fg*.md). Hybrid UO on the free net still unstable (weak C/D IC error ~2.5e3, ~200 diverged OSE weak).
- 2026-12-03: removed src/scripts/m9_launch.sh, m9_monitor.sh, m9_rerun.sh (superseded by src/scripts/m9_campaign.{py,sh}).
- 2026-12-03: findings.md §8 written (grid v2 setup, plain-text summary, 8 full tables, caveats, reproducibility).
- 2026-12-03 UO-C(a) (pilot: "UO-C + the network takes its own previous update, detached, like the gradient; expect the
  network to see curvature-based optimization"; NOT column E: no (s, y) memory, no L-BFGS base). Code: FreeUpdateNet
  prev_input (d extra inputs, zero at iteration 0); meta_greedy GreedyConfig.prev_input: previous APPLIED move
  x^k - x^{k-1} (detached data), input in output units / (step_scale * ctrl_std), used in training (align + move) and
  inference (run_greedy); hybrid loss only. Cell UO-Ca in m9_grid.py (GRID_V2) = UO-C + greedy.prev_input=true
  (outside ACTIVE / DEFERRED cells). m9_lists.py: stage "cells" now honours the 4th argument (cell selection).
  report_m9_summary.py: UO-C(a) row after UO-C. configs/meta_b.yaml greedy.prev_input: false.
  Smoke 89432 (E1 | F1-truth strong + weak, tiny budgets, group smoke_uoca, outputs removed after): OK.
  Campaign: list src/scripts/lists/m9_uoca_all.txt (22 problems; per line test train+infer && first-10 train cases),
  split m9_uoca_{0,1,2}.txt -> jobs 89433 (210), 89434 (211), 89435 (213), sb_parallel 8 CPUs. Budget = UO-C.
- 2026-12-03 21:49 UO-C(a) campaign DONE (89433/89434/89435): 22/22 test + 22/22 train-case records, no error.
  Summaries regenerated (job 89880, M9_OBS=_o40_fg M9_NTRAIN=10; UO-C rows identical to §8). findings.md §9 = UO-C(a)
  tables (rows only, no conclusions). Git: nothing committed (user-only).
- 2026-12-03: src/scripts/lists/m9_*.txt (8 UO-C(a) lists, untracked) deleted on user request (regenerable with
  src/scripts/m9_lists.py, stages cells / train_eval with 4th argument UO-Ca). Tracked ice_* / m8* lists kept.
- 2026-12-04 GRID v3 code (decisions.md 2026-12-04): meta_b_direct.py HistMLPNet + DirectConfig.hist_arch; run_meta_b.py
  passes delta.hist_arch, SR truth for loss state_obs; meta_a.py loss state_obs + obs_misfit (w_obs); configs/meta_b.yaml
  delta.hist_arch / delta_exact.hist_arch / unroll.w_obs; m9_grid.py GRID_V2 cells SO-C/D/E, UO-C/D/E, SR-*;
  report_m9_summary.py + UO-E row. src/scripts/m9_campaign.py (watchdog) is MISSING from the worktree (never committed;
  only __pycache__ left) -> needs rewriting before the full v3 campaign. Smoke + full SO-E check (E1 | F1-truth strong /
  weak, 200 test) jobs 89915-89918 (212, 214, 216, 211), list src/scripts/lists/m9_smoke_v3_*.txt, groups smoke_v3 /
  check_v3_F1_o40_fg. v2 records of the changed cells to be archived to tmp/archive/m9_v2_free/ before the v3 campaign.
- 2026-12-04 00:50 v3 smoke OK (16/18 at first; SO-D / UO-D failed only on the smoke's train.n_train=40 vs the 1000-case
  pair cache, re-run with full train set OK, job 89924). Full SO-E check (E1 | F1-truth, 200 test, shared-MLP SO-E):
  strong IC 2.01 vs teacher 2.09, traj 9.17 vs 9.16, cost to 1.01 J*_T 19.5 vs 18.5 [0.99], median grads 20 = 20;
  weak IC 2.03 vs 2.08, traj 9.23 vs 9.28, cost 27.7 vs 24.6 [0.97], median grads 29 = 29 (mean 56 vs 36, long tail).
  CAMPAIGN v3 LAUNCHED (pilot "go ahead"): gate job 89927 (215) archived v2 records of the 10 changed cells to
  tmp/archive/m9_v2_free/ and runs the watchdog (src/scripts/m9_campaign.py, state tmp/logs/m9/campaign_v3/), 220 tasks,
  24 jobs x 4 runs. Reports after: M9_OBS=_o40_fg M9_NTRAIN=10 python src/report_m9_summary.py {osse,ose} (sbatch).
- 2026-12-04 ~10:50 PARTIAL v3 tables (pilot request, campaign at 214/220 records): report job 90147 ->
  tmp/results/m9/m9_summary_{osse,ose}_o40_fg{,_strong,_weak}.md, m9_table_{osse,ose}_o40_fg.md, combined
  m9_full_tables_o40_fg.md (tmp/scripts/full_tables_v3.py). v2 report files copied to tmp/archive/m9_v2_free/reports/.
  Missing at that time: OSE UO-C (L1 f1/f2 weak, f2 strong) and UO-D (f2 strong / weak) -> regenerate when done.
- 2026-12-04 ~11:00 SR reverted to state loss (decisions.md): tmp/scripts/restore_sr_v2.sh swapped records (176 v2 SR
  records back); reports regenerated (job 90151) + m9_full_tables_o40_fg.md. OSE UO-C still partial (5/6 strong, 4/6 weak).
- 2026-12-04 14:11 CAMPAIGN v3 DONE (220/220). Reports regenerated (job 90230, 212) + combined full tables (job 90231):
  tmp/results/m9/m9_full_tables_o40_fg.md (complete, every cell fully pooled). Pilot request "full tables + results
  summary and opinions": tmp/results/m9/m9_results_summary_o40_fg.md (findings.md not touched).
- 2026-12-04 pilot: objective = meta learner converges as fast as L-BFGS with gradient-only information (no cost gain
  needed). UO-C(a) analysis: its records sit on the grid-v2 free greedy UO-C (no step control), not on the v3 UO-C row;
  vs v2 UO-C it improves 3/4 settings. Caveat added to m9_results_summary_o40_fg.md item 6.
- 2026-12-04 UO-C(y) (pilot: "test UO-C(a) with g^k - g^{k-1} as the additional input instead of the previous move").
  Same base / loss / budget / seed as UO-C(a) (v2 free greedy net, hybrid loss), only the extra input changes:
  y = g^k - g^{k-1} per block / max(RMS g^k, RMS g^{k-1}), detached, zero at k = 0. Code: meta_greedy.py
  GreedyConfig.prev_kind (move | grad_diff) + GreedyOptimizer.prev_feat (training + run_greedy); configs/meta_b.yaml
  greedy.prev_kind; m9_grid.py cell UO-Cy; report_m9_summary.py row UO-C(y); tmp/scripts/full_tables_v3.py row.
  Lists: src/scripts/lists/m9_uocy_all.txt (22 problems, test train+infer && 10 train cases; tmp/scripts/mk_uocy_list.py),
  split m9_uocy_{0..5}.txt. Smoke 90244 (212, E1 | F1-truth strong + weak, tiny budgets, group smoke_uocy);
  campaign jobs 90245-90250 (210, 211, 213, 214, 215, 216; 4 CPUs each) afterok smoke.
- 2026-12-05 UO-C(y) campaign DONE (smoke 90244 + jobs 90245-90250, 22/22 test + train records, no traceback).
  Reports regenerated in 4 parallel jobs (90426-90429) + full tables (90430): m9_full_tables_o40_fg.md now has the
  UO-C(y) row (test IC 13.7 / 1.67e3 / 7.94 / 3.09e3 for OSSE s / w, OSE s / w; 243 diverged OSE weak).
- 2026-12-05 PAUSED (pilot: stop, come back after another fix). Removed the 23 untracked m9 run lists, then (pilot) the 7 tracked ice_/m8 lists (src/scripts/lists/ gone; regenerable with ice_lists.py / m8_lists.py); watchdog moved to tmp/scripts/campaign/ (m9_campaign.py, m9_campaign_v3.sh, path updated). in
  src/scripts/lists/ (v3 smoke / check / report / tasks json, UO-C(y) lists; regenerable with src/scripts/m9_lists.py,
  tmp/scripts/mk_uocy_list.py). Next on return: shared MLP body module + memory ladder on the v3 delta path
  (UO-C + y, + one (s, y) pair, + 10 pairs without L-BFGS base, vs UO-E); C(y) output not scaled with |g|.
- 2026-12-05: memory/branches/m9-meta-4dv/uo_versions.md written (pilot request): UO versions v1 / v2 raw J / v2 hybrid / C(a) / v3 / C(y) — loss, input, output law, safeguards, code path, pooled results.
- 2026-12-05 PHYSICAL CONSISTENCY of the analysed IC, t0 only (pilot: items 2 + 4 of the earlier list; P3 unstable
  projection / P5 path geometry discussed and dropped; first P2-P5 draft removed on request). New src/report_m9_phys.py
  (post-hoc on the records): 2a per-problem 3x3 correlation of increments vs B / truth-model attractor / estimation-model
  attractor / truth increment (RMS off-diagonal distance) + mean |d|; 2b analysis-error correlation vs teacher errors and
  B; 2c local sheet split (K=64 truth-attractor neighbours of x_b, normal fraction of d); 4 distance of x0_a to the truth
  and estimation-model attractors (1e6-point clouds from val truth states, cache tmp/results/m9/phys_cache/) + L63
  trapping-ball check. Checks: 100/100 attractor runs kept for every model (incl. e1b/e2b); truth cloud inside the ball;
  local planarity lambda3/lambda2 median ~2e-5 (q90 0.05-0.15). Jobs 90807-90812 (COMPLETED); lists tmp/scripts/phys/;
  outputs tmp/results/m9/m9_phys_{osse,ose}_o40_fg{,_strong,_weak}.md + _problems.csv / _cases.csv. No findings written.
- 2026-12-05 report_m9_phys.py: rows GD / Adagrad / Adam (ref records, exact adjoint) added after the teacher; table 4
  gains |x0_a - x0_a(teacher)| and fraction J <= 1.01 J*_T. Jobs 90898-90903 (COMPLETED), same output files.
- 2026-12-05 report_m9_phys.py framework split (pilot): 4th argument spec | approx | frameworks (spec = F1/F2, approx =
  E1/E2/E1b/E2b; OSSE spec = perfect model, strong only). Jobs 90927/90928/90945 -> tmp/results/m9/
  m9_phys_frameworks_o40_fg{,_strong,_weak}.md (OSSE + OSE x spec + approx in one file) + per-framework problems CSVs.
- 2026-12-05 report_m9_phys.py good / bad split (pilot): FRAMEWORKS keys spec_good (F1) / spec_bad (F2) / approx_good
  (E1, E2) / approx_bad (E1b, E2b); "frameworks" mode = 7 groups (OSSE perfect model, OSSE approx good / bad, OSE spec
  good / bad, OSE approx good / bad). Jobs 90959-90961 -> m9_phys_frameworks_o40_fg{,_strong,_weak}.md (+ group CSVs).
- 2026-12-05 findings.md §10 written (pilot request): physical consistency of the analysed IC by framework and
  good / bad configuration (methods, 6 tables, analysis, limitations, reproducibility); source
  m9_phys_frameworks_o40_fg.md.
- 2026-12-06 DYNAMICAL physical-consistency diagnostics (pilot: items 1-3). New src/report_m9_phys_dyn.py (post-hoc,
  analysed ICs re-integrated; reuses report_m9_phys.py clouds / groups): 1 CLV split of e = x0_a - x_t in the truth
  dynamics (u = 1st BLV, forward QR over a 500-step proxy past [truth-cloud trajectory ending next to x_t(-105); backward
  L63 integration blows up] + the stored 105-step history; f^ = flow direction; s = last FLV, backward QR over the
  stored future), |a_s| at t = 0/10/20/40/160; 2 relaxation of M_est^t(x0_a): D_est / D_true at t = 0..660, t_relax
  (D_est <= 0.1), max D in window, blow-up; 3 initialization shock: rel. tendency anomaly and energy-rate anomaly vs
  the nearest est.-attractor point at t = 0/10/40/160. Checks: Lyapunov spectra (0.87, 0.01, -14.8) F1, (0.96, 0.006,
  -15.9) F2, (0.85, 0.009, -14.5) L1; BLV plane normal vs cloud normal cos 0.9999995; u vs 1.5-TU past cos 0.985-0.995;
  s converged; basis cond median ~5. Jobs 92728-92735 COMPLETED -> tmp/results/m9/m9_physdyn_frameworks_o40_fg{,_strong,
  _weak}.md, per-case CSVs tmp/results/m9/phys_dyn/. Lists tmp/scripts/phys/dyn_*.txt. No findings written.
- 2026-12-07 findings.md §11 written (pilot request): dynamical consistency of the analysed IC (CLV split, relaxation, initialization shock; 6 tables, analysis, limitations); medians from tmp/results/m9/phys_dyn/*_cases.csv; blow-up vs initial-distance bins added (Table 11.5); dE reported as uninformative.
- 2026-12-07 GRID v4 blueprint written (pilot Q&A: axis switch, SI = teacher iterates, Table 2 criteria forecast RMSE +
  computational cost, reuse SR/UR only if same structure -> verified same unroll recipe). memory/branches/m9-meta-4dv/
  blueprint_v4.md. No code changed yet; next: unroll.use_k, SI loss, 6 new cells, smoke.
- 2026-12-07 blueprint_v4: Table 2 gains physical-consistency metric columns (pilot); selection still forecast RMSE + cost.
- 2026-12-07 blueprint_v4: one physical-consistency metric in both tables = D_est(t0) (pilot: no table blow-up).
- 2026-12-07 blueprint_v4: one update metric per table, one row per architecture in Table 2; pilot GO for code + smoke.
- 2026-12-07 step 1 confirmed (pilot): rollout arch/update/training as in blueprint; SI loss = sum_k |Δ_k − Δ_T^k|²/|Δ_T^k|² (update only, free rollout). Code: networks.py use_k, meta_a.py teacher_iter + teacher_updates, run_meta_b.py, meta_b.yaml unroll.use_k/pairs_cache, m9_grid.py v4 cells (explicit only). Not run yet.
- 2026-12-07 step 2 confirmed (pilot): Table 2 rows rollout / delta supervised (SO-A..E, new row) / delta hybrid (7 UO, PROVISIONAL: UO works badly, further test to define) / local gradient estimation (SLG-G, SLG-L with L-BFGS, new campaign).
- 2026-12-07 naming (pilot): input suffixes -x/-xk/-xkg/-xkgo (+ -xko/-xkgm/-xkgs/-xkgy), SO -> Delta-S, UO -> Delta-H, SLG -> LG-S; old keys kept for files, display via m9_grid.V4_LABEL; new v4 cells keyed SR-x, UR-x, SI-x, SI-xk, SI-xkg, SI-xkgo.
- 2026-12-07 (pilot): LG-S row = SLG-L only (learned 3x3 interval TL operators); UO-C(a) / UO-C(y) (-xkgs / -xkgy) removed from v4. Run counts: C = 22 runs, D = (12 + 5 + 5 + 1 + teacher) x 22 = 528.
- 2026-12-07 (pilot): Delta-S / Delta-H tested at -xkgo only (SO-D, UO-D) in Table 2. Delta-H issue (pilot): its loss
  evaluates the previous meta step at step k+1; in grid v2 it works badly unless given L-BFGS memory -> a solution is
  needed (open; separate Delta-H test). Decisions: (1) build a NEW validation split for the Table-2 selection;
  (2) do the train-case evaluation.
- 2026-12-07 sel split built (job 92956): tmp/data{,_tF1,_tF2}_o40_fg/l63v2_sel_seed42{,_bg_<fg>}.nc (src/m9_sel_data.py, SPLITS += sel). Grid: Delta-S/H = -xkgo only (SO-D, UO-D), V4_REUSE. Lists: m9_lists.py v4tasks / v4smoke (train eval 200 cases). Watchdog v4 tmp/scripts/campaign/m9_campaign_v4.py (ROOT fix parents[3], stuck detection, 12 jobs) + launcher m9_campaign_v4.sh. meta_a.py run_meta_a accidentally cut by an edit, restored from HEAD. Smoke jobs 92957-92960 (214/210/215/206), 32 lines, group smoke_v4.
- 2026-12-07 v4 smoke DONE (92957-92960, all COMPLETED): 78/78 logs + records, no Traceback; SI teacher updates weak train (40,20,15) 783 active; -x cells, SLG-L train+infer, reused checkpoints on sel/train, teacher on sel/train OK. Campaign NOT launched (awaiting pilot go): sbatch --nodelist=sl-mee-br-216 tmp/scripts/campaign/m9_campaign_v4.sh $PWD
- 2026-12-07 Delta-H v4 (pilot): new cell DH-xkgo = UO-D with inner chain delta.K = 10, perf loss only (w_align 0,
  lambda_reg 0; teacher only in the l_perf denominator and l0 init); replaces UO-D in Table 2 (UO-D not reused).
  Campaign order slowest first (DH, SLG-L, SI-xkgo, SI-xkg, rest; m9_grid.V4_SLOW_FIRST, global sort).
  Smoke DH jobs 92975 (214) / 92976 (211); campaign watchdog job 92977 (216, afterok smoke):
  tmp/scripts/campaign/m9_campaign_v4.sh -> 352 tasks, 12 jobs x 4, state tmp/logs/m9/campaign_v4/.
- 2026-12-07 14:02 CAMPAIGN v4 RUNNING: DH smoke rerun OK (92978/92979, no train.n_train=40: pairs-cache index issue as in v3 smoke); watchdog 92980 (216), 12 jobs x 4 tasks, 352 tasks; state tmp/logs/m9/campaign_v4/.
- 2026-12-07 report script src/report_m9_v4.py (Tables 1 / 2 per 13 settings, sel-based rollout selection + appendix;
  test / train). Check run (jobs 93498 / 93499) OK structurally; it revealed SI collapse: per-step relative loss
  -> best val = do-nothing value (16.2 ~ #active steps), learners do not move (IC = first guess).
- 2026-12-07 SI loss -> per-case trajectory normalisation sum_k |Δ_k − Δ_T^k|² / sum_k |Δ_T^k|² (pilot "yes, run them").
  Re-run of the 88 SI tasks: watchdog job 93500 (216), tmp/scripts/campaign/m9_campaign_v4_si.sh, --max-jobs 11,
  state tmp/logs/m9/campaign_v4_si/; per-step SI outputs archived to tmp/archive/m9_v4_si_perstep/.
- 2026-12-07 report_m9_v4.py marks unfinished tasks 'running' (watchdog states); tables page published https://claude.ai/artifact/RQVkDBAQiZc1azyPTeu5Mo (builder tmp/scripts/v4/tables_html.py + tables_tpl.html).
- 2026-12-07 tables page deleted (pilot request); tables stay in tmp/results/m9/m9_v4_tables_{test,train}_o40_fg.md (local HTML copy /homes/j25lee/.claude/jobs/1c5406d1/tmp/m9_v4_tables.html).
- 2026-12-08 00:43 CAMPAIGN v4 DONE (352/352) + SI re-run DONE (88/88, 23:39), no failed task. Final tables regenerated (jobs 93603/93604): tmp/results/m9/m9_v4_tables_{test,train}_o40_fg.md, no running cell. SI moves now (per-case loss). Table-2 rollout row on sel: UR in 12/13 settings, SI-xkg in OSE F1 strong. No findings written.
- 2026-12-08 SI diagnosis (pilot question; tmp/scripts/v4/si_fit.py): train ~ test (no generalisation gap); best val loss median 0.988 (SI-x/-xk), 0.958 (-xkg), 0.921 (-xkgo), some > 1 -> underfit. Causes: L-BFGS step depends on its memory (absent from rollout input; cf. SO-E with memory matched the teacher), free-running targets drift from the learner's path; bound binds only for E1-weak first steps (73 %); teacher > 20 iterations in 25-94 % of cases. Suggested (not run): SI-xkgm (own L-BFGS memory input), iterate matching / teacher restarts.
- 2026-12-08 findings.md §12 written (pilot request): grid v4 summary, methods, Tables 12.1-12.6 (generated from the v4 tables by tmp/scripts/v4/findings_tables.py; SI fit si_fit.py; LG stop lg_check.py), analysis, limitations, reproducibility.
