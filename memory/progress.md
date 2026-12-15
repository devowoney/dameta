# Progress

## 2026-11-09
- Initialized project per vibeCodingInit.md: created memory/, src/, run/, tmp/, empty .env (chmod 600), .gitignore.
- `git init -b main` — no commits made (awaiting pilot authorization).
- Started Phase A: M-O-R questions sent to pilot.
- Phase A: Motivation captured (Lorenz-63; generalization, adjoint cost, emulator gradient fidelity). Objective/Result pending.
- Phase A revised by pilot: single problem = cost of iterative 4D-Var optimization; meta = learned optimizer
  (not meta-trained emulator). 2x2 design {M1 L63, M2 emulator} x {classical, meta}, strong & weak constraint.
- Phase A: meta = learned update rule; two configs Meta-A (optimized K-step correction operator) vs Meta-B (imitate classical optimizer). Ambiguities sent to pilot.
- Phase A: Meta-A/B ambiguities resolved except g_theta inputs (await pilot reference code).
- Phase A: metrics captured (forecast RMSE > window, cost, phys. consistency/grad fidelity, generalization to unseen IC). Proposed concrete PC/GF metrics in findings.md.
- Phase A CLOSED: core metrics G2,P1,P3; target = paper; next models L96 (forced) / multi-layer QG. Phase B started (North Star Q).
- Phase B Q1 North Star captured (X=5%, N=10x + scientific claim). Clarifying 'missing dynamics' & 'delta inner loss'.
- North Star clarified: missing dynamics = intrinsic + deliberate; gap-closure ratio accepted; 'delta inner loss' awaits reference code. Next: Phase B Q2 Integrations.
- Phase B Q2 Integrations: SLURM GPU, TensorBoard, local git only. Rules: git user-only; publication-ready findings.md per development. Next: Q3 Source of Truth.
- Phase B Q3 Source of Truth: seeded L63 generation, xarray NetCDF/Zarr in tmp/data/, IC split, emulator on same trajectories. Next: Q4 Delivery Payload.
- Phase B Q4 Delivery Payload confirmed. Next: Q5 Behavioral Rules.
- Phase B.1 CLOSED: behavioral rules confirmed. Starting B.2 prior-art research + data schema draft.
- Data schema draft v0 (D1 dataset, D2 emulator, D3 analysis output) written to original.md. Research agent running.
- B.2 research done -> findings.md 'Related work' (paper-ready, [V]/[U] tagged). Pending: reference code, DA definitions, schema sign-off.
- 2026-11-10: Read bice reference (delta inner loss). Mapped to Meta-B; method draft + L63 adaptation in findings.md. D2 emulator proposal v0 in original.md.
- 2026-11-10: D2 RK4 approved; Meta-B protocol (train on train ICs, frozen test); supervised Meta-B defined; bice port authorized.
- 2026-11-10: bice optimizer/Hydra/SLURM surveyed; implementation plan v0 in task_plan.md; DA default proposal sent.
- 2026-11-10: Plan v0 + DA config approved. Milestone 1 started (L63, data gen, gradient tests).
- 2026-11-10: Milestone 1 DONE. src/dameta/{dynamics/l63.py,data/generate.py}, src/gen_data.py, src/configs/gen_data.yaml, src/tests/test_m1.py (11/11 pass). D1 in tmp/data (seed 42). Lyapunov 0.904±0.012. Flag: test ICs within 0.033 of train ICs (interpolation).
- 2026-11-10: Added held-out region split test_ood (flag heldout_region); data regenerated (4 splits); tests 13/13. Memory updated.
- 2026-11-10: Pilot decision: held-out split stays on main; Milestone 2 continues in git worktree branch
  `m2-classical-4dvar` (.claude/worktrees/). Branch notes live in memory/branches/<branch>/ (see original.md
  "Memory protocol"); shared memory files are edited on main only.

### Branch m2-classical-4dvar (merged by pilot)
- 2026-11-10: Worktree created from main 4cbb6d2. Restored src/dameta/da/ (cost.py, reference_step.py, fourdvar.py,
  __init__.py), written before isolation. D1 regenerated in the worktree's tmp/data (deterministic, seed 42, 4 splits).
- 2026-11-10: Wrote da/cost.py, da/reference_step.py (bice port), da/fourdvar.py, run_4dvar.py + configs/fourdvar.yaml,
  select_lr.py, tests/test_m2.py (8/8 pass, 39 s). First full val run (strong/full/Adagrad lr 0.1, 200 cases, 132 s):
  0 diverged, median J_final 16.51 (chi2 expectation m/2 = 16.5), rmse_x0 0.458 vs background 0.868.
  lr sweeps (50 val cases, strong + weak, 64 runs) launched in background, logs tmp/logs/sweep_{strong,weak}.log.
- 2026-11-10: lr sweeps done (64 + 4 runs, rule applied, all interior). Final E1 runs: 8 configs x {val, test, test_ood}
  x 200 cases (24 runs), 0 diverged. report_e1.py -> tmp/results/e1/summary.{csv,md}, evals_to_target.csv,
  tmp/figs/m2_e1_{forecast_rmse,convergence}.{png,pdf}. Tests: M1 13/13, M2 8/8. Milestone 2 DONE (pending pilot
  review). Open: which baseline anchors the 10x cost gate (GD vs Adagrad).
- 2026-11-10: Pilot: report cost gate vs GD and Adagrad; claim anchored on Adagrad (recorded in branch decisions/findings).
- 2026-11-10: Pilot merged m2-classical-4dvar into main; branch memory folded into shared files.

### Branch m3-emulator (merged by pilot)
- 2026-11-10: Worktree created from main 31fb43c. D1 regenerated in worktree tmp/data; E1 results copied from the
  m2 worktree (tmp/results/e1) as the reference for E3 / gap-closure.
- 2026-11-10: Wrote dynamics/emulator.py (L63Emulator: SiLU MLP tendency + RK4; TeacherConfig/teacher_rollout for
  deliberate degradation), dynamics/train_emulator.py (rollout loss + curriculum), train_emulator.py + configs/emulator.yaml,
  eval/emulator_metrics.py (free forecast, Lyapunov, TL fidelity, G1), eval_emulator.py, run_4dvar.py dynamics=emulator
  (+ J_true_final = P1, rmse_fc_m1). tests/test_m3.py 5/5 pass. Clean emulator training launched (10k steps).
- 2026-11-10: Clean emulator trained (447 s, best val rmse@0.5TU 0.0286); diagnostics + G1 done. Degradation candidates measured (A/B/B'/C). E3-clean lr sweeps running (50 val cases).
- 2026-11-10: E3-clean lr sweep done (24 runs; same lr as E1). Final E3-clean runs on test/test_ood launched (16 runs).
- 2026-11-10: E3-clean final (16 runs, 0 diverged) + report_e3.py. E3-clean ~ E1 (gap tiny) -> degraded emulator required for gap-closure claim. Awaiting pilot degradation choice.
- 2026-11-10: Pilot chose B' (xz 0.95) main, B (xz 0.9) stress. Training emulators xz095, xz090.
- 2026-11-10: Emulators trained: xz095 (best val 0.0304 vs its teacher, 707 s), xz090 (0.0337, 702 s). lr sweeps running.
- 2026-11-10: Degraded emulators xz095/xz090 diagnostics + E3 final (16 + 8 runs, 0 diverged). report_e3 fixed to pair with E1 by configuration (lr may differ). Large gaps (2.09 / 3.77 @1TU). Found Q mis-specification for degraded emulators -> pilot decision.
- 2026-11-11: Pilot committed m3-emulator; decided to keep Q fixed (sigma_q = 0.1). Milestone 3 closed.
- 2026-11-11: Consolidated IC-estimation report: src/report_ic.py -> tmp/report (3 tables with bootstrap CIs + paired Wilcoxon, 3 figures, CVD-validated palette). Paper-ready section appended to branch findings.
- 2026-11-11: Pilot merged m3-emulator into main (bf6b490); branch memory folded into shared files.

### Branch m3-emulator, revision v2 (merged by pilot)
- 2026-11-13: Pilot: xz emulators remove too much physics; use a biased model parameter instead; emulator must work
  as a rollout model; add 3 quality checks. Worked in worktree .claude/worktrees/m3-emulator (old m3 notes are
  folded/closed -> this folder). Teacher screen on val (tmp/results/emulator/teacher_screen.md): rho 27.5 and
  sigma 10.5 chosen. Trained rho275 (best val rollout rmse@50 0.027, 637 s) and sig105 (0.029, 681 s) with the
  M3 recipe (10k steps). Quality checks (tmp/results/emulator/emulator_qc.md, *_qc.json; figures
  tmp/figs/m3_emuqc_<name>_{1_same_ic,2_pair,3_ensemble}) for rho275, sig105, clean, xz095.
  Next (pilot): choose rho275 vs sig105, then rerun E3 (lr re-selection on val) and E4-B with the new emulator.

### Branch m4-meta-b (merged by pilot)
- 2026-11-11: Worktree created from main 1df3c83 (after m3-emulator merge) at .claude/worktrees/m4-meta-b.
- 2026-11-11: Inputs copied from the m3 worktree into tmp/: data (D1), emulators (clean/xz095/xz090), report,
  results/{e1, e3_clean, e3_xz095, e3_xz090, emulator} (lr sweeps not copied; selected lrs are in decisions).
- 2026-11-11: Ported bice delta chain (branch meta-learner-one-task, read via git show; bice untouched):
  src/dameta/meta/networks.py (StretchNet, IterationEmbedding), src/dameta/meta/meta_b.py (MetaB: chain,
  online delta meta-update ALIGN/TRANS/PERF, advance, checkpoint; run_meta_b = outer loop with run_fourdvar's
  stopping rule and record + step_ratio; train_meta_b = episodes over train ICs). ReferenceStep reused from M2.
  tests/test_m4.py 12/12 pass (s=0 chain == teacher step, frozen s=0 == run_fourdvar Adagrad, l_perf theta-grad
  == dJ(c_K)/dtheta / denom to 3e-16, stretch bound / no sign flip, case independence, training smoke, checkpoint).
  M2 tests 8/8 still pass. Smoke (32 train cases, 2 x 20 iters, Adagrad): step_ratio ~1.29, L_perf_applied ~-1.1.
  Next: Hydra runner run_meta_b.py + config, then meta-training (strong M1) and E2-B val check.
  Open for pilot: bice hyper-parameter defaults; lambda^2 in l_reg; supervised variant design.
- 2026-11-11: Pilot: hyper-parameters adjustable; lambda^2 is a bug (fixed: l_reg = lambda mean(theta^2));
  supervised variant = G(running state, emb(k)) -> running gradient. Implemented meta/meta_b_sup.py (teacher pairs
  via run_fourdvar on_step hook, GradNet fit with best-val epoch, frozen loop fed g_hat, n_fwd_evals cost),
  GradNet + per-sample emb(k) in networks.py, run_4dvar.analysis_record (refactor bit-identical vs saved E1),
  src/run_meta_b.py + configs/meta_b.yaml (variant delta|supervised, every hyper-parameter exposed, checkpoint
  to tmp/meta/<group>, records to tmp/results/<group>). Tests: M4 19/19, M2 8/8, M3 5/5.
  Runner smoke (tmp/results/smoke, tmp/meta/smoke; NOT results): delta strong 32 train ICs x 2 short episodes ->
  0/16 diverged, 10/16 hit the 300-iter cap (episodes only cover k < 20 -> episode_iters must cover the teacher's
  convergence length); supervised weak 3 epochs -> J blows up (median J_final 2.6e4), as expected without obs/grad.
  Next: delta meta-training strong/full M1 on all train ICs + val sweep (episode_iters, w_perf_delta, output_scale).
- 2026-11-11: E2-B delta val sweep launched (12 configs, 4 single-thread workers, src/scripts/sweep_e2b_delta.sh;
  logs tmp/logs/e2b_sweep_*.log, records tmp/results/e2b_sweep, learners tmp/meta/e2b_sweep). Report: src/report_e2b.py.
- 2026-11-12: E2-B delta val sweep done (12/12, 0 diverged; tmp/results/e2b_sweep/sweep_summary.{csv,md}).
  All 12 eligible. Evals to 1% target (median): 53-71 vs E1 Adagrad 108 (GD 252); reached 0.965-0.985 vs 0.925;
  skill unchanged (fc@1TU 0.649-0.666 vs 0.656; J_final 16.4 vs 16.5). Selected (pre-registered rule):
  ep300_wp2.5_os5 (53 evals, reached 0.97). Gate (<= 10.8 evals) NOT met (~5x off): speed-up ~2x only.
  w_perf_delta 1 weaker (68-71); output_scale 2 vs 5 no effect (median stretch ~1.3-1.4, bound never active);
  ep300 slightly better than ep100 (53-58 vs 59-62) at 3x train cost (~19 min vs ~6.5 min). Single training
  seed: differences between top configs likely within seed noise. report_e2b.py uses report_e1.to_markdown
  (tabulate not installed).
- 2026-11-12: Pilot: close the gate gap. Sweep v2 stage A launched (12 configs, src/scripts/sweep_e2b_delta_v2.sh,
  tmp/results/e2b_sweep2, logs tmp/logs/e2b_sweep2_*). report_e2b.py now lists all swept params + seed aggregation.
- 2026-11-12: Sweep v2 stage A done (12/12, 0 diverged; tmp/results/e2b_sweep2/sweep_summary.*). Reproducibility:
  a6/1e-3/os5 == sweep-1 ep100_wp2.5_os5 row exactly (62 evals). ALIGN is the bottleneck: a6 45-65 evals
  (stretch ~1.4), a2 11.5-19.5 (stretch 4-6, fc@1TU 0.645 = E1 skill), a0 unstable (stretch pinned at 1+os;
  os5 stalls: reached 0.24, fc 0.86; os10 fc 0.712 > 1.05 x E1 -> ineligible). Best single run a2/mlr1e-2/os10:
  11.5 evals to 1% target (gate 10.8), reached 0.97, fc 0.646. Stage B launched (18 runs: C1 a2/1e-2/os10,
  C2 a2/1e-3/os10, C3 a2/1e-2/os20 x epochs {1,3} x seeds {0,1,2}; tmp/results/e2b_sweep3).
- 2026-11-12: Stage B done (18/18, 0 diverged; tmp/results/e2b_sweep3/sweep_summary.md + sweep_seed_summary.csv).
  Seed means (3 seeds, val, evals to 1% target / reached / fc@1TU; E1 Adagrad 108 / 0.925 / 0.656; gate 10.8):
    C1 os10 mlr1e-2 ep3: 11.3 +- 0.6 / 0.967 / 0.675 +- 0.035  -> SELECTED by rule (gate missed by 0.5 eval)
    C1 os10 mlr1e-2 ep1: 13.3 +- 2.8 / 0.970 / 0.655 +- 0.014  (most robust skill)
    C3 os20 ep1 11.7 (fc 0.690, ineligible); C2 mlr1e-3 and C3 ep3 ineligible (seed collapses).
  Failure mode: with longer training / larger bound S drifts to s = +output_scale everywhere (step_ratio pinned at
  1 + os; C1-ep3-s1 11.0, C3-ep3-s1/s2 21.0 -> identical trajectories, seed-independent) and skill degrades
  (fc 0.71-0.79). Cause: l_perf is linear in the step, so it rewards longer steps until the gradient flips;
  overshoot is only penalised after it happens, and with ALIGN 2/10 nothing pulls s back.
  Speed-up vs Adagrad now ~9.5x (11.3 vs 108), from ~2x in sweep 1.
- 2026-11-12: Pilot accepted anti-saturation tuning. Implemented w_align_perf (MetaBConfig) and train_meta_b
  val_score / best-epoch restore; runner keys delta.{w_align_perf, select_epoch, select_k, select_n_val}.
  Tests 19/19; selection smoke OK. Sweep v4 launched (12 runs; tmp/results/e2b_sweep4).
- 2026-11-12: Sweep v4 done (12/12, 0 diverged; tmp/results/e2b_sweep4/sweep_summary.md, sweep_seed_summary.csv).
  Seed means (evals to 1% / reached / fc@1TU):  wap0 + selection 11.7 +- 0.6 / 0.970 / 0.665 +- 0.011 (SELECTED);
  wap0.05 12.3 +- 2.1 / 0.960 / 0.670 +- 0.037; wap0.1 13.2 +- 1.0 / 0.960 / 0.673 +- 0.047; wap0.2 16.0 +- 5.6 /
  0.918 (ineligible). Residual l_align does NOT prevent saturation (wap0.05-s2 ratio 10.4 fc 0.71; wap0.1-s1 ratio
  11.0 fc 0.73) and slows convergence -> rejected. Best-epoch selection alone fixes it: wap0 best epochs (2, 1, 1),
  all seeds stretch ~7.2, fc 0.652-0.671 (stage B C1-ep3 fc std 0.035 -> 0.011; s0 identical to stage B since
  epoch 2 = last). Gate (10.8) still missed by ~1 eval: ~9.3x vs Adagrad (per seed 11 / 12 / 12).
  Caveat: epoch score uses the first 100 val ICs, also part of the val evaluation (mild optimism; test is clean).
- 2026-11-12: Pilot locked C1 (sweep v4 wap0) and asked for test. Frozen inference of the 3 v4 seed learners on
  test / test_ood (src/scripts/test_e2b_delta.sh; tmp/results/e2b; report_e2b.py --split). Test: 9.5 +- 0.5 evals
  to 1% vs Adagrad 70 (7.4x), reached 0.967 vs 0.915, fc@1TU 0.595 vs 0.542 (+9.7%) -> gate NOT met (needs ~7 evals
  and <= +5%). test_ood: 29.5 vs 125 (4.2x), reached 0.898 vs 0.835, fc@1TU 1.14 vs 0.975 (+17%). rmse_x0 slightly
  better than Adagrad on both. Paper-ready entry: memory/branches/m4-meta-b/findings.md.
- 2026-11-12: Pilot asked for P3 + G2. New src/dameta/eval/lyapunov.py (spin-up replay, bit-identical; QR BLVs) and
  src/report_p3g2.py -> tmp/results/e2b/p3g2_*.md. Result: forecast gap = basin switching in a few cases (test: 6
  worse / 1 better of 200; ood 16-17 / 5-7); same-basin cases have identical skill. P3 = Adagrad on test, lower on ood;
  G2 cos ~ Adagrad; 3 % of Meta-B steps increase J (overshoot) vs 0.02 %. Findings appended to branch findings.md.
- 2026-11-12: Extension launched: 30 jobs (10 configs x 3 seeds; src/scripts/meta_b_job.sh, xargs -P 4, ~4.5 h);
  records tmp/results/{e2b, e4b_xz095, e4b_xz090, e4b_clean}, learners tmp/meta/<group>, logs tmp/logs/<group>_*.
  Smokes OK (weak/x_only M1; emulator xz095).
- 2026-11-13: Extension interrupted by session end after 18/30 jobs (E2-B 3 configs; xz095 strong/full, strong/x_only,
  weak/full). Found 3 bad records: xz095 weak/x_only s0 val (interrupted write) and xz095 weak/full s2 test/test_ood
  (NetCDF HDF write error at 18:46/18:54 — /Odyssey shared FS at 100 %, 256 GB free, down from 727 GB on 11-12).
  meta_b_job.sh now resumes from a loadable checkpoint (rebuilds val/test/test_ood without retraining). Relaunched
  13 jobs (xz095 weak/full s2 rebuild, xz095 weak/x_only, xz090 strong/weak full, clean strong/full).
- 2026-11-13: Extension complete (30/30 jobs + 3 rebuilt records; 96 records verified readable; log "Logging error"
  tracebacks = log-flush failures during the FS incident, runs completed). report_meta_b.py now skips unreadable
  records with a warning. Results: speed-up 4-14x test (2-8x ood); gate met only xz095 weak/x_only and xz090 weak/full
  (test); gap closure ~0 everywhere (Meta-B converges to the emulator minimum: structural); basin switching drives the
  skill penalty, worst with the lr-0.3 teacher (xz095 strong: 79/200 worse basins, 57 % reach target).
  Findings section appended to branch findings.md.
- 2026-11-13: Pilot: supervised variant at full scale. meta_b_job.sh gained a variant argument (7th, default delta;
  delta naming unchanged); report_meta_b.py --variant supervised. 6 jobs (M1 + xz095 strong/full x 3 seeds), 18
  records OK. Result: fails by construction — train MSE ~1.0 (= mean), val cos ~0; at inference cos(g_hat, grad)
  ~ -0.5, reached 3-15 %, IC error 3.5-10 (background 0.87). Findings appended.
- 2026-11-13: Pilot chose rho275 as main emulator; rerun E3 + E4-B here. Copied rho275/sig105 from the m3 worktree.
  E3 lr sweep (tmp/results/e3_rho275_sweep, 14 runs incl. edge extensions): Adagrad 0.3 strong / 0.1 weak, GD 3e-4.
  Launched 28 jobs (12 E4-B locked C1 + 16 E3 finals test/test_ood; tmp/results/{e4b_rho275, e3_rho275}).
  report_meta_b.py CONFIGS now include rho275.
- 2026-11-14: rho275 reruns done (52 records verified; report_e3.py rho275 needed tmp/figs created). E3 gap E3-E1 @1TU
  halves vs xz095 (1.16 vs 2.09 strong/full). E4-B: speed-up 1.5-7.4x test, closure ~0 (-0.003..0), basin switching
  with lr-0.3 teacher (strong/full 32 worse). Findings appended.
- 2026-11-18: Branch memory of m3-emulator v2 and m4-meta-b folded into shared files (both merged by pilot;
  m5-meta-grid not folded: work continues on that branch).
- 2026-11-29: Pilot asked for the cost-geometry check of M8-R on the 10-case smoke only (no 200-case run), on main.
  Worktree .claude/worktrees/m8-geom (branch worktree-m8-geom from main 796d856; uncommitted: git is the pilot's).
  New src/geom_rect_4dv.py (post-hoc on the m8 worktree's smoke records, L-BFGS full obs; weak = reduced cost
  J(x0) = min_eta J with eta by batched Levenberg-Marquardt Newton, Hessian = Schur complement): (a) minimum shift in
  the reference-analysis metric, truth penalty, misfit; (b) Hessian floor-free H_dyn = H - B^-1 - R^-1 (lambda_min(H)
  ~ 0.34 for every model is the t0-obs + B floor), affine-invariant Hessian distance D to the perfect-model Hessian,
  valley rotation, model-vs-point split, Gauss-Newton nonlinearity; (c) non-convex volume over a fixed B-ball
  (200 points / case, same for every model of a truth), 32-start Newton multistart, quadraticity rho along
  x_a -> x_true / x_b. src/fig_geom_rect_4dv.py: one dashboard (hardness + a/b/c) + median table.
  Jobs 85166-85171 (src/scripts/lists/m8r_geom_smoke.txt); outputs tmp/results/m8r_geom/smoke/,
  tmp/figs/m8r_geom_dashboard_smoke.{png,pdf}.
- 2026-12-11 M10 v5 ST (SR modified, branch decisions.md): rollout.py loss state_traj; cl63_v4.py learner ST-*; m10v4_lists.py
  stages st / smoke_st (88 / 8 cells); cl63_v4_report.py ST column. Campaign tmp/scripts/campaign/m10v5_st.sh (watchdog
  job 98259, 12 workers): smoke -> 88 ST cells -> report 22 -> tables (old tables backed up as *_pre_st.md); state
  tmp/logs/m10v5/st1211/. Not committed.
- 2026-12-11 M10 v5 xkmo (branch decisions.md): DirectConfig.mem_input + mem_features (meta_b_direct), RollConfig.mem
  (rollout), cl63_v4 SI-xkmo / DS-xkmo, lists stage mem / smoke_mem (44 / 4), report Table 3 (xkgo vs xkmo).
  Campaign tmp/scripts/campaign/m10v5_mem.sh, watchdog 98323 chained afterany on the ST watchdog 98270 (12-job cap);
  state tmp/logs/m10v5/mem1211/. Not committed.
- 2026-12-11 M10 v5 optimisation curves (pilot): src/fig_m10v5_curves.py (classic | train | infer) -> tmp/figs/m10v5_curves/
  {classic, train_<family>, infer_<family>}.{png,pdf,csv}; job wrapper tmp/scripts/fig_curves.sh. Classical refs GD /
  Adagrad: lists stages lrtune (308, 100 val cases) / classic (44 test), pick cl63_select.py lr5 -> <truth dir>/
  opt_lr_seed42.json, tmp/results/m10v5/lrtune.md; campaign tmp/scripts/campaign/m10v5_classic.sh (watchdog 98418,
  afterany xkmo 98323). Figures rendered once without GD / Adagrad (L-BFGS only); rerun after the classic campaign.
- 2026-12-11 15:31 xkmo campaign DONE (watchdog 98323): smoke 4, cells 44, report 22 (24 learners), tables test / train
  rebuilt with Table 3 (no 'running' left); post-ST tables kept as m10v5_tables_{test,train}_pre_mem.md. No findings written.
- 2026-12-11 Curves x-axis -> computational cost (pilot): cumulative model runs = forward + adjoint (gradient = 2, forward-only
  = 1, network evals 0; no-grad rollouts at cost 0), J at budget C = last iterate with runs <= C; classic + infer
  figures (fig_m10v5_curves.py). J / J*_T = J over the teacher's final J on the same case.
- 2026-12-11 IC error vs J / J*_T figure (pilot): cl63_v4.py mode iters (reload learners + teacher, deterministic test
  inference, x0 / J iterates -> tmp/results/m10v5/iters/; smoke reproduces the cell records' J), lists stage iters (22),
  fig_m10v5_curves.py ic -> tmp/figs/m10v5_curves/ic_<family>.*; campaign tmp/scripts/campaign/m10v5_iters.sh
  (watchdog 98554) chained afterany on the classic watchdog 98418.
- 2026-12-11 Delta-H-xkgm (branch decisions.md): xkmo code removed; HistMLPNet nx; cl63_v4 DH-xkgm; lists MEMORY = [DH-xkgm],
  LEARNERS without DS-xkgo, stage iters_mem; report Table 2 without Delta-S, Table 3 DH-xkgo vs DH-xkgm; figures Delta-H
  family xkgo + xkgm. Campaign tmp/scripts/campaign/m10v5_dhm.sh (watchdog chained afterany iters 98554): archive ->
  smoke 2 -> cells 22 -> report -> tables (backup *_pre_dhm.md) -> iters_mem 22 -> all figures. State tmp/logs/m10v5/dhm1211/.
- 2026-12-12 Adam replaces Adagrad + linear curve axes (branch decisions.md): lists OPT_GRID adam, stages lrtune_adam /
  classic_adam; fig_m10v5_curves.py CLASSIC adam, linear axes, ic x reversed. Campaign tmp/scripts/campaign/m10v5_adam.sh
  (watchdog 99890, afterany DH-xkgm 98602): archive Adagrad -> lrtune 154 -> lr5 -> classic 22 -> figures.
- 2026-12-12 14:06 Adam campaign DONE (99890): Adagrad archived (tmp/archive/m10v5_adagrad1212/), Adam lrtune 154 + test 22,
  picks in tmp/results/m10v5/lrtune.md (only edge pick: GD F2 E2 weak 1e-4). Figures re-rendered linear; classic / infer
  y and ic x clipped at the first guess + 10 % (Adam's early weak-constraint excursion, 30-300 x J*_T; full values in the
  CSVs), y bottom pinned to the lowest plotted median. 17 figures in tmp/figs/m10v5_curves/.
- 2026-12-12 Summary tables (pilot "result table for all new grid, trajectory SR + memory, summary only"): new src/cl63_v5_summary.py
  parses m10v5_tables_<split>.md (no recompute) -> tmp/results/m10v5/m10v5_summary_test.md: A = SR vs ST (per family the
  sel-split best input, Table-2 rule) + L-BFGS / no DA; B = Delta-H-xkgo vs -xkgm vs L-BFGS (IC, fcst, a6 share, runs).
  13 settings. No findings written. Curve-visualisation proposal given in chat (not built).
- 2026-12-12 Figure (a) "three" (pilot: build (a) with a6 share): fig_m10v5_curves.py mode three (not in 'all') -> tmp/figs/
  m10v5_curves/three_{osse_F1,osse_F2,ose_strong,ose_weak}.{png,pdf,csv}: rows J / J*_T, IC error, a6 share vs model runs
  (median, x cut 400), methods L-BFGS / GD / Adam / SR-xkg / ST-xkg / DH-xkgo / DH-xkgm. a6 per iterate on the cached truth
  CLV bases (check tmp/scripts/check_three_a6.py: teacher final a6 share L1|F1 strong 0.355 ± 0.285 = Table 3). Job wrapper
  tmp/scripts/fig_three.sh (jobs 100056 / 100058). save() legend / layout offset via fig._legend_y (default unchanged).
- 2026-12-13 Time-axis remake (pilot: same x / y scale, raw J, no-DA reference line, x = wall-clock time; Q&A: controlled
  timing run). Per-iterate wall clock t_iter added to run_fourdvar_d (coupled/da.py), run_direct (meta_b_direct, + numpy
  import), run_learned_gradient, Rollout.unroll / run_rollout(diag=False: no diagnostic gradients). cl63_v4.py mode timing
  (one case at a time, 1 thread, warm-up discarded; --cases a:b part files, --learners, --timing_dir) -> tmp/results/m10v5/
  timing/<truth>/<model>_<c>_<method>_test[_c<a>-<b>].nc. Smoke: per-case runs reproduce the batched records to round-off
  (teacher F1|E1 weak: one case rel dJ 1.5e-4, stopping-rule level); nodes 208 / 209 agree within 2 %; physical model
  ~0.2 s / gradient vs MLP emulator ~0.04 s. Campaign: 616 tasks (tmp/scripts/m10v5_timing_lists.py -> tmp/lists/
  m10v5_timing_node{0,1,2}.txt), tmp/scripts/timing_node.sh exclusive nodes 208 / 209 / 212, 64 processes each, jobs
  101573-101575; logs tmp/logs/m10v5/timing/. Figures: new src/fig_m10v5_time.py (classic / infer / ic / three, shared
  limits, --tmax) -> tmp/figs/m10v5_time/ (model-run figures in tmp/figs/m10v5_curves/ kept).
- 2026-12-13 Model-error comparison (pilot: "4D-Var distortion due to model error and its meta solution, every input"; no
  best-input selection): new src/cl63_v5_model_error.py (parses the v5 tables, nothing recomputed) -> tmp/results/m10v5/
  m10v5_model_error_test.md: groups OSSE strong / weak, OSE strong / weak; columns = model-error level; rows = L-BFGS,
  ST / SI / UR x (x, xk, xkg, xkgo), no DA, floor; tables IC, fcst, a6 share, model runs (time pending: timing run).
  Checked: OSSE bad-emulator strong L-BFGS IC = no DA (6.34) is a pooling coincidence (per case: 6.339 vs 6.337).
  Earlier Table-1 draft (one row per family, sel-split input) superseded; not written.
- 2026-12-13 cl63_v5_model_error.py rebuilt on the per-case CSVs (tmp/results/m10v5/cases/; pooled cells identical to the
  tables), --truth pooled|F1|F2 -> m10v5_model_error_test.md (pooled) and m10v5_model_error_test_F1.md (pilot: "OSSE F1
  case"). Cost fixed to the Table-2 unit (1 run per gradient; rollout with gradient input = 20, not 40).
- 2026-12-13 Timing run v1 (64 processes / node) REJECTED by the load check (tmp/scripts/check_timing_load.py): J identical,
  wall clock 1.1-2.2x slower than a lone process, non-uniform across methods. Nodes 208-213 = 2 x AMD EPYC 9224 (48
  physical cores, SMT on). Calibration (tmp/scripts/timing_calib.sh, check_timing_calib.py; job 101761): P copies per
  node -> median slowdown 1.02 (P 8), 1.07 (16), 1.10 (24), 1.13 (32), 1.17 (48). v1 records archived
  tmp/results/m10v5/timing_load64 (+ logs). Rerun v2: shared task pool tmp/scripts/timing_pool.sh (8 workers per
  exclusive node, mkdir locks tmp/logs/m10v5/timing_locks), list tmp/lists/m10v5_timing_pool.txt (616 tasks), jobs
  101770-101775 on 208-213 (3 running, 3 pending). Measured v1 workload 398 core-h under load (~250 lone).
- 2026-12-14 Timing run v2 DONE: 616 / 616 tasks, 1364 records in tmp/results/m10v5/timing/ (nodes 208 / 209 / 211 / 212,
  8-9 h; pending pool jobs 101772 / 101775 cancelled, no work left). No traceback. Load check vs lone smoke (L1 | f1 strong,
  cases 0-2): ratio 0.96-1.04 for every method, J identical -> wall-clock times usable. Next: fig_m10v5_time.py (tmax to
  choose) + time column of the model-error tables.
- 2026-12-14 Time-axis figures rendered (pilot "start time-axis figures"): src/fig_m10v5_time.py all --tmax 25 (covers the
  L-BFGS median time to convergence in every problem, 1.8-23.6 s; GD / Adam / DH-xkgo cut, ~200 s) via tmp/scripts/
  fig_time.sh (jobs 102674, 102679) -> tmp/figs/m10v5_time/ 15 figures + CSVs. Shared limits J 1.2-72.4, IC 1.4-11.5,
  a6 0-0.39. No-DA line restyled thin solid black (dotted clashed with GD). Open: shared linear J range squeezes the
  OSSE panels (J 3-20 vs OSE first guess up to 66); options given to the pilot (log J / per-group range). No findings.
- 2026-12-14 Case tables (pilot: one OSSE + one OSE table, input x configuration, 4 metrics; OSSE truth F1 -> F1 / E1 / E1b,
  OSE truth L1 -> F1 / F2): new src/cl63_v5_case_tables.py [--constraint] -> tmp/results/m10v5/m10v5_case_tables_test_strong.md
  (IC / fcst / a6 share from cases CSVs, time per case from the timing run + model runs). Strong only so far. No findings.
- 2026-12-14 Pre-commit cleanup (pilot: "remove the q edit, remove useless scripts, summary in findings, commit message"):
  q-sweep work of 2026-12-14 (Step 0 IC vs q from the qtune records; Step 2 weak-sweep driver + its 4-case smoke, job
  102876 cancelled) moved to tmp/archive/m10v5_qsweep1214/ (src/cl63_v5_weak_sweep.py, tmp/scripts/qsweep_ic.*,
  smoke list / logs / records, copy of qsweep_ic.md). Branch findings.md §8 added (ST, DH-xkgm, Adam, timing,
  model-error / case tables, a6 and strong ≈ weak readings). Git left to the pilot.
- 2026-12-14 Weak-vs-strong pilot sweep DONE (pilot: Step 2 on OSSE F1 only, 10 test cases): src/cl63_v5_weak_sweep.py
  (restored from tmp/archive/m10v5_qsweep1214/), 138 runs (6 configurations x F1 / E1 / E1b x strong, 6 q, Q_true),
  jobs 102882-102891 (10 nodes, 7 parallel), all completed, no traceback -> tmp/results/m10v5/weak_sweep.md; branch
  findings §9 (window length is the factor; Q_true ~ best q). Driver generalised to any truth (--truth; records now
  <cfg>/<truth>/, pilot records moved to <cfg>/F1/, rebuilt pilot table rows identical), forecast blow-up added to
  the divergence rule, modes grid / report_grid for the L320 22-problem grid (decisions.md 2026-12-14):
  tmp/lists/m10v5_wl320.txt (22 lines, 50 cases) written, NOT RUN (pilot: one more point to modify first).
  Slurm cleanup: one-off wrappers / lists (timing smoke / node / calib, m10v4 smoke / regress, wsweep parts, check
  lists) moved to tmp/archive/slurm1214/.
- 2026-12-14 C1 / C2 coupled consistency added to the L320 grid (pilot: "tendency anomaly only sees the fast dynamics;
  apply C1 and C2"): coupled() / bases_at() in src/cl63_v5_weak_sweep.py (C1 |a5|, |a6| + shares at t = 0, 40 on the
  truth CLVs, t = 40 bases cached tmp/results/m10v5/bases/<truth>_test_t40.npz; C2 fast→slow / slow→fast at 40, 160,
  320; no-DA row from x_b); grid records moved to tmp/results/m10v5/weak_l320/ (--grid) after a smoke overwrote two
  pilot L320 records (re-run, pilot table rows identical). Grid L320 RUN: jobs 102941-102951 (11 nodes), 22 / 22
  records, 50 test cases, 3 diverged cases (OSE L1|F1 strong, L1|F2 strong + weak) -> tmp/results/m10v5/weak_l320_test.md.
  No findings written.
- 2026-12-15 Branch findings §10 (L320 grid, CLV / C1 / C2 definitions and results) and two decisions rows written
  (pilot request). Git left to the pilot.
