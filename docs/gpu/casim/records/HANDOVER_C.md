# HANDOVER_C: phase C checked; restarts fixed; phase C2 GPU re-run of the checks on the fixed build

Written 9 Dec 2026 ~23:55 UTC by team C (orchestrator). Next team: read this, then PLAN.md, REVIEW_C1.md (with
Follow-up 1), LOG.md from "[orch C]" on, then the C2 results below.

## State
- Branch / commit: gpu-casim-s23 @ **ffa5fbb** (worktree $SRC); pushed: **no**
  (9f05f2f is pushed; ffa5fbb = 9f05f2f + an init error when casim_point_kernels=.true. but casim is not in
  gpu_components or twin_components; before, the option was silently ignored). Push when the lead asks.
- Builds (monc/build, at ffa5fbb, rc=0, error string present in each): s23x-casacc (casim-acc2 nofma), -casacc-fused,
  -casacc-saba/-sabb/-sabc, -casfast (FMA production), -casfast-fused, -cascpu-r. Kept: s23-casacc / s23-casfast at
  125e46d (unfixed; K2a 130 registers) for the defect-3 pair and the register comparison.
- **Phase C finding 1 (slowdown, verified by orch and advisor):** MONC restarts read options from the checkpoint and the
  command line only, never case.mcf; monc_casim's ckpt_overrides.py passed only key=value args, so the mkcase presets
  (gpu, twin, diag) were dropped. The host-written dumps (sp_bx64 dump_3600, sp_rn1 dump_28800) have
  gpu_dyn_enabled=false, no gpu_components. So every phase C restart ran dynamics and CASIM on the host (one core),
  FFT on the GPU. Vacuous: c_pairs, c_pairs_x, c_mask*, c_rs, c_cnt, all timing (00710-00712). Valid: all twins
  (twin_components=casim given explicitly) and sabotages. Production (hero/eqShCu) restarts from GPU-written dumps:
  unaffected (lead checked).
- Fixes (worker C): ckpt_overrides_c23.py (presets -> explicit overrides; key=value wins; unknown preset exits 3), used
  by run_tcase.sh, run_pair.sh, run_rsck.sh, run_nsys.sh (backups *.bak_wC). c23_guard.sh on every run: FAIL unless
  out.log shows the kernels that should have run (pw_advection and casim whole-field kernels for gpu; casim for twins;
  "gpu-casim: column workspaces"; "casim_point_kernels on" for point runs) and FAIL on double free / corruption /
  Error: abort / segfault. Checked on old runs (vacuous ones FAIL, valid twins OK).
- CPU proofs at ffa5fbb (s23x-cascpu-r): gpu+diag+point restart GUARD OK; twin 3/3 exact; pair column vs point with
  diagnostics IDENTICAL (167 vars, nonzero praut/pcond); option-ignored init error fires.
- **Phase C valid results (125e46d):** 1x1 twins pass (bomex worst 3.2e-13 nover 0; RCE 1.68e-12 nover <= 3; equal
  to four digits to the column-kernel twins); NaN workspace and fused pass; sabotages a/b/c caught (1e-6, 1.0, 1.4e-6;
  nover ~930 / 4-8 / ~2860). **tg_c_rn34 FAILS**: every step, sq4 (cloud number nl) rel up to 0.99, sq5 5e-3, sq2 5e-4,
  nover 2-26. It is 5 process x 2 sed substeps (RCE dt = 1.5 s), not 3x4. Unexplained by reading (REVIEW_C1 s.5):
  either device-libm last-bit flips amplified at qv/qs = 1 across substeps, or a GPU-only fault. C2 decides it.
- Mask 0 vs 1 "DIFFER" on the fixed build: not the mask. Host dynamics + GPU FFT is not run-to-run deterministic
  (2 of 9 identical-option RCE runs wrong once between steps 2 and 25; u 0.35 m/s, th 0.16 K at 29100). Open defect of
  the merged line, outside step 23; the lead owns it (no big hunt). Every C2 pair has A-vs-A controls.
- mbl_sc "hang" (HANDOVER_B): closed. The run finishes, then all ranks abort with "double free or corruption"; the
  shipped config (z_size=50 vs kgd to 100, SOCRATES stub) does it with point kernels off and no twin (sc_ctl_c2c).
  With the regression settings (z_size=100, SOCRATES off, lwrad_exponential) the point twin is clean, 600/600 exact
  (tw_sc_c1b, needs --mem=32G). Outside step 23.
- Bomex pairs wrote 0 diag files in phase C: the bomex dump has diag_writer_enabled=false and the diag preset was
  dropped; fixed by the overrides (CPU proof wrote diag/).
- Advisor reviews: REVIEW_C1.md (+ Follow-up 1). Points dealt with: restart finding, mask difference, bomex diag, guard,
  option-ignored error, mbl_sc. Open: substep failure (C2 tests), whether the GPU has defect 3 (C2 colpt_rn_u).

## Queued runs (all 1-GPU short, ffa5fbb s23x builds unless noted; estimate 1.9-3.1 GPU-h, mid ~2.5)
Logs jobs/c2_<x>.job.<task>.<n>.log; run dirs $SCRATCH/monc/runs/casim23/gpu/<run>. Every run must
print GUARD OK (this is the "exercised" check: point kernels and GPU kernels actually ran).

| task | what it runs | pass condition |
|---|---|---|
| 20_00714_5494 c2_tw34 | twins (host dyn, twin_components=casim) 100 steps: point 5x2, COLUMN 5x2, point 5x1, point 1x4 | column 5x2 shows the same size/count of failures as point 5x2 -> libm amplification (a); column ULP but point not -> GPU fault in the point substep path (b); 5x1 vs 1x4 localise it (process vs sed substeps) |
| 20_00715_4147 c2_pairs | 10 all-GPU pairs, 300 steps, diag every 25 incl. casim dgs: controls det_rn_pt, det_rn_col, det_rn52_col, det_bx_pt, det_bx_col; colpt_rn, mask_rn, colpt_rn52, colpt_bx; colpt_rn_u (125e46d) | controls IDENTICAL (if one differs: all-GPU nondeterminism, tell the lead at once); comparisons IDENTICAL in dump, snapshots and diagnostics with nonzero checks (> 0 variables) on praut, pracw, pcond, psedr, dth/dqv_cond_evap, surface_precip (RCE), praut/pracw/pcond (bomex); colpt_rn52 carries the substep claim; colpt_rn_u IDENTICAL with nonzero dg = GPU has no defect 3 |
| 21_00716_1770 c2_twrn | RCE twins m0, m1, fused, 100 steps | casim worst_rel 1e-13..1e-12, nover small, as phase C (1.68e-12) |
| 22_00717_1660 c2_twbx | bomex twins m0, m1, NaN ws chunk 1000, 100 steps | as phase C (bomex ~3e-13, nover 0) |
| 23_00718_9736 c2_sab | sabotage a (praut x(1+1e-6), RCE), b (mask w/o supersat term, bomex 3600-3700), c (rain flux x(1+1e-6), RCE) | each FAILS well above libm: a ~1e-6 every step; b rel ~1 at step 3688; c sq3 ~1e-6 every step |
| 24_00719_1327 c2_rs | restart all-GPU, point on, RCE 28800->29100 vs 29000->29100; regress_casim option off | RESTART_TEST BITWISE_EQUAL, NONZERO OK, GUARD OK both; REGRESSION PASS |
| 25_00720_6223 c2_cnt | activity counts all-GPU, bomex and RCE, 100 steps | GUARD OK; fractions near host (bomex 8.2-8.7%, RCE 3.8%) |
| 26_00721_1129 c2_tim_bx | bomex 64x64 from dump_3600, s23x-casfast col/m0/m1/fused + s23-casfast m0 (K2a 130), 300 steps + nsys 40 | timings (step time must be GPU-like, ~30 ms/step, else invalid); casim kernel sums per step and per point |
| 26_00722_7318 c2_tim_rn96 | RCE 96x96 tiled, col/m0/m1/fused + nsys | timings |
| 27_00723_5838 c2_tim_bx512 | bomex 512^2 tiled, col and m0, 50 steps + nsys 20 | timings |

Not queued (budget): bx512 m1/fused (jobs/c2_tim_bx512.job.full_wC). Phase C 27_00712_2211 (vacuous) is held in
spool/held/casim23C: do not release; may be removed.

## How to check the results
- First, every run: `grep -h "GUARD" jobs/c2_*.log` — any GUARD FAIL invalidates that run.
- Twins: `grep -h "== TWIN\|worst casim" -A2 jobs/c2_tw*.log jobs/c2_sab*.log`.
- Pairs/restart: `grep -h "PAIR\|nonzero\|RESTART_TEST\|REGRESSION" jobs/c2_pairs* jobs/c2_rs*`; nonzero with 0
  variables = vacuous = failure.
- Timing: "timestepping=" in out.log per variant; nsys stats kernel sums; casim cost per column and per point vs the
  column kernel from the same dump (target 3-5 ns/point; old column kernel bomex 64x64 16.5 ms/step, ~54 ns/point);
  m1 = cost at 100% activity; s23-casfast m0 vs s23x-casfast m0 = cost of the fix's registers (K2a 146 vs 130).

## Open questions and risks
- Substep failure (above): if (b), find the GPU-only fault before phase D (substeps matter for ice); the column kernel
  computes nsubsteps on the device (micro_main.F90:2751), the point path on the host: both should give 5x2.
- If colpt_rn_u shows the GPU has no defect 3 and the registers cost time, consider making the loop-private copies
  multicore-only (#ifdef); otherwise keep 9f05f2f's form.
- Hybrid (host dyn + GPU FFT) nondeterminism: lead's open defect, not ours. Lead suspects missing sync of
  MONC_CUDA_MEMCPY async copies or managed-memory prefetch.
- pos5 never exercised (equal by reading). rce_casim_noice regression window has no rain (coverage gap).
- mbl_sc_casim shipped config aborts at exit (heap corruption): outside step 23; record for the monc_casim owner.

## Next steps
1. If all pass (and tw34 says (a)): write REPORT.md (correctness incl. substeps with the column baseline, cost per
   column/point vs column kernel and CPU node, ptxinfo, register cost, what ice needs), advisor review 3 on the diff and
   numbers, then the lead verifies phase C and phase D (ice) starts from ffa5fbb (or its successor).
2. If any fails: first the GUARD lines, then the controls (determinism), then tw34 (substeps).
