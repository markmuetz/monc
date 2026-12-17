# HANDOVER_B: warm-rain point kernels (CASIM option 22000) on CPU, ready for GPU checks

Written 9 Dec 2026 ~19:30 UTC by team B (orchestrator). Next team (C): read this, then PLAN.md (phase C), DESIGN.md
(sections 9-10), REVIEW_B1.md, REVIEW_B2.md (with follow-ups), HANDOVER_B_worker_notes.md (builds, scripts, run
dirs, how to read each task), then the results of the tasks below. Detail and timeline: LOG.md ("[orch B]",
"[worker B]").

## State
- Branch / commit: **gpu-casim-s23 @ 9f05f2f** (worktree $SRC), pushed (new
  commits only, no rewrite). The queued phase C builds are at 125e46d (valid for the state; their dg output may hit
  defect 3 below only if the GPU has it); the fix 9f05f2f is built as s23x-* and checked by the extra c_pairs.
  **Phase D starts from 9f05f2f.** Based on **gpu-casim-m13 @
  dba735b** (pushed; tree = e314ab4), merged in (1189719, 0b28f16).
- New code: components/casim/casim_src/casim_warm_pt.F90 (host-neutral kernels K0, K1, K2e/K2a/K2b/K2c split by
  default, -DCASIM_GPU_FUSED for the fused K2, K3a, K3b, K4a, K4b); wrapper in components/casim/src/casim.F90, option
  `casim_point_kernels` (default .false. = column kernel, unchanged), `casim_point_mask_mode` (0 per point, 1 all
  points), `casim_point_ws_nan`, `casim_point_count`. Supports only option 22000, aerosol_option=0, iopt_act=0; other
  settings are an init error with the option on. Twin TWIN lines gained `nover` (1a761ec).
- Builds (monc/build, all at 125e46d, C23_INFO rc=0): s23-casacc (casim-acc2 nofma), s23-casacc-fused,
  s23-casacc-saba/-sabb/-sabc, s23-casfast / -fused (FMA production), s23-cascpu-r, s23-mc-r. Recipe build_s23.sh.
- Done and verified on the host (CPU, cpunofma, all 0 non-exact steps vs the column path):
  - twins from bomex sp_bx64 dump_3600 and RCE noice sp_rn1 dump_28800, 300 steps, mask 0 and 1 (and 0 vs 1 identical);
    substeps 3x1, 1x4, 3x4; NaN-filled workspace with casim_gpu_chunk=100 (found and fixed a partial-chunk addressing
    bug, ac853e0); fused variant; tiled dumps (bx512, bx128, rn96) a few steps;
  - pairs with diagnostics (RCE): dump and all diagnostics identical, process totals and surface precip non-zero;
  - restart with the option on bitwise; option off identical to c23-cascpu;
  - sabotage per new part fails: point rate 100/100 steps, mask 1 step (the new-cloud point), sed flux 100/100 (bomex),
    200/200 (RCE);
  - -acc=multicore (race check) state exact on 1 and 4 cores, incl. 3x4 substeps;
  - limit_psd branches 3-6 exercised with perturbed dumps (exact). Active fraction: bomex 8.2-8.7%, RCE 3.8%.
- ptxinfo (nofma / FMA registers, 0 spills everywhere): K2a 130/128 (304 B stack), K2b 120, K2c 104/100, K2e 104/100,
  K4a 106/104, others <=104; fused K2 218/202 (496 B). K2a at 130 accepted (lead): no spills, little occupancy cost.
- Advisor reviews: REVIEW_B1.md (3 must-fix: no column flag since precondition(nz) is always true; no K3b read of
  q(k+1); n0/lam handed on, never re-queried; all done) and its follow-up; REVIEW_B2.md (code equals CASIM line by
  line) and two follow-ups. Points still open: the multicore dg anomaly (below).
- Phase A (merge) verified: see the verdict appended to HANDOVER_A.md and REVIEW_A2.md.

## Two nvfortran 25.7 defects (advisor, reproduced; recorded in the code's CASIM_PT_ACTUALS comment)
1. -acc=multicore: a caller-local scalar passed by reference to a procedure called in a parallel loop arrives as 0
   (REVIEW_B2_repro.F90). Fix kept: loop-private copies (stl, sdl, keep1, dgl) at every call in a kernel.
2. Why `value` broke the serial host build (ac121d1): the -O2 inliner loses VALUE dummies when the inlined routine
   passes them on in a call that stays a call (pt_k2a -> pt_raut etc.; REVIEW_B2_repro_value.F90, NaN at -O2, right
   with -Mnoinline or -O1). Not our code. Rule: no VALUE dummies in kernels (phase D too); no -Mnoinline.

## Third nvfortran -acc=multicore defect (dg anomaly; advisor REVIEW_B2.md "Follow-up 2")
In the multicore build at 125e46d all 8 CASIM process diagnostics were zero on the point path while the state was
exact: dg_on, a dummy of the step routine used directly in one parallel region and passed to a procedure in another,
arrives as an uninitialised stack temporary (REVIEW_B2_repro_dummy.F90; firstprivate does not help). Not our code.
Fix 9f05f2f: loop-private copies of nz, dg_on, mask_mode in all 11 kernels; CASIM_PT_ACTUALS comment names all three
forms. Host checks at 9f05f2f: twin RCE 300/300 exact, multicore 4 cores 200/200 exact, serial vs multicore pair
s23p_dgmc3 IDENTICAL (dump 44, diagnostics 170 variables; all 8 dg and surface_precip non-zero). ptxinfo s23x-casacc
(nofma): K2a 146 (was 130), K2b 128 (was 120), K3b 80, others unchanged, 0 spills. GPU: untested at hand-over;
c_pairs (unfixed build, 125e46d) shows whether the GPU has the defect; c_pairs_x (fixed build) must pass.
Rule for phase D: no scalar dummy or caller local is passed by reference into a procedure inside a kernel; use
loop-private copies.

## Queued runs (all 1 GPU, short queue; total estimate 1.8-4.0 GPU-h, lead approved up to 4)
Logs: jobs/c_<x>.job.<task>.<n>.log; spool/logs/<task>.out. Run dirs runs/casim23/gpu/<run>.

| task | what it runs | pass condition |
|---|---|---|
| 20_00713_5174 c_pairs_x | as c_pairs, on the FIXED build s23x-casacc (9f05f2f) | IDENTICAL; nonzero on all 8 dg (praut, pracw incl.) and surface precip |
| 20_00702_1256 c_pairs | GPU from CPU dumps: column vs point (RCE, bomex) with diagnostics; mask 0 vs 1 (RCE) | IDENTICAL (if not, ULP only, recorded); nonzero checks on dg (pcond, psedr, dth/dqv_cond_evap) and surface precip pass |
| 20_00703_3251 c_twbx | bomex twins mask 0, mask 1 (from dump_3600) | casim non-exact only at libm level (~1e-13..1e-12), same order as c_twcol |
| 20_00704_9182 c_twrn | RCE twins mask 0, mask 1, 3x4 substeps | as above |
| 21_00705_1251 c_twcol | column-kernel twins, same dumps (ULP baseline) | baseline (expect ~1e-12, as tg_bx / tg_rn2) |
| 22_00706_9523 c_twmisc | NaN workspace chunk 1000; fused variant | as twins |
| 23_00707_6619 c_sab | sabotage a (point rate), b (mask; bomex 3600-3700, step 3688), c (sed flux) | non-exact well above 1e-12 |
| 24_00708_3814 c_rs | restart RCE 28800->29100 vs 29000->29100, option on; regress_casim option off | RESTART BITWISE_EQUAL + NONZERO OK; REGRESSION PASS |
| 25_00709_4378 c_cnt | activity counts on the GPU (separate from timing) | clean; near host fractions (bomex 8.2-8.7%, RCE 3.8%) |
| 26_00710_3781 c_tim_bx | bomex 64x64 from dump_3600: column, split m0, split m1 (100% activity), fused; nsys | timings |
| 26_00711_6078 c_tim_rn96 | RCE 96x96 tiled (3x3 of the 32x32 dump), same variants | timings |
| 27_00712_2211 c_tim_bx512 | bomex 512^2 tiled (8x8), 50 steps, same variants, nsys | timings |

Tiled dumps have the activity fraction of the small dump they came from.

## How to check the results
- Twins: `grep -h "== TWIN\|worst casim" jobs/c_tw*.log`; casim worst_rel per step and nover. Failure: casim worst
  clearly above the column baseline (c_twcol) from the same dump, or any NaN.
- Pairs / restart: `grep -h "PAIR\|nonzero\|RESTART_TEST\|REGRESSION" jobs/c_pairs* jobs/c_rs*`. A nonzero check
  with 0 variables = vacuous = failure.
- Sabotage: each must be non-exact well above the baseline; a sabotage that passes = failure of the check.
- Timing: "timestepping=" per variant in out.log; nsys stats_*.csv kernel sums; casim cost per column and per point vs
  the column kernel (bomex 64x64 column kernel was 16.5 ms/step, ~54 ns/point; target 3-5 ns/point). Report m1 as the
  cost at 100% activity.

## Open questions and risks
- If c_pairs (unfixed) shows zero/wrong dg on the GPU, the GPU has defect 3 too: use only the s23x (9f05f2f) builds
  from then on; the timing tasks (s23-casfast at 125e46d) then need a re-run on an s23x-casfast build.
- The fix raised K2a to 146 registers (no spills). Timing tasks use the 125e46d builds (K2a 130): if 9f05f2f is kept
  (it is the base of phase D), time an s23x-casfast build too and compare; consider making the copies multicore-only
  (#ifdef) if the registers cost time on the GPU.
- pos5 (cloud ensure_positive) never exercised; equal by reading (REVIEW_B2).
- mbl_sc_casim host twin hangs (unexplained): twice exact through step 568 (stdout buffered), dump_500 and dump_600
  written, then no progress until the job limit (tw_sc_r, sbatch 13596116). Since dump_600 (the last step) is written,
  the hang is probably after the time loop (twin/finalisation), but this is not shown. First check for team C (CPU,
  cheap): the same mbl_sc twin with casim_point_kernels off (column path); and a twin restarted from dump_600 with
  unbuffered output.
- Interface deviations from DESIGN section 3 (module-owned workspace, errors via mphys_flag_error, no nice/cf/w
  arguments): the interface changes for ice in phase D (DESIGN section 10).
- Regression coverage gap: rce_casim_noice's regression window has no rain.
- K2a at 130 registers; if occupancy limits it, a further split needs ~24 more ws values per point.

## Next steps
1. If all correctness tasks pass: write REPORT.md (correctness, cost per column vs the column kernel and the CPU node,
   ptxinfo, what ice needs), advisor review 3 (given the diff and numbers), then phase D (ice) per PLAN.md.
2. If any fails: first look at c_pairs (dg, surface precip) and the twin worst lines against c_twcol; the multicore
   dg finding in REVIEW_B2.md.
