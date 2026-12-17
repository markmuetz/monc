# HANDOVER_H: g batch judged (g2 kept); h1, h3 (ice_dg point-parallel) and the DGCK hash done on the host; one GPU batch queued

Written 10 Dec 2026 by team H. Next team: read this, then PLAN.md, REPORT_D.md s.8, LOG.md from "[orch H]" / "[worker H]" on,
REVIEW_H1-H3.md, DESIGN_D.md s.12, then the results of the queued batch.

## State
- Branch: gpu-casim-s23 @ 92ad709 (worktree $SRC). Not pushed (9f05f2f is the last pushed
  commit). Nothing on main, no PRs.
- Commits in phase H:
  - 220e377 = h1. KI3 slot loops use the compile-time bound NQMAX again (the f1 form) by default; the g1 run-time bound pt_nq is
    opt-in with -DCASIM_GPU_KI3RT (-DCASIM_GPU_NO_KI3RT still accepted). Reason: g_tim, KI3 +24% with the run-time bound.
  - d9e152d = h3. ice_dg point path (casim.F90, CASIM_GPU_DGPT): a surface kernel over columns (3 statements verbatim) and a level
    kernel `gang vector collapse(2)` over (column, level) with the 23 guarded dg copies (same assignments, same guards, same
    slots as before: advisor REVIEW_H3 checked statement by statement). -DCASIM_GPU_NO_DGPT gives today's one-thread-per-column kernel.
    Debug switches: -DCASIM_GPU_DGCK (per step and field: CASIMPT_DGCK lines; once: CASIMPT_DGLON with the 23 lon flags), -DCASIM_GPU_FAULT_DG_LEVEL (sabotage:
    pidep copied from level kc+1). The column path's ice_dg is untouched.
  - 92ad709 = hash. CASIMPT_DGCK lines also carry an exact integer hash over the bit patterns (h = ieor(ishftc(h,7), bits*p), no
    overflow); the comment states the weight limit k, j < 1000 and "compare same-flag builds only". Debug-only code.
- Builds (monc/build; every GPU build SCHEDCHECK OK, incl. the new H3DGSCHED rule):
  - at 220e377: s23x-casacc-h1 (nofma), s23x-casfast-h1 (FMA), s23x-casacc-h1sl (-DCASIM_GPU_FAULT_LIST_DROP), s23x-casfast-h1rt
    (-DCASIM_GPU_KI3RT, = casfast-g2 ptx), s23x-casfm2-h1 (casfast + -gpu=fastmath -Mfprelaxed; NON-DEFAULT, measurement only);
    host s23x-cascpu-h1, s23x-mc-h1 (220e377 content, dirty tree).
  - at 92ad709 (used by the jobs): s23x-casacc-h3b, s23x-casfast-h3b, s23x-casacc-h3bck (-DCASIM_GPU_DGCK), s23x-casacc-h3bock
    (-DCASIM_GPU_NO_DGPT -DCASIM_GPU_DGCK), s23x-casacc-h3bsabck (-DCASIM_GPU_FAULT_DG_LEVEL -DCASIM_GPU_DGCK), s23x-casfast-h3boff (-DCASIM_GPU_NO_DGPT; timing
    reference, not in the batch); host s23x-cascpu-h3b, -h3bck, -h3bock, -h3bsabck, s23x-mc-h3bck.
  - at d9e152d (kept, not used by any job: kernel lines differ from 92ad709): s23x-casacc-h3, casfast-h3, casacc-h3ck,
    casacc-h3ock, casacc-h3sabck; host cascpu-h3*, mc-h3ck; dev builds *-h3d*.
  - Older: g2/g2k/g1/f1 builds as in HANDOVER_G.
- ptx facts: casfast-h1 = casfast-g2k; h1 vs g2 differ only in KI3 (168 regs/208 B vs 80/400) plus the out-of-line pt_i_sums_
  copy (132 vs 136 B spill). h3 level kernel 92 regs, 0 spill, 0 barriers; surface kernel 28 regs; today's point ice_dg kernel
  255 regs, 100 B spill.
- Host results (cpunofma unless noted; all GUARD OK):
  - h1 (h1_hostgate.sh): twins exact; host pairs g2 vs h1 IDENTICAL on pc32 forced, pc32 default, rce 4 ranks, bx, rn52, sy.
  - h3 (h3_hostgate.sh, h3b_hostdgck.sh; logs in $SCRATCH/monc/runs/casim23/d0logs): CASIMPT_DGCK new vs old
    identical on pcf, pcd, rce 4 ranks, sy, clc1, the lon subset (l_psacw, l_pgacw, l_psaut off); multicore identical; SAB_DG
    differs in pidep only, at 20 of 20 steps, in both sum and hash; host pairs h1 vs h3 IDENTICAL on 6 cases with diagnostics every
    step; twins exact.
  - Caveat: piacw is never non-zero in these cases and pgacs is off in pc, so those two copies are tested only as zero-stays-zero.
  - clc1 (clear10, chunk 1): the phase G DIFFER was only the NONZERO check with 0 diag files (3 steps < diag interval 25); dump
    and snapshot identical. Fixed with diag_writer_interval=1 (g_mkjob.py nzcheck asserts this now). The qv change at z=0 in
    these runs comes from MONC lowerbc, not CASIM.
- Fast maths (H2, h2_fmprobe.sh; outputs $SCRATCH/tmp/h2fm): -gpu=fastmath and -fast change NO device code
  (the f64 code has no __nv_ calls). -Mfprelaxed does: casim_warm_pt div.rn.f64 1174 -> 18, rcp.rn.f64 76 -> 890; it changes 39 of
  156 objects, including dynamics (fftsolver_gpu, gpu_lowerbc, gpu_physics, gpu_smagorinsky, gpu_tendency, gpu_viscdiff,
  saturation) and host code. Control casfast-h1 vs casfast-g2k: 0 of 156 differ.
- Tools added in phase H (all in $W = $SCRATCH/gpules/models/monc_casim23): h_mkjob.py (writes the h_* drafts),
  h_kern.py (g_kern.py + per-layout casim.F90 tables cm0/h3/h3off/h3a/h3aoff, UNMAPPED/AMBIGUOUS failure, rows ice_dgs, ice_dgl,
  DG, DG+UNP; equals g_kern.py on g1/g2k/bx runs), run_chk.sh `chk dgcmp`, h3_dgsched.sh (called from e1_schedcheck.sh),
  build_s23.sh case s23x-casfm2*, h1_hostgate.sh, h3_hostgate.sh, h3b_hostdgck.sh. Backups *.bak_wH*.

## Queued runs (1-GPU short; jobs/h_*.job; pass conditions in each header; run dirs $SCRATCH/monc/runs/casim23/gpu/h*). Estimate 0.4-0.7 GPU-h.
Queued 10 Dec 2026 by worker H (spool short, `monc_casim23 par jobs/<job>.job`); logs $G/spool/logs/<task>.out, run logs jobs/h_*.log.
| task | job | pass condition (stated before the run) |
|---|---|---|
| 20_00745_3304 | h_tim (8 nsys) | Interleaved pc m0: g2, h1, h3, fm2, x2. Tool h_kern.py, median-based. h1 ANCHOR: g2 KI3 reproduces g_tim within 3% (1.270-1.353 ms, both g2 runs); then h1 KI3 within 0.972-1.074 ms (g2k 1.023 +-5%), else h1 KI3 judged vs g2 in-task (expected about -22%); h1 CASIM total below g2 in both pairs; other kernels within 5% of g2 (reported). h1 fails: -DCASIM_GPU_KI3RT back to default in a follow-up. h3 ANCHOR: h1 ice_dg within 3.83-3.98 ms in both h1 runs (else judge h3 vs h1 in-task only); DG (ice_dgs + ice_dgl) <= 1.0 ms/step and DG+UNP not above h1 in both pairs; other kernels > 0.2 ms within 5% of h1, smaller within 0.05 ms absolute; CASIM total below h1 in both pairs. DG > 1.0 with the total below h1 = "prediction missed, kept"; total at or above h1 in either pair: CASIM_GPU_NO_DGPT becomes the default in a follow-up. fm2 report-only, per kernel, and only if h_fma's step-1 vacuity check shows the flag had an effect. |
| 21_00746_1072 | h_pairs (36) | nofma, all IDENTICAL with NONZERO OK and chk PASS: (a) h1 vs g2 point pc, pcf, rce, rcef, sy3f, pcdt, bx, rn52; (b) clc1 (chunk 1, diag every step): g1 vs g2 and g2 vs h1, with "active 0 points" lines in both runs; (c) h1 A-vs-A pc; (d) h3 vs h1 with diag every step on pc, pcf, rce, clc1, bx; h3 A-vs-A pc; h3 column vs h3 point pc. |
| 21_00747_6312 | h_twin (5) | h1 twin pc vs column lines identical digit for digit (100 steps). Sabotage h1sl: worst rel >= 1e-9 at each of 20 steps while column <= 1e-11, every CASIMPT_FAULT line qi+qs+qg > 0, step-1 CASIMPT_FAULT line = host (entry 17703 of 35406, (k,c) 40 555, qs 7.4328E-08). Restart h1_rs_pcdt BITWISE_EQUAL, NONZERO OK, chk act "2 1". |
| 21_00748_5937 | h_dgck (10) | dgcmp (same-flag builds only, sorted lines, > 0 lines, CASIMPT_DGLON in both, >= 1 non-zero field per step): h3bck vs h3bock IDENTICAL (count, sum, hash) on pc, pcf, lon subset (pgacw, psaut "unallocated" lines present) and clc1 ("active 0 points" present). SAB_DG vs h3bock on pc: pidep lines differ at every step, all others identical. Column vs point (h3bck, pc): IDENTICAL expected; a difference is a FINDING (the column dg kernel is untouched), not noise. |
| 22_00749_0347 | h_fma (10) | Gates: FMA h1 A-vs-A pc and bx IDENTICAL; casfm2 A-vs-A pc IDENTICAL (determinism). Report-only: casfm2 vs FMA h1 at 1 step (max rel per field) and 100 steps (domain means q_2..q_11, th, qv). VACUITY: identical at step 1 = "flag had no effect, gain not measured". |

## How to check the results
- `grep -h GUARD jobs/h_*.log` (any FAIL invalidates that run); `grep -h "PAIR\|NONZERO\|chk_\|CASIMPT_NQ\|RESTART_TEST" jobs/h_*.log`.
  An A-vs-A control that differs on the all-GPU path means nondeterminism: tell the lead at once.
- DGCK: `bash run_chk.sh dgcmp <runA> <runB> [pidep]` (RC = runs/casim23/gpu) reprints the summary; on a FAIL, diff the sorted
  `grep -a '^CASIMPT_DGCK'` lines to see which field and step; the hash column shows any changed bit even when the sum agrees.
- Timing: `python3 h_kern.py <runs...>` on the hns_* nsys dirs (layout from the build name; UNMAPPED/AMBIGUOUS = stop and fix
  the table, never guess). Apply the h_tim header rules exactly as written, anchors first.
- FMA and fastmath report-only: f1_snapdiff.py (needs radar_env python for netCDF4). Word as REPORT_D s.7.2.
- Sabotage h1sl: compare the per-step worst rel of h1tg_sl_pc with h1tg_pc_col; check the CASIMPT_FAULT lines.
- Schedule check of any new build: build_s23.sh runs e1_schedcheck.sh, which now includes H3DGSCHED.

## Open questions and risks
- Fast maths scope: the user asked for fast maths "for CASIM". The only flag that changes device code (-Mfprelaxed) also changes
  dynamics and host code (39 of 156 objects). A CASIM-only option needs per-file flags (CASIM sources only); not built. Any
  acceptance is by ensemble statistics vs r295pc_cpu_s0-s5 with the lead's OK first; no decision in phase H.
- Deferred multi-rank GPU pair: still no multi-rank GPU run of the point path. With h1 the device pt_nq is no longer read by
  default (only with -DCASIM_GPU_KI3RT), but the read-back at init stays; the h3 level kernel and the DGCK lines on several GPU ranks
  are also untested (host rce 4 ranks only).
- Unpack kernel uncoalesced (DESIGN_D s.12 "Not in this change"): casim_point_chunk's unpack is one thread per column with the
  warm dg copies inside, the same form as the old ice_dg. That uncoalesced access is the cause is a hypothesis (one thread per
  column at ~10^4 threads is as likely). It could get the same split once h3 is measured; its kls-1 source term makes the bitwise
  argument harder. The DG+UNP row of h_kern.py tracks it.
- piacw/pgacs dg copies tested only as zero-stays-zero (no case here makes piacw non-zero).
- CASIMPT_DGCK sums are not comparable across builds with different flags or commits (the host 220e377+dirty and 92ad709 sums differ in
  the 15th digit while new and old agree within each); dgcmp compares same-flag builds only.
- From phase G, still open: the FMA column-vs-point process kernel for qi/ni; ice_dg +3-4% and bx K0/pack items from f1; na=0
  chunks only via clear10 chunk 1; host-pair "GUARD FAIL" wording; warm sedimentation off aborts on the gpu-casim path; ice_dg is
  paid in every run (no run-time dg off).
- Rule (PLAN): never edit a file that a queued or running job reads. Until the five tasks finish: no edits to run_chk.sh, run_pair.sh,
  run_tcase.sh, run_par.sh, jobs/h_*.job, or the builds they name. jobs/h_clc1.job.draft is superseded: never queue it (it reuses
  the tag g2_g1pt_clc1h). The drafts are kept as jobs/h_*.job.draft.v1-v4.

## Next steps
1. Wait for 20_00745_3304, 21_00746_1072, 21_00747_6312, 21_00748_5937, 22_00749_0347 (a 1-GPU short worker is needed).
   Judge the batch with an advisor review on the raw outputs; write it into REPORT_D s.9.
2. h1: if its pairs pass and its total is below g2, h1 stays the default; record KI3 back at the f1 cost.
3. h3: kept if every gate (h_pairs (d), h_dgck) passes and the h_tim rule holds; else CASIM_GPU_NO_DGPT default in a follow-up commit.
   A column-vs-point DGCK difference is a finding to explain before anything else.
4. Next in the ice cost plan, re-ranked from the h_tim table: unpack kernel split (same pattern, after h3 is judged);
   registers/occupancy in KI1a-c/KI2; sedimentation level range.
5. Fast maths: report the measured casfm2 gain (if not vacuous) and the scope finding to the user through the lead; a CASIM-only
   per-file flag build only if the user wants it.
6. Deferred: multi-rank GPU pair (incl. h3 and pt_nq read-back), hero-build gate before merge, tiled ice 256^2/512^2, bomex 512^2,
   regress_casim guard, generated slot table, dg gating option, warm sed-off fix.
