# HANDOVER_I: sedimentation skip (i1) committed after host gates; one GPU batch queued

Written 11 Dec 2026 by team I2 (worker I2). Team I stalled 10 Dec 23:58 UTC without a handover; team I2 finished phase I.
Next team: read this, then PLAN.md, DESIGN_D.md s.13, REVIEW_I2-I6.md, LOG.md from "[worker I2]" on, then the results of the batch.

## State
- Branch gpu-casim-s23 @ **a82aedf** (worktree $SRC). Not pushed.
- a82aedf = i1, the sedimentation skip (DESIGN_D s.13): pt_sedskip in casim_warm_pt_rt.inc; K3a and K3b `cycle` at points that are
  inactive (K1 mask), have every hydrometeor slot of ws_q zero, and have no ws_fo flag at k (K3a) or at k and k+1 (K3b, k > 1 only).
  Evaluated every sed substep; nothing cached. Content = i1_sedskip.diff exactly (advisor checked `git diff 92ad709 a82aedf`).
  - -DCASIM_GPU_NO_SEDSKIP gives today's (h3) kernels: per-kernel SASS/ptx identical to h3b, 113/113 (i1_offcmp.py).
  - -DCASIM_GPU_FAULT_SEDSKIP_FLUX (K3b drops the k+1 term) and -DCASIM_GPU_FAULT_SEDSKIP_LEVEL1 (drops the emptiness test) are sabotages.
  - Under CASIM_GPU_COUNT: counters 52 (K3a skipped), 53 (K3b skipped), 54 (SAB_SED wrong skips), 55 (K3b skipped with te /= 0).
- Builds at a82aedf (monc/build; all rc=0, SCHEDCHECK OK, H3DGSCHED OK): s23x-casacc-i1 (nofma), s23x-casfast-i1 (FMA),
  s23x-casacc-i1cnt (+CASIM_GPU_COUNT), s23x-casacc-i1sab (+CASIM_GPU_FAULT_SEDSKIP_FLUX +CASIM_GPU_COUNT). They equal the dev builds (92ad709+dirty) per object,
  stripped SASS + host disassembly: casacc-i1d = casacc-i1 and casfast-i1d = casfast-i1, 245 objects (156 with device code), 0 differ;
  control casacc-i1 vs i1cnt differs in casim_warm_pt and casim.o (i2_objcmp.sh, d0logs/i2_objcmp.sum). Plain cmp of .o differs
  everywhere (debug info, build paths): do not use it.
- ptx: K3a 106 regs / 288 B stack, K3b 122 / 192, 0 spills (= h3b). pt_sedskip inlined.
- Dev builds kept: s23x-cascpu-i1d, -i1doff, -i1dcnt, -i1doffcnt, -i1dsab, -i1dsab2, s23x-mc-i1d, s23x-casacc-i1d/-i1doff,
  s23x-casfast-i1d/-i1doff.

## Host gate (cpunofma; verdict from d0logs/i2_post2.sum, advisor REVIEW_I5: PASS, pre-commit OK)
- The earlier host gates i1_hostgate.sh (prefix i1, killed at the 90 GB cgroup) and its relaunch (prefix i1r, stopped by the lead 11 Dec)
  are INVALID: `cs()` did `shift 5` before `AR[$1]=...`, so every case ran with no case arguments (no ckpt, no forced substeps, no
  cfl_dtmmax, no chunk 1), from step 0. Logs and run dirs kept. RUNCHK fails on them (negative control, i2_post.sum).
- i2_hostgate.sh (new; MAXJ 10, timeout per run, preflight of every ckpt): 42 runs, 6 min. RUNCHK per run: restart line, header carries
  every case argument, first/last CASIMPT_ACT step = S0+1/S0+N, dump and step-1 snapshot present, no NaN, nsubseds as expected (pcdt 2 then 1).
  The raw i2_hostgate.sum shows two checker bugs (6-digit snapshot names for steps < 100000; 4-rank counter lines interleave), fixed
  without rerunning MONC in i2_post2.sh (sed on the as-run functions, asserted).
- Results: 42/42 RUNCHK OK; 11/11 skip vs no-skip pairs IDENTICAL (pcf, pcd, rcef 4r, rce 4r, bx, rn52, sy, pcdt 300, clc1; non-count pcf,
  bx); A-vs-A pcf, pcdt IDENTICAL incl. all counters; counters equal except 9, 10, 45, 52, 53, 55 (all in the stated set); activity
  (pcf K3a 63.5%, K3b 62.8% skipped; c55 3204 pcf, 6746 rcef; c52 = 0 where nsubseds = 1); m0 = m1 (pcf, pcd); multicore = serial
  ("-acc=multicore build, 4 cores requested": no thread count logged); twins exact (pcf 100, rcef 20 rank 0's subdomain only, sy 10,
  bx 100); SAB_SED caught (pcf, pcd, rn52; CNT(54) > 0 from step 1 = the twin's non-exact steps); SAB_SED2 caught (pcd, pcdt),
  IDENTICAL on rce, bx as expected (nsubseds 1).
- Byte level (REVIEW_I5 P1, new bcmp.py): every host pair above plus the R2 diag pairs (i1hd_pcf/pcd/bx, diag every step, psed*,
  surface_precip) byte-identical, 19/19 (d0logs/i2_bcmp.sum). The advisor ran bcmp on the 18 phase H GPU pairs: 18/18 byte-identical.
- Not shown on the host: C3(c) (surface precip changes under SAB_SED): no host sabotage run wrote diagnostics. In the GPU batch.

## Queued (1-GPU short, `monc_casim23 par jobs/<job>.job`; pass conditions in each header; run dirs runs/casim23/gpu/i1*). 0.4-0.65 GPU-h.
| task | job (sha1) | content |
|---|---|---|
| 20_00795_3906 | i2_tim (a9b3628b) | 8 nsys: pc m0 h3, i1, h3, i1 (FMA) + bx report-only. i_kern.py layout i1, median-based. Anchor h3 K3a/K3b within 3% of h_tim (else in-task only); i1 K3a+K3b below h3, others within 5% (> 0.2 ms) / 0.05 ms, total below h3 in both pairs, else -DCASIM_GPU_NO_SEDSKIP default in a follow-up. Prediction K3a+K3b <= 1.6 ms. |
| 21_00796_4498 | i2_pairs (278da267) | i1 vs h3 point, diag every step, on pc, pcf, rce, rcef, sy3f, pcdt, bx, rn52, clc1; m0 vs m1; A-vs-A; column vs point; i1 vs i1cnt (pcf, bx); count runs + icnt act/te. "bcmp same" after every pair. |
| 21_00797_2410 | i2_twin (52fb16a1) | twin pc point vs column (twcmp); SAB_SED twin (icnt sab); SAB_SED diag pair i1_sabpr_pc (bcmp vdiff surface_precip, psed); restart pcdt (BITWISE_EQUAL + bcmp dump). **The spool marks this task failed by design**: the SAB pair returns EXIT 1 (DIFFER). |
| 22_00798_7870 | i2_fma (e17372b9) | FMA A-vs-A pc, bx; FMA pair i1 vs h3 on pc; bcmp. |

## How to check the results
- `grep -h GUARD jobs/i2_*.log*`; `grep -h "PAIR\|NONZERO\|chk_\|icnt_\|bcmp_\|RESTART_TEST\|CASIMPT_NQ" jobs/i2_*.job.<task>.*.log`.
- A pair counts as IDENTICAL only with PAIR IDENTICAL **and** bcmp_same PASS (the pair tool compares values: +0 = -0, and its diag check
  treats NaN = NaN). PAIR IDENTICAL with bcmp FAIL = gate not met, a finding to explain. Restart: BITWISE_EQUAL is value-based; with
  bcmp_dump PASS it is byte-identical.
- SAB pair: vdiff surface_precip FAIL with psed PASS = C3(c) not shown in 300 steps (report only); both FAIL = pair void.
- An A-vs-A that differs on the all-GPU path means nondeterminism: tell the lead at once.
- Timing: `python3 i_kern.py <hns runs>` (layout from the build name; UNMAPPED/AMBIGUOUS = stop and fix the table). Rules in the i2_tim
  header, anchors first. No wall or model-level gain may be quoted from 20-step nsys runs.
- Never edit, until the tasks finish: jobs/i2_*.job, bcmp.py, run_bcmp.sh, run_icnt.sh, run_pair.sh, run_tcase.sh, run_par.sh, run_chk.sh,
  run_rsck.sh, i_kern.py, and the builds casacc/casfast-i1, casacc-i1cnt, casacc-i1sab, casacc/casfast-h3b.

## Tools added in phase I2 (all in models/monc_casim23)
i2_hostgate.sh (+ d0logs/i2_hostgate.sh.asrun), i2_post.sh, i2_post2.sh, bcmp.py + run_bcmp.sh (job line "bcmp same|dump|vdiff <tag>"),
i2_objcmp.sh, i2_mkjob.py (= i_mkjob.py + bcmp lines + SAB pair). run_icnt.sh act fixed (backup .bak_wI2): totals were
nsubsteps*nsubseds*points, but CASIMPT_ACT points is already summed over substeps; now per-step sums over all lines and ranks.

## Open points and risks
- Earlier "bitwise" pair results (phases C-H) were value comparisons; the advisor's bcmp on the 18 phase H GPU pairs found them
  byte-identical too. Older phases are not re-checked.
- run_pair.sh's diag comparison uses array_equal(equal_nan=True); bcmp now covers this for i2 pairs.
- Multicore check: thread count not logged.
- From REVIEW_I1/HANDOVER_H, still open: no multi-rank GPU run of the point path; piacw/pgacs dg copies only zero-stays-zero; long-run
  wall check (hundreds of steps, no nsys) before any model-level speed-up; fast maths is a whole-build flag (no CASIM-only option).

## Next steps
1. When 00795-00798 finish: advisor review on the raw outputs; write REPORT_D s.10 (i1 verdict). If i1's total is not below h3 in both
   pairs, make -DCASIM_GPU_NO_SEDSKIP the default in a follow-up commit.
2. Phase J is not defined yet. Per DESIGN_D s.13.8 and s.10 step 5 the next cost item is KI0 ws_pr zeroing (0.4-0.7 ms/step bound):
   design section first (a writer proof for each of the 112 slots, NaN-poison twin), advisor review, then code. Re-rank against the
   i2_tim table before starting (unpack split is the alternative).
