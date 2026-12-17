# HANDOVER_D: ice CASIM point kernels (option 22222), CPU stage done and verified; GPU checks queued

Written 10 Dec 2026 ~09:30 UTC by team D (orchestrator). Next team: read this, then PLAN.md, DESIGN_D.md, REVIEW_D1.md (with Follow-ups 1-2), REVIEW_D2.md, LOG.md from "[orch D]" on, then the results below. Phase C/C2 (warm) was verified correct in D0: REPORT.md, REVIEW_D0.md.

## State
- Branch / commit: gpu-casim-s23 @ b4d5ecd (worktree $SRC); pushed: no (9f05f2f is the last pushed commit). Commits since: ffa5fbb (init error), 4ce8557 (run-time nq = 6 + nice), 879de69 (ice on the point path), 1b97fb9 (ice dg slots 9-28, graupel surface rate, collection kernel split in 3), b4d5ecd (test switch -DCASIM_GPU_TEST_TIDYALL only; default unchanged). Push when the lead asks.
- Builds (monc/build): s23x-casacc-d1 (nofma acc, 1b97fb9), s23x-casfast-d1 (FMA production, 1b97fb9), s23x-casacc-sabia / -sabic / -tidyall (b4d5ecd, test -D flags), s23x-cascpu-d1 / -d1cnt (host cpunofma at clean 1b97fb9). qsat_test/ binaries qsat_ref, qsat_nofma, qsat_fma. Outside the branch: worktrees casim-s23-qsulp / casim-s23-qsiulp (ULP reproducers, uncommitted).
- Done and verified on the host (advisor REVIEW_D2 checked the raw outputs):
  - Point vs column twins (cpunofma) exact on every CASIM field: RCE295_pcool crop c32 (1x2 default, 13x2 forced), rce_casim sp_rce2 (1x1, 5x2), 300 steps; NaN workspace; mask 1; multicore (ACC_NUM_CORES=4); synthetic chunks; clean build at 1b97fb9 (c6f, c6sy). Only `dis`/`dis_th` (uninitialised subgrid storage CASIM never writes) ever differ.
  - Ice dg pairs bitwise (slots 9-28 + warm); piacw and pgacs are zero in every run (structurally: Eff=0, l_pgacs off). The slot table was checked through the sums (exact twins) and rate diagnostics (bitwise pairs), not entry by entry; nine ice rates have no dg (raci, gacr, gaci, sagg, sbrk, ihal, gshd, homr, gdep) and are checked through the state only; the slot table and lists are hand-written (equal to gpl_* entry for entry, advisor), not generated as DESIGN_D s.3.2 said.
  - Sabotages IA-IH caught (IC ensure_saturated and IH sigevap gate only on the synthetic chunk). Snow tidy2 (counter 42) is never hit naturally; exercised only with -DCASIM_GPU_TEST_TIDYALL (l_tidy_negonly=.false.), exact.
  - dt crossing: cfl_dtmmax=0.9 from the c32 crop gives nsubseds 2 for 280801-280824, 1 from 280825; host restart at 280810 BITWISE.
  - qsi-ULP host reproducer (1 in 16 Qisaturation results +1 ULP): worst casim rel pc32 1.3e-12, rce 1.6e-12 (sth).
  - Warm re-check after the nq change: host twins exact (rce noice 1x1/5x2, bomex, bomex NaN).
  - ptxinfo 1b97fb9: 21 kernels, 0 spills; the three collection kernels 170/154/186 registers (nofma), up to 194 (FMA); all others <= 122; max stack 496 B. Deviation from plan rule B4 (>128 registers): accepted by the advisor for the correctness batch; tune after timing.
- Ice baseline (20_00724_7866, old column kernel, s23x-casfast ffa5fbb, full r295pc_cpu_s4 dump_280800 100x100x99): 261 ms/step timestepping; casim_column_kernel 253 ms/step = 25.3 us/column = 258 ns/point; CASIM 94.7% of GPU kernel time; ice_dg 4.5 ms/step; substeps 1x2, dt 2.29-3.65 s; 34.2% of points active (point mask).
- Advisor reviews: REVIEW_D0 (+FU1), REVIEW_D1 (+FU1, FU2), REVIEW_D2. Points still open: should-fix items noted in REVIEW_D2 that went into the report list (above); deferred timings (below).

## Queued runs (1-GPU short, ~1.8-2.0 GPU-h; jobs/d1_*.job; logs jobs/d1_<x>.job.<task>.<n>.log; run dirs $SCRATCH/monc/runs/casim23/gpu/<run>)
| task | job | pass condition |
|---|---|---|
| 20_00725_4469 | d1_pairs | 12 all-GPU pairs (pc 1x2, pcf 13x2, rce 1x1, rcef 5x2 column vs point with A-vs-A controls of both paths; mask 0 vs 1) each IDENTICAL (dump, snapshots, diag), NONZERO OK (per-case list from the host dgc run), GUARD OK x2; chk act nsubseds pc 2 / pcf 2 / rce 1 / rcef 2; d1sub on column controls |
| 20_00726_5170 | d1_pairs2 | pcdt (dt crossing) col/pt controls + colpt, synthetic controls + colpt, sy3f, syta (tidyall build): IDENTICAL, NONZERO OK, GUARD OK; chk act "2 1" on pcdt point runs |
| 21_00727_2577 | d1_twins | GPU-vs-host twins rce and pc, point and column: chk twcmp point TWIN lines == column TWIN lines digit for digit; GUARD OK; chk act; d1sub |
| 21_00728_2867 | d1_twins2 | rcef, pcf, pcnan (vs pcf_col), sy, sy3f, syta twins: twcmp identical; ws_nan=T present; GUARD OK |
| 22_00729_9199 | d1_rs | rs_rce (sp_rce3) and rs_pcdt (restart at 280810 across the dt change): RESTART_TEST BITWISE_EQUAL, NONZERO OK, GUARD OK; chk act 2 and 1 seen in rs_pcdt A and B; regress_casim reported only |
| 22_00730_2281 | d1_qsat | reported: last-bit difference counts device vs host for Qsaturation and Qisaturation, nofma and FMA (identifies the device function behind the warm substep twin flips) |
| 23_00731_6926 | d1_sab | expected FAIL: IA (gacw eff) on pc32 and IC (ensure_saturated) on the synthetic chunk, well above the column-twin round-off at the same steps |
| 24_00732_9873 | d1_warm | 3 warm column-vs-point pairs (rn, rn52, bx) IDENTICAL, NONZERO OK on the d1 build |
| 25_00733_2964 | d1_tim | GUARD OK; CASIM ms/step (full nsys csv, sum of casim.F90 + casim_warm_pt.F90 kernels per solve_modes instance) for column, m0, m1 on the full pcool dump, and warm bomex 64^2 m0 vs D0's 1.76 ms/step; reported, not a gate |

## How to check the results
- First `grep -h GUARD jobs/d1_*.log`: any GUARD FAIL invalidates that run.
- Pairs: `grep -h "PAIR\|nonzero\|chk act\|D1SUB" jobs/d1_pairs*.log`. A-vs-A control that differs on the all-GPU path = run-to-run nondeterminism: tell the lead at once.
- Twins: `grep -h "chk twcmp\|ws_nan" jobs/d1_twins*.log`. Rule (stated before the runs): point twin lines identical to column twin lines = PASS whatever the size; any different line = fault in the point path. GPU-vs-host sizes are judged once, for the column kernel, against the qsi/qs-ULP reproducer (flip = few points, number fields, size varying step to step; fault = steady error at many points or mass fields dominant).
- Restart: RESTART_TEST and chk act lines in jobs/d1_rs*.log.
- Timing: full stats_cuda_gpu_kern_sum.csv in the nsys run dirs; per point, per column, pack/unpack and set-up shares; compare with the 253 ms/step column baseline.

## Open questions and risks
- Registers: three collection kernels at 154-194; tune (split further or reduce live state) after the timing if they dominate.
- ws_pr traffic at high activity (34% active on the full pcool state) may cost more than the arithmetic.
- Deferred timings: bomex 512^2 m1 and fused; an ice case tiled to 256^2/512^2 (m0, m1).
- RCE295_pcool test states are crops (seam transient): fine for twins and pairs, not for statistics or timing (timing uses the full dump).
- Host 4-rank rce_casim run-to-run nondeterminism (column vs column x_cc300 DIFFER, olqbar/olzqbar first): the lead's defect, not team D's; all phase D pairs use 1 rank.
- Snow tidy2 exercised only under the test switch; qtidy snow branch never hit by a real case.

## Next steps
1. If all pass: write REPORT_D.md (correctness with the wording above, ice cost vs the 253 ms/step baseline, ptxinfo, register deviation, qsat result), advisor review 3 on the diff and numbers; then register tuning / deferred timings as the lead decides; push gpu-casim-s23 when the lead asks.
2. If any fails: GUARD lines, then the A-vs-A controls, then twcmp (which twin line first differs, which field), then the host twin of the same configuration on s23x-cascpu-d1.
