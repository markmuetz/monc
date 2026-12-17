# HANDOVER_E: phase D judged correct (E0); point-path schedule regression found and fixed (3e8b8cc); re-timing and full pair set queued

Written 10 Dec 2026 ~11:00 UTC by team E (orchestrator). Next team: read this, then PLAN.md, REPORT_D.md, REVIEW_E0.md, LOG.md from "[orch E]" on (advisor reviews E1a/E1b are summarised there), DESIGN_D.md s.10, then the results below.

## State
- Branch / commit: gpu-casim-s23 @ 3e8b8cc (worktree $SRC); pushed: no (9f05f2f is the last pushed commit). 3e8b8cc = explicit "gang vector" on the 20 "!$acc parallel loop collapse(2)" directives of casim_warm_pt.F90 (19 compiled; one under #ifdef CASIM_GPU_FUSED), plus a comment. Push when the lead asks.
- E0 verdict: phase D (ice, option 22222, 1b97fb9/b4d5ecd) correct on the GPU: 23 pairs IDENTICAL with A-vs-A controls, twcmp 9/9 (point twin lines = column twin lines), sabotage IA/IC caught, restart BITWISE x2, GUARD OK everywhere (REPORT_D.md, REVIEW_E0.md). Forced-substep GPU-vs-host column twins "reproduced on the host in kind, frequency and size" by the 1-ULP qs/qsi reproducer (d1_pc32_uqsbf, d1_rce1_uqsbf); two GPU tail events of sth/sq1 (steps 280861, 280877) not individually reproduced. d1_qsat: device saturation functions differ from the host in ~1 value in 17 (nofma), 1-2 ULP mostly.
- E1 cause: from 4ce8557 the run-time pt_nq bound made nvfortran schedule every point loop "gang collapse(2)" with the inner per-point copy loops vector(128): one point per 128-thread block, privates in shared memory, a barrier per kernel. This made every point kernel 10-25x slower (warm bomex 64^2 m0 1.73 -> 13.2 ms/step; ice m0 254 ms/step = column kernel 253-275). Results unaffected (advisor E1a). Shown statically (-Minfo, e1_minfo/); the timing proof is e1_tim.
- Fix 3e8b8cc checked on the host: -Minfo 19/19 "gang, vector(128) collapse(2)", no inner vector, no shared memory; ptxinfo 0 spills, 0 smem, barrier only in K1 (na reduction); registers max 200 nofma / 194 FMA; stack per thread up to 880 B (was 496; privates now in local memory). Host twins exact on s23x-cascpu-e1 (pc32 13-14x2, rce 5x2 4 ranks, synthetic 13x2, bomex 64^2 100 steps) and multicore s23x-mc-e1 (pc32, rce forced).
- Build gate: build_s23.sh adds -Minfo=accel and runs e1_schedcheck.sh after casacc/casfast GPU builds (rc=5 refuses the build): fails on gang-only point loops, inner vector loops, shared memory, spills, barriers outside reduction kernels, or a count of good loops different from the directives in the source (e1_nexpect.py). Fails on the d1 logs (73 lines). Only builds named s23*-casacc*/s23*-casfast* and casim_warm_pt_step are gated: record for the merge (hero/merge builds are not gated).
- Builds (monc/build, 3e8b8cc, gate OK): s23x-casacc-e1 (nofma), s23x-casfast-e1 (FMA), s23x-casacc-e1ta (-DCASIM_GPU_TEST_TIDYALL); host s23x-cascpu-e1, s23x-mc-e1. Per-kernel ptxinfo: <build>/ptxsum.txt.
- Other changes: run_d1sub.sh nsubseds now ceiling((dt/nsubsteps)/max_sed_length) (was wrong with process substeps); e1_kern.py (CASIM ms/step from the nsys csv, mean and median-based); e1_twsum.py (twin worst/nover per field); e1_ptxsum.py.
- DESIGN_D.md s.10 "E1 ice cost plan": per-kernel regs/stack/occupancy (KI1a/c 0.12, KI1b/KI2 0.19), ~4-5 GB/step traffic (not the limit), 112 rate slots, ranked fix plan with gates.

## Queued runs (1-GPU short, ~0.7-1.0 GPU-h; jobs/e1_*.job; logs jobs/e1_<x>.job.<task>.<n>.log; run dirs $SCRATCH/monc/runs/casim23/gpu/<run>). The job headers still say "DRAFT (not queued)": wrong wording only, left unedited because the files were queued.
| task | job | pass condition (stated before the run) |
|---|---|---|
| 20_00734_8829 | e1_tim | FMA s23x-casfast-e1: A-vs-A e1f_det_pc_pt IDENTICAL (gate); e1f_colpt_pc REPORTED (sizes per field if it differs; FMA contraction may differ between the paths). Timing reported: nsys bx64 m0, pc m0, pc m1 twice each, pc col once; tcase pc m0/m1 twice, col once; CASIM ms/step mean and median (e1_kern.py). Expected bx64 m0 back to ~1.7-2 ms/step |
| 21_00735_2329 | e1_pairs | nofma e1: pc, pcf, rce, rcef column vs point with A-vs-A controls of both paths (rcef point control new), mask 0 vs 1, e1-point vs d1-point on pc: IDENTICAL, NONZERO OK (d1 lists), GUARD OK; chk act as in d1 |
| 21_00736_7108 | e1_pairs2 | nofma e1: pcdt (chk act "2 1"), sy, sy3f, syta (e1ta build) with controls; warm rn, rn52, bx with point A-vs-A controls: IDENTICAL, NONZERO OK, GUARD OK |

## How to check the results
- `grep -h GUARD jobs/e1_*.log` (any FAIL invalidates that run); `grep -h "PAIR\|NONZERO\|chk_act" jobs/e1_*.log`. An A-vs-A control that differs on the all-GPU path = nondeterminism: tell the lead at once.
- e1_d1pt_pc links the fixed point path to the d1 point path at the default setting only; other settings are linked through the column kernel of the same build. Word it that way.
- Timing: `python3 e1_kern.py <nsys dir>` on e1ns_*; compare with C2's 1.73 ms/step (bomex m0) and the column 253-275 ms/step (three column runs incl. e1ns_pc_col). If bx64 m0 is well above ~2 ms/step, a second cause is open: the 880 B local-memory stack is the prime suspect.
- Not rerun on 3e8b8cc: GPU twins, sabotage, restart (carried over by point = column bitwise; the schedule cannot affect a restart). Say "not rerun", not "passed".

## Next steps
1. Judge e1 (advisor review on the raw outputs). If bx64 m0 recovers: write the e1 result into REPORT_D (or a REPORT_E), ice cost per kernel on the fixed schedule.
2. Ice cost, in order (DESIGN_D s.10; each with host twins exact, multicore, schedcheck, GPU pairs bitwise vs e1 point, plus its own check): compile-time slot count (NQ=6 / NQ=12 via fpp) to remove the local-memory stack (stack <= 304 B); registers/splits in KI1a-c and KI2; column mask for sedimentation; zero only the conditional ws_pr slots; keep KI3's sums literal.
3. Deferred: FMA point-vs-column (if it differs), multi-rank GPU pair, bomex 512^2 m1/fused, tiled ice case 256^2/512^2, regress_casim guard, generated slot table.
