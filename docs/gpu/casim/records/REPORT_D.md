# REPORT_D: ice CASIM point kernels on the GPU (plan step 23, phase D), judged in E0

Team E (orchestrator), 10 Dec 2026. Code judged: gpu-casim-s23 @ 1b97fb9 / b4d5ecd (b4d5ecd adds only the test switch -DCASIM_GPU_TEST_TIDYALL), not pushed. Results: phase D spool tasks 20_00724 (baseline) and 20_00725..25_00733 (1 GPU each, A100-SXM4-40GB); host runs in LOG.md "[worker D]" and "[worker E]". Option 22222 (ice), casim_point_kernels=.true.; default .false. = the current GPU column path, unchanged. Advisor reviews: REVIEW_D2 (CPU stage), REVIEW_E0 (this batch), E1a/E1b (LOG.md "[orch E]" 10:3x-10:5x).

**Verdict: phase D correctness holds on the GPU (output correctness, the success condition). The speed of the point path at 1b97fb9 is not representative: a loop-schedule regression since 4ce8557 (section 3) slowed every point kernel 10-25x; the fix 3e8b8cc is being re-timed (tasks 00734-00736).**

**Update (phase F, section 6): 3e8b8cc judged correct on the GPU (29/30 pairs IDENTICAL; the one DIFFER is the report-only FMA point-vs-column pair, at contraction round-off after one step). Ice point path 12.9x faster than the column kernel (median-based); warm bomex 64^2 0.23 ms/step above C2.**

## 1. Correctness (GPU batch 00725-00733)
"Pair" = two all-GPU runs compared bit for bit (final dump, first snapshot, diagnostics every 25 steps, 300 steps). "Twin" = GPU CASIM against host CASIM every step, on host dynamics. All pairs and twins on the nofma build s23x-casacc-d1 (sabotage and syta on b4d5ecd test builds). Every run printed GUARD OK (76 lines, 0 FAIL).

| check | set-up | result |
|---|---|---|
| ice pairs column vs point | pc32 crop 1x2 (default), pcf 13-14x2, rce_casim 1x1, rcef 5x2, pcdt (dt crossing), synthetic chunk sy 1x2, sy3f 13x2, syta (tidyall build), mask 0 vs 1 | 20 pairs IDENTICAL (dump 0/44, diag 0/222), NONZERO OK per pair (lists from the host dgc runs of the same case and setting; 507 nonzero lines, none zero) |
| A-vs-A controls | both paths at pc, pcf, pcdt, rce, sy; column at rcef | IDENTICAL (all-GPU deterministic). No point control at rcef, sy3f, syta (added in e1) |
| warm pairs on the d1 build | rn (1x1), rn52 (5x2), bx | IDENTICAL, NONZERO OK |
| substeps reached the point path | CASIMPT_ACT recount (advisor) | pc 1x2; pcf 12-14x2; rce 1x1; rcef 5x2; sy3f 13x2 and 5x2; pcdt nsubseds 2 -> 1 at step 280825 |
| restart, point on | rs_rce (sp_rce3); rs_pcdt restart at 280810 across the dt change | RESTART_TEST BITWISE_EQUAL x2, NONZERO OK; chk act "2 1" in both A and B of rs_pcdt |
| twins: point lines = column lines | pc, pcf, pcnan (ws_nan=T, vs pcf_col), rce, rcef, sy, sy3f, syta | chk twcmp PASS in all 9 comparisons, digit for digit (3815 ... 130 lines) |
| sabotage IA (gacw eff) | pc32 twin, 20 steps | caught: 2.1-3.1e-8 every step, nover up to 113; column twin at the same steps 3e-14..1.5e-12 |
| sabotage IC (ensure_saturated) | synthetic chunk twin, default setting, 10 steps | caught at 280803-280807 (1.7-5.0e-8, nover up to 291); column twin there <= 1.2e-15. The branch is hit in 5 of 10 steps; in the other 5 the lines equal the column twin's |

Coverage limits (not caught by this batch): 1 rank only (nc smaller than the declared extent untested on the GPU); no pair on the FMA production build (one is in e1: A-vs-A gate, point-vs-column reported); snow tidy2 exercised only under the test switch; nine ice rates without a dg (raci, gacr, gaci, sagg, sbrk, ihal, gshd, homr, gdep) checked through the state only; pos5 never exercised; piacw and pgacs structurally zero; regress_casim still has no guard and bomex tolerance 2 at step 300. The warm d1w pairs carry no CASIMPT_ACT; rn52's substeps rest on case.mcf and C2. The slot table and process lists in ice_init are hand-written (equal to gpl_* entry for entry today), not generated.

### 1.1 GPU-vs-host twins (column kernel; point lines identical)
| run | worst rel | notes |
|---|---|---|
| rce 1x1 | 4.3e-13 | nover 0 |
| pc 1x2 | 1.5e-12 | sth nover <= 3 in 65 steps; host qs/qsi-ULP reproducer at this setting 1.3-1.6e-12 |
| sy, syta | 4e-15, 1.8e-14 | nover 0 |
| rcef 5x2 | 0.998 | sq7 cloud number, nover <= 29, all steps (as C2) |
| pcf 13x2 | 4.3e-2 | sq8; sq2 3.3e-2, sq3 1.7e-2, sth 5.0e-3; nover <= 24; 80 of 100 steps |
| sy3f 13x2 | 1.1e-5 | sq7 |

Forced substeps: reproduced on the host in kind, frequency and size by a last-bit change of the two saturation functions (1 ULP at 1 value in 16; host build d1-cascpu-qsboth, runs d1_pc32_uqsbf and d1_rce1_uqsbf, 100 steps). pc32 13x2 host vs GPU: sq2 2.6e-2 vs 3.3e-2, sq3 1.3e-2 vs 1.7e-2, sq7 3.5e-2 vs 3.3e-2, sq8 2.8e-2 vs 4.3e-2, with the same steps and the same mean point counts (e.g. sq3 7.9 vs 6.9); ice fields at round-off on both sides. rce 5x2: sq7 0.98 vs 0.998. The two largest GPU values of sth and sq1 (steps 280861 and 280877, 4-8 points, 6-26x the reproducer's largest) are not individually reproduced; the bulk agrees (sth 90th percentile 2.6e-7 vs 7.0e-8). "Reproduced", not "explained": the reproducer moves values up by 1 ULP only, and a quarter of the device differences are 2 ULP. The pre-existing column port shows the same twin lines. Acceptance (as for warm): host point-vs-column exact + GPU point-vs-column bitwise with controls; the GPU-vs-host twin is reported, not a gate.

### 1.2 Device saturation functions (d1_qsat, 137639 (T,p) values: RCE step-28801 points + a grid)
| build | function | values differing from host | ULP 1 / 2 / 3-15 / >15 |
|---|---|---|---|
| nofma | Qsaturation | 7769 (5.6%) | 5468 / 2253 / 48 / 0 (worst 5) |
| nofma | Qisaturation | 8681 (6.3%) | 6520 / 2123 / 36 / 2 (worst 38, at T=314 K, outside the ice range) |
| FMA (vs FMA host) | Qsaturation / Qisaturation | 891 / 411 | worst 3 / 2 |
Own host equals the reference host, so the difference is on the device. This names the functions behind the substep twin flips (both saturation functions, about 1 value in 17); the operation inside (exp is the candidate) is not identified, and the sign of the differences was not printed.

## 2. Cost (FMA s23x-casfast-d1, full nsys csv, all casim* kernels, per solve_modes instance; one run per row)
| run | steps | CASIM ms/step mean (median-based) | MONC timestepping ms/step |
|---|---|---|---|
| ice column, d1base (ffa5fbb) | 40 | 257.5 (243.1) | 261 (300 steps) |
| ice column, d1ns_pc_col (1b97fb9) | 20 | 275.1 (248.9) | 270.6 (50 steps) |
| ice point m0 | 20 | 253.9 (244.0) | 262.4 |
| ice point m1 | 20 | 449.3 (440.1) | 458.7 |
| warm bomex 64^2 m0, C2 (ffa5fbb) | 40 | 1.73 (0.98) | - |
| warm bomex 64^2 m0, d1 (1b97fb9) | 40 | 13.16 (11.65) | - |

- The two column figures differ by 7% (first-call cost over 20 vs 40 steps; medians 245 and 239 ms per call). Full RCE295_pcool 100x100x99 dump_280800, 34.2% of points active, substeps 1x2.
- Ice m0 equals the column kernel (~730 ns per active point); m1 = 1.77x m0 (2.9x more points through the masked kernels; m1 is a test mode).
- Ice m0 shares (ms/step): step_599 (sums, dg rates) 45.8; 795 (sedimentation fluxes) 37.4; 822 (apply, 2 launches) 24.3; 388 (K0) 22.3; 577 21.1; 645 20.2; 556 17.7; 478 15.6; 514 13.2; 535 8.9; others < 6; ice_dg 4.8; pack/unpack 1%. The three collection kernels (154-194 registers) are 16%.
- Warm: every point kernel 10-25x slower per launch than in C2 (K0 median 205 -> 2830 us); pack/unpack not (0.68 -> 0.74 ms/step).
These figures are for the regressed schedule (section 3) and are superseded by e1_tim when it lands.

## 3. The schedule regression (found in E1, static, -Minfo=accel)
- ffa5fbb (C2): every point loop "gang, vector(128) collapse(2)" (one thread per (column, level)); inner per-point loops with constant bounds stay seq; private arrays in local memory.
- From 4ce8557 (run-time pt_nq bound): every point loop "gang collapse(2)" only; nvfortran puts the vector level on the inner per-point copy loops (do iq=1,pt_nq and the constant 7..15 / 9..28 loops): one point per 128-thread block, privates in CUDA shared memory, one barrier per kernel. 4ce8557: 11/11 loops; b4d5ecd: 19/19.
- Results are not affected: only copy loops were vectorised, and the only reduction in the routine is the explicit integer na (advisor E1a). All phase D correctness results stand.
- Fix 3e8b8cc: explicit "gang vector" on the 20 collapse(2) directives (19 compiled). -Minfo: 19/19 "gang, vector(128) collapse(2)", no inner vector loop, no shared memory. Build gate e1_schedcheck.sh (run by build_s23.sh for casacc/casfast builds; refuses the build on a gang-only point loop, an inner vector loop, shared memory, spills, or barriers outside reduction kernels); it fails on the d1 logs (73 lines). Host twins on the fix exact (pc32 13-14x2, rce 5x2 4 ranks, synthetic 13x2, bomex 64^2, multicore pc32 and rce). Not rerun on the fixed build: GPU twins, sabotage, restart (carried over by point = column bitwise; the schedule cannot affect a restart).

## 4. ptxinfo
- d1 (1b97fb9, nofma): 21 kernels, 0 spills; collection kernels 170/154/186 registers (FMA up to 194), others <= 122; max stack 496 B; 19 of 21 point kernels with 1 barrier and 20-32 B shared memory (the schedule regression).
- e1 (3e8b8cc, nofma; s23x-casacc-e1/ptxsum.txt): 0 spills, 0 shared memory, barrier only in K1 (na reduction). Registers: K0 94, K1 56, K2e 106, K2a 108, K2b 88, K2c 101, KI0 130, KI1a/b/c 178/168/200, KI2 154, KI3 80; max 200 (FMA 194). Stack per thread up to 880 B (step_735 880, step_904 576, 630/754 512): privates now in local memory. Candidate second cost if e1 timing stays high.
- Register deviation from plan rule B4 (>128): KI0, KI1a-c and KI2 (130-200), 0 spills; accepted by the advisor (REVIEW_D2) for correctness, to be tuned after the e1 timing. Estimated occupancy (FMA, 128-thread blocks): KI1a/c 0.12, KI1b/KI2 0.19, warm kernels 0.25-0.56.

## 5. Open
- e1 re-timing and the full nofma pair set on 3e8b8cc: tasks 20_00734_8829 e1_tim, 21_00735_2329 e1_pairs, 21_00736_7108 e1_pairs2. Expected warm bomex 64^2 m0 near C2 (1.7-2 ms/step); if well above, the 880 B local-memory stack is the prime suspect. No prediction for ice.
- Ice cost plan (DESIGN_D s.10): after e1 timing; local-memory stack (compile-time slot count), registers of KI1a-c/KI2, fewer ws_pr round trips.
- Multi-rank GPU pair; FMA point-vs-column; the two unreproduced twin tail events; deferred timings (bomex 512^2 m1/fused, a tiled ice case 256^2/512^2).

## 6. e1: the schedule fix 3e8b8cc on the GPU (tasks 20_00734 e1_tim, 21_00735 e1_pairs, 21_00736 e1_pairs2), judged in phase F
Team F (orchestrator), 10 Dec 2026. Advisor review F-e1 (LOG.md "[orch F]"); figures recomputed by the advisor from the raw outputs.

**Verdict: 3e8b8cc is correct on the GPU and the schedule fault is fixed. Warm bomex 64^2 is close to C2 but 12-23% above it; the ice point path is 12.9x faster than the column kernel (median-based; 10.0x on 20-step means).**

### 6.1 Correctness
- 30 PAIR lines (28 in e1_pairs/e1_pairs2, 2 in e1_tim): 29 IDENTICAL, 1 DIFFER (report-only FMA point-vs-column, below). 72 GUARD OK, 0 FAIL; chk_act PASS everywhere (pcdt "2 1").
- nofma s23x-casacc-e1, column vs point IDENTICAL: pc, pcf, rce, rcef, pcdt, sy, sy3f, syta (e1ta build), mask 0 vs 1 (rce); warm rn, rn52, bx. A-vs-A controls IDENTICAL for both paths at pc, pcf, pcdt, rce, rcef (point control new), sy; point at rn, rn52, bx.
- e1_d1pt_pc: the fixed point path equals the d1 point path (1b97fb9) bitwise at the default setting; other settings are linked through the column kernel of the same build.
- FMA s23x-casfast-e1: A-vs-A e1f_det_pc_pt IDENTICAL (gate).
- FMA point vs column (e1f_colpt_pc, report-only): not bitwise. After one step (snapshot 280801) the ten hydrometeor fields q_2..q_11 differ at 177-515 of 101376 points each (0.2-0.5%), by <= 2.1e-15 per point (median 1.5-2.0e-16; 1-2 ULP in ~90%), except 7 cancellation residues at near-zero values (q_2 |x| <= 2e-25, q_7 |x| <= 1.4e-14); no bias (sum(B-A)/sum|A| <= 3.6e-18); th, vapour, u, v, w, p bitwise. The size is that of FMA contraction; the kernel is not identified (sedimentation is the simplest candidate, untested). Later outputs of this pair are not comparable: dt diverges through cfl_monitor (dump times differ). The FMA point path rests on nofma point = column bitwise (above), FMA A-vs-A identical, and this one-step size.
- Not rerun on 3e8b8cc: GPU twins, sabotage, restart (carried over by point = column bitwise; the schedule cannot affect a restart).

### 6.2 Cost (FMA s23x-casfast-e1; CASIM ms/step, mean / median-based)
| run | steps | runs | CASIM ms/step | notes |
|---|---|---|---|---|
| warm bomex 64^2 m0, C2 (ffa5fbb) | 40 | 1 | 1.758 / 0.982 | |
| warm bomex 64^2 m0, e1 | 40 | 2 | 1.938, 1.951 / 1.204, 1.221 | d1 was 13.16 / 11.65 |
| ice point m0, full RCE295_pcool | 20 | 2 | 27.01, 27.13 / 18.83, 18.90 | d1 253.9 |
| ice point m1 (test mode) | 20 | 2 | 29.41, 29.52 / 20.50, 20.49 | d1 449.3 |
| ice column | 20 | 1 | 269.49 / 242.81 (column kernel 264.68 / 238.77) | d1 runs 243-249 median-based |
- Ice speed-up of the point path over the column kernel: 12.9x median-based, 10.0x on 20-step means, with the ice_dg kernel in both; without it 16x / 12x. Whole model (tcase timestepping, 50 steps): 269 vs 37.3 ms/step, 7.2x. About 30% of the 20-step ice mean is first-call cost (KI0, K0, pack); quote medians.
- The ice_dg kernel (3.95-4.04 ms/step median-based, both paths) runs whenever gl_dg (casdiags%l_process_rates) is true, and that is always: CASIM's init sets the process-rate flags from the process switches unconditionally (the original 38dc9b3 too), and casim_profile_dgs_enabled is read only by the IO server. So every run pays it, production included; the speed-ups to quote are those with ice_dg. A non-default option to gate the diagnostics would be a code change.
- Ice point m0 by part (median-based, 18.9 ms/step): active-point kernels KI0-KI3, KIb, KIc 8.1 (43%); all-point kernels K0, K1, K3a, K3b, K4a, K4b 5.8 (31%); ice_dg 4.0 (21%); pack/unpack 1.0 (5%). m1/m0 for the KI kernels is 1.26 for 2.9x the points: the mask saves less than the active fraction suggests (cost follows warps holding an active point; inference, a host count is pending). All 10000 columns hold condensate, so a column mask for sedimentation gains nothing on this case.
- Warm gap to C2: +0.22-0.24 ms/step median-based (+10-11% on means), almost all in K2a, K4a, K2b, K4b, the four kernels whose per-thread stack grew most (e.g. K2a 304 -> 880 B). Candidate cause, not shown: K0's stack also grew and it is 6% faster, and unpack (no stack change) is 27% slower. The compile-time slot count (phase F change 1) is the test: K2a, K4a, K2b, K4b medians back within 10% of C2 (52, 71, 30, 81 us).

### 6.3 Next (phase F)
Ice cost changes in order, each one commit with host gates and its own FMA build, one GPU batch: (1) compile-time slot count NQ=6/12; (2) compacted active-point list for the KI kernels; (3) ice_dg as a point-parallel copy (paid in every run); (4) sedimentation level range (last, possibly dropped). A fixed-dt 5-step FMA point-vs-column pair with a sedimentation-off variant is planned (report-only).

- Defect recorded (pre-existing, not step 23's point kernels): warm sedimentation off (l_psedl/l_psedr=.false.) aborts at setup on the gpu-casim path, column and point alike, through an explicit allocation check in casim.F90 (from 187f39a, 4 Dec); CPU-only runs are fine. Not to be run on the GPU; fix later (checks conditional on casdiags%l_<proc>, and guarded dg writes).

## 7. f1: compile-time slot count CASIM_PT_NQ (0c3ec3d + 53fb47e) on the GPU (tasks 20_00737 f1_tim, 21_00738 f1_pairs, 21_00739 f1_twin, 22_00740 f1_fma), judged in phase G
Team G (orchestrator), 10 Dec 2026. Advisor G checked the twin, sabotage and restart items from the raw out.log files (LOG.md "[orch G]").

**Verdict: change 1 is correct on the GPU. The warm rule passes: K2a, K4a, K2b and K4b are back at C2. CASIM on the ice case is 5.5% faster (median-based), but the pre-stated ice rule fires on KI3 (+24%), so KI3 is revisited (g1) before compaction (g2).**

### 7.1 Correctness
- 61 GUARD OK, 0 FAIL. CASIMPT_NQ lines name casim_warm_pt_step_i for ice and _w for warm in every point run.
- nofma (s23x-casacc-f1): 16 of 16 pairs are IDENTICAL:
  - f1 point vs e1 point on bx, rn, rn52, pc, pcf, rce, rcef and sy3f;
  - A-vs-A point controls on pc, pcf, bx and rn52;
  - column vs point on pc and bx;
  - mask 0 vs 1 on rce (ice) and rn52 (warm, forced substeps).
- FMA (s23x-casfast-f1):
  - Gates pass: A-vs-A is IDENTICAL on bx and pc (100 steps), and e1 FMA point vs f1 FMA point is IDENTICAL after one step on pc and bx.
  - Report-only: column vs point at one step (colpt_pc1) and the 5-step fixed-dt probes with ice sedimentation on and off all DIFFER.
- Twin f1tg_pc vs f1tg_pc_col (pc 1x2, 100 steps): the casim TWIN lines are identical digit for digit (1242 lines).
  - GPU vs host worst rel is 3.3e-14 to 1.5e-12 per step. The column twin has nover > 0 on 27 TWIN lines, within the rule.
- Sabotage IA (s23x-casacc-f1sabia): caught. Worst rel is 2.07e-8 to 3.13e-8 at each of its 20 steps (rule >= 1e-9); the column twin at the same steps is at most 1.46e-12 (rule <= 1e-11).
- Restart f1_rs_pcdt (all-GPU, point on, restart at 280810 across the dt change): RESTART_TEST BITWISE_EQUAL (44 variables at 281100), NONZERO OK, chk act "2 1" in A and B.

### 7.2 FMA point vs column (report-only, c32 crop, 101376 points, f1_snapdiff.py)
- After one step, th, qv, u, v, w and p are bitwise. q_2..q_11 differ at 177-515 points per field, by 1-15 ULP (median 1), worst rel 2.1e-15 apart from near-zero residues; nover(1e-12*max) is 0 in every field.
- Ice sedimentation off (l_psedi/s/g=.false.) cuts the snow and graupel differences: qs 515 -> 91, qg 399 -> 9, ns 502 -> 110, ng 384 -> 8. The counts for ql, qr, qi, nl, nr and ni do not change.
- So ice sedimentation is the source of most of the snow and graupel differences. The ice (qi, ni) differences come from a process kernel that contracts differently between column and point. The cloud and rain differences come from warm sedimentation or a process kernel; the two cannot be separated, because warm sedimentation cannot be switched off on the GPU path.
- From step 2 on, the dynamics carry the difference (u, v, w and p differ; th from steps 3-4). Only step 1 is a clean comparison.
- Wording: not bitwise; one-step size of contraction; partly ice sedimentation; the process kernel is not identified.

### 7.3 Cost (FMA; one task on one node, e1 and f1 interleaved; ms/step, mean / median-based)
| run | e1 (3e8b8cc) | f1 (53fb47e) | C2 |
|---|---|---|---|
| ice pc m0, CASIM, 20 steps, 2 runs | 26.96, 26.66 / 18.86, 18.82 | 25.95, 25.75 / 17.82, 17.82 | |
| warm bomex 64^2 m0, CASIM, 40 steps, 2 runs | 1.72, 1.99 / 1.06, 1.18 | 1.72, 1.66 / 0.96, 0.92 | 1.758 / 0.982 |
| ice column, CASIM, 1 run (f1 build) | | 274.40 / 244.59 (column kernel 269.31 / 240.52) | |

- **Warm rule (pre-stated: K2a, K4a, K2b, K4b medians within 10% of C2's 52, 71, 30, 81 us): PASS.** f1 has 51.5/51.1, 71.6/71.0, 30.2/29.7 and 81.7/81.3 us (e1: 92, 142, 50, 110). The stack was the warm cause.
- **Ice rule (pre-stated: f1 pc m0 CASIM median-based > 3% above e1, or KI3, KIb or K4a individually > 10% slower): FIRES on KI3.**
  - KI3 went from 2.084/2.086 to 2.584/2.586 ms/step (+24%); its registers went from 80 to 170.
  - KIb went from 0.756 to 0.420 and K4a from 1.127 to 0.491 (both faster). KI1a-c, K3a and K3b are 5-16% faster, and the total is -5.5%.
  - Per the rule, KI3 is revisited (g1) before compaction (g2).
- Not explained (node or ordering noise is plausible): ice_dg is +3-4% (3.96-4.00 -> 4.13-4.14) although casim.F90 is unchanged; bx K0 is +11-15%; bx pack medians swing 55-167 us. Quote bx per kernel.
- Ice point vs column (f1 build, both with ice_dg): 244.6 / 17.82 = 13.7x median-based.
- Whole model (tcase timestepping, 50 steps from dump_280800): f1 1786 and 1783 ms = 35.7 ms/step (a GPU node). e1 gave 37.4/37.2 in an earlier task on another node, so the two are not a same-node comparison.

### 7.4 GPU vs CPU (whole step, timestepping / steps, same dump, 50 steps; CPU job 14084996 on a CPU node, EPYC 9654)
- CPU FMA (cperf-cpufma) at 96 ranks, half of a shared 192-CPU node (the QOS high maximum): 48.8 and 52.4 ms/step (2 runs). A third run, 189.8, is an outlier with no known cause and is not used.
- Against 35.7 ms/step for the f1 GPU (1 A100), the GPU is 1.37-1.47x faster than half a node.
- CPU at 32 ranks: FMA 115.7-117.7, original casim-r1cpu (nofma) 123.6-125.3. The GPU is about 3.3x faster than 32 cores.
- CPU "dgoff" runs mean IO profile off with CASIM dg on (there is no run-time CASIM dg switch).
- No available QOS allows a full 192-CPU node. The job stopped after 9 of 13 runs because its set file was rewritten mid-job ("Stale file handle"). The 4 missing runs, including component timing for CASIM's CPU share, are prepared in jobs/g_cputime.sbatch (the lead submits).
- Component timing (h_cputime, Slurm 14197287, UCX_TLS=sm,self):
  - 32 ranks: 110.8 ms/step, which matches 14084996. CASIM takes 40.5 ms/step, 36.6% of the step.
  - 96 ranks: 133-166 ms/step, about 3x slower than 14084996. mean_profiles and fftsolver take about 28% each, so the transport restriction or node load slowed the collectives. These whole-step figures are **not comparable**; the 96-rank whole-step figures above stay 14084996's 48.8/52.4.
  - CASIM itself (no communication) at 96 ranks: 17.9 and 16.8 ms/step. That is about the GPU CASIM f1 time (17.8 median-based).
  - On this small case (100x100x99), one A100's CASIM equals 96 CPU cores' CASIM. The GPU's whole-step lead comes from the rest of the model.
  - [team K, s.12.2] These CPU runs used the ref group layout, which on the CPU is 11% slower than ic at 100x100 (42.00 vs 47.35
    ms/step). This ratio was therefore against the CPU's slower layout.

## 8. g1 (KI3 run-time slot loops, f59b065) and g2 (compacted KI active list, 4eb9db8) on the GPU (tasks 20_00741 g_tim, 21_00742 g_pairs, 21_00743 g_twin, 22_00744 g_fma), judged in phase H
Team H (orchestrator), 10 Dec 2026. The rules are the job headers, written before the run. The advisor read the raw outputs (REVIEW_H1.md). The worker independently traced the clc1 verdict (LOG.md "[worker H]").

**Verdict: g1 and g2 are correct on the GPU. The g1 anchor holds, and g1 passes its rules. g2 is KEPT: CASIM is 14.41 / 14.44 ms/step against 17.20 / 17.25 for g1 (median-based), about -16%. Under compaction, g1's KI3 change now costs time (+28% on KI3), so it is reverted to opt-in (h1, phase H). The fast-maths build did not change the device code, so the fast-maths gain was NOT measured.**

### 8.1 Correctness
- GUARD: 50 OK in g_pairs, 14 in g_fma, 18 in g_tim, all twin runs OK; 0 FAIL.
- **Pairs (nofma):** 24 of 25 are IDENTICAL with NONZERO OK. They cover:
  - g1 vs f1: pc, pcf, rce, rcef, sy3f;
  - g2 vs g1: pc, pcf, rce, rcef, sy3f, pcdt, bx, rn52, and chunk 300;
  - g2 vs f1: pc, bx;
  - g2 column vs point: pc;
  - A-vs-A: g1 pc; g2 pc, pcf, rcef;
  - mask 0 vs 1: rce, pcf;
  - NaN poison: pcf (ws_nan on B only).
- **clc1 (g2 vs g1, clear10 dump, chunk 1, 3 steps):**
  - The content is bitwise identical: snapshot 280801 and dump 280803, 44 variables, 0 differ.
  - The run reported DIFFER only because its NONZERO check had no diagnostics to read. 3 steps is fewer than diag_writer_interval=25, so every count was "A 0, B 0". That is a job-definition error: the job was generated from a 100-step template with only nn_timesteps shortened.
  - na=0 chunks ran on the GPU: in each step, 256 of the 1024 one-column chunks had active 0 (CASIMPT_ACT, identical line for line in A and B).
  - CASIM changed the state: q differs from the start dump at 483 906 of 1 115 136 values.
  - So it is not "25/25 IDENTICAL": the NONZERO part was not testable. A clean rerun from a new job (diag_writer_interval=1) goes in the next batch. g_mkjob.py now refuses a nonzero list when the run is shorter than the diag interval.
- **Twin** g2tg_pc vs g2tg_pc_col (pc 1x2, 100 steps): the 1242 TWIN lines are identical. GPU-vs-host worst rel is 3.3e-14 to 1.5e-12, so the twin is not vacuous.
- **Sabotage SAB_LIST** (entry na/2 dropped): caught.
  - Worst rel is 1.99e-6 to 4.5e-3 at each of the 20 steps; the column twin is 3.3e-14 to 1.46e-12 at the same steps.
  - All 20 CASIMPT_FAULT lines have qi+qs+qg > 0, and they equal the host lines (step 1: entry 17703 of 35406, (k,c) 40 555, qs 7.4328E-08).
- **Restart** g2_rs_pcdt (all-GPU, point on, across the dt change): BITWISE_EQUAL, 0 of 44 differ at 281100, NONZERO OK, act 2 -> 1 at 280825 in A and B.
- **FMA:**
  - Gates pass: A-vs-A is IDENTICAL on pc and bx.
  - Report-only: g1 vs g2 point after 1 step is IDENTICAL. Column vs g2 point after 1 step: q_2..q_11 differ at 177-515 points, at most 1.6e-16 of the field maximum. These are the same point counts as f1 (s.7.2).
- "100-step" pairs compare one snapshot (step 280801), the final dump and the diagnostics, not three snapshots.

### 8.2 Cost (FMA; one task on one node, f1, g1, g2 and g2k interleaved twice; ms/step, median-based; the means are not used: 46% of g2's mean is the first call)
| rule (pre-stated) | verdict | pair a / pair b |
|---|---|---|
| g1 anchor: f1 KI3 2.507-2.663 | PASS | 2.583 / 2.584 |
| g1 KI3 within 10% of e1 2.085 | PASS | 2.087 / 2.081 |
| g1 KIb, K4a <= 10% above f1 | PASS | KIb 0.420 / 0.421; K4a 0.493 / 0.492 |
| g1 CASIM total <= f1 | PASS | 17.199 / 17.253 vs 17.780 / 17.785 |
| g2 KI sum (KI0..KIc) down 1.5-3.6 vs g1 | PASS | 7.619 -> 4.540, 7.613 -> 4.547 (-3.08 / -3.07) |
| g2 list kernels <= 0.1 together | **FAIL** (missed prediction, no consequence in the rule) | 0.154 / 0.152 (L1 0.065, L2a 0.053, L2b 0.007, L2c 0.002, L3 0.026) |
| g2 all-point kernels within 5% of g1 | PASS | largest change K0 +0.4% |
| g2 KEEP/DROP | **KEEP** | 14.405 / 14.435 vs g1 17.199 / 17.253 (-2.79 / -2.82) |

- g2k (g2 without g1, report-only): KI3 1.023 / 1.024 against g2's 1.309 / 1.314; CASIM 14.036 / 14.127.
  - Under compaction, the 170-register unrolled KI3 is the faster one. The hypothesis that 170 registers caused f1's +24% does not survive.
  - Next: h1 = the compile-time KI3 form by default, with its own nofma gates.
- ice_dg medians range 3.83-3.98 across the ten runs, so totals are good to about 0.15 ms. Compare per kernel where the difference is small.
- Single-run controls (no percentages):
  - m1 (all points active): g2 18.867 vs g1 18.572, LIST 0.163. Compaction costs about 0.3 ms when nothing is skipped.
  - bx: f1 1.092, g2 1.084; K2a/K4a/K2b/K4b 51/72/30/82 us, at C2.
- Ice point vs column (s.7.3 column 244.6): 244.6 / 14.4 = about 17x median-based.

### 8.3 Fast maths (user, 10 Dec: non-default option, measure only)
- s23x-casfm-g2 has -gpu=fastmath on all 242 compile lines. Even so, the device code of 155 of its 156 objects is byte-identical to s23x-casfast-g2's. That includes casim_warm_pt.o (__nv_relfatbin, 3 539 040 bytes) and the dynamics. Only micro_main.o (the old column kernel) differs.
- fm vs FMA IDENTICAL at 1 and 100 steps, and fm 14.40 / 14.32 against g2 14.41 / 14.44 ms, are therefore two builds running the same code.
- **Result: with nvfortran 25.7 and these flags, -gpu=fastmath does not change the point kernels or the dynamics; the fast-maths gain was NOT measured.** It is not true that "fast maths gains nothing". Other flag sets are being checked at compile level in phase H (H2).

## 9. h1 (compile-time KI3 default again, 220e377) and h3 (ice_dg point-parallel, d9e152d + DGCK hash 92ad709) on the GPU (tasks 20_00745 h_tim, 21_00746 h_pairs, 21_00747 h_twin, 21_00748 h_dgck, 22_00749 h_fma), judged in phase I
Team I (orchestrator), 10 Dec 2026. The rules are the job headers, written before the run. The advisor read the raw outputs (REVIEW_I1.md); the worker extracted the same numbers independently (i1_batch_raw.txt). The orchestrator compared the two: they agree.

**Verdict: h1 and h3 are correct on the GPU and pass every gate in the job headers. h1 stays the default. h3 is KEPT: CASIM is 10.45 / 10.45 ms/step against h1's 14.22 / 14.09 (median-based), about -26%. The h3 timing anchor was missed in one pair, so h3 is judged against h1 in this task only. The clc1 rerun closes g2's phase G gate. The fast-maths build changed the code and was measured, but only as a whole-build figure (s.9.3).**

### 9.1 Correctness
- GUARD: OK on every run, 0 FAIL. No A-vs-A difference anywhere.
- **Pairs (nofma), 18 pairs (36 runs), all IDENTICAL:** final dump 44 variables 0 differ, one snapshot, one diagnostics file (167-224 variables) 0 differ; all 51 chk lines PASS.
  - h1 vs g2: pc, pcf, rce, rcef, sy3f, pcdt (sed substeps 2 then 1), bx, rn52.
  - clc1 (clear10 dump, chunk 1, diagnostics every step): g1 vs g2 and g2 vs h1. 24 non-zero checks per pair, none zero in A or B; "active 0 points" in all four runs. **This closes the NONZERO part of g2's clc1 pair from phase G (s.8.1).**
  - A-vs-A: h1 pc, h3 pc.
  - h3 vs h1 with diagnostics every step: pc, pcf, rce, clc1, bx. h3 column vs h3 point: pc.
  - Wording: the pair tool prints per-substring "nonzero check ... A n, B n" lines, not "NONZERO OK" (that line comes only from the restart test). Each pair compares one snapshot (280801), the final dump and the diagnostics; the later snapshot steps requested are not written.
- **DGCK (ice_dg, per step and field: count, sum, exact bit hash; same-flag builds only):**
  - new point-parallel (h3bck) vs old one-thread-per-column (h3bock): identical on pc, pcf, the lon subset (psaut, psacw, pgacw off) — 520 lines, 20 steps each — and clc1 (78 lines, 3 steps). A non-zero field at every step.
  - Sabotage SAB_DG (pidep from level kc+1): differs in pidep only, at 20 of 20 steps. Caught.
  - Column vs point (h3bck, pc): identical. No finding.
  - Limit: piacw, pimlt and two surface fields are zero in these cases and pgacs is off: those copies are tested only as zero-stays-zero.
- **Twin** h1tg_pc vs h1tg_pc_col (100 steps): the 1242 TWIN lines are identical.
- **Sabotage SAB_LIST (h1sl):** caught. Worst rel 1.99e-6 to 4.5e-3 at each of the 20 steps; column twin at most 1.46e-12. All 20 CASIMPT_FAULT lines have qi+qs+qg > 0; the step-1 line equals the host (entry 17703 of 35406, (k,c) 40 555, qs 7.4328E-08). This criterion has no automated chk; it was computed by hand by both the advisor and the worker.
- **Restart** h1_rs_pcdt (all-GPU, point on, across the dt change): BITWISE_EQUAL, NONZERO OK, sed substeps 2 -> 1 in A and B.
- **FMA gates:** FMA h1 A-vs-A IDENTICAL on pc and bx; casfm2 A-vs-A IDENTICAL on pc (the fast-maths build is deterministic).
- The spool lists 22_00749 h_fma as failed only because its two report-only pairs (casfm2 vs FMA h1) print DIFFER and exit 1 (run_par.sh sets rc=1 when any sub-task lacks "EXIT 0"). The header expected those pairs to differ.

### 9.2 Cost (FMA; one task on one node, g2, h1, h3 and fm2 interleaved twice; pc m0; ms/step, median-based)
| rule (pre-stated) | verdict | pair a / pair b |
|---|---|---|
| h1 anchor: g2 KI3 1.270-1.353 | met | 1.312 / 1.311 |
| h1 KI3 within 0.972-1.074 | PASS | 1.026 / 1.023 (-22% vs g2) |
| h1 CASIM total below g2 | PASS | 14.221 / 14.089 vs 14.417 / 14.396 (-1.4% / -2.1%) |
| h1 other kernels within 5% of g2 (reported) | all but one | L1 in pair a +16% (0.074 vs 0.064, +0.01 ms); pair b equal |
| h3 anchor: h1 ice_dg 3.83-3.98 in both h1 runs | **NOT MET** | 3.996 / 3.924: h3 judged against h1 in this task only |
| h3 DG (ice_dgs + ice_dgl) <= 1.0 | PASS | 0.288 / 0.288 (surface 0.004, level 0.283) |
| h3 DG+UNP not above h1 | PASS | 0.817 / 0.817 vs 4.525 / 4.452 |
| h3 other kernels: > 0.2 ms within 5%, smaller within 0.05 ms | PASS | largest: pack -3.8% (a), pack0 -0.021 ms (a) |
| h3 CASIM total below h1 | PASS, **KEPT** | 10.446 / 10.446 vs 14.221 / 14.089 (-26.5% / -25.9%) |

- h1: KI3 is back at the g2k cost (1.02 ms). The total falls less than KI3 (-0.20 / -0.31 against -0.29) because several kernels moved up by about 0.01 ms. The mean-based total and the wall time of these 20-step runs are not lower for h1 (first calls are about 45% of the mean): quote the median-based figure only.
- h3: ice_dg goes from about 3.9-4.0 ms to 0.29 ms, inside the 1.0 ms prediction. The mean-based total and the wall time of the timestepping (1031 / 1031 against 1110 / 1099 ms per 20 steps) fall too, and the nsys memcpy counts are the same or lower, so the gain is not moved into transfers.
- K3a is +1.4% in h1 and h3 against g2 in both pairs: inside the band but systematic.
- Where the time goes now (h3, 10.45 ms/step): sedimentation K3a + K3b 2.18; K0 + K1 1.55; pack + unpack 1.07 (unpack 0.53); KI0 1.04; KI3 1.02; K4a + K4b 0.95; KI2 0.56; KIc 0.47; KI1a-c 0.92; KIb 0.24; DG 0.29; list kernels 0.15.
- Ice point vs column, cross-task and indicative only (the column 244.6 is from the f1 task, s.7.3; no column run was in h_tim): 244.6 / 10.45 = about 23x, median-based. The same caveat applies to the "about 17x" of s.8.2.

### 9.3 Fast maths (user, 10 Dec: non-default option, measure only)
- Build s23x-casfm2-h1 = the FMA build s23x-casfast-h1 plus -gpu=fastmath -Mfprelaxed. Only -Mfprelaxed changes code (phase H, H2): it changes 39 of 156 objects, **including the dynamics** (fftsolver_gpu, gpu_lowerbc, gpu_physics, gpu_smagorinsky, gpu_tendency, gpu_viscdiff, saturation) **and host code**. So this is a measurement of a whole-model relaxed-division build, not of "CASIM fast maths".
- Not vacuous: casfm2 vs FMA h1 differs at step 1 in 19 of 44 variables. w and p differ at 97-99% of points; the q fields at 4-6%. Largest |B-A| / field max at step 1: 1.9e-11 (cloud mass), about 1e-12 for u, v, w, th, p. The flag acts on the dynamics at least as widely as on CASIM.
- After 100 steps (domain means): th and qv rel 1e-10; cloud mass (q_2) 2.4e-6; cloud number (q_7) 1.7e-6 (species order of the q index as in i1_batch_raw.txt); other species 1e-9 to 6e-7. The model time itself differs at 100 steps (the adaptive dt diverged). FMA A-vs-A: 0 difference. These numbers are not an accuracy statement; any acceptance needs the ensemble statistics vs r295pc_cpu_s0-s5 agreed with the user first.
- Cost: summed CASIM kernel time 13.76 / 13.61 against h1's 14.22 / 14.09 ms/step, **-3.2% / -3.4%** (KI1a -22%, KI2 -17%, K4b -15%, K3a -6.5%; KI3, ice_dg, K3b about unchanged). The dynamics kernels are not in this table, and the whole-step wall difference (-0.4 to -1.0 ms/step) is within the run-to-run spread.
- **Result: a whole-build -Mfprelaxed lowers the summed CASIM kernel time by about 3-5% on pc m0. No CASIM-only gain and no whole-model gain were measured.** A CASIM-only option would need per-file flags on the CASIM sources; not built. Not measured on h3: if the h1 gain (0.46 / 0.48 ms) carries over (ice_dg has little arithmetic), it would be about 0.3-0.5 ms/step against h3's 10.45 ms.

## 10. i1 (sedimentation skip at empty, inactive points, a82aedf) on the GPU (tasks 20_00795 i2_tim, 21_00796 i2_pairs, 21_00797 i2_twin, 22_00798 i2_fma), judged in phase I2
Team I2 (worker), 11 Dec 2026. The rules are the job headers (jobs/i2_*.job, identical to the .jobfile copies taken at run time), written
before the run and reviewed by the advisor (REVIEW_I6). Host gate: d0logs/i2_post2.sum (REVIEW_I5). The advisor's raw-output review of
this batch: REVIEW_I7 (agrees; wording points applied).

**Verdict: i1 is correct on the GPU: every pair is IDENTICAL by value and byte-identical (bcmp), every control and sabotage gate passes.
But it brings no measurable gain on pc: K3a + K3b fall by only 0.013 / 0.009 ms/step, and the CASIM total is not below h3 in either pair
(10.369 / 10.333 vs 10.332 / 10.275; the excess is mostly pack and K0, within the run-to-run spread: h3 itself moves 0.057 in total and
0.026 in pack between its two runs). By the pre-stated rule -DCASIM_GPU_NO_SEDSKIP becomes the default in a follow-up (the skip stays as the opt-in
-DCASIM_GPU_SEDSKIP). Prediction (K3a + K3b <= 1.6 ms) missed. On warm bx (report only) K3b falls by 30%.**

### 10.1 Correctness
- GUARD OK on every run (32 pairs runs, 7 twin, 6 FMA, 8 timing); 0 FAIL. No A-vs-A difference.
- **Pairs (nofma), 14 pairs, all PAIR IDENTICAL and bcmp_same PASS** (byte comparison of the final dump, the step-1 snapshot and the
  diagnostics file, no NaN/Inf; REVIEW_I5 P1): i1 vs h3 point with diagnostics every step on pc, pcf, rce, rcef, sy3f, pcdt (sed substeps
  2 then 1), bx, rn52, clc1 ("active 0 points" in both runs); i1 m0 vs m1 (pc); i1 A-vs-A (pc); i1 column vs point (pc); i1 vs i1cnt
  (pcf, bx: the counters change no output). 272 non-zero checks (incl. psed*_total and surface_precip), none zero in A or B.
- **Activity (count build, icnt act, per-step totals points*nsubseds):** PASS on pcf, bx, pc, rce, rcef, pcdt (300 steps each): K3b
  skipped > 0 and < total at every step, K3a skipped > 0 where nsubseds >= 2 and 0 where 1. Non-trivial branch (CNT(55), skipped K3b
  points with te /= 0): 33444 over 299 steps (pcf), 103680 over 300 steps (rcef).
- **Twin** i1tg_pc vs i1tg_pc_col (100 steps): 1242 TWIN lines identical.
- **SAB_SED twin:** CNT(54) > 0 at 20 of 20 steps (2134-2172 points per step); sabotaged worst rel 1.1e-2 to 1.1e-1, column 3.3e-14 to
  1.5e-12 at the same steps. Caught.
- **SAB_SED pair with diagnostics every step (C3(c)):** PAIR DIFFER (expected; it marks the spool task failed by design);
  surface_precip_sum differs from time index 1 on and at the last step (299 of 300), surface_precip_max from index 8; psedi/pseds/psedr/
  psedg differ at every step. C3(c) shown.
- **Restart** i1_rs_pcdt (all-GPU, across the dt change): RESTART_TEST BITWISE_EQUAL and bcmp_dump PASS (final dump byte-identical).
- **FMA:** i1 A-vs-A pc and bx IDENTICAL + bcmp PASS; FMA pair i1 vs h3 point on pc IDENTICAL + bcmp PASS.
- Limits: one snapshot per pair is written (280801) although more are requested; twin claims are GPU point vs GPU column (the GPU-vs-host
  twin itself is non-exact at every step, as in every earlier phase, report only).

### 10.2 Cost (FMA; one task, h3, i1, h3, i1 interleaved; pc m0; ms/step, median-based; i_kern.py layout i1, no UNMAPPED; d0logs/i2_tim_pc.txt)
| rule (pre-stated) | verdict | pair a / pair b |
|---|---|---|
| anchor: h3 K3a 1.017-1.082 and K3b 1.096-1.164 | met | K3a 1.050 / 1.046, K3b 1.127 / 1.130 |
| i1 K3a + K3b below h3 | PASS (barely) | 2.164 / 2.167 vs 2.177 / 2.176 (-0.013 / -0.009) |
| other kernels > 0.2 ms within 5% of h3 | **pack outside** | pack 0.441 / 0.420 vs 0.416 / 0.390 (+6.0% / +7.7%); all others inside |
| smaller kernels within 0.05 ms | PASS | L1 +0.011 / +0.006 |
| CASIM total below h3 | **FAIL** | 10.369 / 10.333 vs 10.332 / 10.275 (+0.037 / +0.058) |
| prediction K3a + K3b <= 1.6 | missed | 2.16 |
- Per kernel: K3a goes UP (1.070 / 1.071 vs 1.050 / 1.046, +2%); K3b falls 3% (1.094 / 1.096 vs 1.127 / 1.130). Every other kernel is
  unchanged within noise except pack (casim.F90, not touched by i1), whose +6-8% is within pack's own spread (h3 0.416 vs 0.390 between
  its two runs). Without pack the total difference is +0.012 / +0.028 ms. Wording: "no measurable gain on pc", not "slower" (REVIEW_I7).
- Wall timestepping of the 20-step nsys runs: 945 / 931 ms (i1) vs 924 / 888 ms (h3): consistent, not a separate rule.
- **Why so little (hypothesis, NOT tested by the evidence below; a per-warp skip count from a host count run would test it):** the host counts 63% of K3a/K3b points skipped on pc, but a warp is 32 consecutive levels of
  one column, and on pc nearly every warp below the cloud top mixes skipped and non-skipped levels (the post-tidy empty points are patchy),
  so the warp still runs the full body and issues its loads; the predicate adds ~100 B of loads per point (K3a +2%). In the step-1
  snapshot of pcd, warps of 32 levels that are entirely free of hydrometeors are only the top block (levels 97-99); before tidy the state
  is not empty below level ~72. On bx, whole warps above the cloud layer are empty: **bx K3b 0.079 / 0.079 -> 0.055 / 0.056 (-30%)**,
  CASIM total 0.869 / 1.013 vs 0.992 / 1.037 (report only; bx pack is noisy, 0.054-0.173).
- Where the time goes (h3 in this task, 10.33 / 10.28 ms/step): K3a + K3b 2.18; K0 + K1 1.52; KI0 1.04; KI3 1.02; pack + unpack 0.94;
  K4a + K4b 0.95; KI1a-c 0.92; KI2 0.56; KIc 0.47; DG 0.29; KIb 0.24; list 0.15.

### 10.3 Consequences
- Follow-up (drafted, not committed; i2_sedskip_optin.diff): the skip becomes opt-in (-DCASIM_GPU_SEDSKIP; -DCASIM_GPU_NO_SEDSKIP still accepted and
  wins), so the default build is the h3 kernels again. Gate: per-object SASS and host code of the new default builds = the i1doff builds
  (= h3b per kernel, 113/113), and the opt-in build = i1; advisor review before the commit.
- A warm-only default (bx gains) would deviate from the pre-stated rule; not done (advisor agrees: the bx K3b gain is 0.024 ms).
- Next cost item (DESIGN_D s.14.1, re-ranked from these numbers): J1, the per-point written mask for the KI rate slots (KI0 + KI3 = 2.06
  ms/step). The i1 lesson (per-lane savings do not buy warp time) is written into its design.

## 11. J1 (per-point written mask of the ice rate slots, cd73736) on the GPU (tasks 20_00808 j1_tim, 21_00809 j1_pairs, 21_00810 j1_twin, 22_00811 j1_fma), judged in phase I2/J

### 11.1 Change
- KI0 no longer stores +0 in the 112 rate slots of every active point. It clears a 2-word mask ws_pm instead.
- Every slot write stores the value and sets its bit. Every read returns the slot if its bit is set, otherwise +0.0_wp. Each
  operand is therefore bitwise the value the old code read (DESIGN_D s.14.3).
- -DCASIM_GPU_NO_PRMASK gives the previous code. Its objects equal the reference: 0 of 115 GPU kernels and functions, 0 of 245 host objects.
- Motivation, the zeroing-cost probe (s.14.4b, task 20_00802_4043): a second zeroing pass in KI0 costs 0.450 / 0.455 ms/step, against
  a pre-stated threshold of 0.3, so GO.

### 11.2 Exactness
**Host** (d0logs/j1h2_hostgate.sum, J1_HOSTGATE PASS):
- 11 pairs J1 vs mask-off are byte-identical, diagnostics every step included.
- A-vs-A is identical in bytes and in all 62 counters. Counters 1-56 are equal to mask-off.
- m0 = m1; compact = NO_COMPACT; multicore = serial (multicore build, 4 cores requested).
- Twins are exact (pcf 100, rcef 20 with rank 0's subdomain only, sy 10, bx 100), and so are the NaN-poison twins.
- Debug builds: no violation reported. CASIM_GPU_DEBUG prints only on a violation and is shown compiled in only by the build flag.
- Both sabotages are CAUGHT: SAB_PRM_CLR (19 dump variables differ) and SAB_PRM_SET (pairs plus twins non-exact at every step with
  CNT(61) > 0).
- Post-commit builds equal the dev builds per object, 8 of 8 (d0logs/j1_postcommit_objcmp.sum).

**GPU** (nofma, all-GPU; every pair PAIR IDENTICAL and bcmp_same PASS; GUARD OK on every run; all NONZERO checks non-zero in both
runs; 0 FAIL lines; every task EXIT 0):
- j1 vs ref point with diagnostics every step: pc, pcf, rce, rcef, sy3f, pcdt (nsubseds 2 then 1), bx, rn52, and clc1 ("active 0
  points").
- j1 m0 vs m1 pc; A-vs-A pc; column vs point pc; j1 vs j1cnt on pcf and bx.
- jcnt act on the count runs pcf, pc, rce, rcef, pcdt: counter 58 equals CASIMPT_ACT active at every step. Mean set bits are 20.1-23.1 of
  112 and the warp-union fraction f is 0.34-0.44.
- Twin pc 100 steps: point = column digit for digit (twcmp, 1242 lines).
- SAB_PRM_SET twin: EXPECT_DIFFER CAUGHT (counter 61 > 0 at 20 of 20 steps).
- Restart pcdt: RESTART_TEST BITWISE_EQUAL and the final dump is byte-identical.
- FMA: A-vs-A pc and bx IDENTICAL. The FMA pair j1 vs ref on pc is IDENTICAL, as s.14.3 requires.

### 11.3 Cost
FMA, pc m0, one task with ref, j1, ref, j1 interleaved; ms/step median-based; j1_kern.py (layouts i1 / j1, no UNMAPPED);
d0logs/j1_tim_pc.txt.
| rule (pre-stated) | verdict | pair a / pair b |
|---|---|---|
| anchor: ref KI0 within 3% of 1.035/1.034, KI3 within 3% of 1.027/1.023 | met | KI0 1.032 / 1.038, KI3 1.022 / 1.021 |
| j1 KI0 + KI3 below ref | yes | 2.054 -> 1.384 / 2.059 -> 1.381 (-0.670 / -0.678) |
| other kernels > 0.2 ms within 5% | KI1c, KI2, pack outside (below) | KI1c +6.3% / +6.5%, KI2 +6.4% / +6.8% (expected, s.14.5); pack +7.8% / -0.2% |
| CASIM TOTAL below ref (keep rule) | **yes, both pairs** | 10.304 -> 9.774 (-0.530) / 10.336 -> 9.766 (-0.570) |
| prediction (s.14.5): KI0 + KI3 at least 0.3 below ref | met | -0.670 / -0.678 |

Per kernel, j1 - ref against the s.14.5 prediction:
| kernel | measured | predicted |
|---|---|---|
| KI0 | -0.589 / -0.596 | -0.42 to -0.20 (better than predicted) |
| KI1a+b+c | +0.044 / +0.048 | +0.05 to +0.25 (at the low end) |
| KI2 | +0.037 / +0.038 | +0.03 to +0.15 |
| KI3 | -0.081 / -0.082 | -0.40 to +0.10 |
| total | -0.530 / -0.570 | -0.74 to +0.30 |

**Verdict: J1 stays the default** (-DCASIM_GPU_NO_PRMASK remains available; advisor REVIEW_I13 agrees). Claim: summed CASIM kernel time on
pc m0 is down 5.1-5.5% (0.53-0.57 ms/step, median-based, two interleaved pairs, one task, FMA), with bitwise-identical output on
the nine cases. There is no wall or model-level claim (the two ref runs differ by 30 ms in wall timestepping), no warm-case gain, no
multi-rank claim, and no cross-task totals.

Notes:
- KI0 saved more (0.59) than the second-pass probe measured (0.45). Hypothesis, untested: the first zeroing pass costs more than a
  repeat over lines just written. The zk probe does not support this directly.
- The KI3 saving is small (0.08, in the band -0.40 to +0.10) even though the slot loads are conditional and f is about 0.4. This is
  the same lesson as i1: work removed per lane inside a warp saves little. The inference that most of KI3's time is not in the
  slot loads is to be profiled.
- pack in pair a (+7.8%): the casim.F90 kernels are unchanged code (identical objects). The pair-a ref run is low (0.397 against
  0.429 in ref b and 0.456 / 0.422 in the probe refs), so this is run-to-run noise in an unchanged kernel. Reported, not a breach.
- The first-call share of KI0 (mean minus median 3.4-3.8 ms) moves to KI1a-c and KI2 in j1 (their means rise to 0.43-1.62). It
  follows whichever kernel first touches ws_pr in a run; report only.

Claims are for pc m0 at 20 steps on one A100 (FMA), median-based ms/step. Limits: every GPU run is 1 rank (no multi-rank GPU pair
of the point path has been run); SAB_PRM_CLR was run on the host only; one snapshot per pair is written although three steps are listed
(plus the final dump and diagnostics every step).

## 12. Whole-model GPU vs CPU at 500x500x99 (1 km and relabelled 500 m) and 300x300x99, team K (tasks 20_00812, 21_00813, 22_00814; CPU job 14995530), 11 Dec 2026

What was asked (user, 11 Dec): whole-model ms/step on 1 A100 against a CPU node, and CASIM's share of the GPU step, for RCE295_pcool at
about 512^2 horizontal and 99 levels, at dx = 1 km and 500 m, plus 256^2 at 1 km if cheap. There were no code changes in this phase
(tools and job files only).

### 12.1 Set-up
- **State.** The spun-up 100x100 dump r295pc_cpu_s4 dump_280800 was tiled periodically with k_tile_dump.py, without noise, so each
  tiled state is exactly periodic:
  - 5x5 = **500x500** (asked 512^2);
  - 3x3 = **300x300** (asked 256^2);
  - 2x2 = 200x200 (per-GPU size near an 8-GPU subdomain of 500x500).

  k_tilecheck.py PASS on all four tilings: every tile byte-equal to the source; the x,y variables are exactly the expected 11; grid
  scalars and options as intended; no NaN/Inf.
- **500 m is a relabelled 1 km state.** x/y_resolution, x/y_top and options dxx/dyy were set to 500 m; velocities and everything
  else are the 1 km state. It is not consistent with the new grid spacing and is for timing only.
  - Proof that the grid is applied: a one-step host restart with cfl_frequency=1 gives horizontal Courant numbers 2.0008 / 2.0009
    times those of 1 km, vertical 1.0000, at equal dt (k_hcfl_500_*).
  - At step 6 the ratios are 1.75 / 1.99 / 1.11. This is a start-up shock; the likely cause (not shown) is that the relabelled
    field is no longer non-divergent.
- **GPU.** s23x-casfast-j1 (cd73736, FMA default, point path, casim_point_mask_mode=0), 1 rank on 1 A100-40GB. Settings:
  - default CASIM chunk of 16384 columns: 16 chunks per step at 500x500 (last chunk 4240 columns), 6 at 300x300, 3 at 200x200;
  - snapshots off;
  - no diagnostic sample, checkpoint or dump in steps 280801-280900 (the end dump is written after timestepping).
- **CPU.** One job on a CPU node (EPYC 9654): 96 ranks = **half of a shared 192-CPU node** (QOS high), plus one 32-rank run.
  - s23x-cpufma-k is cd73736 built with the CPU FMA flags of cperf-cpufma (original CPU CASIM). It is the primary whole-step figure.
  - cperf-cpufma (ee3985f) gives the CPU CASIM share; only it has component_timing_start. It is also the link to s.7.4.
  - Group layout "ic" (interchange), the same as the GPU runs. No dump is written on the CPU.
- **Window (both sides).** Steps 280811-280900: the 10-step synopsis blocks 2-10. Block 1 (first-call cost) is dropped.
  - Per run: block median, block min-max, ms per simulated second, and dt per block (k_sum.py, numeric guard).
  - GPU and CPU have the same block-by-block dt sequence:
    - 1 km: 1.826 -> 1.536 -> 1.360 -> ... -> 1.461 s;
    - 500 m: 1.719-2.000 s, mostly at the 2.0 s cap.
- **Options.** k_optdiff.py on each GPU/CPU pair (k5k_aa_A/kc5k_k_a, k5h_aa_A/kc5h_k_a, k3k_aa_A/kc3k_k) prints FAIL. The only
  cause is checkpoint_internal_write=never on the CPU (no end dump, after the window), which was not in its allowed list. Otherwise
  only the gpu/point keys differ; the start dumps are identical and there are 0 IO servers on both sides.
- The GPU-run Courant ratio at step 6 (report-only) is 1.745 / 1.991 / 1.107, the start-up shock above.
- **Transport (the s.7.4 problem).** The slow 96-rank collectives of 14197287 came from UCX_TLS=sm,self. That was a workaround for
  the submit host's 8192 kB memlock limit, which Slurm propagated into the job (lead, LOG 10 Dec 21:38). Here the job was submitted
  with --propagate=NONE and no UCX_TLS; it printed "ulimit -l unlimited, UCX_TLS unset" at start and end.

### 12.2 Correctness and guards
- **GPU runs.** Every run passed:
  - GUARD OK: gpu presets, dynamics and CASIM on the device;
  - the point-path line;
  - restart line;
  - grid line;
  - all CFLMON numbers and block dt finite (numeric parse);
  - memory gate: peak 18.5 GB of 40 GB at 500x500 (9.5 GB at 300x300, 6.8 GB at 200x200).
- **A-vs-A (same binary twice).** The final dumps are byte-identical with no NaN/Inf at 500x500 1 km, 500x500 500 m, 300x300 and
  200x200 (bcmp_dump PASS, 42 variables each).
- **No paging in the window (REVIEW_K4 E1).** Three facts support it:
  - the peak is 18.5 of 40 GB, so memory is not oversubscribed;
  - the blocks are flat within 1%;
  - the nsys runs' unified device-to-host volume (6.3 GB) equals the size of the end dump.

  The 12.5 GB host-to-device is attributed to initialisation, but when the unified-memory traffic occurred inside the window was
  not read. The kernel sum (364.6 of 375.4 ms per step) is not evidence: a page-faulting kernel would run longer inside that sum.
- **CPU runs.** All 18 passed k_sum's guard: grid, rank count, run completed, CFLMON finite. The CPU "no NaN" rests on CFLMON and
  block dt/time only, since there is no end dump.
- **CPU comparability anchors** (100x100, 96 ranks, 50 steps, as 14084996 fct_fma_n96_dgon_a: 45.7 / 48.8 ms/step):

  | anchor | block median / timestepping per step (ms) | band | result |
  |---|---|---|---|
  | start, cperf ref, 2 runs | 47.20 / 48.51 and 46.55 / 48.12 | median 38.8-52.6, timestepping 41.4-56.1 | PASS |
  | start, cd73736 ref | 47.35 / 49.02 | same | PASS |
  | end, cperf ref | 46.30 / 47.53 | same | PASS |

  - Component-timing anchors: mean_profiles 4.9% / 5.2% and fftsolver 3.6% / 3.6% (rule: each < 10%; they were 28% in 14197287).
  - **The 96-rank transport problem is fixed, and these 96-rank figures are comparable with 14084996.**
  - The anchors are dgon (the case default, as all main runs). s.7.4's 48.8 / 52.4 were dgoff figures.
  - The band rests on one 14084996 run; its second dgon run was 185 ms/step, unexplained.
  - The node was shared: three 1-CPU jobs of another user, and a load of 5-96 during the job.
- **Group-layout rule (REVIEW_K2 F4) FIRES.** On the cd73736 CPU build at 100x100, ic takes 42.00 ms/step against 47.35 for ref:
  ic is **11% faster**, outside the pre-stated 5%. The CPU figures below are therefore **flagged as "ic" figures**.
  - ic is the faster layout on the CPU, so the GPU/CPU ratios below are, if anything, conservative for the GPU.
  - A 500x500 1 km ref run (one CPU run, ~3 min) would settle the CPU's best layout at size. It has not been run.
- **s.7.4 was against the slower CPU layout (REVIEW_K4 E3).** s.7.4's 100x100 CPU figures used ref, which is 11% slower than ic on
  the CPU. Its GPU/CPU ratio was therefore against the CPU's slower layout.
- **The cperf build (ee3985f) and cd73736 agree at 500x500**: 862.1 (cperf, component timing off) against 857.1 / 867.1 ms/step.

### 12.3 Whole-step results (block median, ms/step; spread = the two runs; non-profiled runs only)

| case | GPU 1 A100 | CPU 96 ranks (half node), s23x-cpufma-k ic | GPU faster than half a node | dt in window (s) |
|---|---|---|---|---|
| 500x500x99, 1 km | **362.7 / 363.1** (blocks 362.3-363.6) | **857.1 / 867.1** (blocks 855.5-887.4) | **2.36-2.39x** | 1.36-1.83 |
| 500x500x99, 500 m (relabelled) | **364.2 / 364.5** (362.6-365.3) | **858.3 / 871.0** (855.9-893.0) | **2.35-2.39x** | 1.72-2.00 |
| 300x300x99, 1 km | **136.4 / 136.4** | **319.5** (one run, no spread) | **2.34x** | 1.36-1.83 |
| 200x200x99, 1 km | 65.1 / 64.9 | - | - | 1.36-1.83 |

- CPU at 32 ranks, 500x500 1 km: 2323.3 ms/step (one run). One A100 is **6.4x** faster than 32 cores.
- In ms per simulated second over the window, at 500x500:
  - 1 km: GPU 229.6 / 229.3, CPU 550.8 / 541.7;
  - 500 m (relabelled; optimistic dt, see 12.5): GPU 187.3 / 187.5, CPU 443.4 / 447.9.
- The GPU blocks are flat (range < 1%). At 500 m the GPU ms/step drifts up by 0.5% over blocks 2-10 (362.6 -> 364.5).
- **500 m vs 1 km.** The same ms/step (+0.3%) is expected: same grid size, same state, same active fraction (0.3428 vs 0.3423)
  and the same sedimentation substeps (nsubseds 2, nsubsteps 1, every count step at both). The difference is **not** a resolution
  effect, and a consistent 500 m state would differ.
- Scaling on the GPU: 65.0 -> 136.4 -> 362.9 ms/step for 40000 -> 90000 -> 250000 columns. A linear fit gives 8.3 ms +
  1.419 us per column. The 100x100 GPU is under-used; 200x200 and above scale with columns.

### 12.4 CASIM share
- **GPU (nsys runs k5k_ns / k5h_ns, 30 steps, profiler on).** CASIM kernels take **228.6-239.7 / 228.1-239.2 ms/step**,
  median-based. That is **60.9-63.8% / 60.6-63.6%** of the same run's window step (375.4 / 376.1 ms; profiled, 3% above the
  non-profiled runs).
  - The range is for the short last chunk. Its lower end assumes kernel time proportional to columns.
  - CASIM is about **9.3-9.8 ns per point** (24.5M points per step; 34% active). This is the same as at 100x100 (J1: 9.77 ms for
    0.98M points), so the point kernels gain nothing from size.
- **CPU (cperf-cpufma, component timing on, steps 280811-280900).** The window is confirmed by arithmetic: 28.265 s / 90 steps =
  314 ms, and 314 / 0.363 = 865 ms, which is the window median. (k_sum.py's "every step from the start" CTIME label is wrong for cperf
  runs.) CASIM is
  - 314 ms/step = 36.3% of the step at 500x500 1 km (cperf component timing off at that size: 862.1 ms/step; cd73736: 857.1 / 867.1);
  - 313 ms/step = 35.7% at 500 m;
  - 114 ms/step = 35.5% at 300x300;
  - 33.0-33.4% at 100x100.
- **Indicative only** (different measures: nsys kernel sums against component wall time, in different runs):
  - GPU CASIM (229-240) is about **1.3-1.4x** faster than half a node's CASIM (314);
  - the rest of the model (GPU about 136-147 in the nsys run, CPU about 550) is about **3.7-4.0x** faster on the GPU.
  - **CASIM is the GPU's bottleneck at this size: about 62% of the step**, against 36% on the CPU.

### 12.5 Wall time per simulated day (extrapolations)
1 GPU, 500x500:
- **1 km (512 km asked; 500 km domain):** 229.5 ms per simulated second, measured with the window's dt (1.36-1.83 s) = **5.5 h per
  simulated day**. Half a CPU node: 13.0-13.2 h.
- **500 m (256 km asked; 250 km domain): the measured dt is optimistic.** The relabelled state has about half the viscous number of
  1 km, so dt sits at the 2.0 s cap (window 1.72-2.00 s); a real 500 m run would have a shorter dt.
  - At the measured dt: 187.4 ms per simulated second = 4.5 h per simulated day (optimistic, label as such).
  - Extrapolation for an assumed dt of **0.68-1.83 s** (an assumption, not a bound: half the 1 km window dt, up to the 1 km dt):
    364.4 ms/step x 86400/dt = **4.8-12.9 h per simulated day on 1 A100**. Half a CPU node at the measured ratio of 2.35-2.39x:
    11-31 h.

**8 GPUs, 500x500 at 500 m: about 0.8-3.4 h per simulated day.** This is an extrapolation; no multi-GPU CASIM run exists. Assumptions:
- Per-GPU compute at 31250 columns: **52.6-65.0 ms/step** (REVIEW_K4 E2).
  - The low end comes from the 1-GPU linear fit, but 31250 is below the fitted range of 40000-250000 columns. The fit gives
    22.5 ms at 10000 columns, well below the measured 100x100.
  - The high end is the measured 200x200 value (65.0 at 40000 columns).
  - The 200x200 and 300x300 runs ran on another worker job (14927845, same host a GPU node) than the 500x500 runs, so the fit may
    mix two GPUs.
- CASIM (62% of the step) is column-local and needs no communication.
- Communication for halos and the FFT transposes: 10-30 ms/step. This comes from the BOMEX hero 4-GPU runs without CASIM (measured
  minus ideal: 11.3 ms at 512^2x120 and 18.0 ms at 1024^2x120, double; monc_gpu NOTES). There is no 8-GPU measurement.
- The multi-GPU device-buffer code (gpu-m9-devbuf 3ced645) is in gpu-casim-s23. The point path has never run on more than 1 rank on
  the GPU.

Together these give 63-95 ms/step on 8 GPUs (3.8-5.8x over 1 GPU). With the assumed dt range of 0.68-1.83 s, that is 0.8-3.4 h per
simulated day.

### 12.6 GPU use
- Tasks: 00812 22.5 min, 00813 9.1 min, 00814 3.0 min, so **0.58 GPU-h of runs**.
- Worker 14995547 held 51.7 min (0.86 GPU-h incl. about 20 min idle after the last task). 00814 ran on the lead's worker 14927845.
- **About 0.9 GPU-h in total**, within the 2 GPU-h budget.
- The first 500x500 run's wall time was 837 s against 247 s for its twin: a cold read of the 6.1 GB dump, outside the window.

### 12.7 Limits
- 1 rank per GPU; no multi-GPU CASIM run.
- 100 steps from one spun-up state, tiled; 500 m relabelled (not a 500 m state).
- The node was shared; CPU figures are "ic" layout (F4 fired).
- The CPU CASIM share is from the ee3985f build.
- The GPU share is from profiled runs.
- The anchor band rests on one 14084996 run.
- No full-node CPU figure exists (QOS high allows at most 96 CPUs), so there is no per-node ratio by halving.
- The per-day and 8-GPU figures are extrapolations wherever they are quoted.

### 12.8 Addendum: CPU group layout at 500x500 (job 14995530 flag; CPU job 15012930, a CPU node, 11 Dec 22:16-22:25 UTC)
- Set-up: s23x-cpufma-k at 96 ranks (half of a shared node), 500x500 1 km, 100 steps, interleaved ref, ic, ref, ic, plus a 100x100 ref
  anchor. Rule stated in the header before the run: if ref is more than 5% faster than ic, s.12's CPU figure becomes the ref median;
  otherwise the ic figures stand.
- Anchor **FAILS**: kc2_anc_k is 57.75 ms/step (blocks 53.7-73.3), outside 40.2-54.5. The node was busier than for 14995530: about 90
  one-CPU jobs of other users on the other half at the start, load up to 98. The absolute figures of this job are flagged. The
  interleaved same-node ref/ic comparison is used only as a ratio.
- Block medians (ms/step):

  | pair | ref | ic | ref / ic |
  |---|---|---|---|
  | a | 965.4 | 883.3 | 1.093 |
  | b | 949.5 | 880.3 | 1.079 |

  - In kc2_5k_ic_b one block reached 1420 ms; its median is not affected.
  - The ic runs are 2-3% slower than 14995530's 857.1 / 867.1, consistent with the busier node.
- **Result: ref is 8-9% slower than ic at 500x500, not faster.** By the pre-stated rule, **the s.12 ic figures stand** and the
  F4 flag is closed. ic is the CPU's faster layout at 100x100 (11%) and at 500x500 (8-9%), so the GPU/CPU ratios of s.12.3 (2.34-2.39x)
  are against the faster CPU layout. s.7.4's 100x100 ratio was against the slower one.

## 13. Team L, phases L2-L4 (12 Dec 2026; worker L, advisor reviews REVIEW_L2_verdict, REVIEW_L3_verdict, REVIEW_L4_verdict)

### 13.1 L2: first 2-GPU run of the CASIM point path (task 20_00817_7928, 0.70 GPU-h), verdict OK
- Correct by the pre-stated rules: A-vs-A byte-identical on 1 and 2 GPUs; 1 vs 2 GPUs identical in th and q at step 1, inside
  R2's bound to step 20, then following the GPU ULP pair; halo bump caught. Step 2's worst 1 vs 2 difference is cloud liquid mass,
  1.06e-13, band share 0.063 against the band's domain share 0.067: not at the rank boundary (V1; d0logs/l2_v1_table.txt).
- Timing, 300x300 pc300_1km: 137.0 ms/step on 1 GPU, 79.6/79.7 on 2 GPUs (1.72x). Indicative only (V3): 45000 columns per GPU,
  two-rank overhead about 7-8 ms/step; do not scale to 500x500 or 8 GPUs. Peak memory per GPU 7175 MiB (2 ranks), 9515 MiB (1 rank).
- nsys (V2): the per-rank kernel sums (110.1, 100.5 ms/step) are total-based, incl. first calls, and exceed the profiled window
  (96.5); no communication share follows; the UM figures include the initial load; the profiler cost 21% here.
- Chunk probe (V4): one chunk of 90000 columns saves 5.8-5.9 ms/step (4.3%) at 25389 MiB against 9515: ~3.5 GB per 16384 columns.
  A larger default chunk needs the user's OK and a memory gate. DESIGN_L1 corrected.
- Limits (V5): one bump direction and boundary; one state and size; 200 steps; 2 ranks in y; no CASIMPT_ACT in the timing runs.

### 13.2 L3 = R2: CASIM process diagnostics only on sample steps, verdict OK, KEPT, committed b7ecb6f (casim-s23, no push)
- 102/102 pair lines pass: byte-identical to cd73736 on the gate set (nofma and FMA), multi-chunk, flag-off, restart; device
  poison ran with identical outputs; both sabotages caught.
- 300x300, 1 GPU: 136.2 -> 128.5 ms/step (7.7 ms, 5.7%); CASIM kernels 89.0 -> 81.0 (0.910, 0.909). **Scope (W1): only with
  only_compute_on_sample_timestep=.true., on non-sample steps; nothing changes with the global default.**
- W2: the IO-server condensation_rate reader and time_basis=.true. were excluded by reading the code only, not by a run.
- W3 (separate finding): one diagnostic sample step costs about 6.1 s at 300x300 in both builds (744.8 / 736.4 ms/step at interval
  10), about 6.8 ms/step at the case's interval of 900: as large as L3's whole gain.
- W4: L3 GPU time about 0.63 GPU-h incl. idle (main's figure, ~38 min). The kernel analysis (j1_kern.py) failed UNMAPPED on the
  L3 builds; re-run on the host with l34_kern.py (kernel map read from the source of the build that ran).

### 13.3 L4 = R1: sedimentation over compacted lists, verdict correct, NOT KEPT, no commit (casim-s23-l4, l4_full.diff 52103bbb)
- Host gate (X1): l4h_hostgate.sum ends **"L4_HOSTGATE FAIL: O1 host OBJCMP ...; G6 sab1"**. Both explained: O1's host objects
  differ only by the source path length (path artefact; re-run against the same-path build s23x-cascpu-l3o: PASS, l4h_o1.sum;
  device SASS identical after name normalisation); G6 SAB_SLIST1 was output-neutral on the host cases and is judged by the device
  list checker only (main's decision before the run).
- X2: SAB_SLIST1 is output-neutral on five host cases with non-zero surface precipitation, so it shows only that the checker
  fires. "Level 1 is never skipped" is untested as a necessity.
- GPU (tasks 22_00821_1281 lines 1-93, cut by the worker's 1.5 h limit at line 94; 22_00823_1466 lines 94-107): 19 pairs
  byte-identical incl. the 300x300 default-chunk pair and FMA; device list checks clean; SAB_SLIST1 caught by the checker.
- X3: the GPU SAB_SLIST verdict is "caught on the host re-read of the GPU outputs", not an in-task pass: the in-task check crashed
  (bcmp.py raises ValueError when a 0-d variable, here time, differs); bcmp_0d.py (one-expression fix) gives CAUGHT
  (d0logs/l4_f3_sab_expdiff_host.txt). bcmp.py still crashes on differing 0-d variables; new jobs may use bcmp_0d.py (advisor OK
  after a dry-run on identical pairs: l4_f3_ref A/B dump PASS, l4_fma_pc A/B same PASS).
- Timing, 300x300, 1 GPU: 129.3/129.4 -> 153.2/153.8 ms/step (+18.5%). K3a and K3b save 9.1 ms/step as predicted; the list
  builds cost 33.8 ms/step; net -24.7 (one size, one case). The design and reviews costed the lists from the KI list (one logical
  per point); the sed predicate reads the mask, ten slots and two levels of flags, twice per build. "Uncoalesced reads" is a
  hypothesis; no run tests it.
- X4: L4 GPU time about 1.37 GPU-h incl. idle (pairs ~52 min + timing ~22 min + rest task 8 min; main's figures), against the
  1.5 GPU-h cap and the 0.5-0.8 estimate (over the estimate: 300-step pairs and a time-limit cut).
- Follow-up: option R1b in DESIGN_L1 (rank 4b; the point-parallel pass and the advisor's by-product variant, ~6 ms/step net at
  300x300, to be picked by a timing probe), for main and the user to rank.

### 13.4 L5 = R7: single-precision CASIM point path (opt-in), verdict NOT VERIFIED, not committed (REVIEW_L5_verdict.md)
- **Result (R1): the SP opt-in is fast and leaves the default bit-for-bit unchanged, and it is NOT VERIFIED.** Stage 4 ended
  "L5_S4 FAIL: G4a"; the gate failed and was not re-scored. Not committed to the port branch; frozen diffs kept
  (l5_full_v5f.diff 0931c91e, l5_rebased_v5f.diff b73609e3) with worktrees casim-s23-l5 and casim-s23-l5r. No more members on
  this code; another SP phase is the user's decision (needs a new verification plan and more than a phase cap).
- **Default unchanged (stage 2, task 20_00824_0633):** 12 pairs IDENTICAL with bcmp same PASS (DP L5 tree vs L3, nofma and FMA,
  six cases; rebased tree vs no-list, DP and SP; SP A-vs-A twice). The two EXIT 1 lines were my job-writing errors, not
  results: the report-only SP-vs-DP pair scored as a plain pair, and the vdiff line without its argument (re-run on the host:
  PASS). Stage 2 took 33 min against my estimate of 3 min (26 serial 300-step runs with diagnostics every step, 59-78 s each).
- **Speed (stage 3, 300x300 pc300_1km, 1 A100):** CASIM kernel sum, median-based: 80.98 -> 55.34 and 80.90 -> 55.29 ms/step,
  SP/DP 0.683 in both pairs (go rule 0.8). I first quoted 0.686/0.685: those were the mean column, mislabelled as
  median-based; corrected. Whole step (K_WIN window median, 9 blocks): 127.8 -> 103.5 and 127.8 -> 103.6 ms/step (0.81).
- **Host evidence:** one-step process rates (H6) on four states after the two range fixes, each fix off caught. Host gates v4
  and v5 had passed with two rates wrong by orders of magnitude, so the host gate alone is weak for range errors. F3(i): Lbx
  totals SP/DP-1 at step 30 cloud liquid +1.6e-6, cloud number -7.3e-5; at step 40 cloud number -4.2e-4 (rule 2e-3; the
  difference grows). F3(ii) (test build, not in L5): with condevp's p and exner in double, bx 0 of 20930 points differ (v5f
  4209), pc 1 of 1272 (v5f 462): the cause of the condevp difference is established; the fix is not in this code. F4: both rce
  trap runs completed with the guard line only, no trap. (l5_f4sbo.sum ends "L5_F4 FAIL" because its completion check left out
  the host guard exit; the appended correction scores it PASS.) SBO closure residue with fix (a) off 5.7e-9 / 5.5e-9.
- **Stage 4 (task 20_00826_1802, n = 5 SP members s10-s14, all completed, NANCHK PASS; d0logs/l5_s4eval.txt):**
  - G4a (gate) FAIL: all 7 scalars |z| <= 3 (max 2.61, lathf); 12 of 14 profiles ok; u_wind 4 levels |z| > 3 (max 3.52)
    against a reference count of 0, v_wind 4 (max 3.96) against 3. Reference counts written before any SP data (04:31Z).
    The advisor reads this as neither an SP error nor a pass: the rule compares a count with one other realisation's count
    and was never calibrated for its false-alarm rate. Status: not shown.
  - G4b PASS (CDNC z -1.45, ICNC -1.47, SWP -0.60, GWP -0.58). G4f PASS (22 process totals compared, max |z| 1.64 pinuc).
  - G4c, report only: per-level vs double GPU s10-15: theta all levels within 2 (max 1.88); qv max z 27.6 at level 98 (top,
    39.5 km) only. THcol vs double GPU z +0.39, vs CPU s0-5 z +4.94 (calibration double GPU vs CPU +3.32). VWP vs double GPU +0.65, vs CPU -0.95.
- **Not shown:**
  1. G4a, above.
  2. Theta that G4a cannot see (its floor is ~0.3 K): at 8-12.5 km SP is 0.019-0.021 K warmer than CPU (Welch z up to 9.8),
     double GPU 0.012-0.014 K warmer than CPU, SP 0.005-0.008 K warmer than double GPU. Both comparisons share the one CPU
     ensemble, and SP used the double GPU ensemble's seeds 10-14, so they are not independent. **This report does not claim
     that SP has no thermodynamic drift (R4).**
  3. SP spread: at 10-12 km the SP theta sd is 0.0012-0.0026 K against 0.013-0.014 K (double GPU) and ~0.005 K (CPU); THcol sd
     8.5e-4 against 3.7e-3 (both). Per member (d0logs/l5_s4supp_members.txt): THcol CPU 330.8836-330.8922, double GPU
     330.8910-330.9010, SP 330.8946-330.8966; theta at 10.875 km CPU 325.0889-325.1017, double GPU 325.0866 (s11), then
     325.1054-325.1231, SP 325.1163-325.1216. So the double GPU ensemble has one low member at 11 km (s11), and SP is also
     tighter than the other five. Unexplained.
  4. qv at level 98: every member of all three ensembles is at the moisture floor 1e-14; the window means sit above it by
     ~3.9e-25 (CPU, double GPU) and ~6.7e-25 (SP), with member spread ~1e-27, so the z of 27.6 is a deterministic SP
     difference of 3e-11 relative at the floor. Cause not established (likely the rounding of tiny increments at the floor).
  5. G4e not run as designed (my second dry-run miss today): both count runs ran 1 step, not 30 ("Model run complete due to
     model time 438926.61 exceeding limit of 438924.00"; the restart inherited the member's end time; the l5cnt lines were not
     dry-run). Active fraction SP/DP 1.00000 is uninformative (one step from one state). Sub-threshold counters c71-76 SP/DP:
     3224/1676, 119/4, 10631/1390, 118/13, 4/3, 7149/1584 (2-30 times DP's); the spacing() threshold in working precision
     explains this in kind, not in size or effect. Open.
  6. Seven processes have no SP test (pgacs, piacw, pimlt zero in both ensembles; piagg, pgagg, piics, pidps without diagnostic).
  7. Range errors in other regimes: SP checked only on pc32, p100, bx, rce, pcdt.
  8. No DP control member from the same code and seeds: a G4 difference could also come from the DP code vs the build that
     made s10-15.
- **If SP is taken up again:** condevp's p and exner in double; G4e's 30 steps; an ensemble gate calibrated by splits before
  data (false-alarm rate stated; theta without the floor; scalars and process totals rather than per-level counts); a DP twin
  ensemble with the same seeds; at least 6 members each (advisor's estimate 2-3 GPU-h at 100x100).
- **Default path, outside L5 (for main and the lead):** column theta, double GPU vs CPU, z +3.32 (0.0071 K over the window;
  0.012-0.014 K at 8-12.5 km): one ensemble each, different seeds; not established, not dismissed; a paired-seed ensemble tests
  it. B4: casim_warm_pt.F90:1646 (pt_i_warm) `prl(i_qv)*dt/q(i_qr) > .8` computes 0/0 where there is no rain; benign (the
  rain_mass > qr_tidy guard covers it); proposed fix `prl(i_qv) /= 0`. The ~1e-8 closure residue that goes with binary
  collection in double.
- GPU time (R5): about 1.2 of the 1.5 GPU-h cap (stage 4 0.44).
- **User's decisions (via main and the lead, 12 Dec 2026):** single-precision CASIM is parked: the diffs, worktrees and L5
  records are kept, nothing is committed. The double GPU vs CPU upper-troposphere theta difference (~0.013 K at 8-12.5 km;
  column z +3.32) stays an OPEN ITEM here and in the eventual handover; no paired-seed ensemble now.

### 13.5 L6 = R4a: K4a and K4b fused, verdict correct, KEPT, committed 10c22d9 on gpu-casim-s23 (no push; REVIEW_L6_verdict.md)
- When sub-stepping or tidy is on (`nsubsteps > 1 .or. sw_tidy2`) one kernel (line 908) does K4a's work and then K4b's body
  (casim_warm_pt_k4b.inc, the one text shared with the unfused K4b, which remains for the other branch). -DCASIM_GPU_NO_K4FUSE gives
  the previous code. Diff 3 files, +85/-34 (l6_full.diff 7cdd9da9 = b7ecb6f..10c22d9). ptxinfo: fused kernel 152 registers
  (casfast) / 168 (casacc), stack 368, 0 spills.
- **Correct.** Host gate (d0logs/l6_hostgate.sum): byte-identical on Lpc, pcdt, pcf, rce, bx, p100, pcnt, pcfnt; twin identical;
  fused-path counter c63 10035200 (Lpc), 2007040 (pcf, 13 substeps), 0 (pcnt: tidy off, 1 substep, the else path); SAB_K4 caught
  on Lpc and pcf. Device stage 2 (task 22_00827_7735): 10 pairs IDENTICAL, 12 bcmp PASS, 15 chk PASS; reused L3 A-sides
  checked (sha1, case.mcf and start.nc identical; a fresh casfast-l3 pc IDENTICAL to the reused one).
- **The two pcf pairs (P4):** both ended in DIFFER from run_pair's nonzero list alone; snapshot, dump (44 variables) and
  diagnostics (222) have 0 differences and bcmp0 same is PASS (284 variables byte-identical). I copied the nonzero list from
  the 300-step pc case without a dry run (my first dry-run miss today); pcf's 100 steps at dt <= 0.3 s leave pgacw, phomc, pinuc
  and psacw at zero in both builds. Scored PASS on identity by main, confirmed by the advisor. **pcf does not exercise pgacw,
  phomc, pinuc, psacw** (they are exercised and identical in the pc, pcdt and pcc300 pairs).
- **G5 (P3):** SAB_K4Q (last-substep queries skipped) is not caught: the queries have no effect on output on pcf. Not verified;
  a finding for main, outside L6.
- **Speed (stage 3, task 23_00828_8659, 300x300 pc300_1km, 1 A100; only this measurement is claimed, P2):**
  - Whole step, K_WIN window median, 9 blocks each: 128.80 -> 126.90 and 128.80 -> 127.00 ms/step (-1.90, -1.80; 1.5%; block
    ranges do not overlap).
  - Median-based: K4a+K4b 8.970 and 8.986 -> fused K4 7.058 and 7.034 ms/step (-1.91, -1.95). Mean column: 9.517 and 9.411 ->
    7.565 and 7.494. No other kernel slower by more than 0.07 ms/step (median-based, K3b +0.068 in pair b). CASIM total,
    median-based: 81.11 -> 79.20 and 81.07 -> 79.27.
  - Device path: the N runs launch the kernel at line 908 and neither K4a (905) nor the unfused K4b (981); R runs launch 905
    and 936.
  - **The prediction missed (P1):** 1.8-1.9 ms against the predicted 3.2-4.0 ms/step, made from the measured kernels; the
    fused kernel (7.05) costs more than K4a alone (4.82). Hypothesis only, not tested: the fused kernel is not bandwidth-bound
    (72 doubles per point in 7.05 ms is 0.72 TB/s, against 0.88-1.0 TB/s for K4a and K4b before).
- Keep rule (pre-stated, DESIGN_L6 s.9): all three parts met. GPU time about 0.5 GPU-h incl. idle.
- e1_nexpect.py (a monc_casim23 tool, not in the MONC repository) now lists casim_warm_pt_k4b.inc; not part of the commit.
