# HANDOVER_G: f1 judged; KI3 revisit (g1) and compacted KI list (g2) done on the host; one GPU batch queued

Written 10 Dec 2026 by team G (orchestrator). Next team: read this, then PLAN.md, REPORT_D.md s.7, LOG.md from "[orch G]" on (advisor reviews G-f1, G-g1, G-g2 are summarised there), DESIGN_D.md s.11, then the results below.

## User decisions (10 Dec, through the lead)
1. Carry on with the bitwise-safe ice cost plan.
2. Fast maths is acceptable only as a NON-DEFAULT build/option, accepted later by ensemble statistics against the CPU ice ensemble (r295pc_cpu_s0-s5), not bitwise. Default builds stay bitwise-checkable. This phase: measure the gain only. No acceptance ensemble without asking the lead first, and fix the statistic and the s0-s5 spread before any such run.
3. hcoll is OFF by default in all MONC launchers (OMPI_MCA_coll_hcoll_enable=0; done by the lead).
4. CPU follow-up: done (below).

## State
- Branch: gpu-casim-s23 @ 4eb9db8 (worktree $SRC). Not pushed (9f05f2f is the last pushed commit).
- Commits:
  - f59b065 = g1. KI3's slot loops (copy in/out, pt_i_sum, new KI3-only pt_i_update_q) use the run-time bound pt_nq again.
    - Switch: -DCASIM_GPU_NO_KI3RT restores f1.
    - Device pt_nq is read back at init (ierr 6).
  - 4eb9db8 = g2. The 8 ice KI kernels run over a compacted active-point list (CASIM_GPU_COMPACT).
    - List build: L1 per-column count, L2a block sums, L2b serial exclusive scan, L2c offsets, L3 ascending (c,k) fill.
    - Check: ws_ltot == na (K1 count), else error 92 and return before the KI kernels.
    - KI loops: collapse(2) over (block of 128 entries, lane). A 1-D list loop gets a barrier per kernel in nvfortran 25.7.
    - Switches: -DCASIM_GPU_NO_COMPACT gives the g1 loops; -DCASIM_GPU_FAULT_LIST_DROP drops entry na/2 (sabotage); CASIM_GPU_DEBUG host assert (ascending, range, recount, ws_act per entry).
- Builds (monc/build, 4eb9db8 unless noted; every GPU build SCHEDCHECK OK):
  - s23x-casacc-g2 (nofma), s23x-casfast-g2 (FMA);
  - s23x-casfast-g2k (-DCASIM_GPU_NO_KI3RT: g2 without g1, timing only);
  - s23x-casfm-g2 (casfast flags + -gpu=fastmath; NON-DEFAULT, measurement only; applies to ALL device code);
  - s23x-casacc-g2sl (-DCASIM_GPU_FAULT_LIST_DROP), s23x-cascpu-g2;
  - s23x-casacc-g1 and s23x-casfast-g1 (f59b065);
  - old: s23x-casacc-f1 and s23x-casfast-f1 (53fb47e).
- f1 verdict (REPORT_D s.7): change 1 is correct on the GPU.
  - 16/16 nofma pairs; FMA A-vs-A and e1-vs-f1 FMA identical; twin, sabotage IA and restart pass.
  - Warm rule passes (K2a/K4a/K2b/K4b at C2).
  - The ICE RULE fired on KI3 (2.085 -> 2.585 ms median-based, +24%), while CASIM was -5.5% overall (17.82 vs 18.84). Hence g1 before g2.
  - The FMA step-1 probe implicates ice sedimentation for most snow/graupel column-vs-point differences; the qi/ni differences come from an unidentified process kernel.
- g1 on the host (cpunofma, all GUARD OK):
  - Twins exact: pc32 forced, rce 5x2 4 ranks, synthetic, bx, rn52. Multicore runs exact.
  - Host f1-vs-g1 pairs IDENTICAL (pc32, rce, bx, rn52). CASIM_GPU_DEBUG clean.
  - Sabotage IA caught (= f1). The CASIM_GPU_COUNT counts equal f1's.
  - The -DCASIM_GPU_NO_KI3RT build has the same ptx as f1, and its host pairs against f1 are IDENTICAL.
  - Schedule check: KI3 is gang, vector(128) with seq slot loops; i 15/15, w 11/11.
  - KI3 is 80 regs / 400 B, the same as e1. The idea that 170 registers caused the +24% is a hypothesis until the g_tim result.
- g2 on the host:
  - Twins exact: pc32 forced, rce 4 ranks, sy, bx, rn52; chunk 100 (ncd < 256) and 300 (not a multiple of 256).
  - na=0 chunks: new dump s23/ice_dumps/clear10_c32_280800.nc at chunk 1 (9984 CASIMPT_LIST lines). pc, rce and sy have no na=0 chunk even at chunk 1-3.
  - Multicore, NaN poison and mask 1 exact.
  - Host pairs g1-vs-g2 and g1-vs-g2off IDENTICAL.
  - SAB_LIST caught (2.0e-6..4.5e-3 at 20/20 steps; the dropped point held qs/qg every time).
  - Schedule-check negatives N1-N4 FAIL as wanted ($SCRATCH/tmp/g2neg/schedcheck_negative_N1-N4.txt).
  - ptxsum: barrier kernels 4 (the K1 reduction pairs only).
- Advisor reviews (LOG "[orch G]"): G-f1 (twin, sabotage, restart pass; column twin nover > 0 on 27 lines, within the rule), G-g1, G-g2. All blocking points were dealt with before queuing.
- New tools: g_kern.py (layout f1/g1/g2 detected per run; KIsum/LIST/ALLPT rows; fails UNMAPPED/AMBIGUOUS), g_mkjob.py, g2_hostgate.sh, g2_probe.sh. e1_nexpect.py and e1_schedcheck.sh now count 1-D, serial and list loops (backups .bak_wG). build_s23.sh has S23_XDEF and the casfm case.

## Queued runs (1-GPU short; jobs/g_*.job, pass conditions in each header; run dirs $SCRATCH/monc/runs/casim23/gpu/g*). Estimate ~0.7 GPU-h.
| task | job | pass condition (stated before the run) |
|---|---|---|
| 20_00741_6046 | g_tim | Report plus rules. nsys pc m0 interleaved f1, g1, g2, g2k x2; fastmath g2 x2; m1 g1/g2 and bx f1/g2 = single-run controls (no percentages); tcase g2 and fm x2. g1 ANCHOR: f1 KI3 must reproduce 2.585 ms within 3% for the e1 rule (g1 KI3 within 10% of 2.085) to apply, else judge g1 vs f1 in-task (expected about -19%). g1: KIb and K4a <= 10% above f1 (0.420, 0.490); total <= f1. g2: KI sum down 1.5-3.6 ms vs g1; list kernels <= 0.1 ms; all-point kernels within 5% of g1. KEEP/DROP: g2 kept if every bitwise gate passes and the median CASIM total < g1 in BOTH pairs (gain < 1.5 ms = "prediction missed, kept"); total >= g1 in either pair -> compaction off by default in a follow-up. |
| 21_00742_8402 | g_pairs | nofma, all IDENTICAL with NONZERO OK and chk PASS: g1 vs f1 (pc, pcf, rce, rcef, sy3f), g1 A-vs-A pc; g2 vs g1 (pc, pcf, rce, rcef, sy3f, pcdt, bx, rn52), g2 vs f1 pc and bx; chunk 300 pc, clear10 chunk 1; g2 column vs point pc; g2 A-vs-A pc, pcf, rcef; mask 0/1 rce, pcf; NaN poison pcf (ws_nan off vs on). |
| 21_00743_9883 | g_twin | g2tg_pc vs g2tg_pc_col twin lines identical digit for digit (100 steps). Sabotage g2tg_sl_pc: worst rel >= 1e-9 at each of 20 steps while column <= 1e-11; every CASIMPT_FAULT line has qi+qs+qg > 0; the step-1 CASIMPT_FAULT line equals the host one (entry 17703 of 35406, (k,c) 40 555, qs 7.4328E-08). Restart g2_rs_pcdt BITWISE_EQUAL, NONZERO OK, chk act "2 1". |
| 22_00744_9850 | g_fma | Gates: FMA g2 A-vs-A pc and bx IDENTICAL; fastmath g2 A-vs-A pc IDENTICAL. Report-only (the spool may mark the task failed): FMA g1 vs g2 point 1 step; FMA column vs g2 point 1 step; FMA g2 vs fastmath g2 at 1 step (max rel per field) and 100 steps (domain-mean q_2..q_11, th, qv). |

## How to check the results
- `grep -h GUARD jobs/g_*.log` (any FAIL invalidates that run); `grep -h "PAIR\|NONZERO\|chk_\|CASIMPT_NQ\|RESTART_TEST" jobs/g_*.log`. An A-vs-A control that differs on the all-GPU path means nondeterminism: tell the lead at once.
- Timing: `python3 g_kern.py <runs...>` on the gns_* nsys dirs, mean and median-based, ice_dg separate. Apply the g_tim header rules exactly as written, anchor first.
- FMA and fastmath report-only: f1_snapdiff.py (needs radar_env python for netCDF4). Word the FMA results as REPORT_D s.7.2.
- Sabotage: compare the per-step worst rel of g2tg_sl_pc with g2tg_pc_col; check the CASIMPT_FAULT lines.

## CPU timing (done; REPORT_D s.7.4)
- 14084996: 9 of 13 runs. It stopped because its set file was rewritten during the job ("Stale file handle").
- 14195284 (g_cputime): all 4 runs died at MPI start on a CPU node (UCX rc_mlx5, ibv_reg_mr against ulimit -l 8192 kB). The gct_* dirs are kept.
- 14197287 (h_cputime, UCX_TLS=sm,self):
  - 32 ranks: 110.8 ms/step, CASIM 40.5 (36.6%).
  - 96-rank whole-step figures (133-166) are NOT comparable (collectives slowed). Keep 14084996's 48.8/52.4.
  - CASIM alone at 96 ranks: 16.8-17.9 ms/step, about equal to GPU CASIM f1 (17.8).
- GPU (1 A100) vs half a node: 1.37-1.47x whole step; vs 32 ranks about 3.3x.
- No available QOS allows a full 192-CPU node.
- UCX (lead ruling): use UCX_TLS=sm,self ONLY for CPU/host multi-rank test runs on nodes where ibv_reg_mr fails (a CPU node, a CPU node), set per script. Never in the GPU MPIENV (GPU needs cuda_copy/cuda_ipc). Timing runs stay as they are.

## Open questions and risks
- Device pt_nq is read by KI3 again (checked at init on 1 rank). No multi-rank GPU run has exercised it: add it to the deferred multi-rank GPU pair.
- -gpu=fastmath applies to all device code, not only CASIM (the user's wording was "for CASIM"). A CASIM-only fast-maths option would need per-file flags.
- The FMA column-vs-point process kernel for qi/ni is not identified (report-only).
- Unexplained small items from f1: ice_dg +3-4%, bx K0 +11-15%, bx pack medians 55-167 us.
- na=0 chunks are only exercised with 1-column chunks on the clear10 dump.
- Host pair GUARD lines read "GUARD FAIL" by design (f2_hostpair.sh); a host-mode guard word would be clearer.
- Pre-existing: warm sedimentation off aborts on the gpu-casim path (187f39a check); ice_dg is paid in every run (no run-time dg off).
- Rule (PLAN): never edit a file that a queued or running job reads.

## Next steps
1. Judge the batch with an advisor review on the raw outputs. Write it into REPORT_D s.8.
2. If g2 is kept: next in the ice cost plan, re-ranked from the g_tim per-kernel table:
   - (b) ice_dg point-parallel (~4 ms/step, paid in every run; dg pairs bitwise, sums in today's order);
   - (c) registers/occupancy in KI1a-c/KI2;
   - (d) sedimentation level range (last or dropped).
3. If g2 fails its keep rule: make compaction off by default (CASIM_GPU_NO_COMPACT) and go to (b).
4. If any gate fails: first check the GUARD lines, then the chk lines, then the CASIMPT_LIST/CASIMPT_FAULT lines, then g2-vs-g1 pairs per case.
5. Fast maths: report the measured gain to the user through the lead. Any acceptance ensemble needs the lead's OK first, with the statistic and the s0-s5 spread fixed beforehand.
6. Deferred: multi-rank GPU pair (incl. device pt_nq), hero-build gate before merge, tiled ice 256^2/512^2, bomex 512^2, regress_casim guard, generated slot table, dg gating option, warm sed-off fix.


## Lead addendum (10 Dec 2026, 21:50Z)
- The UCX failures (14195284 on a CPU node, 4-rank host runs on a CPU node, and GPU workers 14223465/6, whose first runs looped on UCX errors for 90 min) had ONE cause: Slurm copies the submit host's limits, and a CPU node has memlock 8192 kB. Fix: the lead submits with `sbatch --propagate=NONE`. UCX_TLS=sm,self is no longer needed for Slurm jobs; interactive host tests on a CPU node itself still need it.
- The h_cputime (14197287) 96-rank whole-step figures were taken under this fault plus sm,self: still NOT comparable.
- g_tim and g_pairs were requeued; their partial first-run dirs are renamed *.ucxfail_<job> (out.log 144 GB and 76 GB). Ignore them.
