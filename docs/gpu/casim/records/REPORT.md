# REPORT: warm CASIM point kernels on the GPU (plan step 23, phases B-C2, judged in D0)
Draft by worker D, 10 Dec 2026. Code: gpu-casim-s23 @ ffa5fbb (9f05f2f pushed; ffa5fbb adds only an init error, not pushed). Results: phase C2 spool tasks 20_00714..27_00723 (1 GPU each, A100-SXM4-40GB) and the D0 CPU runs (LOG.md "[worker D]", 10 Dec). Option: casim_point_kernels=.true. (default .false. = the current GPU column path, unchanged). D0 verdict: verified correct (advisor, REVIEW_D0.md Follow-up 1).

## 1. Correctness
Every run printed GUARD OK. "Twin" = GPU CASIM kernel against host CASIM every step, on host dynamics. "Pair" = two all-GPU runs compared bit for bit: dump, first snapshot, and diagnostics at 12 times over 300 steps.

| check | set-up | result |
|---|---|---|
| twin, point m0 / m1 / fused | RCE_casim_noice 32x32 dump_28800, 1x1, 100 steps | worst rel 1.56e-12, nover <= 4; all three identical |
| twin, point m0 / m1 / NaN workspace | bomex_casim 64x64 dump_3600, 100 steps | worst rel 3.18e-13, nover 0 |
| sabotage a: praut x(1+1e-6) | RCE twin | caught: 1.04e-6 every step, nover up to 952 |
| sabotage b: mask without the supersaturation term | bomex twin 3600-3700 | caught: rel 1.0 (sq4) in 51 of 100 steps, nover up to 8 |
| sabotage c: rain flux x(1+1e-6) | RCE twin | caught: 1.37e-6 every step, nover up to 2903 |
| pair A-vs-A controls (RCE point 1x1, RCE column 1x1, RCE column 5x2, bomex point, bomex column) | all-GPU, 300 steps | IDENTICAL |
| pair column vs point | RCE 1x1, bomex | IDENTICAL, nonzero checks pass |
| pair mask 0 vs 1 | RCE 1x1 | IDENTICAL |
| pair column vs point, 5x2 substeps (max_step_length 0.3, max_sed_length 0.2, dt 1.5 s) | RCE, 300 steps | IDENTICAL (dump 0/44, diag 0/170); five non-zero diagnostics (see 1.2) |
| pair column vs point on 125e46d | RCE 1x1 | IDENTICAL with non-zero dg: the GPU does not have defect 3 |
| restart, point on, all-GPU | RCE 28800->29100 vs 29000->29100 | BITWISE_EQUAL, NONZERO OK |
| substep counts reach the point path | host, casim_point_count | CASIMPT_ACT "nsubsteps 5 nsubseds 2" (5x2), "5 1" (5x1), "1 1" (default) |
| regress_casim, option off | monc_casim set | PASS = default path unchanged up to step 100. Bomex's inherited step-300 tolerance is 2, so step 300 is not tested there; no guard |

The 300-step pairs rest on the final dump plus 12 diagnostic times. After a restart MONC writes only the first listed snapshot (28801 / 3601).

### 1.1 GPU-vs-host twin with process substeps
The GPU-vs-host twin with process substeps fails at O(1) in cloud number (nl, sq4), and it fails the same way for the pre-existing column port.
- Cause, shown on the host: CASIM's saturation adjustment leaves qv = qs to round-off, and activation (iopt_act=0) then switches on the round-off sign of the next substep's dmass.
- A 1-ULP qsat change at about 1 in 16 values, on one side only, reproduces the counts.
- The device function responsible is not identified.

GPU twins (c2_tw34):
- Point 5x2 and column 5x2 print the same TWIN lines to every digit.
- Point 5x1 fails the same way. Point 1x4 (sedimentation substeps only) passes (1.5e-12).
- At step 28801 (5x2): sq4 rel 0.39 with nover 23; sth 1.1e-4 with nover 3. Worst over 100 steps: 0.990.

Host reproducer: worktree casim-s23-qsulp, builds build/d0-cascpu-qsulp1/2/3. With -DS23_QSULP, only the point path's qsaturation result moves up 1 ULP (x(1+1.1..2.2e-16)); the host reference is untouched. Host twins, RCE dump_28800, 30 steps:

| run | 1x1 worst (nover) | sq4 nover mean / max, 5x1 | sq4 nover mean / max, 5x2 | steps with sq4 rel > 0.01 (5x1; 5x2) | max worst | sth max rel (5x1; 5x2) |
|---|---|---|---|---|---|---|
| GPU tg2_rn51/52 | 1.56e-12 (0) | 13.4 / 25 | 13.3 / 23 | 11; 16 of 30 | 0.990 | 1.1e-4; 2.8e-4 |
| host control, unperturbed | - | 0 (30/30 exact) | 0 (30/30 exact) | 0 | 0 | 0 |
| host, mode 3 (1 in 16 values) | 1.25e-12 (0) | 9.8 / 19 | 8.8 / 22 | 9; 8 of 30 | 0.993 | 3.0e-5; 3.5e-6 |
| host, mode 1 (about half) | 1.27e-12 (0) | 59.5 / 83 | 60.9 / 80 | 26 of 30 (5x1) | 0.993 | 3.8e-4 |
| host, mode 2 (all) | 1.28e-12 (0) | 99.0 / 115 | 98.5 / 121 | 30 of 30 (5x1) | 0.997 | 3.8e-4 |

At 1x1, mode 3 touches as many points as the GPU does (sq1 ndiff 11 at 28801 in both).

Mechanism (-DS23_QSDBG prints qv/qs-1 in condevp wherever |qv/qs-1| < 1e-12, on both sides; one step, 28801):
- 1x1: no such points.
- 5x1: 1034 point-substeps per side, identical lists on the two sides. Median |qv/qs-1| 1.4e-15; 59 exactly 0; most common values 0, 2.2e-16, 4.4e-16, 8.9e-16. dmass > 0 at 417, < 0 at 558.
- With the perturbation, the point side has dmass > 0 at 426 and = 0 at 46.
- dmass > 0 activates nl up to fixed_cloud_number (150e6); dmass < 0 leaves nl alone. So nl is discontinuous in round-off after the first substep: CASIM's own behaviour on any host or compiler.

Consequence: with process substeps, a GPU-vs-host twin cannot be at round-off. Acceptance at substeps = (i) host cpunofma point-vs-column twin exact, and (ii) GPU point vs GPU column bitwise with A-vs-A controls. The GPU-vs-host twin is reported, not a gate. This applies to the merged column port (monc_casim) too.

Not shown: which device function differs from the host in its last bit. exp in qsaturation is the candidate; -gpu=math_uniform does not promise glibc's last bit. Showing it needs a GPU.

### 1.2 Diagnostics with substeps
- dth/dqv_cond_evap_total are 0 with any process or sedimentation substep, on the host column path too. Host runs (d0_cev): 5x2 gives 0, 1x1 non-zero, 5x1 and 1x4 both 0.
- Reason: procs is zeroed per substep (micro_main.F90 l.1885, l.2474) and the diagnostic is read after the loop (l.927-929). The point path copies this (keep1).
- The rate diagnostics hold the last substep only (pcond_total max 1.28e-4 at 1x1, 2.39e-6 at 5x2).
- The c2_pairs "DIFFER" came from this nonzero check alone. The two names are now dropped for the substep pairs.

## 2. Cost (full nsys kernel csv, FMA build s23x-casfast, all CASIM kernels summed)

| case | path | CASIM ms/step | ns/point | ns/column | pack/unpack share | set-up kernel share | MONC timestepping |
|---|---|---|---|---|---|---|---|
| bomex 64x64x76 (8.2% active) | column | 18.16 | 58.3 | 4433 | - | - | 7521 ms / 300 steps |
| | m0 | 1.76 | 5.65 | 429 | 41% | 22% | 2604 |
| | m1 | 1.82 | 5.83 | 443 | 34% | 19% | 2630 |
| | fused | 1.45 | 4.65 | 353 | 31% | 24% | 2352 |
| | m0 on 125e46d (K2a 130) | 1.74 | 5.60 | 426 | 40% | - | 2590 |
| RCE 96x96x83 (3.8% active) | column | 28.62 | 37.4 | 3106 | - | - | 10750 |
| | m0 | 4.53 | 5.93 | 492 | 38% | 26% | 3265 |
| | m1 | 5.17 | 6.75 | 561 | 33% | 23% | 3412 |
| | fused | 4.36 | 5.70 | 473 | 40% | 24% | 3257 |
| bomex 512x512x76 | column | 691.8 | 34.7 | 2639 | - | - | 38670 / 50 steps |
| | m0 | 57.3 | 2.88 | 219 | 36% | 16% | 6927 / 50 steps |

- CASIM speed-up, point m0 against column: 10.3x (bomex 64^2), 6.3x (RCE 96^2), 12.1x (bomex 512^2). Whole step: 2.9x, 3.3x, 5.6x.
- Target 3-5 ns/point: met at 512^2 (2.9). Not met at 64^2 and 96^2 (5.7-5.9), where fixed per-launch costs weigh more.
- m1 against m0: +3% (bomex) and +14% (RCE). Most of the cost is the wrapper's pack/unpack (33-41%) and the set-up kernel casim_warm_pt_step_172 (16-26%), not process arithmetic. So the mask buys little at these sizes.
- High activity at large size (the ice regime) is not measured: bx512 m1 was not run.
- Register cost of the defect-3 fix (K2a 130 -> 146): +0.9% in the CASIM kernels and +0.5% in timestepping, one run each, so within noise. Keep 9f05f2f's form.
- Aside, not explained: in the point-path nsys runs, some non-CASIM kernels take longer than in the column run (bomex 64^2: diffusion 21.8 vs 8.1 ms over 40 steps, psrce 12.4 vs 0.7; all non-CASIM kernels 5.4 vs 4.2 ms/step). One run each; repeat before relying on whole-step ratios.
- CPU node: there is no warm figure on the same state. The ice reference (monc_casim_perf, RCE295_pcool 100x100, 96 ranks) is 1.4 us per column-step of CASIM, against 24 us for the old GPU column kernel. Warm point here is 0.2-0.5 us per column-step, but warm and ice are not comparable. One CPU job would give a like-for-like figure.

## 3. ptxinfo
nofma s23x-casacc at 9f05f2f, 0 spills everywhere:
- Point kernels: K0 90 registers, K1 56, K2e 104, K2a 146 (130 before the fix; FMA 128), K2b 128, K2c 104, K3a 104, K3b 80, K4a 106, K4b 80.
- Wrapper: casim_point_chunk_1063 128, _1030 38, _1026 24.
- Old column kernel: 92 registers, 240 B stack.

## 4. Open points
- Which device function differs from the host in its last bit: needs a GPU (planned: a device-vs-host qsaturation/qsi check over the step-28801 (T,p) values in the first phase D GPU batch).
- Hybrid (host dynamics + GPU FFT) nondeterminism: the lead's defect, outside step 23. The all-GPU controls are identical.
- Coverage gaps: pos5 never exercised; rce_casim_noice's regression window has no rain; bomex has no substep pair; 1x4 has a twin only.
- mbl_sc_casim's shipped configuration aborts at exit (outside step 23).
- Not run: bx512 m1/fused, a CPU-node warm figure, repeats.

## 5. What ice needs
- Processes: nucleation, deposition and sublimation, riming, aggregation, melting, homogeneous freezing, graupel; 3 more sedimenting species; thresholds at 0 C and at ice saturation. Expect more registers: plan the kernel split by stage, as K2a and K2e were split.
- Acceptance:
  1. host cpunofma point-vs-column twin exact (RCE_casim, RCE295_pcool from spun-up dumps), with and without substeps;
  2. GPU point vs GPU column bitwise with A-vs-A controls, incl. substeps, with CASIMPT_ACT in every pair;
  3. GPU-vs-host twin reported with nover per field, not a gate; expect flips at 1x1 too (qv=qsi, nucleation, melting);
  4. sabotage per new process class, each shown active;
  5. nonzero lists per substep setting.
- Cost: measure at high activity on a large domain (m1 at 512^2).
