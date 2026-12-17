# DESIGN_L1: ranked speed-up plan for the CASIM point path on the GPU (team L, worker L, 11 Dec 2026; design only, no code)

Base: gpu-casim-s23 @ cd73736 (J1), build s23x-casfast-j1 (FMA production, point path, mask mode 0). Case: RCE295_pcool, ice option
22222, 500x500x99 tiled from r295pc_cpu_s4 dump_280800 (team K). Every figure below cites its source. Gains are ranges, at 500x500 on one
A100, per model step. Nothing here has been run for L1 (no GPU time used). Revised after advisor REVIEW_L1 (edits E1-E8, marked [E#]).

**[E5] Scope of every gain figure:** this case and window only: RCE295_pcool at 34% active points, nsubsteps 1, nsubseds 2, no
diagnostic sample step in the window, 16 chunks per step. Other states (more or less cloud, substeps, warm cases) move every figure.

## 1. What the numbers are

**Sources**
- K-nsys = nsys run k5k_ns (task 20_00812, 30 steps, profiler on): `runs/casim23/gpu/k5k_ns/k_kern.txt` (j1_kern.py, median-based
  ms/step = median per launch x launches / 30) and `stats_cuda_gpu_kern_sum.csv`. The CASIM total there is 228.6-239.7 ms/step. The
  range is for the short last chunk: 16 chunks of 16384 columns, the last of 4240 (REPORT_D s.12.4).
- Whole step: 362.7 / 363.1 ms/step without the profiler (REPORT_D s.12.3); the nsys run's own window is 375.4.
- ptxinfo: `build/s23x-casfast-j1/build.log` (registers, stack, spills).
- Byte estimates are static code reads (DESIGN_D s.10 table, updated for J1 and the dg writes), not measurements. **ncu cannot be used on
  ORCHID** (ERR_NVGPUCTRPERM, monc_casim_perf LOG.md l.99), so no measured memory throughput or stall reasons exist. Each option below
  therefore carries a pre-stated prediction, and its timing task decides it.

**Ceiling (Amdahl).** CASIM is 61-64% of the GPU step (REPORT_D s.12.4). Removing all of it would give at most 363 -> ~130 ms/step, a 2.6-2.8x
whole-step speed-up. An option that saves S ms/step speeds up the step by 363 / (363 - S): S = 10 gives 1.028x, S = 30 gives 1.09x, and
S = 100 gives 1.38x.

**What the flat ~9.5 ns per point means** (advisor risk 1). At 100x100 the 10000 columns are one chunk of 0.99M points. At 500x500 each
chunk is 1.62M points (16 chunks). So the GPU was already saturated by one chunk at 100x100, and the flat per-point cost says only that.
It does **not** show that the kernels are memory-bound. The per-kernel view below is mixed: a few kernels look bandwidth-bound and most look
latency/occupancy-bound. **[E5] The "eff. TB/s" column carries at least +-30%**: the B/pt are static estimates (pack at 1.39 of 1.555
TB/s, with a gather, suggests its B/pt is set high), so "bandwidth-bound" is an inference, not a measurement.

**Launch overhead is small.** All GPU kernels sum to 364.6 ms/step against a 375.4 ms/step window in the same run (K_SHARE line,
jobs/k_gpu_500_1km.job.20_00812_6010.*.log). So all launch gaps and host work in the whole model come to about 11 ms/step. CASIM makes
about 16 x 25 = 400 launches per step. **Fusing kernels only to cut launches can save at most ~3% of the step.** Fusion gains below
come from memory traffic only.
*Correction (12 Dec 2026, L2 verdict V4):* the L2 chunk probe contradicts this bound. One chunk of 90000 columns on 1 GPU at
300x300 saves 5.8-5.9 ms/step (131.2 against 137.0, 4.3%), more than the ~3% bound above. The bound came from the summed
kernel time against the window in one 500x500 run. It does not cover the time saved inside kernels when they run over more
columns at once. Treat it as indicative only.

## 2. Per-kernel split at 500x500 (K-nsys, median-based, upper end of the chunk range)

Points per full chunk: 16384 x 99 = 1.62M (all-point kernels); active 34.2% = 0.555M (KI kernels, the g2 list). us/launch is the median.
"B/pt" is the static estimate, "eff. TB/s" = B/pt x points / us. A100-40GB peak is 1.555 TB/s; 1.0-1.4 means bandwidth-bound. The
occupancy column assumes 128-thread blocks, 64K registers per SM, and a 256-register warp granularity.

| kernel | what | ms/step | % CASIM | launches/step | us/launch | regs / stack B | occupancy | B/pt (est.) | eff. TB/s | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| K3a | sed queries + fluxes, all points, nsed>1 | 26.3 | 11.0 | 16 | 1646 | 106 / 288 | 0.25 | ~200-280 | 0.2-0.28 | compute/latency (5 queries, 5 fall speeds) |
| K3b | sed apply, all points, x nsubseds(2) | 28.7 | 12.0 | 32 | 897 | 122 / 192 | 0.25 | ~400-600 | 0.72-1.08 | near bandwidth |
| K0 | qmod, tidy, 5 queries, all points | 22.5 | 9.4 | 16 | 1405 | 82 / 320 | 0.31 | ~600 | 0.69 | mixed |
| K1 | mask, flux zeroing, dg reset, all points | 12.8 | 5.3 | 16 | 798 | 58 / 112 | 0.50 | ~400 (224 of it dg reset) | 0.8 | near bandwidth |
| KI0 | queries, J1 mask clear, warm rates (active) | 11.2 | 4.7 | 16 | 701 | 99 / 368 | 0.25 | ~400 | 0.32 | latency |
| KI1a+b+c | collection (active) | 23.9 | 10.0 | 48 | 474/358/661 | 178-199 / 320-336 | 0.125-0.19 | ~320-440 | 0.37-0.54 | latency, low occupancy |
| KI2 | wetgrowth .. melting (active) | 16.2 | 6.8 | 16 | 1012 | 161 / 256 | 0.19 | ~600-1000 | 0.33-0.55 | latency |
| KI3 | ensure_positive, gpl sums, update_q (active) | 24.0 | 10.0 | 16 | 1500 | 168 / 208 | 0.19 | ~600-1400 (J1: conditional slot reads) | 0.22-0.52 | not known (s.4 R8) |
| KIb | condevp (active) | 6.3 | 2.6 | 16 | 391 | 184 / 304 | 0.125 | ~480 | 0.68 | mixed |
| KIc | queries, sed fluxes (active) | 12.2 | 5.1 | 16 | 761 | 108 / 288 | 0.25 | ~280 | 0.20 | compute/latency |
| L1-L3 | KI active list | 2.2 | 0.9 | 80 | - | 20-38 / 0 | - | - | - | - |
| K4a | tidy2 (qtidy), all points | 12.7 | 5.3 | 16 | 794 | 152 / 368 | 0.19 | ~480 | 0.98 | bandwidth |
| K4b | final tendency, surface, dg cond | 11.5 | 4.8 | 16 | 718 | 117 / 0 | 0.25 | ~480 | 1.08 | bandwidth |
| pack | MONC -> pk_ (casim.F90 l.1063) | 7.8 | 3.3 | 16 | 485 | 40 / 0 | 0.75 | ~420 | 1.39 | bandwidth (at peak) |
| unpack | pk_tend -> s-fields, dg copies (l.1111) | 13.7 | 5.7 | 16 | 857 | 138 / 0 | 0.19, one 128-thread block per column (99 lanes) | ~350-450 | 0.66-0.85 | latency (schedule) |
| ice_dgl | ice diagnostics, level kernel (l.1310) | 7.3 | 3.0 | 16 | 457 | 92 / 0 | 0.31 | - | - | diagnostics only |
| rest | K1red, pack0, ice_dgs, init | 0.5 | 0.2 | | | | | | | |
| **TOTAL** | | **239.7** | 100 | | | | | | | 228.6 with the short last chunk |

The median-based totals leave out the first-call costs: the total-based figure is 269.2. Those costs are paid once per run (unpack,
ice_dgl, KI0 first touch).

## 3. Ranked options

Gain = saving in CASIM ms/step at 500x500 on one A100 (% of CASIM 239.7; % of the 363 ms step). Ranked by expected gain against
risk and effort, bitwise-exact items first except where the gain is much larger. Every bitwise item has these **common gates**, stated
before any code:
- host cpunofma twins exact (pc32, rce, synthetic, bx);
- -acc=multicore race check;
- e1_schedcheck OK; ptxinfo with 0 spills;
- GPU nofma pairs, new vs cd73736, bitwise (bcmp_same) on pc, pcf, rce, rcef, sy3f, pcdt, bx, rn52 and clc1, with diagnostics every step;
  **[E4]** no case in that set has more than one chunk with active points (100x100 = 10000 columns < 16384; clc1 has 0 active), so
  every phase adds a pc pair and a pcdt pair with casim_gpu_chunk=3000 (4 chunks, the last one of 1000 columns). From L4 on, the
  reference is the last kept commit, plus one pair back to cd73736;
- A-vs-A controls;
- one sabotage per new part, caught (an expected-DIFFER job exits 0 when it is caught);
- restart bitwise (pcdt);
- FMA A-vs-A plus the FMA new-vs-ref pair (report-only unless bitwise is expected);
- timing: one task, ref / new / ref / new interleaved, median-based, with an anchor and a pre-stated keep rule.

### Rank 1. R2: CASIM process diagnostics only on diagnostic sample steps (bitwise outputs) - 11-20 ms/step (5-8%; 3-5.5% of step)
*Measured (12 Dec 2026, L3 verdict W4, REVIEW_L3_verdict.md):* 300x300 on one A100 (90000 columns, one size only), median-based
CASIM kernel sums 89.0 -> 81.0 ms/step, a saving of 8.0 ms (9.0% of CASIM), and whole step 136.2 -> 128.5 ms/step (7.7 ms, 5.7%).
Only with only_compute_on_sample_timestep=.true., on non-sample steps. One diagnostic sample step costs about 6.1 s at 300x300 in
both builds, about 6.8 ms/step at the case's interval of 900: the size of R2's whole gain (a separate finding).
- **What.** gl_dg (casdiags%l_process_rates) makes every step:
  - fill the ice dg arrays (ice_dgl 7.3 ms);
  - reset 28 dg slots per point in K1 (224 of K1's ~400 B/pt);
  - write dg rates in KI3, K3b and K4b;
  - copy 12 warm dg fields per point in unpack (l.1160 loop).

  MONC reads these only when it samples diagnostics. Other components already gate on `current_state%diagnostic_sample_timestep`
  (buoyancy, diffusion, damping, coriolis, flux_budget, diagnostics_3d). RCE295_pcool samples every 900 steps, so 99.9% of steps would
  skip the dg work.
- **Change (MONC wrapper only, casim.F90).** Pass `dg_on = gl_dg .and. current_state%diagnostic_sample_timestep` to the point chunk,
  and call casim_ice_dg_kernel only then. The CASIM tree is unchanged (dg_on is already an argument of casim_warm_pt_step).
- **Gain.** ice_dgl 7.3 (certain if the gate holds) + K1 dg reset 3-6 + unpack dg loop 2-4 + KI3/K3b/K4b dg writes 0-3 = **11-20**.
- **Exactness.** dg arrays are write-only in the kernels: dgo only guards dg stores (checked in casim_warm_pt_step.inc K1, K2a/b, KI3,
  K3b and K4b), so prognostics are bitwise by construction.
- **Gate.** Besides the common gates:
  - pairs with diag_writer every step, and every 10 steps: every diagnostics file and dump byte-identical to cd73736. On a sample step
    the dg are computed exactly as today; the every-step pair is a no-op proof.
  - **consumer audit before code:** list every reader of casim_monc_dgs and casim_prof_dgs (diagnostics federator, conditional
    diagnostics, profile_diagnostics, any time accumulation, the column path). If any reads on non-sample steps, R2 is dropped or
    limited to the unread fields.
  - sabotage: gate with the wrong step (sample step - 1), expected DIFFER on the diagnostics only, prognostics identical.
- **[E7] Dependence on only_compute_on_sample_timestep.** current_state%diagnostic_sample_timestep is false on non-sample steps only
  when only_compute_on_sample_timestep=.true.:
  - the case sets it; it is read in gpudyn.F90 l.46-51, iobridge.F90 l.1349 and diagwriter.F90;
  - the global_config default is .false., and then every step is a sample step and R2 changes nothing.
- **[E7] Audit additions** (host, before code):
  - casim_profile_dgs's timestep_callback reads casim_monc_dgs every step and has no sample test of its own. Its totals are reset at
    first_timestep_column each step, so only the sample step's values reach output, but this has to be confirmed.
  - The flag must be set before casim runs in the step: component order.
  - time_basis, and IO-server runs with several sampling intervals.
  - The first step and a restart.
  - Snapshot, checkpoint and conditional diagnostics as readers.
  - Gate addition: one pair with only_compute_on_sample_timestep=.false., which must be identical.
- **Not a default-behaviour change** (advisor's view, REVIEW_L1), conditional on a clean audit. The gain exists only with
  only_compute_on_sample_timestep=.true., and the point path is opt-in. If the audit is not clean, it goes to main as an escalation.
  Warm cases gain only the K1 and unpack parts.

### Rank 2. R1: sedimentation over compacted lists (bitwise by the i1 argument) - 10-28 ms/step (4-12%; 3-8% of step)
*Measured (12 Dec 2026, L4 verdict X5, REVIEW_L4_verdict.md):* 300x300 on one A100, one size, one case: body saving 9.1 ms/step
(K3a, K3b), list cost 33.8 ms/step, net -24.7 ms/step; whole step 129.3 -> 153.2-153.8 (+18.5%). Correct, NOT KEPT. The list cost
was estimated from the KI list (one logical per point); the sedimentation predicate reads the mask, ten slots and two levels of
flags, twice per build. See R1b.
- **What.** K3a and K3b run over every point: 55.0 ms/step, the largest group (23% of CASIM). On the pc state the host counts 63% of
  K3a/K3b point bodies as provable no-ops (REPORT_D s.10.1: the i1 predicate pt_sedskip, DESIGN_D s.13.3). i1 skipped them per lane
  and saved 0.01 ms, because a warp of 32 levels almost always mixes skipped and kept points (REPORT_D s.10.2). A compacted list
  removes them at warp granularity, which g2 did for the KI kernels (REPORT_D s.8.2: CASIM 17.2 -> 14.4 ms/step at 100x100).
- **Change (CASIM tree).** A list of points per sed substep, built with g2's L1-L3 machinery (deterministic counts and an exclusive
  scan, no atomics):
  - K3a list: points with pt_sedskip(k,c,k,k) false;
  - K3b list: points with pt_sedskip(k,c,k,min(k+1,nz)) false, plus every k = 1 point (ws_pw, ws_pc are never skipped, as in i1).

  K3a and K3b loop over their list with the g2 block/lane collapse(2) form; skipped points keep their values, as proven for i1.
- **Gain [E1].**
  - Kept fractions from the host smoke run on pc32 (DESIGN_D s.13.5): K3a skips 63.6% (keeps 0.364), K3b skips 62.8% (keeps 0.372).
  - Compaction cost relative to the kept fraction: 1.0 (ideal) to 1.75. The upper value is g2's measurement: 34% active took the KI
    kernels from 7.62 to 4.54 ms, i.e. 1.75 x the active fraction (REPORT_D s.8.2).
  - K3a: 26.3 x 0.364 x 1.0-1.75 = 9.6-16.8. K3b: 28.7 x 0.372 x 1.0-1.75 = 10.7-18.7.
  - Three list builds per step (K3a once, K3b twice) at the KI list's 2.2 ms/step each (k5k_ns LIST row) = 6.6, up to ~10 if the
    predicate loads cost +50%.
  - New total 27-45 against 55.0, so the saving is **about 10-28 ms/step**.
- **[E6] Conditions for the exactness argument** (written into the L-phase design):
  - each list is built after the last writer of what its predicate reads (ws_act, own-point ws_q, ws_fo at k and k+1) and immediately
    before its kernel: three builds at nsubseds 2, none reused;
  - each point appears at most once;
  - level 1 is always in the K3b list.
- **Exactness.** The i1 proof carries over: a skipped point is an empty, inactive point with no flux out of k and none into k from k+1,
  so its body is a no-op bitwise (DESIGN_D s.13.3). i1 was IDENTICAL on 9 cases plus the restart (REPORT_D s.10.1). The list changes
  only which threads run the body, not its arithmetic.
- **Gate.** Besides the common gates:
  - a count build checking list length = predicate count at every substep;
  - SAB_SED (the k+1 term dropped from the predicate) caught by twin and pair;
  - the dt-crossing pcdt (nsubseds 2 then 1);
  - bx, where whole warps are empty (i1's gain case), is in the pair set.
- **Keep rule.** K3a + K3b + the new list kernels < 0.85 x (K3a + K3b) of ref in both interleaved pairs, and the CASIM total is
  below ref in both.
- **Interaction.** R4b (fusing the last K3b into K4) conflicts with this: R1 is preferred because it is the larger gain.

### Rank 3. R7: single-precision CASIM point path, opt-in build only (NOT bitwise) - 30-120 ms/step (13-50%; 8-33% of step)
User rule (PLAN phase L): it may be built, run, verified against double and checked by ensemble statistics as a non-default option
without asking. Only making it the default needs the user's OK.
- **What.** CASIM's working kind wp comes from one place, `variable_precision.F90` (wp = EightByteReal). An opt-in build (-DS23_SP,
  own build directory) compiles the CASIM tree with wp = FourByteReal. MONC fields stay double; pack converts in and unpack converts the
  tendency out (sth += real(tend, DEFAULT_PRECISION)).
- **Why it is large.**
  - Every kernel's traffic halves: the bandwidth-like kernels K3b, K4a/b, K1, pack/unpack and K0 make up ~110 ms.
  - The register count per value halves: KI1a-c, KI2, KI3 and KIb sit at 161-199 registers and 0.125-0.19 occupancy, and could double
    their occupancy.
  - FP32 FMA throughput on the A100 is 2x FP64, and the transcendental-heavy kernels (K3a, KIc, the queries: pow, exp, log, gamma)
    use far cheaper single-precision sequences.
  - **Range [E2], about 30-120 ms/step**, in two parts:
    - bandwidth-like kernels (K3b, K4a, K4b, K1, pack, unpack, half of K0: ~110 ms) at 0.5-0.7 of their time with half the bytes:
      33-55;
    - latency/occupancy-bound kernels (KI*, K3a, KIc, the other half of K0: ~130 ms) at 0-50%: 0-65.

    The top end needs the KI kernels to gain from lower register use, which is not shown. Most uncertain item in the plan.
  - **Free pre-checks before any GPU time** [E2]:
    - the SP build's ptxinfo: registers, stack, 0 spills;
    - the host SP run and twin (step 1 below).
  - **Keep rule** [E2]: a short 1-GPU timing pair (300x300, SP vs DP interleaved, ~0.1 GPU-h) runs BEFORE the ensemble. The ensemble
    (0.8-1.0 GPU-h) runs only if SP CASIM kernels are <= 0.8 x DP in both pairs and the host checks pass.
- **[E3b] What stays double.**
  - Tendencies are (new - old)/dt on absolute values. One FP32 ULP at 300 K is 3e-5 K, i.e. about 1.7 K/day at dt 1.5 s. So the
    absolute state stays double: q_in, dq, ws_qm (qm = q_in + dt dq), q = qm + te in update_q, and K4b's tendency formation.
  - Process rates and the te accumulators (increments, which start at 0 each step) are held in FP32.
  - This makes R7 a mixed design per array rather than a global wp switch. The array list goes in the L-phase design note.
- **Risks.**
  - CASIM constants or limits that need double (huge(), tiny(), 1e-300-like thresholds, exp of large arguments, gamma lookup
    tables). The first step is a host compile and a host SP run, with a NaN/Inf/overflow scan, before any GPU time.
  - Mass and number budgets losing ~1e-7 relative per step.
  - Threshold flips (thresh_small, qsmall, the active mask).
  - Interface: pk_ arrays and the dg kinds change in casim.F90 (still the opt-in build only).
- **Verification plan (fixed before any SP run).**
  1. **Host SP vs host double, per step, 100 steps from pc32 and the 100x100 pc dump.** Record:
     - the worst relative difference per prognostic field;
     - the count of points over 1e-5 relative;
     - the threshold-flip count: active-mask flips (CASIMPT_ACT per step, SP vs DP) and tidy/ensure_positive branch counts (CASIMPT_CNT counters,
       SP vs DP).

     Also report [E3b] the mean bias of the sth and sqv tendencies, SP minus DP, domain-wide and per level.
     Hard fail on any NaN/Inf. **[E3a] Budget rule, fixed in advance:** per step, SP minus DP of the domain-integrated CASIM water
     change (sum over points of rho dz x the total-water tendency) and of the energy change (rho dz cp x the theta tendency, exner
     weighted) must be <= 1% of DP's mean absolute per-step value, and the 100-step cumulative <= 1% of DP's cumulative surface
     precipitation (water) and of its cumulative CASIM heating (energy).
  2. **GPU SP ensemble vs the CPU ensemble r295pc_cpu_s0-s5**, with exactly the procedure that passed the GPU double members
     r295pc_gpu_s10-15:
     - monc_casim LOG.md l.896: restart from dump_259200, window 3-6.5 h, enscmp_nan.py, scalars and profiles as z-scores;
     - six members, seeds as s10-s15;
     - pass if every scalar has |z| <= 3 and profiles have |z| > 3 on no more levels than the double GPU ensemble had (uw 5 of 99;
       others <= 1 level);
     - [E3c] ensemble-mean theta and qv profiles, SP members against the double GPU members s10-15, over the same window:
       |difference| <= 0.5 x the s10-15 member standard deviation on at least 95% of levels, and never more than 1.0 x it (the
       |z| <= 3 gate alone has little power);
     - the statistic, window and thresholds are copied into the job header before any SP run.

     Cost: 100x100 at ~25-35 ms/step, ~15600 steps per member = 7-9 min per member, so ~0.8-1.0 GPU-h for six members, plus a 1-GPU
     timing pair, all within one phase's 1.5 GPU-h.
  3. **Timing.** SP vs DP interleaved at 300x300, as for every option (this is the pre-ensemble keep pair).
  4. **[E3d] Object compare:** the default build's objects equal cd73736's (the SP code compiles only under -DS23_SP).
- **Variant R7a (mixed: single-precision workspaces, double arithmetic).** Saves traffic only, 25-45 ms/step. It stores te
  accumulators and q in FP32 between kernels, so tendencies (new - old)/dt cancel badly. Ranked below R7, as a fallback only if R7 fails
  its budget or ensemble gate.

### Rank 4. R4a: fuse K4a and K4b (bitwise by construction) - 2-9 ms/step (1-4%; 0.6-2.5% of step)
- **What.** Both are per point with no neighbour reads.
  - K4a reads q, qm, te (36 doubles), runs qtidy and writes q, te (24).
  - K4b reads qm, te, q_in, dq (48) and writes tend (12).

  Fused: read q, qm, te, q_in, dq (60) and write tend (12). That is 72 of 120 values, -40% traffic. ws_q and ws_t are not read after
  K4b: the workspaces are module-private to casim_warm_pt and the next call's K0 rewrites them.
- **Gain [E5].** If they stay at ~1 TB/s: 24.2 -> 14.5-17, a saving of up to 9. But K4a is 152 registers plus qtidy and is not shown
  to be bandwidth-bound, so the lower end is 2-3: **2-9**. Registers: max(152, 117) plus some, so occupancy stays at 0.19-0.25
  (the gate requires 0 spills).
- **Gate.** Common gates, plus forced substeps (pcf: K4a does queries when nsubsteps > 1) and a sw_tidy2-off case.
- **R4b** (also fuse the last K3b in: 10-18 ms) is dropped if R1 is kept: compacted K3b cannot be fused with all-point K4.

### Rank 4b (added 12 Dec 2026, after L4). R1b: sedimentation lists built point-parallel (bitwise by the i1 argument) - 0-15 ms/step, uncertain (0-6%; 0-4% of step)
- **Why.** L4 (R1, DESIGN_L4) was correct (19 pairs byte-identical) but NOT KEPT: 300x300 on one A100, whole step 129.3 -> 153.2-153.8
  ms/step, CASIM kernels 81.0 -> 105.7 ms/step (l4_results.txt d68b812d; diff l4_full.diff 52103bbb, branch gpu-casim-s23-l4,
  uncommitted). The sedimentation kernels did fall as predicted (K3a 9.76 -> 4.52, K3b 10.09 -> 6.21: 9.1 ms/step, -47%), but the
  list build (pt_slist) cost 33.8 ms/step: its count (l.120) and fill (l.147) kernels run one thread per column over nz = 99,
  evaluating the predicate twice, with reads nz apart between neighbouring threads (uncoalesced), 885 us per call, 18 calls each per step.
- **What.** One point-parallel pass over (k, c), coalesced, writing a flag per point; then the scan and scatter of the existing KI
  compaction (L1-L3 kernels, 0.8 ms/step for 6 calls, ~0.13 ms per call).
- **Gain (300x300).** Saving 9.1 ms/step against a list cost per build of ~0.2-0.6 ms (predicate pass bounded by K1 after L3,
  0.44 ms per call, which reads more per point; plus ~0.13 ms of scan): 18 builds per step = 3.6-10.8 ms/step. Net -1.7 to +5.5
  ms/step at 300x300; scaled by columns (x2.78) to 500x500, about -5 to +15, quoted as 0-15 (the option is dropped if a probe shows
  the list cost above the saving). Also possible: fewer builds per step (one list per chunk and substep reused by K3a and K3b).
- **Ranking.** Midpoint ~5-7 ms, the size of R4a, but with a wider range and medium effort (new kernels and a design review), so
  after R4a and before R3. First step when its turn comes: a timing probe of the point-parallel predicate pass alone.
- **Advisor's L4 verdict (REVIEW_L4_verdict.md (b)), which revises the estimate above.** Ceiling with a free list: 9.1 ms/step at
  300x300 (11% of CASIM). A separate point-parallel predicate pass still reads the state three times per step, about 3-4.5 ms plus
  2.3 ms of compaction: net 2-4 ms, at the keep line. The version worth a note writes the predicate bytes as a by-product of K1,
  KIc, K3b and K3a (a point skipped by K3b stays skippable for K3a; one pass over bytes for the k+1 term), so the lists cost what
  the KI list costs: net about 6 ms/step at 300x300 (7% of CASIM). Rules for the note: predict the list cost from a measured pass
  over the same bytes; run a 5-minute timing probe after the host gates and before the pair batch. Whether and where it ranks is
  for main and the user. The 'uncoalesced reads' explanation of L4's list cost is a hypothesis; no run tested it.

### Rank 5. R3: unpack as collapse(2) over (column, level) (bitwise) - 4-7 ms/step, or 2-5 after R2 (1-3%; 0.6-1.9% of step)
- **What.** Unpack (l.1111) is gang over columns with vector over 99 levels: one 128-thread block per column, 138 registers, 0.19
  occupancy. It also has a 1-thread surface part and the kls-1 loop in the same kernel. pack (collapse(2), 40 registers) moves similar
  bytes per point at 1.39 TB/s, while unpack manages 0.66-0.85.
- **Change.**
  - The tendency adds go into a collapse(2) kernel.
  - The kls-1 source-term loop ("sth = sth + real(sth)", HANDOVER_H) and the surface and dg parts go into their own small kernels.
- **Gain.** 13.7 -> 7-9 = **4-7**; if R2 has removed the dg loop on non-sample steps, 2-5.
- **Exactness.** The same single addition per element; no reordering.
- **Gate.** Common gates, with diagnostics every step (the dg copies), and sabotage: one species' add skipped at one level.

### Rank 6. R5: K1 at substep 1 folded into K0 (bitwise) - 2-5 ms/step (1-2%)
- **What.** At n = 1, K1 reads back the ws_q that K0 has just written (its qm) to compute the mask. In a fused kernel the mask comes from
  registers.
- **Gain.** It saves K1's 12-double reload and one pass, so **2-5** (less after R2 removes the dg reset). The per-step count na
  (K1red) stays.
- **Gate.** Common gates, plus the forced-substep cases: n > 1 keeps K1.

### Rank 7. R10 [E8]: reduced work at inactive points in the all-point kernels K0, K1, K4a, K4b (bitwise) - 2-8 ms/step (1-3%)
- **What.** K0 + K1 + K4a + K4b = 22.5 + 12.8 + 12.7 + 11.5 = 59.5 ms/step over all points, and 66% of points are inactive. R1 covers
  sedimentation only.
- **What an inactive point cannot skip:**
  - K0's qm = q_in + dt dq and tidy_qin;
  - K1's mask (it defines "inactive");
  - K4a's qtidy (tidy2 acts on small values at clear points too, so it is not a no-op);
  - K4b's tendency. A clear point's tendency is not exactly zero, so a bitwise version must still evaluate
    (te + qm - qi - dq dt)/dt there.
- **What it can skip:**
  - K0's five queries (ws_d) at points where nothing reads ws_d: the ice KI0 redoes its queries on the list, and K3a redoes its own.
    Every reader has to be listed.
  - Possibly K1's flux zeroing, if R1's lists stop needing ws_f at inactive points.
- **Form.** A per-lane branch saves time only for warps (32 consecutive levels) that are entirely inactive (the i1 lesson, REPORT_D
  s.10.2). A compacted list would add a list build for under half of K0. The gain therefore rests on the warp-uniform inactive fraction
  f_w. That is measured on the host first: the count build, as J1's warp-union fraction, ~0 GPU-h.
- **Gain.** If the queries are 40-60% of K0 and f_w is 0.2-0.5: 22.5 x 0.4-0.6 x 0.2-0.5 = 2-7, plus at most ~1 from K1. Call it
  **2-8**. Below 3 by the host f_w measurement: dropped.
- **Ranking.** Below R5 because of the f_w uncertainty; above R6 because it needs no new kernel.

### Rank 8. R6: CASIM chunk size (run-time option casim_gpu_chunk; no code) - 0-5 ms/step (0-2%)
- **What.** 16 chunks of 16384 columns per step at 500x500, the last one 4240 columns.
  - Larger chunks mean fewer launches (bounded by the ~11 ms of all launch gaps, s.1) and fewer under-filled last chunks.
  - Workspace memory is ~1.5 GB per 16384 columns (team K), so 65536 columns needs ~6 GB, inside the 18.5 of 40 GB peak.
  - *Correction (12 Dec 2026, L2 verdict V4):* measured in L2, the 1-GPU peak is 9515 MiB at chunk 16384 and 25389 MiB at chunk
    90000. That is about 3.5 GB per 16384 columns, not 1.5. The saving is 5.8-5.9 ms/step (4.3%) at 300x300, above R6's 0-5 ms
    (0-2%) range. Changing the default chunk needs the user's OK (through main and lead) and a per-GPU memory gate.
- **Measurement in the L2 batch** (no code, 1 GPU, 300x300): chunk 16384 vs 90000, interleaved, two runs each. The result is
  column-local, so expected bitwise; the pair is checked. [E4] "Bitwise" for the default change also rests on the chunk-3000 pairs
  above. Changing the default is a one-line, run-time default with identical output.

### Rank 9. R8: KI3 and occupancy probes (timing-only builds; measurement, then decide) - 0-10 ms/step, uncertain
- **KI3** (24.0 ms, 168 registers, 0.19 occupancy) has an unknown split between the 111-slot gpl sums (J1 made the slot reads
  conditional: f 0.34-0.44), ensure_positive and update_q. ncu is unavailable, so attribution has to come from timing-only probe builds
  (each never kept, results wrong by design):
  - (a) sums replaced by the first term;
  - (b) update_q skipped;
  - (c) slot reads unconditional;
  - (d) -gpu=maxregcount:128 applied to the casim_warm_pt object.
- **The probe runs in one 1-GPU task.** maxregcount on the old column kernel gave nothing (monc_casim_perf LOG.md l.183), and KI3 under
  run-time slot loops (80 registers) was slower under compaction (REPORT_D s.8.2). So I expect little.
- **The decision rule is set before the probe:** a KI3 change is designed only if one probe removes >= 30% of KI3.
- **Same probe, other kernels.** maxregcount:128 for KI1a-c, KI2 and KIb (0.125-0.19 occupancy); kept only with 0 spills and a
  measured gain.

### Rank 10. R9: drop pack/unpack, kernels read MONC arrays directly (bitwise) - 8-14 ms/step after R2 and R3 (3-6%)
- **What.** pack + unpack = 21.5 ms. K0 would read q, dq from MONC's (k, j, i) halo arrays through the column map, and K4b would add
  into the s-fields.
- **Cost.** The interface stops being plain chunk arrays: the host-neutral requirement needs an index map and halo strides passed in.
  K0's and K4b's loads become strided by the halo-padded column stride.
- **Ranking.** Below R2 and R3 because they take most of unpack's excess cheaply.

### Not recommended
- **Fusing the KI kernels** (KI1a+b+c, KI2): they were split because the fused kernel needed 255 registers with spills (step.inc
  l.336). Already at 0.125-0.19 occupancy, fusion would lower it further. Expected -5 to +10 ms, unknown sign; parked unless R7 (SP)
  halves registers.
- **More launches merged for their own sake:** bounded by ~11 ms for the whole model (s.1).

## 4. Summary, in implementation order (one phase each, L3, L4, ...)

| rank | option | bitwise | gain ms/step (500x500, 1 A100) | % of CASIM | % of step | effort |
|---|---|---|---|---|---|---|
| 1 | R2 dg on sample steps only | outputs yes | 11-20 | 5-8 | 3-5.5 | small (wrapper), audit first |
| 2 | R1 sedimentation lists (L4: correct, NOT KEPT, +18.5% step; see 4b) | yes | 10-28 (measured: -24 at 300x300) | 4-12 | 3-8 | medium (g2 machinery) |
| 3 | R7 single precision (opt-in, absolute state double) | no; ensemble | 30-120 | 13-50 | 8-33 | medium-large, highest uncertainty |
| 4 | R4a K4a+K4b fusion | yes | 2-9 | 1-4 | 0.6-2.5 | small |
| 4b | R1b sedimentation lists built point-parallel (L4's R1: correct, not kept) | yes | 0-15, uncertain | 0-6 | 0-4 | medium; probe first |
| 5 | R3 unpack collapse | yes | 2-7 | 1-3 | 0.6-1.9 | small |
| 6 | R5 K1 into K0 (n = 1) | yes | 2-5 | 1-2 | 0.6-1.4 | small |
| 7 | R10 reduced work at inactive points (K0/K1/K4) | yes | 2-8 | 1-3 | 0.6-2.2 | host f_w measurement first |
| 8 | R6 chunk size | yes (run-time) | 0-5 | 0-2 | 0-1.4 | none (measured in L2) |
| 9 | R8 KI3 and occupancy probes | (probes) | 0-10 | 0-4 | 0-2.8 | probe task first |
| 10 | R9 pack/unpack removal | yes | 8-14 (after 1, 3, 5) | 3-6 | 2-4 | medium; interface change |

- **[E5] Bitwise items 1, 2, 4, 5, 6 together, overlap-corrected:** about 28-60 ms/step, i.e. 12-25% of CASIM and 8-17% of the step:
  363 -> ~305-335 ms/step. The plain sum of the ranges is higher, but R2 shares the unpack dg loop with R3 and the K1 dg reset with R5.
- **With R7 on top** (if it passes its ensemble gate): CASIM ~110-210 ms/step, the step ~235-335 ms.
- **The ranges are not additive at their upper ends.** R2 and R3 share the unpack dg loop, and R2 and R5 share the K1 dg reset.
- **Multi-GPU.** CASIM is column-local, so every saving scales with columns per GPU (1/8 of the above per GPU at 8 GPUs on 500x500).

## 5. What would change the ranking
- **R2's consumer audit.** A per-step reader of the CASIM diagnostics drops R2, and R1 becomes rank 1.
- **The L2 batch.** It measures R6 (chunk size) and multi-GPU ms/step. If the 2-GPU run shows communication or UM paging well above
  10-30 ms/step, a multi-GPU item is added to this list ahead of the small bitwise items.
- **R7's host compile/run.** An SP build that needs widespread kind fixes in the CASIM tree moves R7 below R4a.
