# DESIGN_L5: R7, single-precision CASIM point path as an opt-in build (worker L, 12 Dec 2026)

Phase L5 of plan step 23 (DESIGN_L1.md rank 3, with REVIEW_L1 E2 and E3). This note is for the advisor's design review; no code is
written before that review.

**Status rule.** The SP build is opt-in only (-DS23_SP, its own build directories). It may be built, run, checked against double and
judged by ensemble statistics without asking. Making it the default needs the user's OK, through main and lead. L5 proposes no
default change. Whatever the results, the default build stays double and bitwise with L4.

**Base.** A worktree casim-s23-l5 (branch gpu-casim-s23-l5) off L4's tree, which is cd73736 + l3_r2.diff + l4_r1.diff. It is
rebased when L3 and L4 are committed, as for L4 (F6).

## 1. Kind scheme: SP everywhere except the absolute state

The scheme does two things at once. It switches CASIM's working kind globally, then names the few places that must stay double.

- **wp.** In `variable_precision.F90`: `#ifdef S23_SP` wp = FourByteReal, `#else` EightByteReal (unchanged). The whole CASIM tree
  and casim.F90 then compile with SP rates, constants (mphys_parameters, mphys_constants, thresholds), lookup tables and queries.
  - **Why global and not per routine.** With a local compute kind and wp left double, every expression that touches a CASIM
    constant (Lv, cp, pi, rho0, params%c_x, params%d_x, ...) or calls sweepout, gaussfunclookup, get_slope_generic, qsaturation or
    GammaFunc would be promoted back to double, silently. That would remove most of the gain.
- **sk, the state kind.** A new `integer, parameter :: sk = EightByteReal` in variable_precision. It is double in both builds, so in
  the default build sk = wp and the code is the same code.
- **Kept double (sk), per array** (REVIEW_L1 E3b):

| quantity | where | why |
|---|---|---|
| q_in, dq, tend (pk_q, pk_dq, pk_tend) | casim.F90, step dummies | MONC state, the dynamics increment dt*dq, and the output tendency |
| ws_qm, K0's private qm (qm = q_in + dt dq, then tidy_qin) | K0 writes it; every substep reads it | the absolute state at the substep start |
| update_q's sum: q = real(qm + real(te, sk), wp) | pt_update_q, pt_i_update_q | absolute state formed in double, then rounded for the rates |
| K4b: te + qm - qi - dq dt, and tend | K4b | tendency formation on absolute values |
| tidy_qin on qm | pt_tidy_qin, pt_i_tidy_qin (K0) | writes the absolute state |

- **SP (wp)**:
  - all rates;
  - te, the accumulators (increments that start at 0 each step);
  - ws_q, the state as the rates see it;
  - ws_t, ws_d, ws_f, ws_pe, ws_pw, ws_pc, ws_pr;
  - pk_rho, pk_p, pk_ex, pk_dz, pk_w, pk_dg, pk_surf;
  - the dg arrays.
- **Calls.** Routines that take qm (pt_k2a, pt_k2b, pt_update_q, pt_qtidy, pt_tidy_qin, pt_i_sums, pt_i_update_q, pt_i_sedapply and
  their callers) declare it real(sk). K0's queries on qm get an SP copy, real(qm, wp). pt_qws gets real(q_in(k,c,i_th), wp). These are
  module procedures with explicit interfaces, so a missed kind is a compile error, not a silent conversion.
- **What double state buys** (and the sabotage that tests it, s.4). MONC adds the dynamics increment dt dq to the state through
  qm = q_in + dt dq, and CASIM returns tend = te + (qm - q_in - dt dq). If qm were SP, that bracket would be the SP rounding of the
  state, and every increment smaller than half an SP ULP would be lost each step.
  - For theta at 300 K, the ULP is 3.05e-5 K. RCE295_pcool's prescribed cooling of ~1.5 K/day at dt 1.5 s is 2.6e-5 K per step,
    about one ULP. Clear air would be biased, not just noisy.
  - qv increments of ~1e-9 kg/kg per step are at qv's SP ULP (~1e-9 at 0.015).
  - Rates themselves carry SP noise of the same size at cloudy points: T = th exner to 6e-8 relative gives qs to ~1e-6 relative, so
    condevp changes by ~5e-9 kg/kg, or ~1.2e-5 K, per call. That noise is a relaxation toward qs and does not accumulate. The lost
    dynamics increment does.
- **Substep counts.** nsubsteps = ceiling(dt / max_step_length) and nsubseds are computed in wp, so in the SP build they could round
  differently from the double build. They are not changed in code. Instead, gate H4 (s.3) requires the CASIMPT_ACT lines of SP and DP to
  show the same nsubsteps and nsubseds at every step in every case. If they differ, the counts move to double (sk copies of the two
  option values) before any GPU run.
- **Column path in the SP build.** casim.F90's column path (microphysics_common) also compiles in SP. It is not supported:
  casim_init stops with an error in an S23_SP build unless casim_point_kernels=.true. It does not need to compile into correct SP.
- **casim_monc_dgs_space and um_types (real_lsprec = wp)** follow wp. The diagnostics are written as they are now, converted on
  output.

## 2. Code (all under -DS23_SP, or kind-neutral in the default build)

1. variable_precision.F90: the wp switch and sk.
2. casim_warm_pt.F90 / _rt.inc / _step.inc: sk for the arrays in s.1 (ws_qm, dummies q_in, dq, tend, the qm dummies, private qm and qi);
   update_q's double sum; the SP copies for the K0 queries and pt_qws.
3. casim.F90: pk_q, pk_dq, pk_tend as real(sk); the column-path refusal; the init message gains " sp=" T or F.
4. A host-only budget print, `-DS23_BUD` (casim.F90, after unpack, reads pk_tend, pk_rho and pk_dz, never writes), for gates H2 and H3:
   - `S23BUD step <ts> W <sum rho dz (qv+ql+qr+qi+qs+qg tendencies)> E <sum rho dz cp exner th-tendency>`, one line per chunk;
   - `S23BUDL step <ts> k <k> <sum sth tend> <sum sqv tend> <n>`, per level, for the per-level bias report.
5. Sabotage `-DS23_SAB_SPST` (needs S23_SP): ws_qm, K0's qm and K4b's formation in wp. This is the variant s.1 rules out; gate H3 must
   catch it.

The default build's code is the same code: sk = wp = EightByteReal, and real(x, wp) of a wp value is the value.

## 3. Host gates (no GPU time). Cases and builds fixed now

**Builds.**
- cascpu-l5 (default) and cascpu-sp (-DS23_SP).
- BUD variants of both (cascpu-l5bud, cascpu-spbud).
- Trap variants of both (-Ktrap=inv,divz,ovf): cascpu-l5trap (the control) and cascpu-sptrap.
- cascpu-spsab (S23_SAB_SPST + BUD).
- Count builds: cascpu-l5cnt and cascpu-spcnt.
- GPU: casacc-l5, casfast-l5, casfast-sp, casacc-sp.

**Cases.** All on the host point path with ic groups:
- pc32 (rce295_pcool, c32 dump), 100 steps;
- p100 (100x100 r295pc_cpu_s4 dump_280800), 100 steps;
- bx (bomex_casim 64x64, the warm copy CASIM_PT_NQ = 6), 100 steps;
- pcdt (pc32 with cfl_dtmmax=0.9, 300 steps, crosses the dt change).

| gate | what | pass condition |
|---|---|---|
| H0 | default build = L4 | cascpu-l5 vs cascpu-l4 byte-identical (bcmp same) on pcf, pcdt, rce (4 ranks), bx, rn52, p100 (L4's G1 set); BUD build = plain build byte-identical on pc32 and p100 (the print changes nothing) |
| H1 | no traps, no NaN | cascpu-l5trap runs all 4 cases (control: the trap method does not fire on DP); cascpu-sptrap runs all 4 to completion with no FP trap; no NaN/Inf in any SP output |
| H2 | budget [E3a], SP vs DP (BUD builds) | per step, the abs(SP - DP) water and energy sums are each <= 1% of DP's mean abs per-step value; the 100-step cumulatives are <= 1% of DP's cumulative surface precipitation (water) and of DP's cumulative CASIM heating (energy); pc32, p100, bx |
| H3 | the budget gate has power | cascpu-spsab vs DP on pc32 and p100: H2 FAILS (EXPECT_DIFFER, exit 0 when caught). Prediction: the energy cumulative, since clear-air cooling increments are lost (s.1) |
| H4 | substep counts | CASIMPT_ACT nsubsteps and nsubseds identical SP vs DP at every step, all 4 cases |
| H5 | determinism | cascpu-sp A-vs-A byte-identical (pc32, p100) |
| R | report only (copied from L1 item 1) | per prognostic field, per step: the worst relative difference and the count of points over 1e-5; active-mask flips (CASIMPT_ACT, SP vs DP) and the tidy and ensure_positive counters (CASIMPT_CNT, SP vs DP); the mean bias of the sth and sqv tendencies, domain-wide and per level |

A new script, l5_spcmp.py, reads the S23BUD, S23BUDL, CASIMPT_ACT and CASIMPT_CNT lines and the snapshots (every step at 32x32, every 10 steps at
100x100). Its greps are dry-run on a real BUD log before the gate runs.

**Escalation.** If the active-mask flips exceed 1% of active points in any step, or a tidy counter differs by more than 10%, the report
goes to the advisor before any GPU time. These are not pass/fail, because no threshold is known.

## 4. GPU stages (in order; each stage needs the previous one to pass)

1. **ptxinfo pre-check (free, at build time)** [E2]. casacc-sp and casfast-sp: registers, stack and spills per kernel against L4. Zero
   spills is required. The register change on KI1a-c, KI2, KI3 and KIb is reported; it is the evidence for the top of the gain range.
2. **Device correctness (1-GPU short task, ~0.05 GPU-h).**
   - casacc-l5 vs casacc-l4 byte-identical on pc and pcdt (H0 on the device), and casfast-l5 vs casfast-l4 on pc.
   - casacc-sp A-vs-A on pc.
   - casacc-sp vs cascpu-sp: report only (device and host SP are not bitwise; the double pair is the bitwise check).
   - No NaN/Inf in any output, CASIMPT_NQ lines, GUARD OK.
3. **Timing pair (1-GPU, ~0.1 GPU-h)** [E2 keep rule]. 300x300 K tiled pc300_1km. casfast-l5 and casfast-sp are interleaved R, N, R, N,
   with nsys (knsys + kkern) and ktime 100-step block medians, exactly as L4's l4_tim2.
   - **Ensemble go:** the SP CASIM kernel sum <= 0.8 x DP's in both nsys pairs.
   - **No-go:** otherwise L5 ends with the measured numbers. The SP path stays in the tree, opt-in, and R7a is not started without a
     new design.
4. **Ensemble (1-GPU tasks, 2-3 members each)** [L1 item 2, E3c]. The procedure is the one that passed the double GPU members
   r295pc_gpu_s10-15: monc_casim LOG.md l.896, restart from dump_259200, window 3-6.5 h, enscmp_nan.py.
   - Six SP members (casfast-sp, seeds as s10-s15) against the CPU ensemble r295pc_cpu_s0-5.
     - Pass if every scalar has |z| <= 3, and profiles have |z| > 3 on no more levels than s10-15 had (uw 5 of 99; others <= 1
       level).
     - [E3c] Ensemble-mean theta and qv profiles, SP members against s10-15 over the same window: |difference| <= 0.5 x the s10-15
       member standard deviation on at least 95% of levels, and never more than 1.0 x it.
   - **New control:** two members of the current double build (casfast-l5, seeds s10 and s11) under the same scalar and profile-count
     gates. s10-15 were made by an older build, and this shows that the procedure passes today's double code. E3c is report-only for
     the two controls, since a 2-member mean has ~0.7 sigma noise.
   - The statistic, window and thresholds are written into the job header before any member runs.

**GPU budget.**

| item | GPU-h |
|---|---|
| stage 2 | 0.05 |
| stage 3 | 0.1 |
| 6 SP + 2 DP members at 7-9 min | 0.95-1.2 |
| **total** | **1.1-1.35** (limit 1.5) |

If the members run slower than 9 min, the DP controls drop to one member, so the total stays under 1.5.

## 5. Gain estimate, revised for the double state (500x500, one A100, L1's table)

L1's 30-120 ms/step assumed every array halves. Here q_in, dq, tend, ws_qm and their traffic stay double:
- pack (7.8 ms) and the pk_tend part of unpack: ~0.
- K4b (11.5): only te is SP: ~1.
- K4a (12.7): ~0.6 of its bytes: 3-5.
- K0 (22.5): ~0.75 of its bytes, plus SP queries: 3-8.
- K1 (12.8): 4-6.
- K3b (28.7 before L4): 6-12.
- Latency and occupancy-bound kernels (KI0-KI3, KIb, KIc, K3a: ~120 ms): 0-50%, i.e. 0-55.

**Total about 15-85 ms/step** (6-35% of CASIM, 4-23% of the step). The bandwidth part, ~15-30, is fairly safe. The rest depends on
the register counts (stage 1). L1's ranking of R7 third still holds at the low end, because it is larger than R4a and the items below.

## 6. Risks and fallbacks

- **SP overflow in pow and gamma.** For example lam^(d+1+mu) with lam ~1e4 and large mu, or exp of large arguments. Gate H1 traps
  these at the source line on the host. The fix is local (log-space or a guarded expression), and it is reported as a deviation from
  the CASIM expression.
- **epsilon and spacing in ensure_positive** become SP values, scaled to the kind. This is intended: their role is "below the kind's
  resolution". It is reported in R through the ensure_positive counters.
- **Underflow.** Values below ~1e-38 (1e-45 denormal) become 0 in SP, which shows up as tidy and fix flips (R). Thresholds such as
  m3r_tidy = 1e-30 are representable.
- **Tiny residues instead of exact zeros.** Where the state is removed by an increment of its own size, qm + te leaves ±6e-8 |te|
  instead of 0. tidy_qin and the fix logic handle these the next step; they are counted in R.
- **Fallback order** if H2 or the ensemble fails:
  1. condevp's supersaturation in double (qsat on sk copies), if R points at condevp;
  2. R7a (SP storage, double arithmetic), which needs a new design.

  Neither is started without the advisor.

## 7. Questions for the review

- **Q1.** Is keeping the state double (s.1) worth the bandwidth it costs (~10-15 ms of gain: pack, unpack, K4b, part of K0)? It is
  argued from the lost dynamics increment; H3 tests the argument.
- **Q2.** Is H2's 1% budget rule (L1's E3a, unchanged) the right pass line for the 100-step host comparison, or should it be stated per
  case?
- **Q3.** Are two DP control members enough for the ensemble control, given the 1.5 GPU-h cap?
- **Q4.** Should the substep counts be computed in double from the start, instead of being gated by H4?

## 8. REVIEW_L5 edits S1-S7 (applied; these override s.1-s.7 where they differ)

- **S1, budget gate.** S23BUD per chunk and step adds the chunk's surface precipitation flux P (from pk_surf) and the gross water
  sum G = sum rho dz |tendency| over the water species. It also adds the enthalpy residual R_E = sum rho dz (cp exner th-tend - Lv
  (liquid tendencies) - Ls (ice tendencies)) - Lv x the surface liquid flux, plus the gross heating sum.
  - **H2a, hard, per run, no reference:** |W + P| <= 1e-5 x G at every step, and for the 100-step sums.
  - **Control:** the DP build must show round-off level (<= 1e-12 x G). If it does not, the diagnostic is wrong and the gate stops.
  - **H2b:** SP's R_E is within 1e-4 x DP's gross heating of DP's R_E, per step and summed.
  - **H2c (second line, per case):** the old 1% SP-vs-DP rule. For bx, water is report-only (little precipitation).
- **S2, the exact test (H3b).** At step 1 from the same dump, th and every q after the step are compared SP vs DP point by point.
  - Rule: the number of points where th differs <= 1.2 x (active points + K3b sed list length) of that step (both counts from the
    SP count build's CASIMPT_ACT and c68).
  - The sabotage SAB_SPST must fail it (nearly all points differ): EXPECT_DIFFER.
  - H3 (sabotage vs H2) is kept as a report.
- **S3.** nsubsteps, nsubseds, step_length, sed_length and inv_allsubs are computed in sk (double) from dt and double copies of
  max_step_length and max_sed_length, then converted for use. The double copies are made at init from the options. H4 stays as
  the check.
- **S4, ensemble profile rule in standard errors.**
  - SE = pooled sigma x sqrt(1/6 + 1/6).
  - Rule: |mean difference| <= 2 SE on at least 90% of levels, and <= 3.5 SE on all.
  - Calibration first, free: the same statistic for s10-15 against s0-5 is written into the job header before any SP member. If
    those two double ensembles fail it, the rule is wrong and goes back to the advisor.
  - Added: domain-mean precipitation rate, column water vapour and mass-weighted mean theta over the window, SP mean minus s10-15
    mean, |z| <= 3 in SE units. I will check whether enscmp's scalars already contain these and say so in the job header.
- **S5, default FMA bitwise.** Stage 2 adds casfast-l5 vs casfast-l4 byte-identical on pc, pcdt, rce, bx and pc with chunk 300.
  - If any pair differs, the default source is kept textually unchanged under #ifdef and the pair is repeated.
  - These pairs are the object-level evidence too: an object compare is not possible, because the sources change.
  - The diff sha1s are recorded (F6 style).
- **S6, residues.**
  - R adds: the active fraction per step, SP and DP, and the count of points with a hydrometeor slot non-zero but below
    thresh_small.
  - Escalate to the advisor if SP's active fraction is more than 1% (relative) above DP's in the mean of steps 91-100, or still
    rising.
  - Ensemble: a 30-step count run from one SP member's end dump and from the DP control's, giving the active fractions and ms/step.
    The SP speed-up claimed is the one measured there.
  - **Choice:** removals stay SP increments, CASIM's structure. Exact removal in double (a removed flag per species, with K4b
    forming the tendency to zero in sk) is the first fix if S6 escalates.
- **S7, budget.** One DP control member, run first, with the first SP members. A second control runs only if the total including
  idle is below 1.2 GPU-h after the six SP members. If the 1.5 cap would be passed, I stop and tell main, and do not drop SP
  members.
- **Smaller points.**
  - H1 report: a static list of literals with an exponent beyond +-37, and of every tiny/huge/epsilon/spacing use, in the SP-compiled
    files, with what each becomes.
  - No NaN/Inf is also checked in the stage 3 and 4 outputs.
  - Escalation list: the 100-step domain-mean sth or sqv tendency bias, SP minus DP, above 1% of DP's mean |CASIM tendency|.
  - Stage 3: non-profiled whole-step medians, end-dump NaN/Inf check, and the per-kernel prediction from s.5 written into the job
    header.
  - Stage 1: registers reported for all kernels.

## 9. Gates changed after seeing data (record kept for the L5 report; every original failed result stays in the record)

Added 12 Dec 2026 after the main session asked for it. From now on no further gate changes mid-phase: any further change goes to
the L5 verdict review. Sources: REVIEW_L5_hostgate.md (36767075) and its addendum (d5463412), LOG.md, d0logs/l5h2_hostgate.sum.

| # | Gate | Original rule (s.3) | New rule | Reason | Control that justified it |
|---|------|---------------------|----------|--------|---------------------------|
| G-a | H2c rel, SP vs DP | Gated over all 100 steps: per step, abs(SP-DP) water and energy <= 1e-2 of DP's mean abs per-step value; cumulatives <= 1e-2. | First amendment (A2, tightened): per step gated over steps 1-30 only at 2e-3; cumulative energy limit 1e-3. Then corrected (A2 addendum): both water and energy gated over steps 1-30 only, per step <= 2e-3 and cumulative over steps 1-30 <= 1e-3, on every case. 100-step values report-only, printed with the control next to them. bx water stays report-only (its mean W is near zero, as in s.3). | The original rule FAILED on Lpc (energy per step 2.32e-2, steps 91-100). It also does not separate SP from the sabotage (SAB 3.19e-2 per step on pc32; the sabotage passes the 1e-2 cumulative). | A1, l5a1_Lpc_DBthsp: a DP run with th rounded once to float32. Its energy rel per step reaches 1.7e-1 in steps 91-100, cumulative 1.35e-2. Rule fixed before the run: the failure is "FAILED, explained by divergence". On the run-2 data the new rule gives SP Lpc 3.9e-4 / 4.0e-5, p100 1.6e-4 / 1.8e-5, bx 4.6e-4 / 1.8e-5 (all PASS), SAB Lpc 1.7e-2 / 4.5e-3 and p100 6.8e-3 / 4.0e-3 (FAIL, so it separates them), and A1 4.3e-5 / 3.5e-7. |
| G-b | H2a SP closure tolerance | per step and summed abs(W+P+Pice) <= 1e-5 G | <= 1e-7 G | The 1e-5 tolerance does not separate the sabotage (SAB 1.0e-5 and 2.5e-5; SP 5-6e-9). | The run-2 data (SP against SAB). |

Recorded results under the ORIGINAL rules (kept, not re-labelled):
- Run 2, l5h2_hostgate.sum: H2c Lpc FAIL (energy per step 2.32e-2 > 1e-2). Ruling: "FAILED, explained by divergence" (A1).
- Run 1, l5h_hostgate.sum: rel PASS on all cases (different builds, before the gamma, sedflux and query fixes).

## 10. Stage 4 limits recorded BEFORE any stage 4 data was read (2026-12-12T04:32:24Z; no l5e_* run directory existed when this was written)

- **No gate tests a mean theta or vapour drift below about 1 K.** G4a uses enscmp_nan.py's statistic, whose spread floor is
  1e-3 x max|CPU mean|. For theta that floor is about 0.4 K: in the calibration (GPU s10-15 vs CPU s0-5) theta's max |z| is
  0.01, and qv's 0.32. G4a's theta and qv rows are therefore close to blind. The per-level table (G1) and the column scalars
  (G2: THcol, VWP) are report-only, because both failed their calibrations on the two double ensembles (sixth ruling).
- **G2 is the only measure of thermodynamic drift.** It compares SP n with the GPU DP ensemble s10-15 (same platform) and is
  reported prominently: THcol and VWP z, beside the calibration (GPU vs CPU: THcol +3.32, VWP -1.14).
- **The L5 conclusion will not say that the ensemble shows SP has no thermodynamic drift.**
- **G4a reference counts corrected before SP data.** The header's summary "uw 5 of 99; others <= 1 level" is wrong for v_wind,
  which has 3 levels. G4a applies the rule "no more levels with |z| > 3 than r295pc_gpu_s10-15 had" with counts recomputed by
  l5_g4a.py (sha1 0c2580fb) before any SP data, in d0logs/l5_g4a_refcounts.txt (written 04:31Z).
- **Column theta, GPU s10-15 vs CPU s0-5: open point for the default code, not a finding.** GPU is 0.0071 K warmer, z +3.32
  (one test, about 10 degrees of freedom, p ~0.008). d0logs/l5_ensproc_cal_scal.txt.
