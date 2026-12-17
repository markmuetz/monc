# DESIGN_D: ice CASIM point kernels (plan step 23, phase D)

Worker D, 10 Dec 2026, revised after advisor review 1 (REVIEW_D1.md) and its follow-up 1 (changes 1-7, marked FU1). Code base: gpu-casim-s23 @ ffa5fbb; step 1 (nq interface) done at 4ce8557. Abbreviations: mm = components/casim/casim_src/micro_main.F90; other CASIM files by name.

## 1. What the ice cases run

| | RCE_casim | RCE295_pcool |
|---|---|---|
| CASIM options | option 22222 (2-moment cloud, rain, ice, snow, graupel), l_warm false, aerosol_option 0, iopt_act 0, iopt_inuc 0, process_level 0 | same, number_q_fields 11 |
| l_nudge_to_cooper | not set, so .true. (mphys_switches l.628) | same |
| CASIM dt = 2*dtm (casim.F90 l.806) | dtm 0.75 -> dt 1.5 s -> 1 x 1 substeps | dtm up to 2.0 (CFL check every 17 steps); the active dump has dtm 1.826 -> dt 3.652 s -> 1 x 2. The count changes with dtm (nsubseds 1 when dt <= 2 s) |
| test dumps | sp_rce2 / sp_rce3 dump_43200 (32x32x83, t = 9 h). qi 2.3e-4, qs 2.0e-3, qg 1.6e-4, ni 3.5e7; nucleation condition at about 4500 points; ql > 0 below -38 C at 2196; melting points 19905 | runs/casim23/s23/ice_dumps/r295pc_s4_280800_c32.nc and _c50.nc: crops of the convective part of runs/casim/r295pc_cpu_s4 dump_280800 (100x100x99, t = 5.2 d, w max 11 m/s). c32: qs 5.6e-3, qr 3.2e-3, ql 1.0e-4, qi 7.8e-7, qg 6.7e-6; nucleation condition about 2.2e4 points; ql > 0 below -38 C 1.9e4; melting points 1.3e4. The full dump is for timing |
| crops (FU1-6) | | c32 and c50 are crops of a 100x100 periodic dump, so their edges are non-periodic seams. Fine for twins and pairs (both sides start from the same state). The first steps after a crop are a transient: good for coverage, not for statistics or timing (timing uses the full dump). Reports say which crop |
| not usable | | r295pc_d0p5.nc (t = 12 h) and cp_ckpt_n50.nc: no condensate at all (convection has not started) |
| restart options | | always l_rand_on_restart=.false. (the dump stores .true.: noise on every restart). For twins without the gpu preset, interchange group types (the dump stores column groups) |
| baselines | host twin tw_ice1 300/300 exact; GPU column twin tg_ice1 4.3e-13 over 300 steps (1x1) | host column twin on c32, 10/10 exact (d0_r295c32_twcol2) |

Switches (global_config, cases).
- On: inuc, iacw, saut, sacw, saci, raci, sacr, gacw, gacr, gaci, gacs, sagg, sbrk, gshd, ihal (Hallett-Mossop), smlt, gmlt, imlt, homr, homc, idep, sdep, gdep, isub, ssub, gsub, psedi/s/g, l_sg, l_g, l_idep, l_isub, l_pos1-4, l_limit_psd, l_adjust_D0, l_raci_g, tidy2.
- Off: piagg, pgagg, piics, pidps (l_sip_* off), l_harrington, l_reisner_graupel_embryo, l_kfsm, l_onlycollect, l_no_pgacs_in_sumprocs (so gpl_19, not gpl_20).
- Refused at init: every other value of these switches, iopt_inuc /= 0, aerosol, 3-moment, l_gamma_online, l_subseds_maxv, l_sed_eulexp.

## 2. Ice call tree (mm:2794-3040, = microphysics_common for these options)

### 2.1 Order per substep
After the preconditioner (now also qi/qs/qg > thresh_tidy) and the column exit:
1. l_Tcold(k) = TdegK(k) <= 273.15, from the input theta. Fixed for the step.
2. Warm rates: raut, racw, racr, revp. revp also resets and sets **l_sigevap(k)** (evaporation.F90 l.84: .false.; l.138: .true. if dmass*dt/rain_mass > 0.8).
3. Ice rates, in order: inuc; saut; iacc x9 (iacw, sacw, saci, raci, sacr, gacw, gacr, gaci, gacs); wetgrowth; ice_aggregation (sagg); ice_breakup; hallet_mossop; ihom_rain; ihom_droplets; idep x3 (ice, snow, graupel); ensure_saturated(gpl_1 = idep, sdep, gdep); ensure_saturated(gpl_2 = isub, ssub, gsub); melting x3 (snow, graupel, ice).
4. ensure_positive l_pos1 (cloud; gpl_3 over gpl_4), l_pos2 (ice; gpl_5, gpl_6), l_pos3 (rain; gpl_8, gpl_9), l_pos4 (snow; gpl_11, gpl_12).
5. sum_procs: gpl_18, then gpl_19 (22 processes), then gpl_21 (inuc, imlt, smlt, gmlt, homr, homc). Each call:
   - tend_temp = +0;
   - per species, add procs*dst over the list, ALL ntotalq slots including qv and th;
   - th overwritten: (tt_ql+tt_qr)*Lv/cp*rexner, then + (tt_qi+tt_qs+tt_qg)*Ls/cp*rexner (separate statement);
   - tend += tt.
   Then update_q(fixneg).
6. condevp, gpl_22, update_q (as warm).
7. query_distributions for 5 species (limit_psd rewrites numbers in q).
8. Sedimentation for nsed = 1..nsubseds (for nsed > 1: zero procs, 5 queries): sedr_1M_2M for cloud, rain, ice, snow, graupel, all from the same q, each with its own sum (gpl_23-27) and surface accumulator. Then ONE update_q(fixneg).
9. Substep end (nsubsteps > 1): zero procs, 5 queries.

After the loop: precip times inv_allsubs, qtidy(tidy2) for all species, final tendency as warm. Ice dg: col_dg slots 9-28 (gdg_ice).

### 2.2 Dependencies (fix the kernel split)
- Every ice routine is pointwise in k (no k+1 anywhere). Sedimentation is the only vertical coupling, and it is level-parallel (k, k+1).
- Rates that read other rates at the same point (fixed order, K2i-d):
  - wetgrowth reads and rewrites gacw, gacr, gaci, gacs and writes gshd;
  - hallet_mossop reads sacw and gacw;
  - ensure_saturated rescales gpl_1 / gpl_2;
  - ensure_positive pos1-4 rescale lists in sequence.
- Melting reads procs: acc_correction = procs(i_acw) + procs(i_acr) (+ gshd for graupel) of its own species (ice_melting.F90 l.140-143, used at l.164).
  - Exclusion argument: melting acts only if TdegC(k) > 0, i.e. TdegK > 273.15 (l.89; TdegC from the input theta, passive_fields l.141). Every rate that acc_correction reads (iacc for i_acw/i_acr, wetgrowth for gshd) is gated by l_Tcold = TdegK <= 273.15 (ice_accretion l.122, the l_Tcold gate on the whole body; graupel_wetgrowth l.77). Both gates use the same TdegK for the step, so where melting acts these rates are never written in this substep, and procs holds the +0 of zero_procs. So acc_correction = +0 exactly, and Cwater*TdegC/Lf*(+0) = +0 adds nothing (x + +0 = x).
  - Decision (revised in step 2, accepted by the orchestrator): the kernels run collection (iacc, sagg, sbrk) before wetgrowth, hallet_mossop, inuc, saut, ihom, idep, ensure_saturated and melting, so melting reads acc_correction from the slots literally, as CASIM does. Each routine writes its own (species, process) slots, and every read (wetgrowth: gac*; hallet_mossop: sacw, gacw; ensure_saturated: dep/sub; melting: acw, acr, gshd) comes after its writers, so the slot values equal CASIM's without the exclusion argument. The CASIM_GPU_DEBUG print of a non-zero acc_correction stays as an extra check.
  - Proof: the host debug assert (s.4.1) checks acc_correction == 0 at every melting point, and the host twin must be exact. If either fails, melting moves to K2i-d after wetgrowth (review option a).
- l_sigevap (from revp, a warm rate) gates iacc (ice_accretion l.163), wetgrowth (l.77), ihom_rain (homogeneous_freezing l.85) and all of melting (ice_melting l.86). So the ice kernels follow the warm rate kernel K2e in the same substep. A per-point flag ws_sig(nz, nc) is written by the revp point routine at every active point in every substep (.false., then .true. on the 0.8 test).

### 2.3 Temperature and saturation sources per routine (copied literally)

| routine | input theta (TdegK, TdegC, qws0 at 273.15 K) | current theta (qfields th * exner) |
|---|---|---|
| l_Tcold gate (all ice routines) | TdegK | - |
| inuc | gate | Tk, Tc, qs, qis (both loops, ice_nucleation l.105-108, l.150-158) |
| saut | TdegK (2 uses) | qis |
| iacc | TdegC (3), TdegK (1) | - |
| wetgrowth | TdegC, qws0 | - |
| aggregation | TdegC | - |
| breakup | - | - |
| hallet_mossop | TdegC, TdegK | - |
| ihom_rain / ihom_droplets | gate | th (2), qsaturation and qisaturation (ihom_droplets l.267) |
| idep | TdegK in AB (4) | qis |
| ensure_saturated | gate | qis |
| melting | TdegC, qws0 | - |

qisaturation sites (all routed by the qsi-ULP reproducer): saut, idep, ensure_saturated, inuc, ihom_droplets. New qv = qis sites: idep's min((qv-qis)/dt, dmass) and ensure_saturated.

## 3. Design

### 3.1 Interface (closes deviation iii of DESIGN.md)
- casim_*_pt_step takes nice: nq = 6 + nice, with nice 0 (warm, current behaviour) or 6 (qi, qs, qg, ni, ns, ng).
- Slot order is CASIM's own i_* (runtime permutation, checked at init).
- NQW becomes run-time nq with per-thread arrays of NQMAX = 12. This changes the warm kernels, so warm is re-checked: host twins bitwise, multicore, ptxinfo (registers and spills), one warm timing (s.6).
- Deviations kept: (i) one module-owned workspace; (ii) errors via mphys_flag_error; (iv) no cloud-fraction argument (MONC packs cf = 1.0, so the l_prf_cfrac branches, on in both cases, give cf = 1 exactly).
- Correction (worker D, step 2): deviation (iv) does NOT hold for w. ihom_droplets (l_use_critical_w) reads w, so the step takes w_in(nz, ncd), packed as the column path's pf_w (zw at kc+koff).

### 3.2 Rates: compact workspace, every slot defined
- ws_pr(nz, nc, nslot): nslot = the (species incl. qv and th, process) pairs that these options write, from a table generated at init from CASIM's allocp lists. Estimate 60-80; k fastest.
  - **As built (REVIEW_D2 should-fix 13c):** the slot table (sadd calls) and the process lists pl_* (pladd calls) are written by hand in casim_warm_pt ice_init, not generated from CASIM's allocp / gpl_* lists. Checked entry for entry and in order against micro_main.F90 gpl_1..21 (advisor, REVIEW_D2), and the init refuses other switch settings; but a change of gpl_* or allocp in micro_main is not followed automatically.
- Size: about 0.9 GB per chunk at 70 slots, 99 levels and the default chunk (16384 columns at 512^2). The chunk default is unchanged.
- **Every slot and ws_sig are written for every active point at the start of the rate stage of every substep:** +0 for every slot, .false. for sig, in one store loop in the first rate kernel. This is what CASIM's zero_procs does at entry, for nsed > 1 and at the substep end.
- Pairs that are read but never written (processes switched off, e.g. iics and idps in gpl_6 / gpl_19 / gpl_20) have no slot: the reading code skips them. This is exact because their value in CASIM is +0: in sums, x + +0 = x; in the ensure_* rescalings, +0*ratio is not stored anywhere that matters.
- -0.0: sum_procs starts at +0 and adds in list order. A partial sum that starts at +0 is never -0, so dropping +0 or -0 terms changes no bit (also with FMA, since 0*dst is exact). Written rates can be -0.0; this is harmless for the same reason.
- The sums read slots in gpl list order, whatever order the kernels wrote them in.
- **Inactive points (FU1-1):** ws_pr and ws_sig are defined at active points only, and nothing reads them at an inactive point:
  - the sums, update_q and gather run in the active-point kernels only;
  - dg at an inactive point is the +0 written by the dg reset of K1 (as warm), never a slot;
  - a level that is inactive in the rate stage but gets sedimentation from k+1: its sedimentation fluxes are written by the sedimentation kernel (which runs at all points, as warm K3), and no rate slot of it is read.
- The NaN poison (ws_nan) covers the whole chunk, inactive points included, before every substep (and before every nsed > 1), so a read of an undefined slot anywhere shows as NaN in the twin.

### 3.3 Kernel stages per substep (the split is decided by ptxinfo; target <= 128 registers, 0 spills)

| stage | content |
|---|---|
| K2e / K2a | warm rates as now. revp writes ws_sig. The first rate kernel zeroes ws_pr and ws_sig for the point first |
| KI1a / KI1b / KI1c (collection) | iacc iacw, sacw, saci / raci, sacr / gacw, gacr, gaci, gacs, ice_aggregation, ice_breakup. Split in step 4 (worker D): as one kernel 255 registers and 64 B spill; split 170/154/186 (nofma), 0 spills. Each reads q and the queries only, so the split is exact |
| KI2 (after collection) | wetgrowth, hallet_mossop, inuc, saut, ihom_rain, ihom_droplets, idep x3, ensure_saturated x2, melting x3 (acc_correction read from the slots) |
| KI3 | ensure_positive pos1-4, sums gpl_18, gpl_19, gpl_21 (th overwrite per call, all ntotalq slots), update_q(fixneg), dg 1-3 |
| K2b | condevp (unchanged), then 5 queries |
| K2c / K3 | sedimentation fluxes for 5 species, level-parallel, per sed substep (ws_pr zeroed again for nsed > 1, as zero_procs), one update_q after all five |
| K4a / K4b | qtidy for 11 species; final tendency; 5 surface rates; dg |

### 3.4 Mask: no ice-saturation term
Every ice process is a no-op at a point with no hydrometeor (all of ql, qr, qi, qs, qg and the numbers zero):
- inuc needs ql*cf > ql_small (ice_nucleation l.207);
- saut needs qi and ni >= thresh_small;
- iacc and wetgrowth need both species present;
- sagg and sbrk need snow;
- hallet_mossop works from riming rates, which are 0 without hydrometeors;
- ihom needs ql or qr;
- idep needs mass > thresh_small (ice_deposition l.165);
- melting needs mass > thresh_tidy;
- ensure_* only rescale existing rates;
- sedimentation of an empty point and an empty level above is 0.

Outside the rate stage (FU1-2), for the ice species at an empty point:
- query_distributions (5 extra calls: substep start for n > 1, before sedimentation, nsed > 1, substep end): limit_psd and adjust_D0 act only if qfields(k, i1) > 0 (distributions.F90 l.288, the only qfields writes in limit_psd), so they rewrite nothing at an empty point (true for -0 too).
- update_q(fixneg), after the sums and after sedimentation: the column path computes q + tend with tend = +0 there, then sets ni/ns/ng and their mass to 0.0 where the number <= 0. At an empty point this only replaces a -0 by +0 in q; the point path leaves q alone. q at an inactive point feeds no output bit: the tendency comes from qm and the tendency accumulator (+0 at an inactive point), and q enters only rates that are no-ops by the list above and the sedimentation flux, which is 0 for zero mass (sedimentation.F90 l.715-716: flux in and out only above thresh_small).
- qtidy(tidy2): runs at every point (K4a has no mask), as warm, so no reading is needed.
The m0-vs-m1 exact twin tests this, but only on states the cases reach; the reading above is the argument for the rest.

So the mask is the warm mask plus "any ice species or number non-zero". The water-saturation term stays (condensation, as warm). The m0-vs-m1 host twin must be exact; the CASIM_GPU_COUNT activity is reported.

### 3.5 Diagnostics
dg slots 9-28 (gdg_ice) are filled from the rates when dg_on, with the current semantics (last process substep; sedimentation summed over sedimentation substeps). Done in step 4: K1 resets them (-0 in the isub/ssub/gsub slots, as -1.0 * procs), KI3 writes the process slots from ws_pr after ensure_positive, K3b adds psedi/pseds/psedg; surf(:,4) carries graupel for SurfaceGraupR. Per REVIEW_D1 Follow-up 2 the slot table is checked through the sums (twins) and these rate diagnostics (host pairs, bitwise), not entry by entry. dth/dqv_cond_evap are 0 whenever nsubseds > 1 (RCE295_pcool by default).

## 4. Acceptance (pass conditions stated before any run)

1. **Host (cpunofma) point vs host column twin: EXACT**, every step, every field:
   - RCE_casim sp_rce2 dump_43200: 1x1 and forced 5x2, 300 steps;
   - RCE295_pcool c32 crop: 1x2 default and 5x2 forced, 100-300 steps;
   - also exact: -acc=multicore; mask 0 vs 1; NaN-poisoned ws_pr and ws_sig before every substep (as ws_nan for warm);
   - host debug build (CASIM_GPU_DEBUG): at every active point, ws_pr equals procs slot by slot and every procs entry without a slot is 0, checked twice per substep (FU1-3): after the last rate writer (ensure_positive pos4) and before the sums / zero_procs, so a wrong kernel order that undoes wetgrowth's rewrites is seen; and after sedimentation (sedimentation slots), before the next zero_procs. Melting's acc_correction == 0 at every melting point.
2. **GPU point vs GPU column: BITWISE pairs** (dump, snapshot, 12 diagnostic times), with A-vs-A controls for both paths:
   - RCE_casim 1x1; RCE295_pcool 1x2; 5x2 forced;
   - one RCE295_pcool pair with cfl_dtmmax lowered so that dt crosses 2 s and nsubseds goes 2 -> 1 in the run;
   - substep counts (CASIMPT_ACT) printed every step in every pair;
   - the NaN workspace run on the GPU (twin) as well.
3. **Coverage:**
   - CASIM_GPU_COUNT on every branch (both paths, host first): nucleation (both nudge signs), wet-growth branch, gshd, Hallett-Mossop (-2.5..-7.5 C with riming), homc, homr, imlt/smlt/gmlt, ensure_saturated scaling, ensure_positive per list, l_sigevap true with ice present, fixneg and tidy2 per ice species;
   - every branch with zero hits in the cases gets a host twin on a synthetic chunk (columns with all species over T = -45..+10 C, sub- and supersaturated; the step takes plain arrays);
   - synthetic chunk (FU1-5): host point vs host column must be exact on it, and at least one of sabotages (a)-(f) must FAIL on it, or the chunk is not known to exercise anything;
   - the list of zero-hit branches is reported.
4. **GPU-vs-host twin: reported, not a gate at substeps.** At 1x1 it is expected near ULP (tg_ice1 4.3e-13). Rule, stated now:
   - a **flip** = few points (tens), dominated by number fields (sq of ni / ns / nl), size varying from step to step, reproduced in kind and count by the qsi/qs-ULP host run;
   - a **fault** = a steady error at many points, or every step at similar size (as the sabotages show), or mass fields dominant without a matching ULP-reproducer picture.
   - A fault stops the phase.
5. **Sabotage**, one per new process class, each with its rate shown non-zero in that run and caught well above round-off:
   - (a) collection: gacw x(1+1e-6);
   - (b) deposition: idep x(1+1e-6);
   - (c) ensure_saturated ratio x(1+1e-6);
   - (d) snow or graupel sedimentation flux x(1+1e-6);
   - (e) gpl_21 group: smlt or homr x(1+1e-6);
   - (f) the Ls thermal term: Ls x(1+1e-6) in the K2i-s th update;
   - (g) ice mask term removed (must FAIL somewhere: show the step);
   - (h) l_sigevap gate ignored (must FAIL where sigevap is true with ice present). FU1-4: if the cases give no point with l_sigevap true and ice present, the synthetic chunk must (strongly subsaturated rain with snow or graupel below 0 C), and (h) runs on that.
6. **Restart bitwise on the GPU with point on:** RCE_casim from sp_rce3; RCE295_pcool across a dt change that changes nsubseds.
7. **Warm after the interface change:** host warm twins exact, GPU warm pairs bitwise, warm ptxinfo, one warm timing (bomex 64^2 m0) against D0's 1.76 ms/step.
   - **CASIM ms/step (FU1-7), one definition throughout:** from the full nsys csv (cuda_gpu_kern_sum, not a truncated list), the sum over all kernels from casim.F90 (pack, unpack, set-up) and casim_warm_pt.F90 (K0-K4b and the small ones) per MONC step; steps counted as the fftsolver_gpu_mod_solve_modes instances. D0's 1.76 ms/step (bomex 64^2 m0) is this sum.
   - Step 1 result (4ce8557): host warm twins and multicore exact; ptxinfo 0 spills, most kernels fewer registers, K2a stack 304 -> 496 B. GPU pairs and timing pending.

## 5. Kept ready, outside the branch
- qsi-ULP reproducer: in casim-s23-qsulp (detached, uncommitted), -DS23_QSIULP routes every qisaturation of the ice point path (saut, idep, ensure_saturated, inuc, ihom_droplets) through nearest(+1) at about 1 in 16 values. Built once the ice path exists.
- First phase D GPU batch: a standalone device-vs-host test of Qsaturation and Qisaturation (same nofma/math_uniform and FMA flags), on the (T, p) of RCE step 28801 and a grid over 180-320 K and 100-1050 hPa. It counts last-bit differences per function and flag set. About 1 GPU-minute.

## 6. Timing plan
- RCE295_pcool full 100x100x99 from r295pc_cpu_s4 dump_280800 (active), column vs point m0 and m1.
  - Note: the casim_perf figure of 240 ms/step for the old kernel was measured on r295pc_d0p5, a state with no condensate.
- bomex 512^2 warm m1 and fused (pending from C2).
- An ice case tiled to 256^2 or 512^2, m0 and m1 (anvil / high activity).
- Warm bomex 64^2 m0 after the nq change.
- Full nsys csv; per point, per column, pack/unpack and set-up shares.
- One CPU-node warm reference job.

## 7. Order of work and estimate (ranges)
1. Interface nq = 6 + nice, warm re-check (s.4.7): 1-2 h.
2. Slot table, ws_pr zeroing, ws_sig; K2i-t and K2i-c; host debug slot-vs-procs assert: 3-6 h.
3. K2i-d, sums, ice queries, 5-species sedimentation, qtidy: host twins exact, 1x1 then substeps; NaN workspace: 3-6 h.
4. Coverage counts and synthetic chunk; mask; sabotage builds; multicore; ptxinfo nofma + FMA: 3-5 h.
5. Advisor review, then GPU (pairs, twins, restart, qsat device test, timing): about 2-3 GPU-h on 1-GPU short tasks (range 1.5-3.5).

Total before GPU: 10-19 h.

## 8. Risks
- Registers: iacc is the heaviest routine; it may need one kernel per collector.
- ws_pr traffic at high activity (about 1 KB per point per substep) may cost more than the arithmetic at 512^2 m1.
- The RCE295_pcool substep count changes with dt during a run; pairs must use the same dt history (bitwise pairs do).
- Zero-hit branches in the two cases: covered only by the synthetic chunk.
- Nucleation with nudging removes ice number (dN < 0): a sign that the warm code never had.

## 9. Phase D findings recorded for the report (10 Dec 2026, worker D)
- **Registers, known deviation from plan B4:** only the three collection kernels KI1a/b/c exceed 128 registers (nofma 170 / 154 / 186,
  FMA 170 / 154 / 194); the other 18 kernels 10-122; 0 spills in all 21, largest stack 496 B. Accepted for the correctness batch
  (REVIEW_D2 answer 2); tune after the timing (one kernel per iacc call if KI1a-c dominate in nsys).
- **Rates with no dg (should-fix 13a):** the dg has 20 of the ice rates (slots 9-28). raci, gacr, gaci, sagg, sbrk, ihal, gshd, homr and
  gdep have no diagnostic; they are checked only through the exact state fields of the twins and pairs and through the branch counters.
- **Sink-slot assert (should-fix 13b):** the CASIM_GPU_DEBUG check of slot 0 sees only the last value written there at a point, so it is a weak
  check (a write followed by a zero write is not seen).
- **qtidy of snow (counter 42):** never hit with the default l_tidy_negonly=.true. in either case or in four synthetic variants (v1 all
  combinations; v2 extreme numbers; v3 small ice-phase masses; v4 = v3 on every 4th level only), while ice (41) and graupel (43) are hit.
  Likely reason (from the code, not proven): with negonly, tidy2 acts only on negative values, and every snow mass sink (gacs, smlt,
  sacr, ssub) is in the scalable list of ensure_positive pos4, so snow mass ends at 0 up to round-off; the number then tends to reach
  <= 0 as well (sagg is an unscaled number sink), and update_q's fixneg (counter 46) zeroes both before tidy2. Test switch -DCASIM_GPU_TEST_TIDYALL (b4d5ecd, mphys_switches.F90; off in every production
  build) sets l_tidy_negonly=.false. for both paths, so the small-value resets run: host counters 41/42/43 = 19477 / 18188 / 20997 (v1
  synthetic, 10 steps), 93187 / 111250 / 146728 (pc32, 100 steps); host twins and dg pairs exact on it.
- **The `dis` / `dis_th` fields (should-fix 9, for the lead):** the twin flags them in some host runs (maxabs 0, ref 1e-255, ndiff 2):
  uninitialised subgrid storage that CASIM never writes (outside step 23). Twin summaries now count casim fields without them.
- **rce at 4 ranks is not reproducible run to run (host, outside step 23):** two host runs of the same column-path build and options
  (rce_casim sp_rce2, 4 ranks, gpu preset, 300 steps, diag every 25) differ: first as last-bit differences in the mean profiles
  olqbar/olzqbar of all q fields, then everywhere (dgc_x_cc300). The column-vs-point pair of the same configuration was IDENTICAL once
  (dgc_x_cp300) and DIFFER once (dgc_n_rc11), with the same numbers as the column-vs-column DIFFER. All GPU pairs run at 1 rank.
- **Deferred to a later batch (should-fix 12):** bomex 512^2 m1 and fused timing, and the tiled ice timing (s.6).
- **regress_casim (should-fix 14):** run_regress_casim.sh has no guard and bomex has a tolerance of 2 at step 300 (REVIEW_D0 point 4):
  reported, not a gate.

## 10. E1 ice cost plan (worker E, 10 Dec 2026; static, before the e1 timing; no code changed for it)

**Status of the numbers.** The d1 ice timings (pc m0 253.9, m1 449.3 ms/step) were measured with the schedule fault (every point
loop gang-only with a 128-thread block per point, fixed in 3e8b8cc). They rank the kernels only roughly. The fixed timings come
from 20_00734 e1_tim. This plan is ordered for after those numbers and must be re-ranked by them.

**Per kernel, full RCE295_pcool 100x100x99 (990k points, 34.2% active, 1x2 substeps).** d1 m0 time is per step (old
schedule). Occupancy is from e1 FMA ptxinfo (128-thread blocks, 64K regs/SM, allocation granularity ignored). Bytes are per point
per call, reads + writes of workspace/state, 8 B a value, nq=12, 112 rate slots (0:111, from the sadd table: 30 processes, 111
(species, process) pairs + sink). They are estimated from the code's structure, not measured.

| kernel (d1 line / e1 line) | points | d1 m0 ms/step | e1 regs / stack B / occupancy | bytes per point (approx.) |
|---|---|---|---|---|
| K0 qmod, tidy, queries (388/391) | all | 22.3 | 100 / 336 / 0.31 | ~600 (q_in, dq in; ws_qm, ws_q, ws_t, ws_d out) |
| K1 mask (426/429) | all | 4.7 | 56 / 112 / 0.56 | ~200 |
| KI0 queries, ws_pr zeroing, warm rates (478/481) | active | 15.6 | 108 / 368 / 0.25 | ~1300 (896 of it zeroing ws_pr) |
| KI1a iacw sacw saci (514/517) | active | 13.2 | 178 / 336 / 0.12 | ~320 |
| KI1b raci sacr (535/538) | active | 8.9 | 168 / 320 / 0.19 | ~350 |
| KI1c gac*, sagg, sbrk (556/559) | active | 17.7 | 194 / 352 / 0.12 | ~440 |
| KI2 wetgrowth ... melting (577/580) | active | 21.1 | 160 / 256 / 0.19 | ~600-1000 (reads and rewrites ~50 slots) |
| KI3 ensure_positive, sums, update_q (599/602) | active | 45.8 | 80 / 400 / 0.38 | ~1400 (all 111 slots read by the gpl sums) |
| KIb condevp (627/630) | active | 5.5 | 88 / 512 / 0.31 | ~480 |
| KIc queries, fluxes (645/648) | active | 20.2 | 108 / 288 / 0.25 | ~280 |
| K3a sed queries, nsed>1 (795/798) | all | 37.4 | 98 / 320 / 0.31 | ~200 |
| K3b sed apply, x2 (822/825) | all | 24.4 | 114 / 288 / 0.25 | ~400 per call |
| K4a, K4b (901/904, 928/931) | all | 9.7 | 64-72 / 288-576 / 0.44-0.50 | ~300 each |
| pack/unpack, ice_dg (casim.F90) | all | 2.6 + 4.8 | unchanged | |

- **Traffic estimate:** about 6-7 KB per active point per substep in the KI kernels, plus about 2 KB per point in the all-point kernels.
  That is about 2.3 + 2.0 GB, ~4-5 GB per step, or ~3 ms at ~1.5 TB/s. Memory traffic alone does not explain tens of ms. After
  the fix, expect latency and occupancy (KI1a-c, KI2 at 0.12-0.19) and the local-memory stack (up to 880 B per thread) to dominate.
- **m1 vs m0:** m1 is the test mode (all points). The active-only kernels (KI*) do 2.9x the points (1/0.342), and the all-point
  kernels are unchanged, so m1 = 1.8x m0 is consistent. Nothing to fix there.
- **All-point kernels** (K0, K1, K3a, K3b x2, K4a/b) were ~98 of the 254 ms in d1. Sedimentation (K3a/K3b) runs every point at
  every sed substep.

**Ranked fix plan (cheapest and safe first).** Each step has its correctness gate. The common gate: host cpunofma twins exact (pc32
13x2, rce 5x2, synthetic 13x2, bomex), the multicore twin, e1_schedcheck OK, and GPU nofma pairs bitwise with A-vs-A controls,
including new-point vs e1-point IDENTICAL on pc, pcf, rce and bx.
1. **Read e1_tim first.** If bomex 64^2 m0 is back at ~1.7-2 ms/step, the stack is not a first-order cost; go to step 3. If it is
   well above, do step 2 first.
2. **Compile-time slot count (removes the 880 B stack):**
   - The per-thread q/qm/te/pe/qi arrays are sized NQMAX=12 and indexed with run-time bounds (pt_nq), so they live in local
     memory.
   - Option A: two specialisations of casim_warm_pt_step (NQ=6 warm, NQ=12 ice) generated from one source by the preprocessor
     (include file with `#define NQ`), selected at run time by pt_ice. Loop bounds become constants and the arrays can stay in
     registers.
   - Option B: fully unrolled slot loops (hand or fpp). A keeps one source of truth.
   - Gate: the common gate, plus ptxinfo stack per kernel back to <= 304 B (C2 level) with 0 spills.
3. **Registers in KI1a-c and KI2 (occupancy 0.12-0.19):**
   - (a) Try `-gpu=maxregcount` per file, or the routine-level `!$acc routine` split, and accept it only with 0 spills.
   - (b) Split KI1c (gacw/gacr/gaci/gacs vs sagg/sbrk) and KI2 (wetgrowth+hallet_mossop | inuc+saut+ihom | idep+ensure_saturated |
     melting) along the dependency order of s.2.2.
   - Gate: common gate, plus the CASIM_GPU_DEBUG slot-vs-procs host check (s.4) on every new split.
4. **Sedimentation on all points (K3a/K3b):** restrict to columns with any sedimenting mass above (a column mask, built per sed
   substep like the point mask, s.3.4).
   - Exactness argument: a column with no sedimenting species at any level has zero flux everywhere, a provable no-op.
   - Gate: common gate, plus mask 0 vs 1 pairs bitwise, plus the dt-crossing pair (pcdt) and the restart test.
5. **ws_pr zeroing in KI0 (~896 B per active point per substep):** zero only the slots whose writer is conditional; every
   unconditional writer overwrites its own slot.
   - Gate: common gate, plus the NaN-poison twin (ws_nan) on pcf and synthetic, and CASIM_GPU_DEBUG slot-vs-procs.
6. **KI3 sums read all 111 slots:** keep (the order of the gpl sums must stay literal). Consider fusing KIb/KIc into KI3 only if
   registers allow after step 2. Gate: common gate.
7. **Small items:**
   - K0+K1 fusion for n=1.
   - pack/unpack (2.6 ms/step).
   - ice_dg column kernel (4.8 ms/step, only when dg is on).
   - Defer until 1-6 are measured.

Every timing figure: at least 2 runs, mean and median, and the column baseline in the same task (REVIEW_E0).

## 11. Change 2 design: compacted active-point list for the KI kernels (worker F, 10 Dec 2026; design only, no code)

**Status.** For the next team. Change 1 (CASIM_PT_NQ, 0c3ec3d + 53fb47e) is measured first by the phase F GPU batch; the advisor's rule
holds: if the ice copy regresses there, revisit it before stacking compaction on it.

**Why (F3a, `f3_warps.py`, host count from the pc start dump r295pc_cpu_s4 280800, 100x100x98 CASIM levels).**
- The mask with tidy_qin emulated is 34.22% of points, equal to the measured CASIMPT_ACT 34.2%. The supersaturation term adds no points
  in this run.
- In K1/KI order (column c with y fastest, then k fastest), 69.45% of 32-thread warps hold at least one active point, with 15.8
  active lanes each. A compacted list needs 34.22% of the warps, 51% fewer. 128-thread blocks: 99.99% hold an active point, so
  skipping whole blocks would save nothing.
- e1 FMA, pc m0, median-based: the KI kernels (KI0..KIc) take 8.11 of 18.83 ms/step. At m1 (2.9x the points) they take 9.88
  ms/step (1.22x), so dry lanes are cheap and the cost is the warps that run the active path.
- Estimate: KI 8.1 -> 4.5-6.5 ms/step. That saves ~1.5-3.6 ms/step, 8-19% of CASIM median-based with dg on. The range is wide
  because occupancy (KI1a-c and KI2 at 0.12-0.19) may cap the gain.

**List (deterministic, no atomics), built after K1 in every substep (K1 is the only writer of ws_act, so the list is rebuilt
wherever the mask is).** New workspaces are allocated with the others in casim_warm_pt.F90 and sized for all points:
`ws_list(nz*ncd)` integer, `ws_lcnt(ncd)` and `ws_loff(ncd)` integer, `ws_lblk(nblk)` with nblk = ceiling(ncd/256), and the
device scalar `ws_ltot`. Up to 4 MB at 99 x 10000.
- **L1** (gang vector over c, seq over k): `ws_lcnt(c)` = number of k with ws_act(k,c).
- **L2a** (gang vector over blocks of 256 columns, seq inside): the block sum goes to `ws_lblk(b)`, and the exclusive offsets within
  the block go to `ws_loff(c)`.
- **L2b** (`!$acc serial`): exclusive scan of `ws_lblk` (40 entries at 10000 columns). The total goes to `ws_ltot`.
- **L2c** (gang vector over c): `ws_loff(c) += ws_lblk(block of c)`.
- **L3** (gang vector over c, seq over k): j = ws_loff(c); for k ascending, if ws_act(k,c) then j = j+1 and
  `ws_list(j) = (c-1)*nz + k`.
- **Order.** Entries are strictly ascending in (c, k), the collapse(2) order. Within a column k ascends. Column ranges follow
  ascending offsets.
- **Check, every substep.** `!$acc update host(ws_ltot)`. If ws_ltot /= na (the K1 reduction), call
  mphys_flag_error(bad_values, 92) and return before any KI kernel. One integer copy, about 10 us. K1 already synchronises for na.
- **Cost estimate.** 5 launches plus ~8 MB of traffic, 0.03-0.1 ms per substep. The integer scan is exact and order-free in the
  sense that matters: integer addition.

**KI kernels (KI0, KI1a, KI1b, KI1c, KI2, KI3, KIb, KIc; ice copy only).**
- `do c / do k / if (.not. ws_act(k,c)) cycle` becomes:
  `!$acc parallel loop gang vector ...` over `j = 1, na` with `p = ws_list(j); c = (p-1)/nz + 1; k = p - (c-1)*nz`.
- The body is otherwise unchanged: same statements, same order, same private lists plus j and p.
- With na == 0 the KI block is skipped (no kernel launches; both versions do no work).
- Under mask_mode 1 the list holds every point, so the m1 test mode exercises the list at full size.
- The warm copy (K2e..K2c) is unchanged in this change. The same list could serve it later. The bx warm gap is small.
- Coalescing: 32 consecutive entries are mostly consecutive k of one column (15.8 active lanes per occupied warp now, in vertical
  runs). ws(k,c,...) accesses stay mostly contiguous, and every kernel reads one extra 4-byte index per point.

**Bitwise argument (nofma).**
1. Every KI kernel reads and writes ws, state and dg only at its own (k,c). The 9 cycle-masked loops in the ice block (lines
   184-397 of casim_warm_pt_step.inc) contain no k+-1 or c+-1 index, no reduction and no atomic. The current collapse(2) loops
   already give no order guarantee, so no result can depend on iteration order.
2. The compacted loop runs the same body on exactly the set {(k,c): ws_act(k,c)}:
   - the list is built from ws_act after K1;
   - its length is checked against K1's count;
   - on the host it is checked to be strictly increasing (below).
   Inactive points are untouched in both versions (cycle vs absent).
3. The floating-point statements do not change. The new statements are integer index arithmetic. With -Mnofma -Kieee
   nofma,math_uniform, nothing is contracted, so the results are bitwise identical.
   - FMA: a changed kernel may contract differently, so new-vs-old under FMA is report-only (as for e1 colpt). The FMA gate is
     A-vs-A.
4. K1, K0, K3a/b, K4a/b and the unpack are unchanged. They still read ws_act and ws_f/ws_fo as now. K1 still zeroes the fluxes and
   flags of inactive points.

**Checks (pass conditions to be stated in the job headers before any run).**
- **Host (cpunofma):**
  - twins exact (pc32 13x2, rce 5x2 4 ranks, synthetic 13x2, bomex, rn52);
  - multicore twin (L1-L3 threaded on the host: catches a race in the scan);
  - CASIM_GPU_DEBUG adds a host assert after L3: ws_list(j) > ws_list(j-1) for j = 2..na, 1 <= ws_list <= nz*nc, and a serial recount
    of ws_act equal to na. Any failure prints an CASIMPT_DBG line and flags error 92. The pass condition is zero CASIMPT_DBG lines on pc32
    and synthetic.
- **NaN poison:** the ws_nan twin (inactive ws NaN-filled before every substep, forced substeps) on pcf and synthetic, on the host
  and on the GPU, equal to the forced column twin.
- **Mask 0/1 pairs** bitwise (pc, rce) on the GPU.
- **GPU nofma bitwise:**
  - new point vs f1 point on bx, rn, rn52, pc, pcf, rce, rcef, pcdt (dt crossing; nsubseds 2 then 1);
  - point A-vs-A on pc, pcf, rcef;
  - column vs point on pc;
  - restart test across the dt crossing.
- **Sabotage** (-DCASIM_GPU_FAULT_LIST_DROP): L3 drops the last list entry, and the KI loops run to na-1 (the length check is disabled in
  this build only).
  - Expected: the twin FAILS.
  - To show the dropped point matters, the sabotage build prints, per substep and chunk, the dropped (k,c), its q_ice/q_snow/
    q_graupel and the sum of |ws_pr| at that point from the unsabotaged rate kernel. The FAIL counts only where that sum is > 0.
  - If the last entry is a near-zero cloud-top point, a second variant drops entry na/2 (inside the cloud body). The FAIL of that
    variant is the gate.
- **Schedule gate:**
  - e1_nexpect.py counts the 1-D `!$acc parallel loop gang vector` loops per routine (8 KI + L1, L2a, L2c, L3) as well as the
    collapse(2) ones.
  - e1_schedcheck.sh accepts "gang, vector(128)" for those lines (not collapse), and exactly one serial region (L2b) per ice copy.
  - Negative tests:
    - a KI directive stripped to `parallel loop gang` FAILs;
    - a KI loop left as collapse(2) FAILs the per-routine count;
    - a missing L2b FAILs the serial count.
- **Timing (one task, same node):** nsys pc m0 and m1 x2 on f1 and on the new build, dg on and off. Gain stated before the run: KI
  sum down by 1.5-3.6 ms/step median-based. List overhead (L1-L3) <= 0.1 ms/step.

**Order of work and estimate (ranges).**
1. L1-L3, the check and the CASIM_GPU_DEBUG assert, host only: 2-4 h.
2. Convert the 8 KI loops: 1-2 h.
3. Host gate, multicore and sabotage: 1-2 h.
4. nexpect/schedcheck and the negative tests: 1-2 h.
5. GPU batch: ~1-1.5 GPU-h (pairs ~25 min, twins ~15 min, timing ~10 min, restart and sabotage ~10 min, plus start-up).

**Risks.**
- (i) The serial L2b grows with the chunk (casim_gpu_chunk): 40 entries at 10000 columns, so negligible.
- (ii) Occupancy, not lane waste, may dominate KI1a-c and KI2. The gain would then be at the low end. That is why the m1/m0 KI
  ratio of 1.22 is recorded.
- (iii) The list adds a host sync per substep (ws_ltot). It could be folded into K1's existing reduction sync if it shows in the
  timing.
- (iv) Kernel line numbers move: f1_kern.py needs a new map (it exits "UNMAPPED kernel" otherwise).

## 12. Change H3 design: ice_dg point-parallel (worker H, 10 Dec 2026; design only, no code)

**What ice_dg is today** (casim.F90 `casim_ice_dg_kernel`, called after each chunk when `gl_dg .and. .not. l_warm`; gl_dg is on in
every ice run, so it is paid every step; g_tim median 3.83-3.98 ms/step, ~27% of the g2 CASIM total 14.4).
- One `parallel loop gang vector vector_length(64)` over the chunk's columns cc; each thread does the column's surface values
  (dg_ssnow, dg_precip = real(rain)+real(snow), dg_sgraup), then loops kc=1..nzc (99) writing up to 23 3-D fields:
  dg_<rate>(k, jl, il2) = pk_dg(kc, cc, 9..28) for the 20 ice rates, dg_dqi/dqs/dqg = pk_tend(kc, cc, xqi/xqs/xqg), each under
  a uniform flag lon(1..23) (casdiags%l_*).
- No arithmetic except the one precip add (column level). Everything else is a copy.
- Why it is slow (HYPOTHESIS, not measured; one thread per column at ~10^4 threads is as likely a cause): adjacent threads are adjacent columns, but both sides are contiguous in k (pk_dg(kc, cc, s): kc fastest;
  dg(k, jl, il2): k fastest). So each warp access touches 32 lines 8*99 B apart: uncoalesced reads and writes, 23 x 99 of
  them per thread, at 64-thread blocks and one column per thread (10^4 threads for the full pc domain: ~0.1 of the GPU).
- Traffic (full pc, 10^4 columns x 99 levels x 23 fields; 8 B read (real(wp)) + 4 or 8 B write (dg arrays are default REAL; kind
  not checked)): ~0.27-0.36 GB/step, ~0.2-0.25 ms at ~1.5 TB/s.
- The column path (pt=.false.) has the same form over col_dg(kc, s, cc) / cw_tend(kc, iq, cc).

**Change (point path only, pt=.true.; S23 switch `CASIM_GPU_NO_DGPT` restores today's kernel).**
1. Surface kernel: one `parallel loop gang vector` over cc with the three surface statements exactly as today (same
   expressions, same order: dg_ssnow, then dg_precip, then dg_sgraup).
2. Level kernel: `parallel loop gang vector collapse(2)` over (cc, kc) with kc innermost, body = today's 23 guarded copies
   unchanged (k=kc+kls-1, jl/il2 from cc as today). Consecutive lanes then read consecutive pk_dg/pk_tend elements and write
   consecutive dg elements: coalesced on both sides. Optional variant (timing decides; only if the 23 guards cost): one
   collapse(3) over (field, cc, kc) with a select on the field index; not planned first.
3. Both kernels on the same (default, synchronous) queue as today and after casim_point_chunk's unpack kernel, which writes
   dg_precip = real(pk_surf(cc,2)) first; ice_dg then overwrites it with rain+snow when l_snow AND l_precip (the l_precip test
   nested inside l_snow, verbatim; dg_ssnow=pk_surf(cc,3) without real(), verbatim). Nothing else writes these 23 level fields
   or the 3 surface fields on the point path between unpack and the diagnostics component.
   Each kernel has its own copyin(lon) (the level kernel; the surface kernel does not use lon). In the collapse(2) kernel
   c, j, i, jl, il2, k are computed inside the kc loop (tightly nested) and are private scalars; (cc,kc) -> (k,jl,il2) is
   injective, so no two iterations write the same element.
4. The column path (pt=.false.) is not touched (it is the reference path of the column-vs-point pairs).

**Bitwise argument.** Every level statement is a copy (no arithmetic, no conversion: both sides real(wp)/real as today; the
declarations are unchanged). The single add is the same expression on the same operands. No element is written twice by
different statements within one kernel, and the two new kernels write disjoint arrays (2-D surface vs 3-D level fields), so
their order and the iteration order inside them cannot change any value. Levels outside kls..kle are not written (as today).
=> The dg outputs are bitwise those of today on host and GPU, nofma and FMA alike; state is not touched (dg are outputs only).

**Gates (stated before any run; revised after advisor review REVIEW_H2).**
- Element-wise check (blocking): compile switch CASIM_GPU_DGCK prints after every step, per field (23 level fields, precip,
  SurfaceSnowR, SurfaceGraupR), the non-zero count and a position-weighted sum (value * (k + 1000 j + 1000000 i), double, serial
  on the host in a fixed order), plus once the 23 lon flags (CASIMPT_DGLON). h3 (-DCASIM_GPU_DGCK) and today's kernel (-DCASIM_GPU_NO_DGPT
  -DCASIM_GPU_DGCK) must print identical lines (sorted) digit for digit, host and GPU. Sabotage -DCASIM_GPU_FAULT_DG_LEVEL (pidep copied from level
  kc+1 in the new level kernel) must DIFFER, in the pidep lines only.
- lon subset on the GPU (blocking): the same h3 vs today comparison with l_psacw, l_pgacw, l_psaut off (their dg fields are
  then unallocated and are still named in the default(present) regions). In pc today only pgacs is off (CASIMPT_DGLON).
- Timing tool: h_kern.py (per-layout casim.F90 tables, UNMAPPED/AMBIGUOUS failure; rows ice_dgs, ice_dgl, DG, DG+UNP).
- GPU pair h3 column vs h3 point on pc (nofma, diag every step, DGCK lines): the one comparison against an untouched dg kernel.
- Host cpunofma: host pairs h3 vs h1 IDENTICAL with diagnostics written and compared every step (diag_writer_interval=1 so the
  dg fields are in the comparison, NONZERO on all 20 ice process substrings + dqi/dqs/dqg + surface_precip/snow/graup):
  pc32 forced, pc32 default, rce forced 4 ranks, sy, clear10 chunk 1 (na=0 chunks); bx and rn52 (warm: ice_dg not called;
  must be IDENTICAL trivially). Twins exact (dg are outside the twin, so this only checks nothing else moved). Multicore pc32
  pair (race check: the collapse writes disjoint elements). -DCASIM_GPU_NO_DGPT build = h1 ptx.
- A lon-subset pair: a diag config with some ice rates off (e.g. only phomc, psedi, dqs on) to check the guards; IDENTICAL.
- kls > 1 (casim_fix_passive_levels on, as in the rce cases): levels below kls unchanged (part of the IDENTICAL dump/diag).
- Schedule: e1_schedcheck extended so the new level kernel must be gang vector collapse(2) with no barrier.
- GPU (next batch): h3 vs h1 nofma pairs with diags every step on pc, pcf, rce, clc1 (and bx as warm control); h3 A-vs-A pc;
  timing pc m0 h1/h3 x2 interleaved. Pre-stated timing rule (median-based, both pairs): ANCHOR h1 ice_dg in the same task within
  the g_tim range 3.83-3.98 ms (else judge h3 vs h1 in-task only); DG (ice_dgs + ice_dgl) <= 1.0 ms/step (from 3.9; expectation
  0.3-0.8, bandwidth floor ~0.25), and DG+UNP (with the unpack kernel, which shares the arrays) below h1's; every other kernel
  above 0.2 ms within 5% of h1, smaller ones within 0.05 ms absolute (reported); CASIM total below h1 in both pairs. DG > 1.0
  with the total below h1: "prediction missed, kept". Total at or above h1 in either pair: the change stays behind an opt-in
  switch (CASIM_GPU_NO_DGPT default).

**Not in this change (noted for later, same pattern):** casim_point_chunk's unpack kernel (one thread per column with the warm dg
copies inside, part of the 2.6 ms pack/unpack) has the same uncoalesced column-thread form; it could get the same split after
H3 is measured. Its tendency/state updates include arithmetic (the kls-1 source term), so its bitwise argument needs more care.

**Risks.** (i) dg arrays are `real` (default kind) on the MONC side while pk_* are real(wp): today's assignment converts
implicitly; the new code keeps the same assignments, so the same conversion. (ii) With nzc=99 not a multiple of 32, the
collapse(2) splits warps across columns: still contiguous within each column, fine. (iii) 23 guarded stores per thread at
~10^6 threads: if the guards show, the collapse(3) variant.

## 13. Change I1 design: skip sedimentation work at empty, inactive points (worker I, 10 Dec 2026; revised after REVIEW_I2 C1-C6; code drafted in the worktree, uncommitted)

Source: gpu-casim-s23 @ 92ad709. Line numbers are from casim_warm_pt_step.inc (step), casim_warm_pt.F90 (F90) and
casim_warm_pt_rt.inc (rt). Ranking is from the h3 runs of h_tim (pc m0, FMA, median-based ms/step; i1_batch_raw.txt).

### 13.1 Why sedimentation, with numbers
The CASIM total is 10.45 ms/step for h3. The candidates, with an upper bound on what each can save:

| group | ms/step (h3 a/b) | runs on | upper bound on saving | exactness work |
|---|---|---|---|---|
| K3a + K3b (x2 calls) | 1.050 + 1.130 = 2.18 | every point, every sed substep (pc: 1 substep, nsubseds 2) | ~1.3-1.4 (65% of points inactive) | local: 3 routines, below |
| K0 + K1 | 1.056 + 0.501 = 1.56 | every point | small: tidy, queries and the mask are needed at every point | - |
| pack + unpack | 0.478 + 0.529 = 1.01 | every column | unpack split as h3: ~0.3-0.4 (hypothesis: uncoalesced) | the kls-1 source term (HANDOVER_H) |
| KI0 (ws_pr zeroing) | 1.038 | active list | ~0.4-0.7 (896 of ~1300 B/point is zeroing) | a writer proof for each of 112 slots (conditional writers), NaN-poison twin |
| KI3 | 1.022 | active list | none planned (gpl sums must read every slot) | - |
| K4a + K4b | 0.490 + 0.463 = 0.95 | every point | K4b is the output; K4a qtidy runs at every point by design (s.3.4) | - |

Sedimentation is the largest group, and it is the only one that runs every point at every sed substep. Its exactness argument is
local (s.13.3). KI0 zeroing comes second: it saves less (0.4-0.7) and needs a per-slot proof. The ranking stays as DESIGN_D s.10
step 4.

### 13.2 What K3a and K3b do per point today
- **K3a** (step l.713-742, only for nsed > 1; one call per step in pc): every (c,k). It loads ws_q (12 slots) and calls
  pt_i_qflux (F90 l.1606-1623):
  - 5 pt_query (rt l.109-154; rewrites the number q(i2) only if q(i1) > 0, under l_limit_psd/l_adjust_D0);
  - 5 pt_sedflux (rt l.642-719): l_fluxout = q(i1) > thresh_small, and flux_n1/flux_n2 = 0.0 unless l_fluxout; at k = nz it
    returns after setting the flag.
  It stores ws_q (12), ws_f(k,c,1:10) and ws_fo(k,c,1:5). Warm (CASIM_PT_NQ=6): 2 queries and 2 sedfluxes (step l.733-739).
- **K3b** (step l.744-811, every sed substep; 2 calls per step in pc): every (c,k).
  - It loads ws_qm and ws_t (24 values) and the dg slots 5, 6 (and 15, 23, 28 if dg is on), plus ws_pw at k = 1.
  - It calls pt_i_sedapply (F90 l.1668-1683): 5 x pt_i_sed1 (F90 l.1685-1712), each doing:
    - pt_sedrate (rt l.771-793), which reads ws_f and ws_fo at k and at kp = min(k+1,nz), gives p1 = p2 = 0 at k = nz, and
      gives dn = 0 unless fluxout(k) or fluxin(k+1);
    - te += tt with tt = 0.0 + p*dst;
    - dg += p1 if dg is on;
    - at k = 1: pw += f*c_x if fluxout, else pw += 0.0.
  - Then pt_update_q(qm, q, te, .true.) (rt l.257-307): q = qm + te, then fixneg.
  - It stores ws_q and ws_t (24 values) and the dg slots; at k = 1 it stores ws_pw, and at the last sed substep it does
    ws_pc += ws_pw (step l.799-808).
  - K3b never reads ws_q: it rebuilds q from qm + te at every point.
  - Warm: pt_sedapply (rt l.723-769), same structure for 2 species.
- Flux state where K2/KI did not run: K1 (step l.126-180) sets ws_f = 0.0_wp and ws_fo = .false. at inactive points. KIc (step
  l.532-556) computes them at active points. So in sed substep 1, an inactive point has zero flux and false flags.

### 13.3 The restriction and its exactness argument
Predicates, evaluated inside the existing kernels (no new state):
- **E(k,c), empty:** every hydrometeor slot of ws_q(k,c,:) is zero (== 0.0, so -0 counts as zero). Ice has 10 slots (ql, qr,
  qi, qs, qg and the 5 numbers); warm has 4 (ql, qr, nl, nr). These are exactly the hydrometeor terms of pt_active (rt l.18-40).
- **K3a skip** at (k,c): .not. ws_act(k,c) .and. E(k,c) .and. no ws_fo(k,c,s) is true, for s = 1..ns.
- **K3b skip** at (k,c): k > 1 .and. .not. ws_act(k,c) .and. E(k,c) .and. no ws_fo(k,c,s) and no ws_fo(min(k+1,nz),c,s) is
  true, for s = 1..ns (REVIEW_I2 C1: fo(k) is tested in the predicate, so the rate argument below is local; it is also false at
  every inactive empty point by K1/K3a, but that would be a cross-kernel invariant). Code: pt_sedskip(k, c, k, min(k+1,nz)).
- **Assumptions** (REVIEW_I2): thresh_small >= 0; c_x > 0; l_sed true (K3 runs at all); IEEE round-to-nearest.

The predicates are rebuilt at every sed substep from the current ws_q and ws_fo, never cached across sed substeps, substeps or
steps. ws_act is the K1 mask of the current substep. E is still needed in sed substep >= 2: an inactive point can receive mass in
sed substep 1 (it is not skipped then, because its fluxin flag was set). Inactive implies E at K1 time (pt_active tests the same
slots), so E decides only in sed substep >= 2 (REVIEW_I2 C4).

**Why a skipped K3a point is a bitwise no-op:**
- At an empty point every q(i1) is 0, so pt_query rewrites nothing (rt l.127, l.131) and l_fluxout is false, which makes both
  fluxes 0.0.
- The stored values are already (0.0, 0.0, .false.). With fo false, the last writer was pt_sedflux with l_fluxout false
  (fluxes set to 0.0 at rt l.656-657) or K1 (0.0_wp). So the recomputation would store identical bits.
- ws_q would be written back unchanged.

**Why a skipped K3b point leaves every output bit unchanged:**
- *Rates:* fluxout(k) = ws_fo(k,c,s) is false and fluxin(k+1) = ws_fo(k+1,c,s) is false (both tested by the predicate), so pt_sedrate gives p1 = p2 = +0.0 for every
  species, and tt = 0.0 + (+0.0)*dst = +0.0.
- *te:* te + (+0.0) == te bitwise unless te = -0. te is never -0. It starts at 0.0_wp (K0, step l.110) and changes only by
  te = te + tt, where tt starts at 0.0_wp and accumulates by tt = tt + x. Under round-to-nearest, +0 + x is -0 only if x is -0
  and the sum starts at -0. The only other assignments are the K4b final formula (step l.872-874) and the loads. This was checked by a scan of every `te(..)=` in the three files, 10 Dec.
- *dg:* dg slots 5, 6 are reset to 0.0_wp in K1 (pt_dg_reset; slot 3 is -0 but is not a sed slot). Slots 15, 23, 28 are set to
  0.0_wp by pt_i_dg_reset and pt_i_dg_rates. K3b only adds p1 to them, so dg + (+0.0) is a no-op.
- *pw/pc:* level 1 is never skipped (k > 1 in the predicate), so the ws_pw accumulation and the ws_pc += ws_pw at the last sed
  substep run as today.
- *q:* the only difference is in ws_q, and only in the sign of zeros. ws_q(k,c,:) at K3b entry at an inactive point is either:
  - K0's qm with te = +0 (step l.110, before any K3b of the step), or
  - the output of the last update_q with the same qm and the same te. Inactive points get no KI update, a skipped K3b does not
    change te, and K3a's queries are no-ops at empty points.

  So skipping leaves ws_q = qm + te bitwise, except that a -0 slot stays -0 where update_q would write +0. fixneg at an empty
  point only sets zeros to +0.0.
- *Where ws_q is read afterwards:* the K1 mask (comparisons, sign-blind), K3a/K3b predicates (== 0, sign-blind), K4a queries
  (no-op at empty points) and qtidy flags (< 0, > thresh, > 0: sign-blind; the reset branches need a negative or positive
  value). The output tendency comes from qm and te only (K4b, step l.872-874).
- *Can a skipped point later meet arithmetic on its stale -0?* Only if it becomes active in a later substep, and that needs ws_q
  to change. Only a non-skipped K3b changes ws_q at an inactive point (fluxin), and that K3b rewrites q = fix(qm + te) as today.
  This is the s.3.4 argument ("q at an inactive point feeds no output bit"), applied to one more writer.
- *Supersaturated empty points* are active, so not skipped. Under mask_mode 1 every point is active, so nothing is skipped:
  **m0 vs m1 compares skip against no skip** on the same build.

**Number species:** a point with only a number non-zero is not empty, so it is not skipped. The number flux needs fluxout of the
mass, so the predicate is conservative there.

**Substeps and dt crossing (pcdt):** nothing is stored across calls, so a change of nsubseds (2 then 1 in pcdt) or of nsubsteps
needs no handling. For nsubseds = 1, only the K3b predicate applies (no K3a call). Restart is unaffected: no new state.

**Tendency = (new-old)/dt:** K4b is unchanged and reads te and qm, which the skip leaves bitwise equal.

### 13.4 Form chosen: an in-kernel predicate (early cycle), not a list and not a level bound
- *Level bound (global or per column):* in the pc dump (r295pc_cpu_s4 dump_280800, before tidy) every column has hydrometeors
  up to levels 68-77 of 99. A global top bound covers 79% of points and a per-column bound 76%, so it saves at most 21-24% of
  2.18 (~0.5 ms; advisor recount: global 77/99 = 78%, per column 74.9%). It misses the horizontally patchy empty points that tidy creates: 65% of points are inactive (CASIMPT_ACT pc:
  35406 of 100352 active), while 73% are non-empty before tidy.
- *Compacted list (as g2):* one build costs ~0.15 ms (g2 LIST 0.152), and pc would need 3 builds a step (K3a, K3b x2; the K3b
  predicate depends on the new fo(k+1)). That costs ~0.45 ms against a ~1.4 ms upper bound, plus a new list type and its gates.
- *Predicate:* each skipped thread reads 10 (ice) or 4 (warm) ws_q slots, plus ws_act and 5 flags at k or k+1 (~100 B), against
  ~200-400 B of loads and stores plus pt_i_qflux's powers for a full point.
  - Loop order: collapse(2) with k inner, so a warp is 32 consecutive levels of one column. Empty regions are vertically
    contiguous above cloud top and in clear columns, so divergence is limited to warps that cross a cloud edge.
  - No new kernel, no change to the schedule (e1_schedcheck still applies).
  - Code: one logical function pt_sedskip in rt (shared warm and ice) and an `if (skip) cycle` at the top of K3a and K3b.
  - The skip sits behind a compile option: -DCASIM_GPU_NO_SEDSKIP gives today's kernels, as for CASIM_GPU_NO_DGPT.

### 13.5 Predicted gain (range)
- The skipped fraction is inactive points minus inactive points with fluxin from k+1, minus level 1: ~0.58-0.64 of points in pc.
  Host smoke run (pc32, default substeps, 3 steps, draft code): K3a skipped 63815-63879 of 100352 (63.6%), K3b 126031-126137 of
  200704 (62.8%).
- A skipped point should cost 0.15-0.35 of a full one: the predicate loads, plus warps that diverge at cloud edges.
- K3a + K3b then becomes 2.18 x (0.36-0.42 + 0.58-0.64 x 0.15-0.35) = 2.18 x 0.45-0.64 = 0.98-1.40 ms.
- **Gain: 0.8-1.2 ms/step** (8-11% of 10.45), with a wider uncertainty band of 0.5-1.3 because the divergence is not measured.
  The advisor expects the low half (0.5-0.9): empty points already skip the slope and the powers in K3a today, so the uniform-cost
  model over-predicts K3a.
- Per kernel (so that a miss can be attributed): **K3b** 1.13 -> 0.45-0.70 ms/step (both calls; uniform cost per point fits
  K3b); **K3a** 1.05 -> 0.55-0.85 (low half of the band).
- Warm bx (where most points are clear) should gain proportionally more; it is reported only.
- Prediction rule for h_tim-like timing: K3a+K3b <= 1.6 ms/step in both pairs; above that = "prediction missed".

### 13.6 Gates (stated before any run)
**Host (cpunofma), as the common gate of s.10:**
- twins exact (pc32 forced 13x2, rce 5x2, synthetic, bomex);
- multicore twin;
- e1_schedcheck OK;
- **host pairs skip vs -DCASIM_GPU_NO_SEDSKIP IDENTICAL** (snapshot of step 1 and the final dump, as f2_hostpair) on: pc32 forced and
  default, rce 4 ranks, bx, rn52, sy, pcd (default substeps), pcdt (dt crossing, 300 steps), clc1 (chunk 1, na = 0 chunks);
- m0 vs m1 pair IDENTICAL on pc32 forced and pcd (m1 = every point active = no skip). It tests the skip together with the
  mask; the pair against -DCASIM_GPU_NO_SEDSKIP is the direct test.
- **Counters (C5):** CASIMPT_CNT lines of the count builds skip vs -DCASIM_GPU_NO_SEDSKIP IDENTICAL except counters 9, 10 and 45-47 (a
  no-skip update_q at an empty point can count a fixneg reset again at every K3b; the skip does not) and 52-55 (new). Stated
  before the run.

**Activity proof (C2, C6):** under CASIM_GPU_COUNT,
- CNT(53) (K3b skipped points) > 0 and < total in every case;
- CNT(52) (K3a skipped points) > 0 and < total only where nsubseds >= 2 (pc, pcf, rcef, sy, pcdt first part), and = 0 where
  nsubseds = 1 (no K3a call: rce default, bx, pcdt after the dt crossing);
- CNT(55) (K3b skipped points with any te /= 0: the non-trivial branch, points active in an earlier substep or emptied by
  fixneg) > 0 in at least one forced-substep case (pcf or rcef);
- reported with the fractions, on pc, pcf, rce, rcef, bx, clc1, pcdt.

**Sabotage SAB_SED (C3):** -DCASIM_GPU_FAULT_SEDSKIP_FLUX drops the k+1 term from the K3b predicate (it skips even when fo(k+1) is true), so
mass falling into an empty level is lost. Criterion:
- (a) CNT(54), K3b points skipped under SAB_SED with fo(k+1) true, > 0 (steps listed);
- (b) q differs from no-skip from the first such step on;
- (c) surface precipitation differs by the end of the run (level 1 is never skipped, so the surface sees the loss only later).
- GPU sabotage twin: worst rel >= 1e-9 while the column twin <= 1e-11, at the steps of (a).

**Sabotage SAB_SED2 (C4):** -DCASIM_GPU_FAULT_SEDSKIP_LEVEL1 drops E. Since inactive implies E at K1 time, it breaks only the K3a of a level filled
in sed substep 1 (its flux out is never computed). It must DIFFER on pc and on the nsubseds = 2 part of pcdt; IDENTICAL is expected
on rce default and bx (nsubseds = 1) and is not a failure.

**ptxinfo:** K3a/K3b registers within +8 of h3, 0 spills, stack unchanged.

**GPU (nofma, all-GPU, controls):**
- pairs skip vs h3 point IDENTICAL on pc, pcf, rce, rcef, sy3f, pcdt, bx, rn52, clc1 (diag every step, NONZERO incl.
  psed*_total and surface_precip);
- skip m0 vs skip m1 on pc;
- skip A-vs-A pc;
- skip column vs point pc;
- twin pc 100 steps digit for digit with the column;
- SAB_SED twin (steps of (a));
- restart pcdt BITWISE_EQUAL;
- FMA A-vs-A pc and bx, and one FMA pair skip vs h3 point on pc (FMA is the production flag; the argument uses only +0 additions
  and comparisons).

**Timing:** nsys interleaved h3, i1, h3, i1 on pc m0 (h_kern.py; layout table for the new line numbers). Anchor: h3 K3a/K3b
within 3% of h_tim (1.050/1.048, 1.130/1.130); if not, i1 is judged against h3 in this task only. Rules:
- i1 K3a+K3b below h3 in both pairs;
- every other kernel > 0.2 ms within 5%, smaller ones within 0.05 ms;
- CASIM total below h3 in both pairs, else -DCASIM_GPU_NO_SEDSKIP becomes the default in a follow-up.

Plus bx m0 x2 (report only).

### 13.7 GPU tasks it would need (1-GPU short, ~0.35-0.6 GPU-h, inside the phase cap)
- i_pairs: ~13 pairs, 26 runs;
- i_twin: twin, SAB_SED, restart;
- i_fma: 2 A-vs-A and 1 FMA pair skip vs h3 on pc;
- i_tim: 4 pc + 2 bx nsys.

The host gates come first. The advisor reviews this section and then the code before any build is queued.

### 13.8 Not in this change
- KI0 ws_pr zeroing (next, s.10 step 5).
- unpack split.
- Active-but-empty (supersaturated) points stay unskipped (a few % of points; skipping them would need the sign-of-zero argument
  for active arithmetic).
- A list form, if the divergence shows in the timing.

## 14. Change J1 design: a per-point "written" mask for the rate slots instead of zeroing ws_pr in KI0 (worker I2, 11 Dec 2026; design only, no code)

Source: gpu-casim-s23 @ a82aedf. Line numbers are from casim_warm_pt.F90 (F90) and casim_warm_pt_step.inc (step). Phase J is not in
PLAN.md yet; this section is the design the orchestrator asked for (DESIGN_D s.10 step 5, s.13.8). It is to be re-ranked against the
i2_tim table (s.14.1) before any code.

### 14.1 Re-ranking against i2_tim (filled 11 Dec after 20_00795_3906; REPORT_D s.10)
i1 is not kept (its CASIM total was not below h3 in either pair; -DCASIM_GPU_NO_SEDSKIP becomes the default), so by the rule below the
table is read from the h3 rows of the same task (median-based ms/step, FMA, pc m0, pairs a / b):
| item | h3 (i2_tim a / b) | upper bound on saving | exactness work |
|---|---|---|---|
| KI0 (queries, ws_pr zeroing, warm rates) | 1.035 / 1.036 | (s.14.5) | s.14.3: mechanical invariant |
| KI3 (ensure_positive, sums, update_q) | 1.024 / 1.021 | (s.14.5) | same change |
| K3a + K3b | 2.177 / 2.176 | i1 showed ~0.01 (REPORT_D s.10) | - |
| unpack (+ warm dg copies) | 0.526 / 0.528 | ~0.3-0.4 (hypothesis: uncoalesced) | the kls-1 source term (HANDOVER_H) |
| K0 + K1 | 1.522 / 1.506 | small | - |
| pack | 0.416 / 0.390 | not estimated | - |
Decision rule (stated before i2_tim): J1 goes ahead if KI0 + KI3 >= 1.5 ms/step in both pairs and J1's lower predicted saving (0.3 ms)
is not below the unpack split's upper bound by more than its own uncertainty; otherwise the unpack split is designed first.
**Result: KI0 + KI3 = 2.059 / 2.057 >= 1.5; J1's band 0.3-1.0 vs unpack's 0.3-0.4: J1 goes ahead.**
Lesson from i1 for this design: the sedimentation skip removed 63% of K3a/K3b point bodies on the host yet saved ~0.01 ms on pc,
while bx (whole warps of empty levels) saved 30% of K3b. A warp is 32 consecutive levels (all-point kernels) or 32 consecutive list
entries (KI kernels); work removed per lane, not per warp, buys little, and the predicate's own loads cost something (K3a +2%).
For J1 this means: the KI0 saving (a coalesced 896 B store replaced by a 16 B store) does not depend on divergence; the KI3 read
saving does, through the warp-union fraction f (s.14.4), and must be predicted from the host-measured f, not from per-point counts.

### 14.2 What KI0 does today and why s.10's plan does not work as written
- KI0 (step l.280-318, active points only, over the compacted list) runs the queries, then stores +0.0_wp in all pt_nslot+1 = 112
  slots ws_pr(k,c,0:111) (step l.308-310), then the warm rates (pt_i_warm). 896 of its ~1300 B per point are this zeroing.
- Every slot is read later in the substep whether or not a process wrote it: the gpl sums in KI3 read every listed slot through
  pt_prr (F90 l.1391); ensure_saturated / ensure_positive read and rescale whole process lists (F90 l.1179, 1198, 1311-1367); wetgrowth,
  hallet_mossop and melting read other processes' slots (F90 l.821-862, 963-965, 1256-1259); the dg copies read 20 slots (F90 l.1549-1663).
  So an unwritten slot must read as +0.
- s.10 step 5 proposed "zero only the slots whose writer is conditional". Almost every writer is conditional: the 52 PRW sites sit
  under mass/number thresholds (e.g. inuc F90 l.515-525 under dnumber > ni_tidy) and the four warm processes under sw_* switches
  (pt_i_warm l.1431-1452). Only pt_i_store (all 12 iq of a warm process, when its switch is on) writes unconditionally. The plan would
  save a few slots and need a per-slot writer proof for 112 slots. Rejected.

### 14.3 The change and its exactness argument (bitwise by construction, no sign-of-zero reasoning)
- New per-point state ws_pm(nz, nc, 2), integer(8): bit s of the 112 slot bits (word 1 = slots 0-63, word 2 = 64-111) says "slot s
  written in this substep". Define the slot value V(k,c,s) = ws_pr(k,c,s) if the bit is set, else +0.0_wp (the literal, i.e. the same
  bits KI0 stores today).
- Code rules (all inside the ice copy, behind `#ifndef CASIM_GPU_NO_PRMASK`; with the flag, today's code):
  1. KI0: the zeroing loop is replaced by ws_pm(k,c,1:2) = 0 (16 B instead of 896 B).
  2. Every write `ws_pr(k,c,s) = x` of today's code becomes "store x; set bit s": the PRW macro (52 sites), pt_i_store (F90 l.1414),
     and the three ensure rescale loops (F90 l.1198, 1334, 1367), which become `PRW_S(s) = V(s)*ratio` (write AND set bit, also for a
     slot that was unset, so the stored value is exactly today's +0*ratio, whatever the sign or finiteness of ratio).
  3. Every read of ws_pr in today's code becomes V(s): pt_prr (F90 l.436-446, both forms incl. CASIM_GPU_KI3RT) and the CASIM_GPU_DEBUG sink check.
  4. No other statement reads or writes ws_pr or ws_pm. Static audit gate (s.14.6): `grep -n "ws_pr\|ws_pm"` in the three files may
     only show the declarations, ws_alloc, the accessor bodies, the KI0 clear, the NaN poison and the debug lines (listed before the
     code is written); and every PRW occurrence is a plain assignment target (`PRW(...) = expr`, never an actual argument or read).
- Invariant: at every point of the ice block, for every active point and slot, V(k,c,s) in the new code equals ws_pr(k,c,s) in
  today's code.
  - Base: after KI0's clear every bit is 0, so V = +0.0_wp, which is the value (bits included) today's KI0 stores.
  - Step: each write sets the stored value and the bit, so V = x, as today. Each read sees V = today's value. Nothing else touches
    either array (audit).
  - So every expression in the KI kernels gets bitwise the same operands in the same order, and every output (q, te, dg, sig,
    counters) is bitwise today's. This needs no statement about -0, ratio signs, FMA contraction of 0*dst, or which writer runs.
- Scope of the invariant: KI0 clears at exactly the points and substeps where it zeroes today (same loop, same list). ws_pr is read
  nowhere outside KI0..KI3 (grep: step.inc only l.72 poison, l.309 zeroing, l.493 debug), so inactive points (stale ws_pr today,
  stale bits and values then) are never read, as now (s.3.2 FU1-1).
- Threads: ws_pm(k,c,:) is touched only by the thread of point (k,c), as ws_pr; no atomics; the compacted list (one entry per active
  point) keeps that.
- **Where the mask lives (REVIEW_I7 C2):** every bit set and every bit test goes through ws_pm in memory (a read-modify-write of
  ws_pm(k,c,w) in the PRW accessor, a read in V), never through a local copy. A local copy held across routine calls in one kernel and
  a memory read in another routine would see stale bits, and the audit grep would not catch it. If the timing later shows the memory
  form costs too much, a register form needs its own review (load and store points per kernel written down) before it is coded.
- **Nothing carried across substeps (C5):** ws_pm is cleared by KI0 at the start of every substep's rate stage, at the points where
  ws_pr is zeroed today, and is read only in KI0..KI3 of the same substep. It is not in the checkpoint; restart is unaffected. The
  rescale rule (rule 2: a rescaled unset slot is written and its bit set) raises the set fraction f at points where ensure_* fires.
- NaN poison (ws_nan, step l.50-80): also set ws_pm = -1 (all bits), so a read at a point whose clear did not run sees the NaN slots,
  as today.
- What it does not do: no store is skipped. A slot written with +0 still sets its bit (pt_i_store writes all 12 iq of each warm process).
  Skipping zero-valued stores would need the sign argument; not in this change.
- FMA: the arithmetic expressions are unchanged; the operand is a select instead of a load. The FMA pair j1 vs ref must be IDENTICAL;
  a difference is a finding to explain before the change is kept (not waived as round-off).

### 14.4 Cost model
- Saved: the 896 B zeroing store in KI0. In KI3 and the ensure routines, reads of unset slots: a warp loads slot s only if some lane has
  bit s set. Today KI3 reads all listed slots (~888 B of its ~1400 B).
- Added: 16 B mask clear in KI0; in every KI kernel a mask load (16 B), per write a bit set (register or L1 read-modify-write), and a
  mask store per kernel; per read a bit test (a select, plus divergence where lanes differ).
- Registers: two 64-bit words per thread, held across the slot loops if the compiler keeps them in registers. KI1a-c are at 154-194
  registers today; this is the main risk (s.14.6 ptxinfo gate).
- Unknown until measured: the fraction f of (warp, slot) pairs with any bit set at KI3. Measured on the host first (s.14.6 activity).

### 14.4b Zeroing-cost probe before any J1 code (REVIEW_I7 C3; go/no-go stated before the probe)
The cost model above assumes time follows bytes per point; i1 refuted that for K3a/K3b. So the zeroing cost is measured first, with
timing-only builds that change no result. They are named s23x-casfast-tprobe-* and are NEVER used for a correctness claim.
- **tprobe-z2:** a second, identical zeroing loop in KI0 right after the existing one (reverse slot order), so KI0 does the 112-slot
  store twice. Valid only if the SASS of the KI0 kernel shows both store loops (count of global 64-bit stores to ws_pr about doubled
  against the reference); if the compiler removed the second loop, z2 is void.
- **tprobe-zk:** a separate kernel over the active list, launched just before KI0, that does only the zeroing (KI0 then zeroes again).
  A separate kernel cannot be eliminated; its median time is one zeroing pass with its own launch and list-index load (an upper bound
  for what J1 removes).
- Reference: the default build after the opt-in follow-up commit (= h3b kernels; s23x-casfast at that commit). One 1-GPU task, nsys,
  interleaved ref, z2, zk, ref, z2, zk on pc m0 (FMA, 20 steps), median-based, a kern table with the probe layouts (no UNMAPPED).
- **GO/NO-GO (stated now):** J1 goes ahead only if the zeroing is worth >= 0.3 ms/step: z2's KI0 is at least 0.3 ms above the
  reference KI0 in both pairs (if z2 is valid); if z2 is void, the zk kernel's median-based time is >= 0.3 ms in both pairs. Otherwise J1
  is dropped and the unpack split is designed next. zk is reported in every case; if z2 is valid, z2 decides.
- Expected (not a rule): 0.4-0.7 ms if KI0 is bandwidth-bound on the store.
- **Result (11 Dec, task 20_00802_4043, rc=0, 6/6 GUARD OK; i3_kern.py, d0logs/i2_tprobe_pc.txt; median-based ms/step, pairs a / b):**
  | | ref | z2 | zk |
  |---|---|---|---|
  | KI0 | 1.035 / 1.034 | 1.484 / 1.490 | 1.043 / 1.041 |
  | ZK (zk only) | - | - | 0.699 / 0.699 |
  | CASIM TOTAL | 10.413 / 10.359 | 10.809 / 10.831 | 11.100 / 11.094 |
  - Anchor met: ref KI0 1.035 / 1.034 is within 1.004-1.067.
  - z2 is valid: the zero stores in KI0's SASS go from 7 to 14, and the other 75 stores are unchanged.
  - **z2 KI0 - ref KI0 = +0.450 / +0.455 ms: >= 0.3 in both pairs, so GO: J1 goes ahead.** What was measured is the cost of a
    second zeroing pass, the pre-stated proxy; it is not a measurement of J1.
  - Cross-check: z2 - ref CASIM TOTAL = +0.396 / +0.472. The z2 total therefore rises by about KI0's rise; other kernels move a
    little the other way.
  - When KI0 rises in z2, KI2 falls by 0.012 / 0.014 and K3a by 0.011 / 0.012. K3a falls by the same amount in zk, so this is
    probably an effect of the build or kernel layout, not of the zeroing. Every other kernel is within 0.01, except pack and
    pack0, which are noisy in the ref runs too.
  - ZK = 0.699 ms is one zeroing pass with its own launch and list-index load. KI0 does not get cheaper when its slots were
    zeroed just before (zk KI0 1.043 / 1.041): the store costs the same whether or not the line already holds zeros.
  - The first-call share (mean minus median-based) of KI0 moves into ZK in zk (KI0 mean 1.06, ZK mean 4.1). So the large
    first-call cost of KI0 belongs to the first kernel that touches ws_pr, not to KI0's work (report only).

### 14.5 Predicted gain (range, to be updated from the probe and the host f measurement before any GPU time)
- KI0 (1.04 ms in h_tim and in i2_tim): the zeroing is ~70% of its bytes; if KI0 is bandwidth-bound it falls by 0.4-0.7 ms.
  Probe (s.14.4b): a second zeroing pass costs 0.45 ms and a separate zeroing kernel 0.70 ms. So the KI0 term is 0.40-0.45 ms
  (one pass, less the 16 B mask clear); the band is now 0.40-0.70 with the zk bound.
- KI3 (1.02 ms): slot reads ~63% of its bytes; saving ~0.65 x (1 - f) x 1.02, i.e. 0.2-0.45 ms for f = 0.3-0.7, **only if the slot
  load is conditional in the SASS** (REVIEW_I7 C4): a speculative load before the select is legal, and then KI3 saves nothing.
- KI1a-c, KI2: +0.02-0.05 ms each for the mask load/store and bit sets.
- Net: **about -0.2 to +1.0 ms/step** on pc m0 (C4: the lower end is a loss from the mask traffic and bit tests if neither the store
  nor the load saving materialises); the probe (s.14.4b) narrows the KI0 term before any code.
- Prediction rule for timing: KI0 + KI3 at least 0.3 ms below the reference in both pairs; below that = "prediction missed".
- **Net per-kernel prediction (11 Dec, before any J1 GPU timing; REVIEW_I9 point 1, REVIEW_I10).** Inputs:
  - Host f (j1h2_hostgate.sum): f = 0.34-0.43 on the pc-like cases (pcf 0.341, pcd 0.418, pcdt 0.400), 0.58 on sy. The mean set
    bits at KI3 entry are 20-23 of 112 (sy 32).
  - The probe: one zeroing pass is worth 0.45 ms gross.
  - SASS instruction counts, ref to j1: KI0 +24%, KI1a-c +13% each, KI2 +23%, KI3 +34%.
  - The KI3 slot loads are conditional: 23 are branch-guarded and 2 predicated in pt_i_sum.
  Reference values are the probe task's ref (pc m0, FMA, median-based ms/step).
  | kernel | ref | predicted j1 - ref | reasoning |
  |---|---|---|---|
  | KI0 | 1.035 | -0.42 to -0.20 | -0.45 for the zeroing pass; + the read-modify-write of the mask word at each of pt_i_warm's ~48 slot writes |
  | KI1a + KI1b + KI1c | 0.916 | +0.05 to +0.25 | +13% instructions each; a read-modify-write of the mask at each slot write (allowing more than 0.02-0.05 each, REVIEW_I10) |
  | KI2 | 0.559 | +0.03 to +0.15 | +23% instructions; mask reads and read-modify-writes |
  | KI3 | 1.027 | -0.40 to +0.10 | slot reads ~63% of its bytes; a warp loads a slot only where some lane has its bit set (f ~0.4), less the 16 B mask load per point and the extra branches |
  | others | | 0 +/- 0.02 | unchanged code; wsnan and L1-L3 differ only in data offsets |
  | **sum (CASIM total)** | | **-0.74 to +0.30** | |
  - KI0 + KI3: -0.82 to -0.10.
  - The prediction rule (KI0 + KI3 at least 0.3 below ref in both pairs) stands. A result between -0.3 and -0.1 is "prediction missed".
  - The keep rule is unchanged: the CASIM total must be below ref in both pairs, judged in-task against the interleaved ref runs
    only (REVIEW_I9 point 2).
  - A miss is attributed by kernel from this table.

### 14.6 Gates (stated before any code)
**Static and build:**
- Audit grep (s.14.3 rule 4): the exact list of allowed ws_pr / ws_pm lines, written into the code review request; any other hit fails.
- -DCASIM_GPU_NO_PRMASK gives today's kernels: per-kernel SASS/ptx identical to a82aedf (i1_offcmp.py-style, line-shift tolerant), so the
  default can be switched back without risk.
- ptxinfo: every KI kernel 0 spills, registers within +8 of ref (KI1a-c, KI2 especially), stack unchanged or +16 B; e1_schedcheck OK,
  H3DGSCHED OK. Warm copy (CASIM_PT_NQ = 6) object SASS identical to ref (ws_pr is ice-only).

**Host (cpunofma), all runs through a gate script with the i2 RUNCHK checks (restart line, case args in the header, first/last step,
nsubseds, timeouts, <= 10 concurrent):**
- (Reference everywhere below, REVIEW_I7 C1: the default build of the opt-in follow-up commit, = h3b kernels; "ref".)
- Pairs j1 vs -DCASIM_GPU_NO_PRMASK, byte-identical (bcmp same) and PAIR IDENTICAL: pcf, pcd, rcef 4r, rce 4r, sy, pcdt (300, dt crossing),
  clc1 (chunk 1); with diag every step and casim_profile_dgs on pcf, pcd, rcef, sy (the dg copies read 20 slots); warm controls bx,
  rn52 (expected trivially identical).
- A-vs-A controls on pcf and pcdt (bytes and all counters).
- m0 vs m1 (pcf, pcd); compact vs -DCASIM_GPU_NO_COMPACT (pcf); multicore vs serial (pcf; worded "multicore build, 4 cores requested").
- Twins exact: pcf 100, rcef 20 (rank 0's subdomain only), sy 10, bx 100.
- NaN-poison twin (ws_nan on, mask poisoned all-ones) on pcf and sy: exact.
- CASIM_GPU_DEBUG slot-vs-procs check (through V) on pcf and sy: 0 mismatches, sink V = 0.
- Counters: CASIMPT_CNT identical except the new ones.
- **Activity (new counters, CASIM_GPU_COUNT):** per step, set bits summed over active points at KI3 entry, and the union over each 32
  consecutive list entries (the warp proxy f). Pass: 0 < mean set bits < 112 on pcf and sy (else the change saves nothing or the
  counters do not run); f reported per case; s.14.5 recomputed from it before the GPU batch.
- **Sabotages** (each must DIFFER in bytes on the stated cases, with RUNCHK OK on both runs, and its counter showing it active):
  - SAB_PRM_CLR: KI0 does not clear the mask (stale bits and values of the previous substep or step are read): pcf (13 substeps) and pcd.
  - SAB_PRM_SET: one writer (idep, F90 l.1158-1160) stores without setting its bit (its rate reads as +0): pcf and sy; twin non-exact from
    the first step where CNT shows idep active.

**GPU (nofma, all-GPU, 1-GPU short tasks; every pair followed by bcmp same; IDENTICAL = PAIR IDENTICAL and bcmp PASS):**
- pairs j1 vs ref point, diag every step (interval 1 on all): pc, pcf, rce, rcef, sy3f, pcdt, bx, rn52, clc1; nonzero lists as i2.
- j1 A-vs-A pc; j1 m0 vs m1 pc; j1 column vs point pc; j1 vs j1cnt (pcf) and count runs with the activity check.
- twin pc 100 steps digit for digit with the column; SAB_PRM_SET twin at the steps its counter is > 0 (worst rel >= 1e-9 while the
  column <= 1e-11).
- restart pcdt BITWISE_EQUAL + bcmp dump.
- FMA: A-vs-A pc and bx; FMA pair j1 vs ref on pc IDENTICAL (s.14.3).
- Timing: nsys interleaved ref, j1, ref, j1 on pc m0 (FMA), median-based, a kern table with a j1 layout (no UNMAPPED). Anchor: ref KI0
  within 3% of 1.035 / 1.036 and KI3 within 3% of 1.024 / 1.021 (h3 in i2_tim), else in-task only. Rules: j1 KI0 + KI3 below ref in
  both pairs; every other kernel > 0.2 ms within 5%, smaller within 0.05 ms; CASIM total below ref in both pairs, else -DCASIM_GPU_NO_PRMASK
  becomes the default in a follow-up. No wall or model-level
  gain from 20-step runs.
- Estimate 0.4-0.7 GPU-h in 4 tasks.

### 14.7 Not in this change
- Skipping +0 stores (pt_i_store's zero rows): needs the sign-of-zero argument (s.3.2) for each reader.
- Reordering or packing the slot table (e.g. per-process contiguity for better warp unions).
- ws_sig, the KI0 queries and the warm rates are unchanged.
