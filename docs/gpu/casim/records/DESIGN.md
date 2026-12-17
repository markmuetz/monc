# DESIGN: warm CASIM point kernels (plan step 23, phase B)

Worker B, 9 Dec 2026. Branch gpu-casim-s23 (from gpu-casim-m13 32810bc), worktree monc/casim-s23. Line numbers
refer to that tree: `mm` = components/casim/casim_src/micro_main.F90, `cs` = components/casim/src/casim.F90, other
CASIM files by name. Scope: option 22000 (2-moment cloud and rain, no ice), as bomex_casim and RCE_casim_noice set it.

## 1. What the cases run (from the configs and global_config)

Both cases (testcases/shallow_convection/bomex_casim.mcf:174-184, radiative_convective_equilibrium/RCE_casim_noice.mcf:
185-194): `option=22000, l_warm=.true., aerosol_option=0, iopt_act=0, iopt_inuc=0, process_level=0`. From
global_config:515-615: l_pcond, l_praut, l_pracw, l_pracr, l_prevp, l_psedl, l_psedr, l_ptidy2 on; l_inhom_revp on;
l_limit_psd on, l_adjust_D0 on; l_gamma_online off, l_subseds_maxv off, l_sed_eulexp off; l_tidy_conserve_E/q on;
max_step_length 120 s, max_sed_length 2 s. Defaults in mphys_switches: l_pos5, l_pos6 on (:369-371, kept on because
praut/pracw/prevp are on, :1601-1602), l_tidy_negonly on (:421), l_prf_cfrac on (:64; all cloud fractions are 1.0 in
the GPU pack, cs:874-878), l_cfrac_casim_diag_scheme off, l_kfsm off, casim_parent = MONC.
Consequences: no aerosol processes (l_process false), activation is `active=fixed_cloud_number` (activation.F90:
231-234), dt = 2*dtm is 0.8 s (bomex) and 1.5 s (RCE), so **one process substep and one sedimentation substep** in
both cases (`nsubsteps=ceiling(dt/120)`, `nsubseds=ceiling(step_length/2)`, mm:2751-2756).

## 2. The warm call tree as it runs now (microphysics_column, mm:2725-3078; = microphysics_common for these options)

Per column (one thread now), `tend` = accumulated increment since the start of the step (not a rate):
1. `tend=0`, `procs=0`, dg slots 0 (mm:2748-2750). Substep counts (mm:2751-2780).
2. `qmod = qin + dt*dq` (mm:2782; qin = state at n, dq = MONC source term), `tidy_qin(qmod)` (mphys_tidy.F90:678-846:
   negative, below `qin_thresh`, or mass/number mismatched -> zero, with conserve_E (`th -= Lv/cp*q/exner`) and
   conserve_q (`qv += q`)), `query_distributions(cloud), (rain)` on qmod (mm:2786-2787): with l_limit_psd and
   l_adjust_D0 this **rewrites nl/nr where q>0 and D0 is out of [Dmin,Dmax]** (distributions.F90:255-290), so qmod
   (the base of every later update_q, and of the final tendency) includes it. `q = qmod`.
3. Substep loop `n=1..nsubsteps` (mm:2794):
   a. `preconditioner` (preconditioning.F90:25-80) for k = nz-1..1: `pre(k) = (ql>thresh_tidy(ql) or qr>thresh_tidy(qr)
      or qws(k)<qv or pre(k+1)) and not (qws(k)<=1e-6 or qv<=3e-6)`; level nz never set. `if (.not.any(pre)) exit`
      (mm:2797): **a column with no preconditioned point does nothing more in this or later substeps** (it still gets
      step 4). qws, TdegK come from set_passive_column with the *input* theta (passive_fields.F90:187-189), qws(nz)=1e-8
      (:192).
   b. Rates into `procs` (all levels 1..nz): raut (autoconversion.F90:25-163; gate `ql*cf>ql_small` and number test),
      racw (accretion.F90:34-187; `ql>ql_small and qr>qr_small`), racr (aggregation.F90; `qr>qr_small and nr>nr_small`),
      revp (evaporation.F90; `qv/qws<1-ss_small and ql<ql_tidy and qr>qr_tidy`, then `qr>qr_small`).
   c. ensure_positive l_pos5 on cloud over (praut, pracw) and l_pos6 on rain over (prevp) with (praut, pracw)
      non-scalable (mm:2940-2947; mphys_tidy.F90:993-1100): rescales rates where `q + delta < spacing(q)`.
   d. `sum_procs(gpl_18 = praut, pracw, pracr, prevp; thermal)` (mm:2950; sum_procs.F90:91-273) then
      `update_q(qmod, q, tend, fixneg)` (mm:2963; mm:3128-3197).
   e. `condevp` (condensation.F90:107-410; gate `(qv/qs > 1-ss_small or ql>0) and qs/=0`, qs from the current theta;
      condensation only if `dmass*dt+ql > ql_small`, then activation with fixed number; evaporation of all cloud if
      the remainder < ql_small, partial otherwise, nothing if ql<=thresh_tidy(ql)), `sum_procs(gpl_22 = cond; thermal)`,
      `update_q(fixneg)` (mm:2965-2969).
   f. `query_distributions(cloud), (rain)` on q (mm:2971): limit_psd rewrites nl/nr in **q** (not qmod), so it lasts
      only until the next update_q but is seen by sedimentation.
   g. dg gather ncall=0 (rates of this substep, mm:2984; mm:3082-3116).
   h. Sedimentation `nsed=1..nsubseds` (mm:2987-3034): for nsed>1 zero procs and query_distributions again; cloud
      `sedr_1M_2M` (sedimentation.F90:539-1175) then `sum_procs(psedl)`, rain `sedr_1M_2M` then `sum_procs(psedr)`
      (rain sees q before the cloud update: one update_q after both, mm:3030), surface flux `flux(level1)` added to
      precip_l_w / precip_r_w, dg gather ncall=1 (psedl/psedr summed over sed substeps).
   i. Substep end: if nsubsteps>1, zero procs and query_distributions on q (mm:3041-3050).
4. After the loop, for every column: precip sums times inv_allsubs (default REAL), `qtidy(tidy2, negonly)` with
   `sum_procs(tidy2)` (no thermal), `update_q` (no fixneg) (mm:3061-3064); **`tend = ((tend + qmod) - qin) - dq*dt`,
   `tend = tend/dt`** (mm:3066-3067): the output tendency is the sum of process increments plus the tidy_qin/limit_psd
   change of qmod; fixneg zeroing changes the internal q only, never the output. Surface outputs (mm:3068-3071), dg
   cond/evap slots 7-8 (mm:3072-3077).

sum_procs arithmetic (sum_procs.F90:140-262), per species iq and level k: `tt = 0; tt = tt + procs(p1)*dst; tt = tt +
procs(p2)*dst; ...` in list order; theta **overwritten** with `tt_th = (tt_ql + tt_qr)*Lv/cp*rexner` (Fortran left to
right: `(((tt_ql+tt_qr)*Lv)/cp)*rexner`, rexner = 1.0/exner from set_passive_column) when thermal; then `tend = tend +
tt`. update_q: `q = qmod + tend`, then fixneg: `nl<=0 -> nl=ql=0`, `nr<=0 -> nr=qr=0`.

Sedimentation (sedr_1M_2M, warm, no aerosol): per level k=nz-1..1, `fluxout = q1(k) > thresh_small`, `fluxin =
q1(k+1) > thresh_small`; if fluxout, fall speeds u1r/u2r from (n0, mu, lam) of query_distributions, `Grho=(rho0/rho)
**g_x` and the precomputed `params%gam_*`/`exp_*` (rain: Abel-Shipway form), capped by maxv; `flux_n1(k)=n1*u1r`,
`flux_n2(k)=n2*u2r`; flux at nz is 0. Tendency `dn = (flux(k+1)-flux(k))*rdz_on_rho(k)` (fluxout) or `flux(k+1)*
rdz_on_rho(k)` (fluxin only); `procs(k, i_1m) = c_x*dn1`, `procs(k, i_2m) = dn2`; precip1d(k) = flux_n1(k)*c_x.
**Every term is a function of level k and k+1 only: no recursion down the column** (no eulexp), so sedimentation is
level-parallel exactly as it stands.

## 3. New code (host-neutral, in casim_src)

New module `casim_warm_pt` (casim_src/casim_warm_pt.F90). Nothing from MONC; real(wp) inside; OpenACC, runs on the host
in CPU builds (as the column path does now).

**Init (CASIM-owned), once:** `casim_warm_pt_init(nz, ncol_max, ierr)` after CASIM's own initialisation: copies what
the kernels read into one module derived type `wpt_cfg` (scalars and small arrays: cloud_params/rain_params fields
used (c_x, p1-3, a_x, b_x, f_x, g_x, maxv, Dmin, Dmax, gam_*/exp_*, i-indices), thresholds (ql_small, qr_small,
nl_small, nr_small, ql_tidy, qr_tidy, ss_small, cfliq_small, thresh_tidy, thresh_small, qin_thresh of the 6 warm
slots), constants (Lv, cp, rho0, Rd, eps, ...), switches (gsw_* warm, l_pos5, l_pos6, l_2mc, l_2mr, l_kk00, l_beheng,
l_preventsmall, l_inhom_revp, l_abelshipway, l_limit_psd, l_adjust_D0, l_tidy_conserve_E/q, l_tidy_negonly,
fixed_cloud_number, max_step_length, max_sed_length)), `!$acc declare create` + one `update device`. The exact list is
produced from the code at implementation (scan of every module name the new routines use; written into the module
header and LOG). **Kernels never write a module variable.** Refused at init with ierr (no silent fallback): ice
(l_warm false), aerosol_option>0 / l_process, iopt_act/=0, l_gamma_online, l_subseds_maxv, l_sed_eulexp, l_kfsm,
l_rp2_casim, 3-moment, l_passive, casim_parent=UM with l_prf_cfrac paths, p1/=sp1 (error 108 at init, not per point).

**Step call:** `casim_warm_pt_step(nz, ncol, nice, dt, metric_stride, rho, p, exner, dz, q_in, th_in_abs, dq, w, tend,
surf, dg_on, dg, opts, ws, ierr)`:
- `q_in(nz, ncol, nq)`, `dq(nz, ncol, nq)` (in), `tend(nz, ncol, nq)` (out, rate per second), with the CASIM slot
  order `th, qv, ql, qr, nl, nr` and **nq = 6 + nice** (nice = 6 ice slots qi, qs, qg, ni, ns, ng; nice=0 now, >0 refused
  in phase B; phase D keeps the interface). th is absolute theta (MONC: zth+thref).
- Level metrics `rho, p, exner, dz (nz, nm)`, nm = 1 (shared profile, MONC) or ncol (LFRic-like); index `min(c, nm)`.
  rdz_on_rho, rexner, Grho computed per point exactly as set_passive_column/sedr_1M_2M do.
- `w(nz, ncol)` (activation). `surf(ncol, 2)` out: cloud and rain surface rates (as col_surf_cloud/col_surf_rain).
- `dg_on`, `dg(nz, ncol, 8)` optional rate outputs: praut, pracw, -prevp, pcond, psedl (sum over sed substeps), psedr,
  dth_ce, dqv_ce, with the current semantics (last process substep; zero where nothing ran). **Process-rate
  diagnostics are not lost:** the point kernel has the rates in registers and writes them when dg_on. Ice dg refused.
- `opts`: `mask_mode` (0 = per point (default of the new path), 1 = all points of preconditioned columns, i.e. the
  mask off but the column semantics kept), `count_active` (return active-point counts).
- `ws`: workspace (caller-owned, allocated once): q, tend accumulators (nz, ncol, 6), qmod (nz, ncol, 6), flux arrays
  (nz, ncol, 4), point flags, column flags, active list, per-column precip accumulators. ~16 doubles per point
  (~130 B) instead of ~400 KB per column of procs.
- `ierr`: integer error bits (OR over points; e.g. qws==0, error 90 of set_passive_column); the host reports them.

**Layout:** (nz, ncol) with k fastest; one thread per (k, c) with consecutive threads on consecutive k (coalesced).

**MONC wrapper** (cs, gpu_casim_timestep): new option `casim_point_kernels` (logical, default `.false.` = the current
column kernel, unchanged). When on: a pack kernel (MONC fields -> q_in/dq in CASIM levels, with the same level map,
koff for casim_fix_passive_levels, FIELD_PRECISION -> wp), the step call, an unpack kernel (tendencies added to sth/sq,
the below-kls doubling, surface_precip/cloudsed/rainsed, casim_monc_dgs) as casim_column_kernel does now (cs:804-932).
Option `casim_point_mask_mode` (0/1) for the check. In twins (twin_components=casim) the GPU side is the new path, the
reference is microphysics_common, as now.

## 4. Kernels and launch sequence (per CASIM call)

- **K0 prep, all points:** qmod = qin + dt*dq; tidy_qin; query_distributions limit_psd on qmod (cloud, rain); q = qmod;
  tend = 0; qws, TdegK from the input theta (qws(nz)=1e-8). Error 90 if qws==0.
- Per substep n:
  - **K1 flags, all points:** `pre_loc(k) = (ql>thresh_tidy or qr>thresh_tidy or qws<qv) and not (qws<=1e-6 or
    qv<=3e-6)` for k<=nz-1; **column flag = any_k pre_loc(k)**. This equals `any(precondition)` of the
    preconditioner: a true chain starts at a k with pre_loc true and not forced false, and any such k makes
    precondition(k) true. One thread per column ORs nz flags (cheap). Point flag (mask_mode 0):
    `act(k) = colflag and (ql/=0 or qr/=0 or nl/=0 or nr/=0 or (qs/=0 and qv/qs > 1-ss_small))` with qs =
    qsaturation(th*exner, p/100) from the current state, **the same expression as condevp** (condensation.F90). Points
    of columns with colflag false and points with act false are skipped. Active list: atomic append (order does not
    matter: points are independent in K2).
  - **K2 point kernel (active list), registers only:** query_distributions (n>1) -> raut, racw, racr, revp ->
    ensure_positive pos5/pos6 -> warm sum (order of section 5) -> update_q fixneg -> condevp (+activation) -> sum ->
    update_q fixneg -> query_distributions -> write q, tend, dg rates. Routines are the CASIM ones turned into
    per-point (scalar) `!$acc routine seq` functions, with the code of each rate kept verbatim (same expressions, same
    kinds), only the k loop and procs indexing removed.
  - **K3a sed flux, points of flagged columns:** per (k<nz): query_distributions on q(k) for nsed>1 (same as now),
    flux_n1, flux_n2 for cloud and rain into ws flux arrays (flux(nz)=0).
  - **K3b sed apply, points of flagged columns:** tendency from flux(k), flux(k+1) and q(k+1)>thresh_small (fluxin),
    cloud then rain into tend in the current order, update_q fixneg; level 1 adds flux(1)*c_x to the column precip
    accumulators (one writer per column); dg psedl/psedr sums. K3a/K3b repeat for each nsed.
  - n>1: query_distributions on q (limit_psd) at the start of K2 of the next substep (and in K3a for every level, so
    sedimentation of inactive levels sees the same limited numbers as now).
- **K4 finish, all points:** precip * inv_allsubs (default REAL, as now) at k=1; qtidy (tidy2, negonly) on q, its
  sum and update_q; `tend = ((tend + qmod) - qin) - dq*dt`, `tend = tend/dt`; dg cond/evap slots.
For nsubsteps = nsubseds = 1 (both cases): K0, K1, K2, K3a, K3b, K4 plus pack/unpack: 8 launches per call.

**Why a skipped point is a no-op (mask exactness).** Given the column flag (kept exactly), a point with ql=qr=nl=nr=0
(after tidy_qin; tidy_qin zeroes nl when ql<=0, nr when qr<=0) and not (qs/=0 and qv/qs>1-ss_small) gets: raut, racw,
racr, revp: zero (their gates need ql>ql_small or qr>qr_small/qr_tidy); ensure_positive: skipped (q>0 test); sums:
+0 contributions, so tend stays 0 and q = qmod + 0 = qmod bitwise (tend is never -0: it starts at +0 and x+(-0) = x,
(+0)+(-0) = +0); theta tend `(0+0)*Lv/cp*rexner = +0`; fixneg on zero numbers rewrites zeros with zeros; condevp:
gate false with the same qs (theta unchanged); query_distributions: q=0, nothing. So K2 would leave it unchanged. K0
and K4 run on every point and sedimentation on every level of a flagged column, as now, so trace amounts tidied by
tidy_qin/tidy2 and rain falling into a clear level are treated as now. The mask is rebuilt every process substep
(after sedimentation, which can feed a level from k+1). The preconditioner is nearly always true for columns with
any cloud (pre(k) propagates down from the highest cloudy or supersaturated level), so the column flag alone saves
little; the point flag carries the saving: measured per case (section 7).

Vertical terms: in K3 a thread at k reads q(k+1) and flux(k+1) (written in K3a, a separate launch: no race); level nz
has flux 0 and is processed by K2 like any other level (rates at nz are computed now as well; qws(nz)=1e-8 kept);
level 1 is the surface level of the column (rdz_on_rho(1) from dz(1+koff), as set_passive_column: with
casim_fix_passive_levels off it is Inf exactly as upstream).

## 5. Sum order (kept) and reorderings (listed)

Kept, written from sum_procs and the call sequence, per point:
- Warm: for iq in (qv, ql, qr, nl, nr): `tt = (((0 + praut*dt) + pracw*dt) + pracr*dt) + prevp*dt` with absent
  processes for that species contributing +0, i.e. skipped: e.g. `tt_ql = (-dm_aut)*dt + (-dm_acw)*dt` evaluated as
  `(0 + a*dt) + b*dt`; theta `(((tt_ql+tt_qr)*Lv)/cp)*rexner`; `tend = tend + tt`; `q = qmod + tend`, fixneg.
- Cond: `tt = cond*dt` (qv, ql, nl), theta as above with tt_qr = 0; `tend = tend + tt`; update_q fixneg.
- Sed: cloud `tt = c_x*dn1*sed_length` (ql), `dn2*sed_length` (nl); `tend = tend + tt`; rain likewise; one update_q.
- tidy2: `tend = tend + tidy2*dt` (no thermal), update_q (no fixneg).
- Final: `((tend + qmod) - qin) - dq*dt`, then `/dt`. `rate*dst` products never re-associated or hoisted
  (no `dt*(a+b)`), no Lv/cp folding.
Reorderings, each exact:
1. Skipping `+ 0*dst` terms for processes that do not touch a species: exact (x + (+0) = x for x /= -0; tend is
   never -0, see above).
2. Cloud-fraction factors (all 1.0 in the GPU pack): `x*1.0` and `x/1.0` are exact; kept literally anyway where cheap.
3. Point order (active list, atomics): no cross-point arithmetic in K2; per-column sums (precip) have one writer
   in the same nsed order as now.
4. procs/tend_temp arrays replaced by registers: same operations in the same order.
Not exact (expected): none on host cpunofma. FMA builds and the GPU (nofma, math_uniform) differ from the CPU path as
the column kernel does now (contraction, libm pow/exp); phase C checks those. Compile flags: the exact builds use
casim-cpunofma (-Mnofma -Kieee) and casim-acc2 (nofma, math_uniform); default-REAL vs real(wp) kinds kept as declared
(inv_allsubs, precip).

## 6. Error flags

ierr bits: 90 (qws==0, K0), activation/condevp flag sites that exist in the column path (mphys_flag_error calls in
the routines used), init refusals (section 3). The wrapper calls the existing mphys_report_flagged path.

## 7. Checks (B3) and ptxinfo (B4)

Builds: s23-cascpu (casim-cpunofma flags, CASIM on), s23-casacc (casim-acc2 flags), s23-mc (-acc=multicore: race
check, the new kernels run threaded on the host), ptxinfo builds with nofma (casim-acc2) and FMA production flags.
- **Twins, new vs microphysics_common, every step, host cpunofma** (twin_components=casim, gpu_components=casim,
  casim_point_kernels=.true.): bomex_casim 64x64 300 steps; RCE_casim_noice from sp_rn1 dump_28800 (32x32, has rain,
  qr max 2.8e-3), 300 steps; each with mask_mode 0 **and** 1. Expected: 0 non-exact steps (state and the tendencies
  sth, sq*). Reported per step: worst relative difference and the **count of points over tolerance** (TWIN line, model_core/src/components/twin.F90, gets
  `nover` = points with |a-b| > 1e-12*max|ref| per field; small change to the twin compare).
- **Substeps:** bomex_casim twin with `max_step_length=0.3` (3 process substeps at dt 0.8) and with
  `max_sed_length=0.2` (4 sed substeps), and one with both; RCE from the dump the same. mbl_sc_casim (z_size=100 if
  cheap) one twin.
- **Process shown active per case:** count of points with non-zero praut, pracw, prevp, pcond, psedr over the run
  (dg on); bomex_casim may have no rain in its first 300 steps (240 s): if praut/psedr counts are 0, the bomex twins
  start from a spun-up bomex dump (made on CPU if none exists).
- **Sabotage, one per new part, each must FAIL the twin (and PASS when the option is off):** (a) point rate: praut
  rate *(1+1e-6) in K2 only; (b) active mask: drop the supersaturation term from act(k) (skips condensation-only
  points); (c) sedimentation flux: rain flux_n1 *(1+1e-6) in K3a. Built as -D switches (S23_SAB=a/b/c) on separate
  builds; each run where the sabotaged process is shown active.
- **Restart bitwise, option on:** 200 steps vs 100+100 on CPU (bomex_casim 32x32 4 ranks), cmpdump all variables;
  GPU restart from a CPU checkpoint in phase C.
- **Active-point fraction** per case and step (counts from K1): bomex_casim, RCE noice dump, mbl_sc_casim.
- Regression set (run_regress_casim) with the option off: unchanged (default path untouched).
- **ptxinfo** (-gpu=ptxinfo, no GPU needed) per new kernel, nofma and FMA flags: registers, spills, stack. Point
  kernel >128 registers or any spill: rework (split condevp/activation into its own pass over condensing points,
  or reduce live state) before GPU time.

## 8. Decisions (orchestrator, 9 Dec ~16:35Z)

1. Rain in bomex_casim: measured first (CPU 64x64 spin-up, dumps every 300 steps, job 13507990, runs/casim23/s23/
   sp_bx64); twins and sabotage start from the first dump with praut, pracw and psedr active (ensemble diagnostics
   bc2_cpu_s0 show praut and psedr non-zero from ~600 s, established by ~1800 s). RCE noice: sp_rn1 dump_28800.
2. TWIN `nover` added at the END of each field line (twin.F90; tolerance option twin_nover_tol, default 1e-12 of
   max|ref|); run_tcase/run_par/twin_cpu greps and the `$10` (rel) sort still parse.
3. Phase B supports only option 22000 with aerosol_option=0 and iopt_act=0. Anything else with casim_point_kernels on
   is an init error (no fallback). Default (option off) = current path unchanged.

## 9. Changes after review B1 (REVIEW_B1.md, all adopted; these override sections 2-7 where they differ)

1. **No column flag.** precondition is allocated .true. (mm:330-331) and the preconditioner never writes level nz,
   so `any(precondition)` is always true and the exit at mm:2797 never fires (as monc_casim/LOG.md recorded). Every
   column runs every substep in the reference. The new path has the point flag only; `mask_mode=1` = all points
   active; sedimentation runs on all columns, per point. Section 2.3a's "a column ... does nothing more" is wrong.
2. **No read of q(k+1) in the sedimentation apply.** The kernel that computes the fluxes (K2 at nsed=1, K3a at
   nsed>1) also stores the flux-out flag per point and species (`q1(k) > thresh_small`, cloud and rain) in ws, and
   for level nz the flag of q(nz) (fluxin of nz-1). K3b reads flux(k), flux(k+1), fluxout(k), fluxout(k+1) only and
   keeps the three-way branch (fluxout / fluxin only / neither), so `0*Inf` at level 1 with casim_fix_passive_levels
   off stays as in the reference.
3. **One distribution query per reference query, values handed on.** K0 stores the rain and cloud n0, lam, mu of
   its query on qmod in ws; K2 at substep 1 uses them (revp's ventilation, etc.). At substep n>1 K2 queries at its
   start (= the reference's query at the end of substep n-1, mm:3043, same q). K2 ends with the reference's query
   after condevp (mm:2971) and computes from it the nsed=1 fluxes and flux-out flags of its point. K3a exists only
   for nsed>1 (query on q, as mm:2990). Nothing is re-queried where the reference does not.
   Points not in K2 (act false: q=n=0) must still get flux 0 and flag false: K1 (all points, every substep) writes
   them. ws is fully written each call (item 14 check).
4. **Time steps:** rates, ensure_positive, the warm and cond sums, condevp, **qtidy(tidy2) and its sum** use
   step_length; sedimentation sums sed_length; only qmod and the final formula use dt. Section 5 corrected to this.
5. **tidy2 writes theta and vapour:** procs(th) = -Lv*dmass/cp/exner (cloud), then procs(th) - Lv*dmass/cp/exner
   (rain), procs(qv) = dmass then + dmass, as qtidy does, with `nl_reset = ql_reset .and. l_qsig(nl)` overriding;
   sum without thermal adds procs(th)*step_length. The three latent forms are kept each as written:
   `Lv/cp*q/exner` (tidy_qin), `-Lv*dmass/cp/exner` (qtidy), `(((a+b)*Lv)/cp)*rexner` (thermal sum).
6. **Kinds:** sedr_1M_2M's `real :: a_x, b_x, f_x, g_x, c_x, d_x` are default REAL (single in these builds): the
   sedimentation copies go through `real(x)` exactly there; Grho uses params%g_x (wp); ventilation's a_x, b_x, f_x
   are wp. Added to the kinds list with inv_allsubs and the precip declarations. The cfg struct holds the wp values;
   the kernels convert where the code does.
7. **Leading zero kept:** `tt = 0; tt = tt + p1*dst; ...` literally (raut/racw can write -0.0).
8. **Surface precipitation nested:** precip_w zeroed per process substep, summed over nsed, added to precip_col per
   substep; after the loop `*inv_allsubs` (default REAL) and `precip_r_col = precip_l_col + precip_r_col`. ws holds
   both levels per column; written by the k=1 thread only.
9. **dg slots 7-8 (dth_ce, dqv_ce):** match the column kernel: read from the i_cond rate left at the end, i.e. zero
   when nsubseds>1 or nsubsteps>1 (zero_procs at mm:2989/3041), else the condevp rate. Slots 1-4: last process
   substep; 5-6: sum over nsed in the last process substep. Compared in the pair run (check 13).
10. **Mask margin:** `act = ql/=0 .or. qr/=0 .or. nl/=0 .or. nr/=0 .or. (qs/=0 .and. qv/qs > 1 - 2*ss_small)`; any
    superset of the gate is exact (K2 applies the real gate), so K1 and K2 need not compute qs bit-identically.
11. **Refusals (init error) added:** casim_parent other than MONC (KiD casim_smax branch, UM branches), 
    l_cfrac_casim_diag_scheme, l_passive, l_rp2_casim, l_sed_rain_1m / l_sed_icecloud_as_1m unless carried,
    cloud fraction /= 1 ("cf = 1 assumed" in the interface: an LFRic/UM wrapper would need a cf argument).
    Error bits carried: 90, 101, 102 (query_distributions), 104 (get_slope_generic), 106 (ensure_positive), 108.
Checks added (section 7):
12. **Branch counters** (debug build -DCASIM_GPU_COUNT, counts per run reduced and printed by the wrapper): tidy_qin
    resets, limit_psd Dmin/Dmax hits (cloud, rain; on qmod and on q), pos5/pos6 rescales, fixneg hits, condevp full
    evaporation and "not worth it", revp full evaporation, racr, sedimentation flux-in-only levels, tidy2 resets,
    act false->true between substeps. A zero count is reported as "not exercised", not as passed.
13. **Pair runs with diagnostics** (new path vs column kernel on the host, casim_profile_dgs on, diagnostics files
    and surface precipitation compared, non-zero asserted), one without and one with substeps.
14. **Stale workspace:** option `casim_point_ws_nan` fills ws with NaN before each step call; one twin with it and
    casim_gpu_chunk smaller than the column count (several step calls per step).
15. **Substep twins** log the actual nsubsteps/nsubseds per step (MONC changes dtm); combinations 3x1, 1x4, 3x4.
16. **Read list** (arrays read at an index other than the thread's own point): K3b reads flux and fluxout at k+1;
    nothing else. Mask modes 0 and 1 compared with each other bitwise (dumps). Sabotage (b) run where new cloud
    forms at points with ql=nl=0 (counted).
GPU notes adopted for B4/C: K2 is written as stages (rates+sum | condevp | query+fluxes) with q and tend in ws
between them, fused or split by a compile switch, so ptxinfo can decide; cfg is scalars and fixed-size arrays only;
the active list has a deterministic dense variant (`if (act)` over all points, the default in phase B) beside
compaction.

Start dumps: bomex_casim 64x64 spin-up sp_bx64 (CPU, 16 ranks): rain processes active from ~960 s; **dump_3600
(1440 s)**: ql>1e-9 at 3.4% of points, pracw 2.7%, qr>1e-9 5.5%, qr max 3.9e-5; rain not yet at the lowest 4 levels
(surface precipitation 0); the run continues to 2400 s, a later dump may have surface rain. RCE noice: sp_rn1
dump_28800 (qr max 2.8e-3).
Follow-up (advisor on section 9, adopted):
- (i) With nsubsteps>1 the reference also queries q at the end of the last substep (mm:3041-3050), before tidy2:
  K4 runs that query (cloud, rain; limit_psd may rewrite nl/nr in q) before tidy2 when nsubsteps>1, whatever
  l_tidy_negonly is.
- (ii) In K2/K3a, flux(nz) = 0 and fluxout(nz) = q(nz) > thresh_small (the fluxin test of level nz-1).
- (iii) Surface precipitation must be non-zero in at least one twin and one pair run (RCE sp_rn1 dump or a later
  bomex dump), so the level-1 flux and the precip accumulators are exercised; asserted, not assumed.
Implementation note: tidy_qin is called without l_negonly in microphysics_column, so it uses qin_thresh =
thresh_tidy; qtidy uses thresh = 0 if l_tidy_negonly else thresh_tidy (recompute_*_constants, mphys_tidy.F90). The
point code takes these from thresh_tidy and l_tidy_negonly directly (no current_* state). The "cfg" is the existing
CASIM module variables (switches, thresholds, cloud_params/rain_params, process_name %on flags), set once at CASIM
init and already on the device; the new kernels read them and write none (list in the module header).

## 10. Implementation notes (worker B, 9 Dec, after the B3 host checks)

- Code: casim_src/casim_warm_pt.F90 (module casim_warm_pt), MONC wrapper casim.F90 (casim_point_setup,
  casim_point_chunk; options casim_point_kernels, casim_point_mask_mode, casim_point_ws_nan, casim_point_count).
  Workspace is module-owned (allocated on first use, sized nz x chunk), not caller-owned as section 3 said; no effect
  on results. The step takes ncd, the declared column extent of the caller's arrays (a partial last chunk was
  mis-addressed before ac853e0; found by the NaN + small-chunk twin). w is not passed (iopt_act=0 never uses it).
- Refusals as section 9.11 except: l_prf_cfrac is .true. by default but MONC packs cffields=1, so every cloud-fraction
  factor is exact (x*1, x/1, min(1,1)); casim_parent is never set by MONC (parent_unset), so the refusal is UM or KiD.
- K2 is split by default (K2e: queries at n>1, rain evaporation rate -> ws_pe; K2a: other rates, ensure_positive,
  gpl_18 sum, update_q; K2b: condevp, gpl_22 sum, update_q; K2c: queries, sedimentation fluxes and flags), with q and
  the tendency accumulators in ws between stages; -DCASIM_GPU_FUSED builds the fused kernel for timing. Registers
  (nofma/FMA): K2e 104/100, K2a 130/128, K2b 120, K2c 104/100, K4a 106/104; fused K2 218/202; 0 spills. K4 is K4a (query of the last substep when nsubsteps>1,
  qtidy, its sum and update_q) and K4b (final tendency, surface rates, dg 7-8).
- Multicore (-acc=multicore) is NOT exact for the point path, not even with ACC_NUM_CORES=1 (so not a race); the column
  path in the same build is exact. Evidence (CASIM_GPU_DEBUG prints, s23-mcdbg): in K4, the step routine's local scalar
  step_length, passed to pt_qtidy, arrived as 0 inside the kernel; firstprivate(dt, step_length, ...) on every
  kernel did not change that; a private copy (stl=step_length inside the loop) did, but other values then came out
  as Inf. Variables involved: casim_warm_pt_step's local scalars (dt dummy, step_length, sed_length, inv_allsubs,
  nsubsteps) and the module allocatables ws_* with `!$acc declare create` (allocated in ws_alloc). Open for advisor
  review 2 (a data-clause or declare problem here would also matter on the GPU); the phase C GPU twin is decisive.
- Deviations from section 3 (interface), to carry into phase D and to any second host: (i) the workspace is
  module-owned, one instance (a host that calls the step from several threads at once cannot use it as is);
  (ii) errors go through mphys_flag_error (a module the parent supplies), not an ierr argument; (iii) no `nice`
  argument and NQW fixed at 6, so the interface changes when ice is added; (iv) no cloud-fraction and no w arguments
  (MONC packs cf=1; iopt_act=0 never uses w).
- Multicore cause (review B2, reproducer REVIEW_B2_repro.F90): nvfortran 25.7 -acc=multicore passes a scalar local to
  the routine holding the parallel loop (step_length, sed_length) by reference into a called procedure as 0.
  ac121d1: every intent(in) scalar dummy of the pt_* routines is `value`. The level-1 precipitation accumulators
  are passed as private copies and written back by the k = 1 thread only (review B2 note 1).
