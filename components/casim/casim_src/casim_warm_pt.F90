!> CASIM on the GPU, point kernels: warm CASIM (option 22000, aerosol_option=0, iopt_act=0) and ice (option 22222).
!!
!! One thread per (k, column), rates in registers, no procs array; level-parallel sedimentation. The same result as
!! microphysics_column (micro_main.F90) bit for bit on the host (cpunofma): every rate is the CASIM expression copied
!! with its kinds, the sums keep sum_procs' order, the queries happen where the reference queries. See
!! GPU_PORT.md (CASIM point kernels).
!!
!! Host-neutral: plain arrays in (CASIM levels, columns, CASIM species slots i_qv..i_nr), tendencies (per second)
!! and surface rates out, errors through mphys_flag_error (sites 90, 91, 101, 102, 104, 106) as the column path.
!! Configuration read (never written by the kernels): mphys_switches (i_* indices, l_2mc, l_2mr, l_kk00,
!! l_preventsmall, l_inhom_revp, l_abelshipway, l_sed_icecloud_as_1m, l_sed_rain_1m, l_limit_psd, l_adjust_D0,
!! l_pos5, l_pos6, l_tidy_conserve_E/q, l_tidy_negonly, l_sed, max_step_length, max_sed_length, i_qstart, i_nstart,
!! i_m3start), thresholds (ql_small, qr_small, nl_small, nr_small, ql_tidy, qr_tidy, ss_small, thresh_tidy,
!! thresh_small), mphys_constants (Lv, cp, Rv, ka, Dv, rho0, visair, rhow, fixed_cloud_number), mphys_parameters
!! (cloud_params, rain_params, c_r, d_r, vent_1, vent_2), special (pi), process_routines (i_praut, i_pracw, i_prevp
!! %on), and this module's own process switches (pt_sw, set by casim_warm_pt_init from pswitch).
module casim_warm_pt
  use variable_precision, only: wp
  use variable_precision, only: iwp
  use mphys_die, only: mphys_flag_error, bad_values, incorrect_opt
  use mphys_parameters, only: hydro_params, cloud_params, rain_params, c_r, d_r, vent_1, vent_2, ice_params, &
       snow_params, graupel_params, DImax, tau_saut, DI2S, T_hom_freeze, DR_melt, DSbrk, tau_sbrk, ZERO_REAL_WP, &
       dN_hallet_mossop, M0_hallet_mossop
  use mphys_constants, only: Lv, cp, Rv, ka, Dv, rho0, visair, rhow, fixed_cloud_number, Ls, Lf, Cwater, Cice, &
       fixed_ice_number, g, Rd
  use special, only: pi, GammaFunc
  use mphys_switches, only: i_qv, i_th, i_ql, i_qr, i_nl, i_nr, i_qstart, i_nstart, i_m3start, ntotalq, &
       l_2mc, l_2mr, l_kk00, l_preventsmall, l_inhom_revp, l_abelshipway, l_sed_icecloud_as_1m, l_sed_rain_1m, &
       l_limit_psd, l_adjust_D0, l_pos5, l_pos6, l_tidy_conserve_E, l_tidy_conserve_q, l_tidy_negonly, l_sed, &
       max_step_length, max_sed_length, pswitch, i_qi, i_qs, i_qg, i_ni, i_ns, i_ng, l_2mi, l_2ms, l_2mg, l_warm, &
       iopt_act, iopt_inuc, l_nudge_to_cooper, mpof, l_g, l_sg, l_raci_g, l_srg, l_sed_snow_1m, l_sed_graupel_1m, &
       l_idep, l_isub, l_pos1, l_pos2, l_pos3, l_pos4, l_prf_cfrac, l_harrington, l_onlycollect, &
       l_reisner_graupel_embryo, l_no_pgacs_in_sumprocs, l_kfsm, l_gamma_online
  use thresholds, only: ql_small, qr_small, nl_small, nr_small, ql_tidy, qr_tidy, ss_small, thresh_tidy, thresh_small, &
       ni_tidy, thresh_sig
  use process_routines, only: i_praut, i_pracw, i_prevp, i_pracr, i_cond, i_inuc, i_idep, i_iacw, i_saut, i_sdep, &
       i_sacw, i_gdep, i_saci, i_raci, i_sacr, i_gacr, i_gacw, i_gaci, i_gacs, i_sagg, i_sbrk, i_gshd, i_ihal, i_smlt, &
       i_gmlt, i_homr, i_homc, i_ssub, i_gsub, i_isub, i_imlt, i_iics, i_idps
  use sweepout_rate, only: sweepout, binary_collection
  use gauss_casim_micro, only: gaussfunclookup
  use lookup, only: get_slope_generic
  use qsat_funs, only: qsaturation, qisaturation, dqwsatdt
  implicit none
  private

  integer, parameter :: NQW=6          ! warm CASIM species slots (qv th ql qr nl nr)
  integer, parameter :: NQMAX=12       ! per-thread q arrays: nq = NQW + nice (option 22222: 6 ice slots)
  integer :: pt_nq=0                   ! run-time nq (= ntotalq), set at init; the step runs the compiled copy with CASIM_PT_NQ = pt_nq
  !$acc declare create(pt_nq)
  integer, parameter :: P_AUT=1, P_ACW=2, P_ACR=3, P_EVP=4   ! gpl_18 order
! Written mask: per-point written mask ws_pm for the ice rate slots; -DCASIM_GPU_NO_PRMASK = every slot zeroed instead.
#ifndef CASIM_GPU_NO_PRMASK
#define CASIM_PT_PRM
#endif
#if (defined(CASIM_GPU_FAULT_PRM_CLR) || defined(CASIM_GPU_FAULT_PRM_SET)) && !defined(CASIM_PT_PRM)
#error "CASIM_GPU_FAULT_PRM_CLR / CASIM_GPU_FAULT_PRM_SET need the mask: no -DCASIM_GPU_NO_PRMASK"
#endif
#ifdef CASIM_PT_PRM
  integer, parameter, public :: CASIM_PT_NCNT=63   ! 57-60 mask activity at KI3 entry, 61-62 deliberate faults, 63 fused K4 points
#else
  integer, parameter, public :: CASIM_PT_NCNT=57   ! 57 fused K4 points
#endif
  ! ice: slots of (q slot, process id) pairs written by the point routines, process lists (gpl_*) of
  ! ensure_saturated / ensure_positive / sum_procs: 1 gpl_1, 2 gpl_2, 3 gpl_3, 4 gpl_5, 5 gpl_6, 6 gpl_8, 7 gpl_9,
  ! 8 gpl_11, 9 gpl_12, 10 gpl_18, 11 gpl_19, 12 gpl_21
  integer, parameter :: NPID=80, NPL=12, NPLM=22
  logical :: pt_ice=.false.
  integer :: pt_nslot=0, pt_nd=6
  integer, public :: pt_ndg=8   ! dg slots: 8 warm, 28 ice (col_dg 9-28 = gdg_ice)
  integer :: pslot(NQMAX, 0:NPID)=0, pl_id(NPLM, NPL)=0, pl_n(NPL)=0
  logical :: pl_on(NPLM, NPL)=.false.
  logical :: sw_pinuc=.false., sw_psaut=.false., sw_piacw=.false., sw_psacw=.false., sw_psaci=.false., &
       sw_praci=.false., sw_psacr=.false., sw_pgacw=.false., sw_pgacr=.false., sw_pgaci=.false., sw_pgacs=.false., &
       sw_psagg=.false., sw_psbrk=.false., sw_pihal=.false., sw_phomr=.false., sw_phomc=.false., sw_pidep=.false., &
       sw_psdep=.false., sw_pgdep=.false., sw_psmlt=.false., sw_pgmlt=.false., sw_pimlt=.false., sw_psedi=.false., &
       sw_pseds=.false., sw_psedg=.false.
  !$acc declare create(pt_ice, pt_nslot, pt_nd, pslot, pl_id, pl_n, pl_on)
  !$acc declare create(sw_pinuc, sw_psaut, sw_piacw, sw_psacw, sw_psaci, sw_praci, sw_psacr, sw_pgacw, sw_pgacr)
  !$acc declare create(sw_pgaci, sw_pgacs, sw_psagg, sw_psbrk, sw_pihal, sw_phomr, sw_phomc, sw_pidep, sw_psdep)
  !$acc declare create(sw_pgdep, sw_psmlt, sw_pgmlt, sw_pimlt, sw_psedi, sw_pseds, sw_psedg)

  ! process switches (pswitch at init), on the device
  logical :: sw_praut=.false., sw_pracw=.false., sw_pracr=.false., sw_prevp=.false., sw_pcond=.false., &
       sw_psedl=.false., sw_psedr=.false., sw_tidy2=.false.
  !$acc declare create(sw_praut, sw_pracw, sw_pracr, sw_prevp, sw_pcond, sw_psedl, sw_psedr, sw_tidy2)

  ! workspace (module-owned, sized on first use; fully written every call)
  integer :: ws_nz=0, ws_nc=0
  real(wp), allocatable :: ws_q(:,:,:), ws_qm(:,:,:), ws_t(:,:,:), ws_d(:,:,:), ws_f(:,:,:), ws_pe(:,:,:)
  logical, allocatable :: ws_fo(:,:,:), ws_act(:,:)
  real(wp), allocatable :: ws_pw(:,:), ws_pc(:,:)
  real(wp), allocatable :: ws_pr(:,:,:)   ! ice: rates (nz, nc, 0:pt_nslot); slot 0 = sink of pairs without a slot
#ifdef CASIM_PT_PRM
  integer(8), allocatable :: ws_pm(:,:,:)  ! ice: slot s written in this substep = bit mod(s,64) of word s/64+1 (nz, nc, 2)
  !$acc declare create(ws_pm)
#endif
  logical, allocatable :: ws_sig(:,:)      ! ice: l_sigevap of the substep
  ! CASIM_GPU_COMPACT (ice): list of the active points of a substep, ascending (c,k), built after K1
  integer, parameter :: LBLK=256           ! columns per block of the offset scan
  integer, allocatable :: ws_list(:), ws_lcnt(:), ws_loff(:), ws_lblk(:)
  integer :: ws_ltot=0                     ! list length (device, set by the serial scan; checked against K1's count)
  !$acc declare create(ws_list, ws_lcnt, ws_loff, ws_lblk, ws_ltot)
  !$acc declare create(ws_q, ws_qm, ws_t, ws_d, ws_f, ws_fo, ws_act, ws_pw, ws_pc, ws_pe, ws_pr, ws_sig)

  integer :: pt_cnt(CASIM_PT_NCNT)=0   ! branch counters (-DCASIM_GPU_COUNT builds)
  !$acc declare create(pt_cnt)

  public casim_warm_pt_init, casim_warm_pt_step, pt_cnt, casim_warm_pt_counts

#ifdef CASIM_GPU_COUNT
#define CNT(i) call pt_cnt_add(i)
#else
#define CNT(i)
#endif
! PRWS(iq, id, x): rate x into the slot of (iq, id). store and set the slot's bit (pt_prw); ref: the plain store.
#ifdef CASIM_PT_PRM
#define PRWS(iq,id,x) call pt_prw(k, c, pslot(iq, id), real(x, wp))
#else
#define PRWS(iq,id,x) ws_pr(k, c, pslot(iq, id))=x
#endif
! CASIM_GPU_KI3RT (opt-in -DCASIM_GPU_KI3RT; default = compile-time bound NQMAX; -DCASIM_GPU_NO_KI3RT = default): with
! it, KI3's slot loops (ensure_positive, sums, update_q) use the run-time bound pt_nq (12 in the ice copy). Timings:
! the constant bound unrolls (KI3 170 regs vs 80) and was +24% on full columns; over the compacted list (CASIM_GPU_COMPACT)
! the run-time bound is ~28% SLOWER (1.31 vs 1.02 ms). Same statements and order; only the bound expression differs (=12).
#if defined(CASIM_GPU_KI3RT) && !defined(CASIM_GPU_NO_KI3RT)
#define CASIM_PT_KI3_NQ pt_nq
#else
#define CASIM_PT_KI3_NQ NQMAX
#endif

contains

  !> Once, after CASIM's initialisation. ierr /= 0: the configuration is not covered (message in msg).
  !! nq out: q slots per point (NQW + nice), the third extent of the step's q_in, dq and tend.
  subroutine casim_warm_pt_init(nq, ierr, msg)
    integer, intent(out) :: nq, ierr
    character(len=*), intent(out) :: msg
    integer :: iqs(NQMAX), iq, nqd
    logical :: ok
    ierr=0; msg=''; nq=ntotalq
    if (ntotalq < NQW .or. ntotalq > NQMAX) then
      ierr=1; msg='casim_point_kernels: q slots outside 6..12'; return
    end if
    if (ntotalq /= NQW .and. ntotalq /= NQMAX) then
      ierr=1; msg='casim_point_kernels: 6 (warm) or 12 (option 22222) q slots only'; return
    end if
    pt_ice = ntotalq == NQMAX
    if (pt_ice) then
      call ice_init(ierr, msg)
      if (ierr /= 0) return
    end if
    pt_nd=merge(15, 6, pt_ice)
    pt_ndg=merge(28, 8, pt_ice)
    !$acc update device(pt_ice, pt_nd)
    ! q slots: CASIM's own indices (22222: qv th ql qr qi qs qg nl nr ni ns ng); they must be a permutation
    ! of 1..ntotalq, i.e. distinct and in range
    iqs=0
    iqs(1:6)=[i_qv, i_th, i_ql, i_qr, i_nl, i_nr]
    if (pt_ice) iqs(7:12)=[i_qi, i_qs, i_qg, i_ni, i_ns, i_ng]
    ok=i_qstart == 1 .and. i_m3start-1 == ntotalq
    do iq=1, ntotalq
      ok=ok .and. iqs(iq) >= 1 .and. iqs(iq) <= ntotalq .and. count(iqs(1:ntotalq) == iqs(iq)) == 1
    end do
    if (.not. ok) then
      ierr=1; write(msg,'(A,12(1X,I0))') 'casim_point_kernels: q slots must be a permutation of 1..ntotalq:', &
           iqs(1:ntotalq); return
    end if
    pt_nq=ntotalq
    !$acc update device(pt_nq)
    ! CASIM_GPU_KI3RT: KI3's slot loops are bounded by the DEVICE copy of pt_nq (the dispatcher checks the host copy only):
    ! read it back once and refuse a mismatch
    nqd=-1
    !$acc serial copyout(nqd)
    nqd=pt_nq
    !$acc end serial
    if (nqd /= ntotalq) then
      ierr=6; write(msg,'(A,I0,A,I0)') 'casim_point_kernels: device pt_nq ', nqd, ' /= ', ntotalq; return
    end if
    ! CASIM_PT_NQ: the compiled copy the step will run (one line per rank, at init)
    print '(A,A,A,I0,A)', 'CASIMPT_NQ casim_point_kernels runs casim_warm_pt_step_', merge('i', 'w', pt_ice), ' (', ntotalq, &
         ' q slots)'
    if (.not. (l_2mc .and. l_2mr .and. cloud_params%l_2m .and. rain_params%l_2m)) then
      ierr=2; msg='casim_point_kernels: needs double-moment cloud and rain'; return
    end if
    if (cloud_params%l_3m .or. rain_params%l_3m) then
      ierr=3; msg='casim_point_kernels: 3-moment not supported'; return
    end if
    if (cloud_params%p1 /= cloud_params%p1 .or. rain_params%p1 /= rain_params%p1) then
      ierr=4; msg='casim_point_kernels: bad params'; return
    end if
    sw_praut=pswitch%l_praut; sw_pracw=pswitch%l_pracw; sw_pracr=pswitch%l_pracr; sw_prevp=pswitch%l_prevp
    sw_pcond=pswitch%l_pcond; sw_psedl=pswitch%l_psedl; sw_psedr=pswitch%l_psedr; sw_tidy2=pswitch%l_tidy2
    if (pt_ice .and. .not. sw_prevp) then
      ierr=5; msg='casim_point_kernels: ice needs prevp (l_sigevap)'; return
    end if
    !$acc update device(sw_praut, sw_pracw, sw_pracr, sw_prevp, sw_pcond, sw_psedl, sw_psedr, sw_tidy2)
    pt_cnt=0
    !$acc update device(pt_cnt)
  end subroutine casim_warm_pt_init

  !> Ice configuration check (supported ice options), process switches, slot table and process lists
  subroutine ice_init(ierr, msg)
    integer, intent(out) :: ierr
    character(len=*), intent(out) :: msg
    ierr=0; msg=''
    if (l_warm .or. .not. (l_2mi .and. l_2ms .and. l_2mg .and. ice_params%l_2m .and. snow_params%l_2m .and. &
         graupel_params%l_2m) .or. ice_params%l_3m .or. snow_params%l_3m .or. graupel_params%l_3m) then
      ierr=11; msg='casim_point_kernels: ice needs double-moment ice, snow and graupel'; return
    end if
    ! l_prf_cfrac (on in the cases) is accepted: MONC packs every cloud fraction as 1.0_wp, and with cf = 1 the cf
    ! branches of inuc, iacc, wetgrowth, hallet_mossop (max(cf, cfliq_small), cf > cfliq_small) give cf = 1 exactly,
    ! as the point routines set
    if (iopt_act /= 0 .or. iopt_inuc /= 0 .or. l_kfsm .or. .not. l_sg .or. .not. l_g .or. &
         l_onlycollect .or. l_reisner_graupel_embryo .or. l_harrington .or. l_gamma_online .or. &
         l_no_pgacs_in_sumprocs) then
      ierr=12
      write(msg, '(A,2I3,9L2)') 'casim_point_kernels: unsupported ice options: iopt_act, iopt_inuc, cfrac, '// &
           'kfsm, sg, g, onlycollect, graupel embryo, harrington, gamma_online, no_pgacs =', iopt_act, iopt_inuc, &
           l_prf_cfrac, l_kfsm, l_sg, l_g, l_onlycollect, l_reisner_graupel_embryo, l_harrington, l_gamma_online, &
           l_no_pgacs_in_sumprocs
      return
    end if
    if (pswitch%l_pidps .or. pswitch%l_piics .or. pswitch%l_piagg .or. pswitch%l_pgagg) then
      ierr=13; msg='casim_point_kernels: ice: idps, iics, iagg, gagg must be off'; return
    end if
    if (max(i_qi, i_qs, i_qg, i_ni, i_ns, i_ng) > NQMAX .or. min(i_qi, i_qs, i_qg, i_ni, i_ns, i_ng) < 1) then
      ierr=14; msg='casim_point_kernels: ice slots'; return
    end if
    sw_pinuc=pswitch%l_pinuc; sw_psaut=pswitch%l_psaut; sw_piacw=pswitch%l_piacw; sw_psacw=pswitch%l_psacw
    sw_psaci=pswitch%l_psaci; sw_praci=pswitch%l_praci; sw_psacr=pswitch%l_psacr; sw_pgacw=pswitch%l_pgacw
    sw_pgacr=pswitch%l_pgacr; sw_pgaci=pswitch%l_pgaci; sw_pgacs=pswitch%l_pgacs; sw_psagg=pswitch%l_psagg
    sw_psbrk=pswitch%l_psbrk; sw_pihal=pswitch%l_pihal; sw_phomr=pswitch%l_phomr; sw_phomc=pswitch%l_phomc
    sw_pidep=pswitch%l_pidep; sw_psdep=pswitch%l_psdep; sw_pgdep=pswitch%l_pgdep; sw_psmlt=pswitch%l_psmlt
    sw_pgmlt=pswitch%l_pgmlt; sw_pimlt=pswitch%l_pimlt; sw_psedi=pswitch%l_psedi; sw_pseds=pswitch%l_pseds
    sw_psedg=pswitch%l_psedg
    !$acc update device(sw_pinuc, sw_psaut, sw_piacw, sw_psacw, sw_psaci, sw_praci, sw_psacr, sw_pgacw, sw_pgacr)
    !$acc update device(sw_pgaci, sw_pgacs, sw_psagg, sw_psbrk, sw_pihal, sw_phomr, sw_phomc, sw_pidep, sw_psdep)
    !$acc update device(sw_pgdep, sw_psmlt, sw_pgmlt, sw_pimlt, sw_psedi, sw_pseds, sw_psedg)
    ! slots: every (q slot, process) pair the point routines write
    pslot=0; pt_nslot=0
    call sadd(i_praut%id, [i_ql, i_qr, i_nl, i_nr])
    call sadd(i_pracw%id, [i_ql, i_qr, i_nl, i_nr])
    call sadd(i_pracr%id, [i_qr, i_nr])
    call sadd(i_prevp%id, [i_qv, i_qr, i_nr])
    call sadd(i_inuc%id, [i_ql, i_nl, i_qi, i_ni])
    call sadd(i_saut%id, [i_qi, i_ni, i_qs, i_ns])
    call sadd(i_iacw%id, [i_ql, i_nl, i_qi, i_ni])
    call sadd(i_sacw%id, [i_ql, i_nl, i_qs, i_ns])
    call sadd(i_saci%id, [i_qi, i_ni, i_qs, i_ns])
    call sadd(i_raci%id, [i_qr, i_nr, i_qi, i_ni, i_qs, i_ns, i_qg, i_ng])
    call sadd(i_sacr%id, [i_qr, i_nr, i_qs, i_ns, i_qg, i_ng])
    call sadd(i_gacw%id, [i_ql, i_nl, i_qg, i_ng])
    call sadd(i_gacr%id, [i_qr, i_nr, i_qg, i_ng])
    call sadd(i_gaci%id, [i_qi, i_ni, i_qg, i_ng])
    call sadd(i_gacs%id, [i_qs, i_ns, i_qg, i_ng])
    call sadd(i_gshd%id, [i_qr, i_nr])
    call sadd(i_sagg%id, [i_ns])
    call sadd(i_sbrk%id, [i_ns])
    call sadd(i_ihal%id, [i_qi, i_ni, i_qs, i_ns, i_qg, i_ng])
    call sadd(i_homr%id, [i_qr, i_nr, i_qg, i_ng])
    call sadd(i_homc%id, [i_ql, i_nl, i_qi, i_ni])
    call sadd(i_idep%id, [i_qv, i_qi, i_ni])
    call sadd(i_isub%id, [i_qv, i_qi, i_ni])
    call sadd(i_sdep%id, [i_qv, i_qs, i_ns])
    call sadd(i_ssub%id, [i_qv, i_qs, i_ns])
    call sadd(i_gdep%id, [i_qv, i_qg, i_ng])
    call sadd(i_gsub%id, [i_qv, i_qg, i_ng])
    call sadd(i_imlt%id, [i_qi, i_ni, i_qr, i_nr])
    call sadd(i_smlt%id, [i_qs, i_ns, i_qr, i_nr])
    call sadd(i_gmlt%id, [i_qg, i_ng, i_qr, i_nr])
    if (ierr /= 0) return
    ! process lists (micro_main.F90 gpl_*)
    pl_n=0
    call pladd(1, [i_idep%id, i_sdep%id, i_gdep%id], [i_idep%on, i_sdep%on, i_gdep%on])
    call pladd(2, [i_isub%id, i_ssub%id, i_gsub%id], [i_isub%on, i_ssub%on, i_gsub%on])
    call pladd(3, [i_praut%id, i_pracw%id, i_iacw%id, i_sacw%id, i_gacw%id, i_homc%id, i_inuc%id], &
         [i_praut%on, i_pracw%on, i_iacw%on, i_sacw%on, i_gacw%on, i_homc%on, i_inuc%on])
    call pladd(4, [i_raci%id, i_saci%id, i_gaci%id, i_saut%id, i_isub%id, i_imlt%id], &
         [i_raci%on, i_saci%on, i_gaci%on, i_saut%on, i_isub%on, i_imlt%on])
    call pladd(5, [i_ihal%id, i_idps%id, i_iics%id, i_gshd%id, i_inuc%id, i_homc%id, i_iacw%id, i_idep%id], &
         [i_ihal%on, i_idps%on, i_iics%on, i_gshd%on, i_inuc%on, i_homc%on, i_iacw%on, i_idep%on])
    call pladd(6, [i_prevp%id, i_sacr%id, i_gacr%id, i_homr%id], [i_prevp%on, i_sacr%on, i_gacr%on, i_homr%on])
    call pladd(7, [i_praut%id, i_pracw%id, i_raci%id, i_gshd%id, i_smlt%id, i_gmlt%id], &
         [i_praut%on, i_pracw%on, i_raci%on, i_gshd%on, i_smlt%on, i_gmlt%on])
    call pladd(8, [i_gacs%id, i_smlt%id, i_sacr%id, i_ssub%id], [i_gacs%on, i_smlt%on, i_sacr%on, i_ssub%on])
    call pladd(9, [i_sdep%id, i_sacw%id, i_saut%id, i_saci%id, i_raci%id, i_gshd%id, i_ihal%id, i_iics%id], &
         [i_sdep%on, i_sacw%on, i_saut%on, i_saci%on, i_raci%on, i_gshd%on, i_ihal%on, i_iics%on])
    call pladd(10, [i_praut%id, i_pracw%id, i_pracr%id, i_prevp%id], [i_praut%on, i_pracw%on, i_pracr%on, i_prevp%on])
    call pladd(11, [i_idep%id, i_sdep%id, i_gdep%id, i_iacw%id, i_sacr%id, i_sacw%id, i_saci%id, i_raci%id, &
         i_gacw%id, i_gacr%id, i_gaci%id, i_gacs%id, i_ihal%id, i_iics%id, i_idps%id, i_gshd%id, i_sbrk%id, &
         i_saut%id, i_sagg%id, i_isub%id, i_ssub%id, i_gsub%id], &
         [i_idep%on, i_sdep%on, i_gdep%on, i_iacw%on, i_sacr%on, i_sacw%on, i_saci%on, i_raci%on, &
         i_gacw%on, i_gacr%on, i_gaci%on, i_gacs%on, i_ihal%on, i_iics%on, i_idps%on, i_gshd%on, i_sbrk%on, &
         i_saut%on, i_sagg%on, i_isub%on, i_ssub%on, i_gsub%on])
    call pladd(12, [i_inuc%id, i_imlt%id, i_smlt%id, i_gmlt%id, i_homr%id, i_homc%id], &
         [i_inuc%on, i_imlt%on, i_smlt%on, i_gmlt%on, i_homr%on, i_homc%on])
    !$acc update device(pslot, pt_nslot, pl_id, pl_n, pl_on)
  contains
    subroutine sadd(id, iqs)
      integer, intent(in) :: id, iqs(:)
      integer :: i
      if (id > NPID) then
        ierr=15; msg='casim_point_kernels: process id > NPID'; return
      end if
      if (id < 1) return
      do i=1, size(iqs)
        if (pslot(iqs(i), id) == 0) then
          pt_nslot=pt_nslot+1
          pslot(iqs(i), id)=pt_nslot
        end if
      end do
    end subroutine sadd
    subroutine pladd(il, ids, ons)
      integer, intent(in) :: il, ids(:)
      logical, intent(in) :: ons(:)
      pl_n(il)=size(ids)
      pl_id(1:size(ids), il)=ids
      pl_on(1:size(ids), il)=ons
      if (any(ids > NPID)) then
        ierr=15; msg='casim_point_kernels: process id > NPID'
      end if
    end subroutine pladd
  end subroutine ice_init

  !> Branch counters to the host (and cleared there and on the device)
  subroutine casim_warm_pt_counts(cnt)
    integer, intent(out) :: cnt(CASIM_PT_NCNT)
    !$acc update host(pt_cnt)
    cnt=pt_cnt
    pt_cnt=0
    !$acc update device(pt_cnt)
  end subroutine casim_warm_pt_counts

#ifdef CASIM_GPU_COUNT
  subroutine pt_cnt_add(i)
    !$acc routine seq
    integer, intent(in) :: i
    !$acc atomic update
    pt_cnt(i)=pt_cnt(i)+1
  end subroutine pt_cnt_add
#ifdef CASIM_PT_PRM
  subroutine pt_cnt_add_n(i, n)
    !$acc routine seq
    integer, intent(in) :: i, n
    !$acc atomic update
    pt_cnt(i)=pt_cnt(i)+n
  end subroutine pt_cnt_add_n
#endif
#endif

  subroutine ws_alloc(nz, nc)
    integer, intent(in) :: nz, nc
    if (ws_nz == nz .and. ws_nc >= nc) return
    if (allocated(ws_q)) deallocate(ws_q, ws_qm, ws_t, ws_d, ws_f, ws_fo, ws_act, ws_pw, ws_pc, ws_pe)
    if (allocated(ws_pr)) deallocate(ws_pr, ws_sig)
#ifdef CASIM_PT_PRM
    if (allocated(ws_pm)) deallocate(ws_pm)
#endif
    if (allocated(ws_list)) deallocate(ws_list, ws_lcnt, ws_loff, ws_lblk)
    allocate(ws_q(nz, nc, pt_nq), ws_qm(nz, nc, pt_nq), ws_t(nz, nc, pt_nq), ws_d(nz, nc, pt_nd), ws_f(nz, nc, 10), &
         ws_fo(nz, nc, 5), ws_act(nz, nc), ws_pw(nc, 5), ws_pc(nc, 5), ws_pe(nz, nc, pt_nq))
    if (pt_ice) allocate(ws_pr(nz, nc, 0:pt_nslot), ws_sig(nz, nc))
#ifdef CASIM_PT_PRM
    if (pt_ice) allocate(ws_pm(nz, nc, 2))
#ifdef CASIM_GPU_FAULT_PRM_CLR
    if (pt_ice) then   ! deliberate fault: KI0 never clears the mask; zero it once here so the stale bits are deterministic
      ws_pm=0
      !$acc update device(ws_pm)
    end if
#endif
#endif
    if (pt_ice) allocate(ws_list(nz*nc), ws_lcnt(nc), ws_loff(nc), ws_lblk((nc+LBLK-1)/LBLK))
    ws_nz=nz; ws_nc=nc
  end subroutine ws_alloc

  !> One CASIM call for nc columns. Arrays are present on the device (or host arrays in CPU builds).
  !! Metrics m_*(nz, nm) at CASIM levels (column c uses min(c, nm)). q_in, dq: state and source (per second) in
  !! CASIM slots; th absolute. tend out: rate per second. surf(:,1) cloud, surf(:,2) rain (= cloud + rain, as
  !! col_surf_rain); ice: surf(:,3) ice + snow + graupel (col_surf_snow), surf(:,4) graupel (col_surf_graup).
  !! dg(nz, nc, pt_ndg): praut, pracw, -prevp, pcond, psedl, psedr, dth_ce, dqv_ce (when dg_on); ice: 9-28 as col_dg.
  !! Columns 1..nc of arrays declared with ncd columns. mask_mode 0: per-point mask; 1: all points. nact: active points summed over substeps (count_act).
  subroutine casim_warm_pt_step(nz, nc, ncd, nm, nq, dt, m_rho, m_p, m_exner, m_dz, q_in, dq, w_in, tend, surf, dg_on, &
       dg, mask_mode, ws_nan, count_act, nact)
    integer, intent(in) :: nz, nc, ncd, nm, nq, mask_mode
    real(wp), intent(in) :: dt
    real(wp), intent(in) :: m_rho(nz, nm), m_p(nz, nm), m_exner(nz, nm), m_dz(nz, nm)
    real(wp), intent(in) :: q_in(nz, ncd, nq), dq(nz, ncd, nq), w_in(nz, ncd)
    real(wp), intent(inout) :: tend(nz, ncd, nq), surf(ncd, 4)
    logical, intent(in) :: dg_on, ws_nan, count_act
    real(wp), intent(inout) :: dg(nz, ncd, pt_ndg)
    integer, intent(out) :: nact
    ! CASIM_PT_NQ: two compiled copies of the step (casim_warm_pt_step.inc) and of the shared point routines
    ! (casim_warm_pt_rt.inc), slot count a compile-time constant: _w (CASIM_PT_NQ = 6, warm) and _i (CASIM_PT_NQ = 12, ice).
    nact=0
    if (nq /= pt_nq .or. (pt_ice .neqv. (nq == NQMAX)) .or. (nq /= NQW .and. nq /= NQMAX)) then
      call mphys_flag_error(bad_values, 91)   ! nq must be the init value; no kernel runs
      return
    end if
    if (pt_ice) then
      call casim_warm_pt_step_i(nz, nc, ncd, nm, nq, dt, m_rho, m_p, m_exner, m_dz, q_in, dq, w_in, tend, surf, dg_on, &
           dg, mask_mode, ws_nan, count_act, nact)
    else
      call casim_warm_pt_step_w(nz, nc, ncd, nm, nq, dt, m_rho, m_p, m_exner, m_dz, q_in, dq, w_in, tend, surf, dg_on, &
           dg, mask_mode, ws_nan, count_act, nact)
    end if
  end subroutine casim_warm_pt_step


  ! ---- CASIM_PT_NQ copies (see casim_warm_pt_step): ice (12 slots, routine names as written), then warm (6 slots, _w)
#define CASIM_PT_NQ 12
#define CASIM_PT_STEP_NAME casim_warm_pt_step_i
#include "casim_warm_pt_step.inc"
#include "casim_warm_pt_rt.inc"
#undef CASIM_PT_STEP_NAME
#undef CASIM_PT_NQ
#define CASIM_PT_NQ 6
#define CASIM_PT_STEP_NAME casim_warm_pt_step_w
#define pt_qws pt_qws_w
#define pt_active pt_active_w
#define pt_sedskip pt_sedskip_w
#define pt_dg_reset pt_dg_reset_w
#define pt_dg_cond pt_dg_cond_w
#define pt_tidy_qin pt_tidy_qin_w
#define pt_query pt_query_w
#define pt_k2e pt_k2e_w
#define pt_k2a pt_k2a_w
#define pt_k2b pt_k2b_w
#define pt_update_q pt_update_q_w
#define pt_raut pt_raut_w
#define pt_racw pt_racw_w
#define pt_racr pt_racr_w
#define pt_revp pt_revp_w
#define pt_ventilation pt_ventilation_w
#define pt_ensure_positive pt_ensure_positive_w
#define pt_condevp pt_condevp_w
#define pt_sedflux pt_sedflux_w
#define pt_sedapply pt_sedapply_w
#define pt_sedrate pt_sedrate_w
#define pt_qtidy pt_qtidy_w
#include "casim_warm_pt_step.inc"
#include "casim_warm_pt_rt.inc"
#undef pt_qws
#undef pt_active
#undef pt_sedskip
#undef pt_dg_reset
#undef pt_dg_cond
#undef pt_tidy_qin
#undef pt_query
#undef pt_k2e
#undef pt_k2a
#undef pt_k2b
#undef pt_update_q
#undef pt_raut
#undef pt_racw
#undef pt_racr
#undef pt_revp
#undef pt_ventilation
#undef pt_ensure_positive
#undef pt_condevp
#undef pt_sedflux
#undef pt_sedapply
#undef pt_sedrate
#undef pt_qtidy
#undef CASIM_PT_STEP_NAME
#undef CASIM_PT_NQ



  ! ============================================================================== ice (option 22222)
  ! Point copies of the CASIM ice routines (supported ice options). Rates go to ws_pr(k, c, pslot(iq, id)) (PRW);
  ! slot 0 is a sink for pairs without a slot (never read; CASIM_GPU_DEBUG checks it stays 0). Reads through pt_prr (0 for
  ! a pair without a slot, as procs after zero_procs). dd(3*id-2:3*id) = n0, lam, mu of species id (1..5).
  ! Passive values of the point: rho, p, exner, TdegK = th_in*exner, TdegC = TdegK - 273.15, qws0 (qsaturation at
  ! 273.15 K), w; lTcold = .not. TdegK > 273.15; sig = l_sigevap of the substep (ws_sig).

  real(wp) function pt_prr(k, c, iq, id)
    !$acc routine seq
    integer, intent(in) :: k, c, iq, id
    integer :: s
    s=pslot(iq, id)
    if (s > 0) then
#ifdef CASIM_PT_PRM
      pt_prr=pt_prv(k, c, s)
#else
      pt_prr=ws_pr(k, c, s)
#endif
    else
      pt_prr=0.0_wp
    end if
  end function pt_prr
#ifdef CASIM_PT_PRM

  !> value of slot s, V = ws_pr if the slot's bit is set, else +0.0_wp (the value KI0 stored without the mask)
  real(wp) function pt_prv(k, c, s)
    !$acc routine seq
    integer, intent(in) :: k, c, s
    if (btest(ws_pm(k, c, s/64+1), mod(s, 64))) then
      pt_prv=ws_pr(k, c, s)
    else
      pt_prv=0.0_wp
    end if
  end function pt_prv

  !> store x in slot s and set its bit (the mask goes through memory)
  subroutine pt_prw(k, c, s, x)
    !$acc routine seq
    integer, intent(in) :: k, c, s
    real(wp), intent(in) :: x
    integer :: w
    w=s/64+1
    ws_pm(k, c, w)=ibset(ws_pm(k, c, w), mod(s, 64))
    ws_pr(k, c, s)=x
  end subroutine pt_prw
#endif

  !> inuc (ice_nucleation.F90), iopt_inuc 0 (default case), cf = 1, no aerosol
  subroutine pt_i_inuc(k, c, dt, lTcold, q, rho, p, exner)
    !$acc routine seq
    integer, intent(in) :: k, c
    real(wp), intent(in) :: dt, rho, p, exner
    logical, intent(in) :: lTcold
    real(wp), intent(in) :: q(NQMAX)
    real(wp) :: dmass, dnumber, Tc, Tk, th, qv, ice_number, cloud_number, cloud_mass, qs, qis, dN_imm, dN_contact, ql, &
         Si, Sw, cf_liquid, cf_ice
    logical :: l_condition
    if (lTcold) then
      th=q(i_th)
      Tk=th*exner
      qs=qsaturation(Tk, p/100.0)
      qis=qisaturation(Tk, p/100.0)
      qv=q(i_qv)
      if (qs > 0.0) then
        Sw=qv/qs - 1.0
      else
        Sw=-999.0
      end if
      if (qis > 0.0) then
        Si=qv/qis - 1.0
      else
        Si=-999.0
      end if
      cf_liquid=1.0
      cf_ice=1.0
      qv=q(i_qv)
      th=q(i_th)
      ql=q(i_ql)
      Tk=th*exner
      cloud_mass=q(i_ql) / cf_liquid
      if (cloud_params%l_2m) then
        cloud_number=q(i_nl) / cf_liquid
      else
        cloud_number=cloud_params%fix_N0
      end if
      Tc=Tk - 273.15
      l_condition=(( Sw >= -0.001 .and. Tc < -8 .and. Tc > -38) .or. &
           Si >= 0.08)
      if (l_condition) then
        if (ice_params%l_2m)then
          ice_number=q(i_ni) / cf_ice
        else
          ice_number=1.e3 ! PRAGMATIC SM HACK
        end if
        dN_contact=0.0
        dN_imm=0.0
        if (ql * cf_liquid > ql_small) then  !only make ice when liquid present
          dN_imm=5.0*exp(-0.304*Tc)/rho
          if (iopt_act .eq. 0) then !for fixed number concs adjust the rate
            if (l_nudge_to_cooper) then
              dN_imm =  (dN_imm-ice_number)*0.8
            else
              dN_imm = MAX( dN_imm-ice_number, 0.0 )
            end if
          endif
        endif
        if (cloud_params%l_2m) dN_imm=min(dN_imm, cloud_number)
        dN_imm=dN_imm/dt
        dN_contact=dN_contact/dt
        dnumber=dN_imm + dN_contact
        dnumber=min(dnumber, cloud_number/dt)  !this is limit for condensation/imm fzg
        dnumber=dnumber*cf_liquid
        cloud_number=cloud_number*cf_liquid
        cloud_mass=cloud_mass*cf_liquid
        if (dnumber > ni_tidy) then
          CNT(21)
          dmass=cloud_mass*dnumber/cloud_number
          PRWS(i_qi, i_inuc%id, dmass)
          if (l_2mi) then
            PRWS(i_ni, i_inuc%id, dnumber)
          end if
          if (cloud_params%l_2m) then
            PRWS(i_nl, i_inuc%id, -dnumber)
          end if
          PRWS(i_ql, i_inuc%id, -dmass)
        end if
      end if
    end if
  end subroutine pt_i_inuc

  !> saut (snow_autoconversion.F90), not l_harrington
  subroutine pt_i_saut(k, c, dt, lTcold, q, dd)
    !$acc routine seq
    integer, intent(in) :: k, c
    real(wp), intent(in) :: dt
    logical, intent(in) :: lTcold
    real(wp), intent(in) :: q(NQMAX), dd(15)
    real(wp) :: dmass, dnumber, ice_lam, ice_mu, ice_mass, ice_number, lami_min
    logical :: l_condition
    if (lTcold) then
      ice_mass=q(i_qi)
      if (ice_params%l_2m) then
        ice_number=q(i_ni)
      else
        ice_number=fixed_ice_number
      end if
      if (ice_mass >= thresh_small(i_qi) .and. ice_number >= thresh_small(i_ni)) then
        ice_mu=dd(3*ice_params%id)
        ice_lam=dd(3*ice_params%id-1)
        lami_min=(1.0 + ice_mu)/DImax
        l_condition=ice_lam < lami_min ! LEM autconversion
        if (l_condition) then
          dmass=((lami_min/ice_lam)**ice_params%d_x - 1.0)*ice_mass/tau_saut
          if (ice_mass < dmass*dt) then
            dmass=.5*ice_mass/dt
          end if
          dmass=min(dmass, .5*ice_mass/dt)
          dnumber=dmass/(ice_params%c_x*DI2S**ice_params%d_x)
          if (ice_number < dnumber*dt) then
            dnumber=dmass/ice_mass * ice_number
          end if
          if (dmass*dt > thresh_small(i_qs)) then
            CNT(22)
            PRWS(i_qi, i_saut%id, -dmass)
            PRWS(i_qs, i_saut%id, dmass)
            if (ice_params%l_2m) then
              PRWS(i_ni, i_saut%id, -dnumber)
            end if
            if (snow_params%l_2m) then
              PRWS(i_ns, i_saut%id, dnumber)
            end if
          end if
        end if
      end if
    end if
  end subroutine pt_i_saut

  !> iacc (ice_accretion.F90), cf = 1 (not l_prf_cfrac), not l_rp2_casim, no aerosol. pz: params_snow present.
  subroutine pt_i_iacc(k, c, dt, lTcold, sig, q, dd, rho, TdegK, TdegC, params_X, params_Y, params_Z, pz)
    !$acc routine seq
    integer, intent(in) :: k, c
    real(wp), intent(in) :: dt, rho, TdegK, TdegC
    logical, intent(in) :: lTcold, sig, pz
    real(wp), intent(in) :: q(NQMAX), dd(15)
    type(hydro_params), intent(in) :: params_X, params_Y, params_Z
    integer :: iproc
    real(wp) :: dmass_X, dmass_Y, dmass_Z, dnumber_X, dnumber_Y, dnumber_Z, number_X, mass_X, mass_Y, number_Y
    real(wp) :: n0_X, lam_X, mu_X, n0_Y, lam_Y, mu_Y, cf_X, cf_Y, overlap_cf, Eff
    logical :: l_condition, l_alternate_Z, l_slow, l_Zi_2m
    integer :: Zid, Zi_1m, Zi_2m
    dmass_X = 0.0_wp
    dnumber_X = 0.0_wp
    iproc=0
    if (lTcold) then
      cf_X=1.0
      cf_Y=1.0
      mass_Y=q(params_Y%i_1m) / cf_Y  !only do cloud species
      mass_X=q(params_X%i_1m) / cf_X  !only do cloud species
      l_condition=mass_X * cf_X > thresh_small(params_X%i_1m) .and. &
           mass_Y * cf_Y > thresh_small(params_Y%i_1m)
#ifndef CASIM_GPU_FAULT_ICE_SIG
      if ((params_X%id .eq. rain_params%id .or. params_Y%id .eq. rain_params%id) &
           .and. sig)  l_condition =.false.
#endif
      if (l_condition) then
        number_X=0.0
        dnumber_Y=0.0
        Zid = params_Z%id
        Zi_1m = params_Z%i_1m
        if (params_Z%l_2m) then
          l_Zi_2m = params_Z%l_2m
          Zi_2m = params_Z%i_2m
        endif
        if (params_X%id .eq. rain_params%id .and.  params_Y%id .eq. ice_params%id) then
          if (mass_X > thresh_sig(params_X%i_1m) .and. l_g .and. l_raci_g) then
            Zid = params_Z%id
            Zi_1m = params_Z%i_1m
            if (params_Z%l_2m) then
              l_Zi_2m = params_Z%l_2m
              Zi_2m = params_Z%i_2m
            endif
          else ! resulting hydrometeor is snow
            if (pz) then
              Zid = snow_params%id
              Zi_1m = snow_params%i_1m
              if (snow_params%l_2m) then
                l_Zi_2m = snow_params%l_2m
                Zi_2m = snow_params%i_2m
              endif
            else
              call mphys_flag_error(incorrect_opt, 110)
            endif
          endif
        endif
        if (params_X%id .eq. snow_params%id .and.  params_Y%id .eq. rain_params%id) then
          if (TdegK < 268.15 .and. l_g .and. l_srg) then
            Zid = params_Z%id
            Zi_1m = params_Z%i_1m
            if (params_Z%l_2m) then
              l_Zi_2m = params_Z%l_2m
              Zi_2m = params_Z%i_2m
            endif
          else ! resulting hydrometeor is snow
            if (pz) then
              Zid = snow_params%id
              Zi_1m = snow_params%i_1m
              if (snow_params%l_2m) then
                l_Zi_2m = snow_params%l_2m
                Zi_2m = snow_params%i_2m
              endif
            else
              call mphys_flag_error(incorrect_opt, 111)
            endif
          endif
        endif
        l_alternate_Z=params_X%id /=  Zid ! params_Z%id
        select case (params_Y%id)
        case(1_iwp) ! cloud liquid is collected
          l_slow=.true. ! Y catagory falls slowly compared to X
          select case (params_X%id)
          case (3_iwp) !ice collects
            iproc=i_iacw%id
            Eff=0.0 !1.0  !PRF turn off ice collecting cloud drops - too small
          case (4_iwp) !snow collects
            iproc=i_sacw%id
            Eff=0.5 !make assumption that collecting area is approx half of circle - similar to operational.
          case (5_iwp) !graupel collects
            iproc=i_gacw%id
            Eff=1.0
#ifdef CASIM_GPU_FAULT_GACW
            Eff=Eff*(1.0_wp+1.0e-6_wp)   ! deliberate fault: gacw
#endif
          end select
        case(2_iwp) ! rain is collected
          l_slow=.false. ! Y catagory falls slowly compared to X
          select case (params_X%id)
          case (4_iwp) !snow collects
            iproc=i_sacr%id
            Eff=1.0
          case (5_iwp) !graupel collects
            iproc=i_gacr%id
            Eff=1.0
          end select
        case(3_iwp)! cloud ice is collected
          l_slow=.true. ! Y catagory falls slowly compared to X
          select case (params_X%id)
          case (2_iwp) !rain collects
            iproc=i_raci%id
            Eff=1.0          ! Rain collecting ice efficiency to make graupel =~0.5? Lew and Pruppacher 1983
          case (4_iwp) !snow collects
            iproc=i_saci%id
            Eff = min(1.0_wp, 0.2*exp(0.08*TdegC))
          case (5_iwp) !graupel collects
            iproc=i_gaci%id
            Eff = min(1.0_wp, 0.2*exp(0.08*TdegC))
          end select
        case(4_iwp) ! snow is collected
          l_slow=.false. ! Y catagory falls slowly compared to X
          select case (params_X%id)
          case (5_iwp) !graupel collects
            iproc=i_gacs%id
            Eff = min(1.0_wp, 0.2*exp(0.08*TdegC))
          end select
        end select
        if (params_X%l_2m) number_X=q(params_X%i_2m)  / cf_X
        n0_X=dd(3*params_X%id-2)
        mu_X=dd(3*params_X%id)
        lam_X=dd(3*params_X%id-1)
        if (l_slow) then  ! collected species is approximated to have zero fallspeed
          dmass_Y=-Eff*sweepout(n0_X, lam_X, mu_X, params_X, rho)*mass_Y
          dmass_Y=max(dmass_Y, -mass_Y/dt)
          if (params_Y%l_2m) then
            number_Y=q(params_Y%i_2m) / cf_Y
            dnumber_Y=dmass_Y*number_Y/mass_Y
          end if
          if (l_alternate_Z) then ! We move resulting collision to another species.
            if (params_Y%l_2m) then
              number_Y=q(params_Y%i_2m)  / cf_Y
            else
              call mphys_flag_error(incorrect_opt, 112)
            end if
            dmass_X=-Eff*sweepout(n0_X, lam_X, mu_X, params_X, rho, mass_weight=.true.) * number_Y
            dmass_X=max(dmass_X, -mass_X/dt)
            dnumber_X=dnumber_Y !dmass_Y*number_X/mass_Y
            dmass_Z=-1.0*(dmass_X + dmass_Y)
            dnumber_Z=-1.0*dnumber_X
          end if
        else  ! both species have significant fall velocity
          if (params_Y%l_2m) then
            number_Y=q(params_Y%i_2m) / cf_Y
          end if
          n0_Y=dd(3*params_Y%id-2)
          mu_Y=dd(3*params_Y%id)
          lam_Y=dd(3*params_Y%id-1)
          dmass_Y=-Eff*binary_collection(n0_X, lam_X, mu_X, n0_Y, lam_Y, mu_Y,&
               params_X, params_Y, rho, mass_weight=.true.)
          dmass_Y=max(dmass_Y, -mass_Y/dt)
          if (params_Y%l_2m) then
            dnumber_Y=-Eff*binary_collection(n0_X, lam_X, mu_X, n0_Y, lam_Y, &
                 mu_Y, params_X, params_Y, rho)
          end if
          if (l_alternate_Z) then ! We move resulting collision to another species.
            dmass_X=-Eff*binary_collection(n0_Y, lam_Y, mu_Y, n0_X, lam_X,   &
                 mu_X, params_Y, params_X, rho, mass_weight=.true.)
            dmass_X=max(dmass_X, -mass_X/dt)
            dnumber_X=dnumber_Y
            dmass_Z=-1.0*(dmass_X + dmass_Y)
            dnumber_Z=-1.0*dnumber_X
          end if
        end if
        if (-dmass_Y*dt >0.95*mass_Y .or. (params_Y%l_2m .and. -dnumber_Y*dt > 0.95*number_Y)) then
          dmass_Y=-mass_Y/dt
          dnumber_Y=-number_Y/dt
        end if
        if (l_alternate_Z .and. (-dmass_X*dt >0.95*mass_X .or.                                          &
             (params_X%l_2m .and. -dnumber_X*dt > 0.95*number_X))) then
          dmass_X=-mass_X/dt
          dnumber_X=-number_X/dt
          dmass_Z = -1.0*( dmass_X + dmass_Y )
          dnumber_Z = -1.0*dnumber_X
        end if
        if (.not. l_alternate_Z) then
          dmass_X=-dmass_Y
          dnumber_X=0.0
          dnumber_Z=0.0
          dmass_Z=0.0
        end if
        if (((params_Y%id == cloud_params%id) .OR. (params_X%id == cloud_params%id)) &
             .OR. ((params_Y%id == rain_params%id) .OR. (params_X%id == rain_params%id)) ) then
          overlap_cf=min(1.0,max(0.0,mpof*min(cf_X, cf_Y) +  max(0.0,(1.0-mpof)*(cf_X+cf_Y-1.0))))
        else
          overlap_cf = min(cf_Y, cf_X)
        endif
        dmass_Y = dmass_Y * overlap_cf
        dmass_X = dmass_X * overlap_cf
        if (params_Y%l_2m) dnumber_Y = dnumber_Y * overlap_cf
        if (params_X%l_2m) dnumber_X = dnumber_X * overlap_cf
        if (l_alternate_Z) then
          dmass_Z = dmass_Z * overlap_cf
          if (params_Z%l_2m) dnumber_Z = dnumber_Z * overlap_cf
        endif
        CNT(23)
        PRWS(params_Y%i_1m, iproc, dmass_Y)
        if (params_Y%l_2m) then
          PRWS(params_Y%i_2m, iproc, dnumber_Y)
        end if
        PRWS(params_X%i_1m, iproc, dmass_X)
        if (params_X%l_2m) then
          PRWS(params_X%i_2m, iproc, dnumber_X)
        end if
        if (l_alternate_Z) then
          CNT(24)
          PRWS(Zi_1m, iproc, dmass_Z)
          if (l_Zi_2m) then
            PRWS(Zi_2m, iproc, dnumber_Z)
          end if
        end if
      end if
    end if
  end subroutine pt_i_iacc

  !> wetgrowth (graupel_wetgrowth.F90), cf = 1, not l_kfsm, not l_gamma_online
  subroutine pt_i_wetgrowth(k, c, lTcold, sig, q, dd, rho, TdegC, qws0)
    !$acc routine seq
    integer, intent(in) :: k, c
    real(wp), intent(in) :: rho, TdegC, qws0
    logical, intent(in) :: lTcold, sig
    real(wp), intent(in) :: q(NQMAX), dd(15)
    real(wp) :: qv, dmass, dnumber, mass, n0, lam, mu, V_x, pgacw, pgacr, pgaci, pgacs, Eff, sdryfac, idryfac, &
         pgaci_dry, pgacs_dry, pgdry, pgwet, pgacsum, cf_graupel
    integer :: ig
    ig=graupel_params%id
#ifndef CASIM_GPU_FAULT_ICE_SIG
    if (.not. sig .and. lTcold) then
#else
    if (lTcold) then
#endif
      cf_graupel=1.0
      mass=q(graupel_params%i_1m) / cf_graupel
      if (mass > thresh_small(graupel_params%i_1m)) then
        pgacw=pt_prr(k, c, graupel_params%i_1m, i_gacw%id)/cf_graupel !convert to ingraupel rates
        pgacr=pt_prr(k, c, graupel_params%i_1m, i_gacr%id)/cf_graupel !convert to ingraupel rates
        pgaci=pt_prr(k, c, graupel_params%i_1m, i_gaci%id)/cf_graupel !convert to ingraupel rates
        pgacs=pt_prr(k, c, graupel_params%i_1m, i_gacs%id) /cf_graupel !convert to ingraupel rates
        Eff=0.001
        sdryfac=1.0_wp ! min(1.0_wp, 0.2*exp(0.08*TdegC(k))/Eff)
        Eff=0.001
        idryfac=1.0_wp !min(1.0_wp, 0.2*exp(0.08*TdegC(k))/Eff)
        pgaci_dry=idryfac*pgaci
        pgacs_dry=sdryfac*pgacs
        pgdry=pgacw+pgacr+pgaci_dry+pgacs_dry
        pgacsum=pgacw+pgacr+pgaci+pgacs
        if (pgacsum > thresh_small(graupel_params%i_1m)) then
          qv=q(i_qv)
          mass=q(graupel_params%i_1m) / cf_graupel
          n0=dd(3*ig-2)
          mu=dd(3*ig)
          lam=dd(3*ig-1)
          call pt_ventilation(rho, V_x, n0, lam, mu, graupel_params)
          pgwet=(910.0/graupel_params%density)**0.625*(Lv*Dv*(qws0-qv)- &
               Ka*TdegC/rho)/(Lf+Cwater*TdegC)*V_x *cf_graupel ! grid mean
          pgwet=pgwet+(pgaci+pgacs)*(1.0-Cice*TdegC/(Lf+Cwater*TdegC))
          if (pgdry < pgwet .or. TdegC < T_hom_freeze) then ! Dry growth, so use recalculated gaci, gacs
            if (pgaci + pgacs > 0.0) then
              CNT(25)
              dmass=pgacs_dry * cf_graupel !convert back to gridbox mean
              PRWS(graupel_params%i_1m, i_gacs%id, dmass)
              PRWS(snow_params%i_1m, i_gacs%id, -dmass)
              if (snow_params%l_2m) then
                dnumber=pt_prr(k, c, snow_params%i_2m, i_gacs%id)*sdryfac
                PRWS(snow_params%i_2m, i_gacs%id, dnumber)
              end if
              dmass=pgaci_dry * cf_graupel !convert back to gridbox mean
              PRWS(graupel_params%i_1m, i_gaci%id, dmass)
              PRWS(ice_params%i_1m, i_gaci%id, -dmass)
              if (ice_params%l_2m) then
                dnumber=pt_prr(k, c, ice_params%i_2m, i_gaci%id)*idryfac
                PRWS(ice_params%i_2m, i_gaci%id, dnumber)
              end if
            end if
          else ! Wet growth mode so recalculate gacr, gshd
            if (abs(pt_prr(k, c, graupel_params%i_1m, i_gacr%id)) > &
                 thresh_small(graupel_params%i_1m)) then
              dmass=(pgacr+pgwet-pgacsum) * cf_graupel !convert back to gridbox mean
              if (dmass > 0.0) then
                CNT(26)
                PRWS(graupel_params%i_1m, i_gacr%id, dmass)
                PRWS(rain_params%i_1m, i_gacr%id, -dmass)
              else
                CNT(27)
                dmass=min(pgacw * cf_graupel, -1.0*dmass)
                PRWS(rain_params%i_1m, i_gshd%id, dmass)
                if (rain_params%l_2m) then
                  dnumber=dmass/(rain_params%c_x*DR_melt**3)
                  PRWS(rain_params%i_2m, i_gshd%id, dnumber)
                end if
              end if
            end if
          end if
        end if
      end if
    endif
  end subroutine pt_i_wetgrowth

  !> ice_aggregation (aggregation.F90) for snow, not 3-moment
  subroutine pt_i_sagg(k, c, dt, lTcold, q, dd, rho, TdegC)
    !$acc routine seq
    integer, intent(in) :: k, c
    real(wp), intent(in) :: dt, rho, TdegC
    logical, intent(in) :: lTcold
    real(wp), intent(in) :: q(NQMAX), dd(15)
    real(wp) :: dnumber, Eff, mass, gaussterm, n0, lam, mu
    integer :: is
    is=snow_params%id
    if (lTcold) then
      Eff=min(1.0_wp, 0.2*exp(0.08*TdegC))
      Eff=MIN(1.0_wp, 0.1*exp(0.08*TdegC))
      mass=q(snow_params%i_1m)
      if (mass > thresh_small(snow_params%i_1m) .and. snow_params%l_2m) then ! if no significant ice, we don't bother
        n0=dd(3*is-2)
        mu=dd(3*is)
        lam=dd(3*is-1)
        n0=n0*(lam**(mu+1.0))/(GammaFunc(1.0+mu))
        call gaussfunclookup(snow_params%id, gaussterm)
        dnumber=-1.0*gaussterm * pi*0.125*                                &
             (rho0/rho)**snow_params%g_x*snow_params%a_x*n0*n0*         &
             Eff*lam**(-(4.0 + 2.0*mu + snow_params%b_x))
        dnumber=-1.0 * q(i_ns) *                                 &
             min( -dnumber*dt/q(i_ns), 0.5  )/dt
        PRWS(snow_params%i_2m, i_sagg%id, dnumber)
      end if
    end if
  end subroutine pt_i_sagg

  !> ice_breakup (breakup.F90) for snow
  subroutine pt_i_sbrk(k, c, lTcold, q, dd)
    !$acc routine seq
    integer, intent(in) :: k, c
    logical, intent(in) :: lTcold
    real(wp), intent(in) :: q(NQMAX), dd(15)
    real(wp) :: dnumber, num, mass, lam, mu, Dm
    integer :: is
    is=snow_params%id
    if (lTcold) then
      mass=q(snow_params%i_1m)
      if (mass > thresh_small(snow_params%i_1m) .and. snow_params%l_2m) then ! if no existing ice, we don't bother
        num=q(snow_params%i_2m)
        mu=dd(3*is)
        lam=dd(3*is-1)
        Dm=(1.0 + snow_params%d_x + mu)/lam
        if (Dm > DSbrk) then ! Mean size exceeds threshold
          CNT(28)
          dnumber=(Dm/DSbrk - 1.0)**snow_params%d_x * num / tau_sbrk
          PRWS(snow_params%i_2m, i_sbrk%id, dnumber)
        end if
      end if
    end if
  end subroutine pt_i_sbrk

  !> hallet_mossop (ice_multiplication.F90), cf = 1, not l_rp2_casim
  subroutine pt_i_hm(k, c, dt, TdegC)
    !$acc routine seq
    integer, intent(in) :: k, c
    real(wp), intent(in) :: dt, TdegC
    real(wp) :: gacw, sacw, dnumber_s, dnumber_g, dmass_s, dmass_g, Eff, cf_snow, cf_graupel, cf_liquid, &
         overlap_cfsnow, overlap_cfgraupel
    if (.not. ice_params%l_2m) then
      return
    end if
    if (TdegC < 0.0_wp) then
      cf_snow=1.0
      cf_graupel=1.0
      cf_liquid=1.0
      overlap_cfsnow=min(1.0,max(0.0,mpof*min(cf_liquid, cf_snow) +         &
           max(0.0,(1.0-mpof)*(cf_liquid+cf_snow-1.0))))
      overlap_cfgraupel=min(1.0,max(0.0,mpof*min(cf_liquid, cf_graupel) +   &
           max(0.0,(1.0-mpof)*(cf_liquid+cf_graupel-1.0))))
      Eff=1.0 - abs(TdegC + 5.0)/2.5 ! linear increase between -2.5/-7.5 and -5C
      if (Eff > 0.0) then
        sacw=0.0
        gacw=0.0
        if (snow_params%i_1m > 0) &
             sacw=pt_prr(k, c, snow_params%i_1m, i_sacw%id)/overlap_cfsnow  !insnow process rate
        if (graupel_params%i_1m > 0) &
             gacw=pt_prr(k, c, graupel_params%i_1m, i_gacw%id)/overlap_cfgraupel ! ingraupel process rate
        if ((sacw*overlap_cfsnow + gacw*overlap_cfgraupel)*dt > thresh_small(snow_params%i_1m)) then
          CNT(29)
          dnumber_g=dN_hallet_mossop * Eff * (gacw) ! Number of splinters from graupel
          dnumber_s=dN_hallet_mossop * Eff * (sacw) ! Number of splinters from snow
          dnumber_g=min(dnumber_g, 0.5*gacw/M0_hallet_mossop) ! don't remove more than 50% of rimed liquid
          dnumber_s=min(dnumber_s, 0.5*sacw/M0_hallet_mossop) ! don't remove more than 50% of rimed liquid
          dmass_g=dnumber_g * M0_hallet_mossop * overlap_cfgraupel  ! convert back to grid mean
          dmass_s=dnumber_s * M0_hallet_mossop * overlap_cfsnow ! convert back to grid mean
          dnumber_g=dnumber_g * overlap_cfgraupel  ! convert back to grid mean
          dnumber_s=dnumber_s * overlap_cfsnow  ! convert back to grid mean
          PRWS(ice_params%i_1m, i_ihal%id, dmass_g + dmass_s)
          PRWS(ice_params%i_2m, i_ihal%id, dnumber_g + dnumber_s)
          if (sacw > 0.0) then
            PRWS(snow_params%i_1m, i_ihal%id, -dmass_s)
            PRWS(snow_params%i_2m, i_ihal%id, 0.0)
          end if
          if (gacw > 0.0) then
            PRWS(graupel_params%i_1m, i_ihal%id, -dmass_g)
            PRWS(graupel_params%i_2m, i_ihal%id, 0.0)
          end if
        end if
      end if
    end if
  end subroutine pt_i_hm

  !> ihom_rain (homogeneous_freezing.F90), l_ziegler
  subroutine pt_i_homr(k, c, dt, lTcold, sig, q, exner, rho)
    !$acc routine seq
    integer, intent(in) :: k, c
    real(wp), intent(in) :: dt, exner, rho
    logical, intent(in) :: lTcold, sig
    real(wp), intent(in) :: q(NQMAX)
    real(wp) :: dmass, dnumber, th, qr, nr, Tc
    real(wp), parameter :: A_bigg = 0.66, B_bigg = 100.0
    logical :: l_condition
    if (lTcold) then
      th = q(i_th)
      Tc = th*exner - 273.15
      qr = q(i_qr)
      if (rain_params%l_2m)then
        nr = q(i_nr)
      else
        nr = 1000. ! PRAGMATIC SM HACK
      end if
#ifndef CASIM_GPU_FAULT_ICE_SIG
      l_condition=(Tc < -4.0 .and. qr > thresh_small(i_qr) .and. .not. sig)
#else
      l_condition=(Tc < -4.0 .and. qr > thresh_small(i_qr))
#endif
      if (l_condition) then
        CNT(30)
        dnumber = B_bigg*(exp(-A_bigg*Tc)-1.0)*rho*qr/rain_params%density
        dnumber = min(dnumber, nr/dt)
        dmass = (qr/nr)*dnumber
        if (dmass*dt >0.95*qr .or. dnumber*dt > 0.95*nr) then
          dmass=qr/dt
          dnumber=nr/dt
        end if
#ifdef CASIM_GPU_FAULT_HOMR
        dmass=dmass*(1.0_wp+1.0e-6_wp)   ! deliberate fault: homr (gpl_21 group)
#endif
        PRWS(i_qr, i_homr%id, -dmass)
        PRWS(i_qg, i_homr%id, dmass)
        if (rain_params%l_2m) then
          PRWS(i_nr, i_homr%id, -dnumber)
        end if
        if (graupel_params%l_2m) then
          PRWS(i_ng, i_homr%id, dnumber)
        end if
      end if
    end if
  end subroutine pt_i_homr

  !> ihom_droplets (homogeneous_freezing.F90), l_use_critical_w, not l_use_ni_limit
  subroutine pt_i_homc(k, c, dt, lTcold, q, exner, rho, p, w)
    !$acc routine seq
    integer, intent(in) :: k, c
    real(wp), intent(in) :: dt, exner, rho, p, w
    logical, intent(in) :: lTcold
    real(wp), intent(in) :: q(NQMAX)
    real(wp) :: dmass, dnumber, th, qv, ql, Tc, Tk, cap, rhoi, Ei, Ew, bm, Ai, B0, Bis, aw, dnumberi, &
         ka, min_homog_ni, dniraw, d0_homog
    logical :: l_use_critical_w, l_use_ni_limit, l_condition
    l_use_critical_w = .True.
    l_use_ni_limit = .False.
    if (lTcold) then
      th = q(i_th)
      Tc = th*exner - 273.15
      ql = q(i_ql)
      l_condition=(Tc < T_hom_freeze .and. ql > thresh_tidy(i_ql))
      if (l_condition) then
        CNT(31)
        dmass=min(ql, cp*(T_hom_freeze - Tc)/Lf)/dt
        if (cloud_params%l_2m) then
          dnumber=dmass*(q(i_nl))/ql
          dnumberi=dnumber ! this will be overwritten if l_use_critical_W is used
          if (l_use_ni_limit) then
            dnumberi=min(dnumber, 1e2)
            dmass=q(i_ql)*dnumberi/q(i_nl)
          endif
          if (l_use_critical_w) then
            qv = q(i_qv)
            Tk = th*exner
            ka=((5.69+0.017*(Tk-273.15))*1e-5) * 418.6
            cap=1.0 !assume spheres and radius used
            rhoi=200.0
            min_homog_ni=1e2 !kg-1
            d0_homog=50e-6 !m
            Ei=qisaturation(Tk,p/100.)*p/ &
                 (qisaturation(Tk,p/100.)+0.62198) !vap press over ice [Pa]
            Ew=qsaturation(Tk,p/100.)*p/ &
                 (qsaturation(Tk,p/100.)+0.62198) !vap press over liq [Pa]
            bm=1.0/(qv)+Lv*Lf/(cp*Rv*Tk**2)
            Ai=1.0/(rhoi*Lf**2/(ka*Rv*Tk**2)+rhoi*Rv*Tk/(Ei*Dv))
            B0=4.0*pi*cap*rhoi*Ai/rho
            Bis=bm*B0*(Ew/Ei-1.0)
            aw=g/(Rd*Tk)*(Lv*Rd/(cp*Rv*Tk)-1.0)
            dnumberi=max(w,0.0)*(aw/Bis)/d0_homog  / dt  !convert to a rate
            dniraw=dnumberi
            dnumberi=min(dnumber*0.90, max(min_homog_ni, dnumberi))
          endif
        endif
        PRWS(i_ql, i_homc%id, -dmass)
        PRWS(i_qi, i_homc%id, dmass)
        if (cloud_params%l_2m) then
          PRWS(i_nl, i_homc%id, -dnumber)
          if (ice_params%l_2m) then
            PRWS(i_ni, i_homc%id, dnumberi)
          end if
        end if
      end if
    end if
  end subroutine pt_i_homc

  !> idep (ice_deposition.F90), cf = 1, not l_gamma_online, no aerosol, l_latenteffects false
  subroutine pt_i_idep(k, c, dt, lTcold, params, q, dd, rho, p, exner, TdegK)
    !$acc routine seq
    integer, intent(in) :: k, c
    real(wp), intent(in) :: dt, rho, p, exner, TdegK
    logical, intent(in) :: lTcold
    type(hydro_params), intent(in) :: params
    real(wp), intent(in) :: q(NQMAX), dd(15)
    integer :: iproc
    real(wp) :: dmass, dnumber, th, qv, num, mass, qis, n0, lam, mu, V_x, AB, cf
    if (lTcold) then
      th=q(i_th)
      qis = qisaturation(th*exner, p/100.0)
      mass=q(params%i_1m)
      qv=q(i_qv)
      if (qv>qis) then
        select case (params%id)
        case (3_iwp) !ice
          iproc=i_idep%id
        case (4_iwp) !snow
          iproc=i_sdep%id
        case (5_iwp) !graupel
          iproc=i_gdep%id
        end select
      else
        select case (params%id)
        case (3_iwp) !ice
          iproc=i_isub%id
        case (4_iwp) !snow
          iproc=i_ssub%id
        case (5_iwp) !graupel
          iproc=i_gsub%id
        end select
      end if
      cf=1.0_wp
      if (mass > thresh_small(params%i_1m)) then ! if no existing ice, we don't grow/deplete it.
        CNT(32)
        if (params%l_2m) num=q(params%i_2m)
        n0=dd(3*params%id-2)
        mu=dd(3*params%id)
        lam=dd(3*params%id-1)
        call pt_ventilation(rho, V_x, n0, lam, mu, params)
        AB=1.0/(Ls*Ls/(Rv*ka*TdegK*TdegK)*rho+1.0/(Dv*qis))
        dmass=(qv/qis-1.0)*V_x*AB *cf ! grid mean
#ifdef CASIM_GPU_FAULT_IDEP
        if (params%id == ice_params%id) dmass=dmass*(1.0_wp+1.0e-6_wp)   ! deliberate fault: idep
#endif
        if (dmass > 0.0) dmass=min((qv-qis)/dt,dmass)
        if (dmass < 0.0) dmass=max(-mass/dt,dmass)
        if (params%l_2m) then
          dnumber=0.0
          if (dmass < 0.0) dnumber=dmass*num/mass
        end if
        if (-dmass*dt >0.98*mass .or. (params%l_2m .and.                     &
             -dnumber*dt > 0.98*num)) then
          dmass=-mass/dt
          dnumber=-num/dt
        end if
        PRWS(i_qv, iproc, -dmass)
#ifdef CASIM_GPU_FAULT_PRM_SET
        if (iproc == i_idep%id) then   ! deliberate fault: idep's mass rate stored without its bit (reads as +0)
          ws_pr(k, c, pslot(params%i_1m, iproc))=dmass
          if (dmass /= 0.0_wp) then
            CNT(61)
          end if
        else
          PRWS(params%i_1m, iproc, dmass)
        end if
#else
        PRWS(params%i_1m, iproc, dmass)
#endif
        if (params%l_2m) PRWS(params%i_2m, iproc, dnumber)
      end if
    end if
  end subroutine pt_i_idep

  !> ensure_saturated (mphys_tidy.F90) on list il (pl_id/pl_on)
  subroutine pt_i_ensat(k, c, lTcold, dt, q, p, exner, il)
    !$acc routine seq
    integer, intent(in) :: k, c, il
    logical, intent(in) :: lTcold
    real(wp), intent(in) :: dt, p, exner
    real(wp), intent(in) :: q(NQMAX)
    integer :: iproc, id, iq, s
    real(wp) :: delta_scalable, ratio, delta_sat, th, qis
    if (lTcold) then
      delta_scalable=0.0
      do iproc=1, pl_n(il)
        if (pl_on(iproc, il)) then
          id=pl_id(iproc, il)
          delta_scalable=delta_scalable+pt_prr(k, c, i_qv, id)*dt
        end if
      end do
      delta_scalable=abs(delta_scalable)
      if (delta_scalable > spacing(delta_scalable)) then
        th=q(i_th)
        qis=qisaturation(th*exner, p/100.0)
        delta_sat=abs(qis-q(i_qv))
        if (delta_scalable > delta_sat) then
          CNT(33)
          ratio=delta_sat/delta_scalable
#ifdef CASIM_GPU_FAULT_SAT_RATIO
          ratio=ratio*(1.0_wp+1.0e-6_wp)   ! deliberate fault: ensure_saturated ratio
#endif
          do iproc=1, pl_n(il)
            if (pl_on(iproc, il)) then
              id=pl_id(iproc, il)
              do iq = i_qstart, i_nstart-1
                s=pslot(iq, id)
#ifdef CASIM_PT_PRM
                if (s > 0) call pt_prw(k, c, s, pt_prv(k, c, s)*ratio)
#else
                if (s > 0) ws_pr(k, c, s)=ws_pr(k, c, s)*ratio
#endif
              enddo
            end if
          end do
        end if
      end if
    end if
  end subroutine pt_i_ensat

  !> melting (ice_melting.F90), cf = 1, not l_gamma_online, no aerosol. acc_correction read from the slots (written
  !! before this routine in the kernel order: iacc, wetgrowth)
  subroutine pt_i_melt(k, c, dt, params, sig, q, dd, rho, TdegC, qws0)
    !$acc routine seq
    integer, intent(in) :: k, c
    real(wp), intent(in) :: dt, rho, TdegC, qws0
    logical, intent(in) :: sig
    type(hydro_params), intent(in) :: params
    real(wp), intent(in) :: q(NQMAX), dd(15)
    integer :: iproc, iacw, iacr
    logical :: acw_on, acr_on
    real(wp) :: qv, dmass, dnumber, num, mass, m1, n0, lam, mu, V_x, acc_correction, cf
    dmass=0.0
    dnumber=0.0
#ifndef CASIM_GPU_FAULT_ICE_SIG
    if (.not. sig) then
#else
    if (.true.) then
#endif
      mass=q(params%i_1m)
      if (mass > thresh_tidy(params%i_1m) .and. TdegC > 0.0) then
        if (params%l_2m) num=q(params%i_2m)
        if (params%id == ice_params%id) then ! instantaneous removal
          CNT(34)
          iproc=i_imlt%id
          dmass=mass/dt
          if (params%l_2m)then
            dnumber=num/dt
            PRWS(ice_params%i_2m, iproc, -dnumber)
            if (rain_params%l_2m) then
              PRWS(rain_params%i_2m, iproc, dnumber)
            end if
          end if
          PRWS(ice_params%i_1m, iproc, -dmass)
          PRWS(rain_params%i_1m, iproc, dmass)
        else
          if (params%id==snow_params%id) then
            CNT(35)
            iacw=i_sacw%id; acw_on=i_sacw%on
            iacr=i_sacr%id; acr_on=i_sacr%on
            iproc=i_smlt%id
          else
            CNT(36)
            iacw=i_gacw%id; acw_on=i_gacw%on
            iacr=i_gacr%id; acr_on=i_gacr%on
            iproc=i_gmlt%id
          end if
          cf=1.0_wp
          acc_correction=0.0
          if (acw_on)acc_correction=pt_prr(k, c, params%i_1m, iacw)
          if (acr_on)acc_correction=acc_correction + pt_prr(k, c, params%i_1m, iacr)
          if (params%id==graupel_params%id .and. i_gshd%on) then
            acc_correction=acc_correction + pt_prr(k, c, params%i_1m, i_gshd%id)
          end if
#ifdef CASIM_GPU_DEBUG
          if (acc_correction /= 0.0_wp) print '(A,2I6,ES12.4)', 'CASIMPT_DBG melt acc_correction', k, c, acc_correction
#endif
          qv=q(i_qv)
          m1=mass/params%c_x
          if (params%l_2m) num=q(params%i_2m)
          n0=dd(3*params%id-2)
          mu=dd(3*params%id)
          lam=dd(3*params%id-1)
          call pt_ventilation(rho, V_x, n0, lam, mu, params)
          dmass=(1.0/(rho*Lf))*(Ka*TdegC + Lv*Dv*rho*(qv - qws0)) * V_x&
               + (Cwater*TdegC/Lf)*acc_correction
          dmass=dmass*cf ! grid mean
          dmass=max(dmass, ZERO_REAL_WP) ! ensure positive
          dmass=min(dmass, mass/dt) ! ensure we don't remove too much
          if (dmass*dt > 0.95*mass) then ! we're pretty much removing everything
            dmass=mass/dt
          end if
          PRWS(params%i_1m, iproc, -dmass)
          PRWS(rain_params%i_1m, iproc, dmass)
          if (params%l_2m) then
            dnumber=dmass*num/mass
            PRWS(params%i_2m, iproc, -dnumber)
            PRWS(rain_params%i_2m, iproc, dnumber)
          end if
        end if
      end if
    end if
  end subroutine pt_i_melt

  !> ensure_positive (mphys_tidy.F90) with scalable list ils and non-scalable list iln (0: none); not
  !! l_rescale_on_number (a parameter, .false.)
  subroutine pt_i_enpos(k, c, dt, q, params, ils, iln)
    !$acc routine seq
    integer, intent(in) :: k, c, ils, iln
    real(wp), intent(in) :: dt
    real(wp), intent(in) :: q(NQMAX)
    type(hydro_params), intent(in) :: params
    integer :: iproc, id, iq, i_1m, i_2m, s
    real(wp) :: delta_scalable, delta_nonscalable, ratio
    logical :: l_rescaled
    i_1m=params%i_1m
    if (params%l_2m) i_2m=params%i_2m
    l_rescaled=.false.
    if (q(i_1m) > 0.0) then
      delta_scalable=0.0
      delta_nonscalable=0.0
      do iproc=1,pl_n(ils)
        if (pl_on(iproc, ils)) then
          id=pl_id(iproc, ils)
          delta_scalable=delta_scalable+pt_prr(k, c, i_1m, id)
        end if
      end do
      delta_scalable=delta_scalable*dt
      if (iln > 0) then
        do iproc=1, pl_n(iln)
          if (pl_on(iproc, iln)) then
            id=pl_id(iproc, iln)
            delta_nonscalable=delta_nonscalable+pt_prr(k, c, i_1m, id)
          end if
        end do
      end if
      delta_nonscalable=delta_nonscalable*dt
      if (delta_scalable+delta_nonscalable+q(i_1m) < spacing(q(i_1m)) &
           .and. abs(delta_scalable) > epsilon(delta_scalable)) then
        CNT(merge(37, merge(38, merge(39, 40, ils==6), ils==4), ils==3))
        ratio=-(q(i_1m)+delta_nonscalable)/delta_scalable
        if (ratio > 1.0) call mphys_flag_error(bad_values, 106)
        do iproc=1, pl_n(ils)
          if (pl_on(iproc, ils)) then
            id=pl_id(iproc, ils)
            do iq = i_qstart, i_nstart-1
              s=pslot(iq, id)
#ifdef CASIM_PT_PRM
              if (s > 0) call pt_prw(k, c, s, pt_prv(k, c, s)*ratio)
#else
              if (s > 0) ws_pr(k, c, s)=ws_pr(k, c, s)*ratio
#endif
            enddo
          end if
        end do
        l_rescaled=.true.
      end if
      if (l_rescaled) then
        if (params%l_2m) then ! second moment
          delta_scalable=0.0
          delta_nonscalable=0.0
          do iproc=1,pl_n(ils)
            if (pl_on(iproc, ils)) then
              id=pl_id(iproc, ils)
              delta_scalable=delta_scalable+pt_prr(k, c, i_2m, id)
            end if
          end do
          delta_scalable=delta_scalable*dt
          if (abs(delta_scalable) > epsilon(delta_scalable)) then
            if (iln > 0) then
              do iproc=1, pl_n(iln)
                if (pl_on(iproc, iln)) then
                  id=pl_id(iproc, iln)
                  delta_nonscalable=delta_nonscalable+pt_prr(k, c, i_2m, id)
                end if
              end do
            end if
            delta_nonscalable=delta_nonscalable*dt
            ratio=-(q(i_2m)+delta_nonscalable)/delta_scalable
            do iproc=1, pl_n(ils)
              if (pl_on(iproc, ils)) then
                id=pl_id(iproc, ils)
                do iq = i_nstart, i_m3start-1
                  s=pslot(iq, id)
#ifdef CASIM_PT_PRM
                  if (s > 0) call pt_prw(k, c, s, pt_prv(k, c, s)*ratio)
#else
                  if (s > 0) ws_pr(k, c, s)=ws_pr(k, c, s)*ratio
#endif
                enddo
              end if
            end do
          end if
        end if
      end if
    end if
  end subroutine pt_i_enpos

  !> sum_procs (sum_procs.F90) of list il with the thermal exchange (ice: Lv and Ls terms), added to te
  subroutine pt_i_sum(k, c, dst, exner, il, te)
    !$acc routine seq
    integer, intent(in) :: k, c, il
    real(wp), intent(in) :: dst, exner
    real(wp), intent(inout) :: te(NQMAX)
    real(wp) :: tt(NQMAX), rexner
    integer :: iq, i
    rexner=1.0/exner
    do iq=1, CASIM_PT_KI3_NQ
      tt(iq)=0.0_wp
    end do
    do i=1, pl_n(il)
      do iq=1, CASIM_PT_KI3_NQ
        tt(iq)=tt(iq)+pt_prr(k, c, iq, pl_id(i, il))*dst
      end do
    end do
    tt(i_th)=(tt(i_ql)+tt(i_qr))*Lv/cp * rexner
#ifndef CASIM_GPU_FAULT_ICE_LATENT
    tt(i_th)=tt(i_th)+ &
         (tt(i_qi)+tt(i_qs)+tt(i_qg))*Ls/cp *rexner
#else
    tt(i_th)=tt(i_th)+ &
         (tt(i_qi)+tt(i_qs)+tt(i_qg))*(Ls*(1.0_wp+1.0e-6_wp))/cp *rexner   ! deliberate fault: Ls thermal term
#endif
    do iq=1, CASIM_PT_KI3_NQ
      te(iq)=te(iq)+tt(iq)
    end do
  end subroutine pt_i_sum

  !> Warm rate routine output (local pr of process id) into the slots
  subroutine pt_i_store(k, c, id, pr)
    !$acc routine seq
    integer, intent(in) :: k, c, id
    real(wp), intent(in) :: pr(NQMAX)
    integer :: iq
    do iq=1, NQMAX
      PRWS(iq, id, pr(iq))
    end do
  end subroutine pt_i_store

  !> Warm rates of the ice substep (raut, racw, racr, revp: as pt_k2a / pt_k2e) into the slots; sig = l_sigevap
  !! (evaporation.F90: dmass*dt/rain_mass > .8 where revp writes; pe(i_qv) = dmass, rain_mass = q(i_qr))
  subroutine pt_i_warm(k, c, nz, dt, rho, p, exner, th_in, q, dd, sig)
    !$acc routine seq
    integer, intent(in) :: k, c, nz
    real(wp), intent(in) :: dt, rho, p, exner, th_in
    real(wp), intent(in) :: q(NQMAX), dd(15)
    logical, intent(out) :: sig
    real(wp) :: prl(NQMAX)
    integer :: iq
    do iq=1, NQMAX
      prl(iq)=0.0_wp
    end do
    if (sw_praut) then
      call pt_raut(dt, rho, q, prl)
      call pt_i_store(k, c, i_praut%id, prl)
      do iq=1, NQMAX
        prl(iq)=0.0_wp
      end do
    end if
    if (sw_pracw) then
      call pt_racw(q, prl)
      call pt_i_store(k, c, i_pracw%id, prl)
      do iq=1, NQMAX
        prl(iq)=0.0_wp
      end do
    end if
    if (sw_pracr) then
      call pt_racr(dt, rho, q, prl)
      call pt_i_store(k, c, i_pracr%id, prl)
    end if
    sig=.false.
    if (sw_prevp) then
      call pt_k2e(k, nz, dt, rho, p, exner, th_in, q, dd(4), dd(5), dd(6), prl)
      call pt_i_store(k, c, i_prevp%id, prl)
      if (prl(i_qv)*dt/q(i_qr) > .8) sig=.true.
      if (sig) then
        CNT(48)
      end if
    end if
  end subroutine pt_i_warm

  !> Collection: iacc x9 in CASIM's order, ice_aggregation (snow), ice_breakup (snow)
  subroutine pt_i_coll1(k, c, dt, lTcold, sig, q, dd, rho, TdegK, TdegC)   ! KI1 part 1
    !$acc routine seq
    integer, intent(in) :: k, c
    real(wp), intent(in) :: dt, rho, TdegK, TdegC
    logical, intent(in) :: lTcold, sig
    real(wp), intent(in) :: q(NQMAX), dd(15)
    if (sw_piacw) call pt_i_iacc(k, c, dt, lTcold, sig, q, dd, rho, TdegK, TdegC, ice_params, cloud_params, ice_params, &
         .false.)
    if (sw_psacw) call pt_i_iacc(k, c, dt, lTcold, sig, q, dd, rho, TdegK, TdegC, snow_params, cloud_params, &
         snow_params, .false.)
    if (sw_psaci) call pt_i_iacc(k, c, dt, lTcold, sig, q, dd, rho, TdegK, TdegC, snow_params, ice_params, snow_params, &
         .false.)
  end subroutine pt_i_coll1

  subroutine pt_i_coll2(k, c, dt, lTcold, sig, q, dd, rho, TdegK, TdegC)   ! KI1 part 2
    !$acc routine seq
    integer, intent(in) :: k, c
    real(wp), intent(in) :: dt, rho, TdegK, TdegC
    logical, intent(in) :: lTcold, sig
    real(wp), intent(in) :: q(NQMAX), dd(15)
    if (sw_praci) call pt_i_iacc(k, c, dt, lTcold, sig, q, dd, rho, TdegK, TdegC, rain_params, ice_params, &
         graupel_params, .true.)
    if (sw_psacr) call pt_i_iacc(k, c, dt, lTcold, sig, q, dd, rho, TdegK, TdegC, snow_params, rain_params, &
         graupel_params, .true.)
  end subroutine pt_i_coll2

  subroutine pt_i_coll3(k, c, dt, lTcold, sig, q, dd, rho, TdegK, TdegC)   ! KI1 part 3
    !$acc routine seq
    integer, intent(in) :: k, c
    real(wp), intent(in) :: dt, rho, TdegK, TdegC
    logical, intent(in) :: lTcold, sig
    real(wp), intent(in) :: q(NQMAX), dd(15)
    if (sw_pgacw) call pt_i_iacc(k, c, dt, lTcold, sig, q, dd, rho, TdegK, TdegC, graupel_params, cloud_params, &
         graupel_params, .false.)
    if (sw_pgacr) call pt_i_iacc(k, c, dt, lTcold, sig, q, dd, rho, TdegK, TdegC, graupel_params, rain_params, &
         graupel_params, .false.)
    if (sw_pgaci) call pt_i_iacc(k, c, dt, lTcold, sig, q, dd, rho, TdegK, TdegC, graupel_params, ice_params, &
         graupel_params, .false.)
    if (sw_pgacs) call pt_i_iacc(k, c, dt, lTcold, sig, q, dd, rho, TdegK, TdegC, graupel_params, snow_params, &
         graupel_params, .false.)
    if (sw_psagg) call pt_i_sagg(k, c, dt, lTcold, q, dd, rho, TdegC)
    if (sw_psbrk) call pt_i_sbrk(k, c, lTcold, q, dd)
  end subroutine pt_i_coll3

  !> After collection: wetgrowth (rewrites gac*), hallet_mossop (reads sacw, gacw), inuc, saut, ihom_rain,
  !! ihom_droplets, idep x3, ensure_saturated (gpl_1, gpl_2: dep/sub only), melting x3 (reads acw, acr, gshd).
  !! Each routine writes its own slots, so this order gives CASIM's values.
  subroutine pt_i_thermo(k, c, dt, lTcold, sig, q, dd, rho, p, exner, TdegK, TdegC, qws0, w)
    !$acc routine seq
    integer, intent(in) :: k, c
    real(wp), intent(in) :: dt, rho, p, exner, TdegK, TdegC, qws0, w
    logical, intent(in) :: lTcold, sig
    real(wp), intent(in) :: q(NQMAX), dd(15)
    call pt_i_wetgrowth(k, c, lTcold, sig, q, dd, rho, TdegC, qws0)
    if (sw_pihal) call pt_i_hm(k, c, dt, TdegC)
    if (sw_pinuc) call pt_i_inuc(k, c, dt, lTcold, q, rho, p, exner)
    if (sw_psaut) call pt_i_saut(k, c, dt, lTcold, q, dd)
    if (sw_phomr) call pt_i_homr(k, c, dt, lTcold, sig, q, exner, rho)
    if (sw_phomc) call pt_i_homc(k, c, dt, lTcold, q, exner, rho, p, w)
    if (sw_pidep) call pt_i_idep(k, c, dt, lTcold, ice_params, q, dd, rho, p, exner, TdegK)
    if (sw_psdep) call pt_i_idep(k, c, dt, lTcold, snow_params, q, dd, rho, p, exner, TdegK)
    if (sw_pgdep) call pt_i_idep(k, c, dt, lTcold, graupel_params, q, dd, rho, p, exner, TdegK)
    if (l_idep) call pt_i_ensat(k, c, lTcold, dt, q, p, exner, 1)
    if (l_isub) call pt_i_ensat(k, c, lTcold, dt, q, p, exner, 2)
    if (sw_psmlt) call pt_i_melt(k, c, dt, snow_params, sig, q, dd, rho, TdegC, qws0)
    if (sw_pgmlt) call pt_i_melt(k, c, dt, graupel_params, sig, q, dd, rho, TdegC, qws0)
    if (sw_pimlt) call pt_i_melt(k, c, dt, ice_params, sig, q, dd, rho, TdegC, qws0)
  end subroutine pt_i_thermo

  !> ensure_positive pos1-4, sum_procs gpl_18, gpl_19, gpl_21, update_q (fixneg); dg 1-3 (column_dg_gather 0)
  subroutine pt_i_sums(k, c, dt, exner, q, qm, te, dg_on, dg1, dg2, dg3)
    !$acc routine seq
    integer, intent(in) :: k, c
    real(wp), intent(in) :: dt, exner
    real(wp), intent(in) :: qm(NQMAX)
    real(wp), intent(inout) :: q(NQMAX), te(NQMAX)
    logical, intent(in) :: dg_on
    real(wp), intent(inout) :: dg1, dg2, dg3
    if (l_pos1) call pt_i_enpos(k, c, dt, q, cloud_params, 3, 0)
    if (l_pos2) call pt_i_enpos(k, c, dt, q, ice_params, 4, 5)
    if (l_pos3) call pt_i_enpos(k, c, dt, q, rain_params, 6, 7)
    if (l_pos4) call pt_i_enpos(k, c, dt, q, snow_params, 8, 9)
    call pt_i_sum(k, c, dt, exner, 10, te)
    call pt_i_sum(k, c, dt, exner, 11, te)
    call pt_i_sum(k, c, dt, exner, 12, te)
    call pt_i_update_q(qm, q, te, .true.)
    if (dg_on) then
      dg1=0.0_wp; dg2=0.0_wp; dg3=0.0_wp
      if (sw_praut) dg1=pt_prr(k, c, rain_params%i_1m, i_praut%id)
      if (sw_pracw) dg2=pt_prr(k, c, rain_params%i_1m, i_pracw%id)
      if (sw_prevp) dg3=-1.0 * pt_prr(k, c, rain_params%i_1m, i_prevp%id)
    end if
  end subroutine pt_i_sums

  !> update_q of KI3 (ice copy only): pt_update_q of the 12-slot copy, same statements and order, slot loops bounded by
  !! CASIM_PT_KI3_NQ (see the CASIM_GPU_KI3RT note at the top). Called only from pt_i_sums.
  subroutine pt_i_update_q(qm, q, te, l_fix)
    !$acc routine seq
    real(wp), intent(in) :: qm(NQMAX), te(NQMAX)
    real(wp), intent(inout) :: q(NQMAX)
    logical, intent(in) :: l_fix
    integer :: iq
    do iq=1, CASIM_PT_KI3_NQ
      q(iq)=qm(iq)+te(iq)
    end do
    if (l_fix) then
      do iq=1, CASIM_PT_KI3_NQ
        if (iq==i_nr .and. q(iq)<=0.0) then
          if (q(iq) < 0.0 .or. q(i_qr) /= 0.0) then
            CNT(10)
          end if
          q(iq)=0.0
          q(i_qr)=0.0
        end if
        if (iq==i_nl .and. q(iq)<=0.0) then
          if (q(iq) < 0.0 .or. q(i_ql) /= 0.0) then
            CNT(9)
          end if
          q(iq)=0.0
          q(i_ql)=0.0
        end if
        if (iq==i_ni .and. q(iq)<=0.0) then
          if (q(iq) < 0.0 .or. q(i_qi) /= 0.0) then
            CNT(45)
          end if
          q(iq)=0.0
          q(i_qi)=0.0
        end if
        if (iq==i_ns .and. q(iq)<=0.0) then
          if (q(iq) < 0.0 .or. q(i_qs) /= 0.0) then
            CNT(46)
          end if
          q(iq)=0.0
          q(i_qs)=0.0
        end if
        if (iq==i_ng .and. q(iq)<=0.0) then
          if (q(iq) < 0.0 .or. q(i_qg) /= 0.0) then
            CNT(47)
          end if
          q(iq)=0.0
          q(i_qg)=0.0
        end if
      end do
    end if
  end subroutine pt_i_update_q

  !> Queries of the 5 species (q numbers may be rewritten) and their sedimentation fluxes into ws_f / ws_fo
  subroutine pt_i_qflux(k, c, nz, q, rho)
    !$acc routine seq
    integer, intent(in) :: k, c, nz
    real(wp), intent(in) :: rho
    real(wp), intent(inout) :: q(NQMAX)
    real(wp) :: dd(15)
    call pt_query(cloud_params, q, dd(1), dd(2), dd(3))
    call pt_query(rain_params, q, dd(4), dd(5), dd(6))
    call pt_query(ice_params, q, dd(7), dd(8), dd(9))
    call pt_query(snow_params, q, dd(10), dd(11), dd(12))
    call pt_query(graupel_params, q, dd(13), dd(14), dd(15))
    call pt_sedflux(cloud_params, k, nz, q, rho, dd(1), dd(2), dd(3), ws_f(k,c,1), ws_f(k,c,2), ws_fo(k,c,1), .false.)
    call pt_sedflux(rain_params, k, nz, q, rho, dd(4), dd(5), dd(6), ws_f(k,c,3), ws_f(k,c,4), ws_fo(k,c,2), .true.)
    call pt_sedflux(ice_params, k, nz, q, rho, dd(7), dd(8), dd(9), ws_f(k,c,5), ws_f(k,c,6), ws_fo(k,c,3), .false.)
    call pt_sedflux(snow_params, k, nz, q, rho, dd(10), dd(11), dd(12), ws_f(k,c,7), ws_f(k,c,8), ws_fo(k,c,4), .false.)
    call pt_sedflux(graupel_params, k, nz, q, rho, dd(13), dd(14), dd(15), ws_f(k,c,9), ws_f(k,c,10), ws_fo(k,c,5), &
         .false.)
  end subroutine pt_i_qflux

  !> sedr_1M_2M's tendency of level k for the 5 species in CASIM's order (cloud, rain, ice, snow, graupel), each with
  !! its own sum (gpl_23-27), then one update_q with fixneg; dg psedl/psedr; level-1 fluxes into pw(1:5)
  !> col_dg 9-28 at a point where nothing ran (all procs 0): -1.0 * procs (= -0) for the sublimation slots, as
  !! column_dg_gather
  subroutine pt_i_dg_reset(d)
    !$acc routine seq
    real(wp), intent(out) :: d(9:28)
    real(wp) :: pz
    integer :: i
    pz=0.0_wp
    do i=9, 28
      d(i)=0.0_wp
    end do
    d(13)=-1.0 * pz; d(21)=-1.0 * pz; d(27)=-1.0 * pz
  end subroutine pt_i_dg_reset

  !> col_dg 9-28 from the rate slots (column_dg_gather, ncall 0); sedimentation slots 15, 23, 28 are 0 here
  subroutine pt_i_dg_rates(k, c, d)
    !$acc routine seq
    integer, intent(in) :: k, c
    real(wp), intent(out) :: d(9:28)
    d(9)=pt_prr(k, c, i_qi, i_homc%id)
    d(10)=pt_prr(k, c, i_qi, i_inuc%id)
    d(11)=pt_prr(k, c, i_qi, i_idep%id)
    d(12)=pt_prr(k, c, i_qi, i_iacw%id)
    d(13)=-1.0 * pt_prr(k, c, i_qi, i_isub%id)
    d(14)=pt_prr(k, c, i_qr, i_imlt%id)
    d(15)=0.0_wp
    d(16)=pt_prr(k, c, i_qr, i_smlt%id)
    d(17)=pt_prr(k, c, i_qs, i_saut%id)
    d(18)=pt_prr(k, c, i_qs, i_saci%id)
    d(19)=pt_prr(k, c, i_qs, i_sacw%id)
    d(20)=pt_prr(k, c, i_qs, i_sacr%id)
    d(21)=-1.0 * pt_prr(k, c, i_qs, i_ssub%id)
    d(22)=pt_prr(k, c, i_qs, i_sdep%id)
    d(23)=0.0_wp
    d(24)=pt_prr(k, c, i_qg, i_gacw%id)
    d(25)=pt_prr(k, c, i_qg, i_gacs%id)
    d(26)=pt_prr(k, c, i_qr, i_gmlt%id)
    d(27)=-1.0 * pt_prr(k, c, i_qg, i_gsub%id)
    d(28)=0.0_wp
  end subroutine pt_i_dg_rates

  subroutine pt_i_sedapply(k, c, nz, dst, rho, dz, qm, q, te, dg_on, dg5, dg6, dg15, dg23, dg28, pw)
    !$acc routine seq
    integer, intent(in) :: k, c, nz
    real(wp), intent(in) :: dst, rho, dz
    real(wp), intent(in) :: qm(NQMAX)
    logical, intent(in) :: dg_on
    real(wp), intent(inout) :: q(NQMAX), te(NQMAX), dg5, dg6, dg15, dg23, dg28, pw(5)
    real(wp) :: rdz_on_rho
    rdz_on_rho=1.0/(dz*rho)
    if (sw_psedl) call pt_i_sed1(k, c, nz, cloud_params, dst, rdz_on_rho, te, dg_on, dg5, pw(1))
    if (sw_psedr) call pt_i_sed1(k, c, nz, rain_params, dst, rdz_on_rho, te, dg_on, dg6, pw(2))
    if (sw_psedi) call pt_i_sed1(k, c, nz, ice_params, dst, rdz_on_rho, te, dg_on, dg15, pw(3))
    if (sw_pseds) call pt_i_sed1(k, c, nz, snow_params, dst, rdz_on_rho, te, dg_on, dg23, pw(4))
    if (sw_psedg) call pt_i_sed1(k, c, nz, graupel_params, dst, rdz_on_rho, te, dg_on, dg28, pw(5))
    call pt_update_q(qm, q, te, .true.)
  end subroutine pt_i_sedapply

  subroutine pt_i_sed1(k, c, nz, params, dst, rdz_on_rho, te, dg_on, dgv, pwv)
    !$acc routine seq
    integer, intent(in) :: k, c, nz
    type(hydro_params), intent(in) :: params
    real(wp), intent(in) :: dst, rdz_on_rho
    real(wp), intent(inout) :: te(NQMAX), dgv, pwv
    logical, intent(in) :: dg_on
    real(wp) :: p1, p2, tt
    integer :: s, kp
    s=params%id
    kp=min(k+1, nz)
    call pt_sedrate(k, nz, real(params%c_x), rdz_on_rho, ws_f(k,c,2*s-1), ws_f(kp,c,2*s-1), ws_f(k,c,2*s), &
         ws_f(kp,c,2*s), ws_fo(k,c,s), ws_fo(kp,c,s), p1, p2)
    tt=0.0_wp
    tt=tt+p1*dst
    te(params%i_1m)=te(params%i_1m)+tt
    tt=0.0_wp
    tt=tt+p2*dst
    te(params%i_2m)=te(params%i_2m)+tt
    if (dg_on) dgv=dgv+p1
    if (k == 1) then
      if (ws_fo(k,c,s)) then
        pwv = pwv + ws_f(k,c,2*s-1)*real(params%c_x)
      else
        pwv = pwv + 0.0_wp
      end if
    end if
  end subroutine pt_i_sed1

  !> tidy_qin (mphys_tidy.F90), the ice part (resets of qi, qs, qg from their own fields; applied after ql, qr)
  subroutine pt_i_tidy_qin(q, exner)
    !$acc routine seq
    real(wp), intent(inout) :: q(NQMAX)
    real(wp), intent(in) :: exner
    logical :: qi_reset, ni_reset, qs_reset, ns_reset, qg_reset, ng_reset
    ni_reset=.false.
    ns_reset=.false.
    ng_reset=.false.
    qi_reset=q(i_qi) < 0.0 .or. (q(i_qi) < thresh_tidy(i_qi) .and. q(i_qi) > 0.0)
    if (l_2mi) then
      ni_reset=q(i_ni) < 0.0 .or. (q(i_ni) < thresh_tidy(i_ni) .and. q(i_ni) > 0.0) .or. &
           (q(i_ni) > 0.0 .and. q(i_qi) <= 0.0)
      qi_reset=qi_reset .or. (q(i_qi) > 0.0 .and. q(i_ni) <= 0.0)
    end if
    qs_reset=q(i_qs) < 0.0 .or. (q(i_qs) < thresh_tidy(i_qs) .and. q(i_qs) > 0.0)
    if (l_2ms) then
      ns_reset=q(i_ns) < 0.0 .or. (q(i_ns) < thresh_tidy(i_ns) .and. q(i_ns) > 0.0) .or. &
           (q(i_ns) > 0.0 .and. q(i_qs) <= 0.0)
      qs_reset=qs_reset .or. (q(i_qs) > 0.0 .and. q(i_ns) <= 0.0)
    end if
    qg_reset=q(i_qg) < 0.0 .or. (q(i_qg) < thresh_tidy(i_qg) .and. q(i_qg) > 0.0)
    if (l_2mg) then
      ng_reset=q(i_ng) < 0.0 .or. (q(i_ng) < thresh_tidy(i_ng) .and. q(i_ng) > 0.0) .or. &
           (q(i_ng) > 0.0 .and. q(i_qg) <= 0.0)
      qg_reset=qg_reset .or. (q(i_qg) > 0.0 .and. q(i_ng) <= 0.0)
    end if
    if (qi_reset .or. ni_reset) then
      CNT(49)
      if (l_tidy_conserve_E) q(i_th)=q(i_th)-Ls/cp*q(i_qi)/exner
      if (l_tidy_conserve_q) q(i_qv)=q(i_qv)+q(i_qi)
      q(i_qi)=0.0
      if (l_2mi) then
        q(i_ni)=0.0
      end if
    end if
    if (qs_reset .or. ns_reset) then
      CNT(50)
      if (l_tidy_conserve_E) q(i_th)=q(i_th)-Ls/cp*q(i_qs)/exner
      if (l_tidy_conserve_q) q(i_qv)=q(i_qv)+q(i_qs)
      q(i_qs)=0.0
      if (l_2ms) then
        q(i_ns)=0.0
      end if
    end if
    if (qg_reset .or. ng_reset) then
      CNT(51)
      if (l_tidy_conserve_E) q(i_th)=q(i_th)-Ls/cp*q(i_qg)/exner
      if (l_tidy_conserve_q) q(i_qv)=q(i_qv)+q(i_qg)
      q(i_qg)=0.0
      if (l_2mg) then
        q(i_ng)=0.0
      end if
    end if
  end subroutine pt_i_tidy_qin

  !> qtidy (mphys_tidy.F90), the ice part: resets of qi, qs, qg into pt (after ql and qr, as there)
  subroutine pt_i_qtidy(dt, exner, q, l_qsig, l_qsneg, pt)
    !$acc routine seq
    real(wp), intent(in) :: dt, exner
    real(wp), intent(in) :: q(NQMAX)
    logical, intent(in) :: l_qsig(NQMAX), l_qsneg(NQMAX)
    real(wp), intent(inout) :: pt(NQMAX)
    logical :: qi_reset, ni_reset, qs_reset, ns_reset, qg_reset, ng_reset
    real(wp) :: dmass, dnumber
    ni_reset=.false.
    ns_reset=.false.
    ng_reset=.false.
    qi_reset=l_qsneg(i_qi)
    if (l_2mi) then
      ni_reset=l_qsneg(i_ni) .or. (l_qsig(i_ni) .and. qi_reset)
      qi_reset=qi_reset .or. (l_qsig(i_qi) .and. ni_reset)
    end if
    qs_reset=l_qsneg(i_qs)
    if (l_2ms) then
      ns_reset=l_qsneg(i_ns) .or. (l_qsig(i_ns) .and. qs_reset)
      qs_reset=qs_reset .or. (l_qsig(i_qs) .and. ns_reset)
    end if
    qg_reset=l_qsneg(i_qg)
    if (l_2mg) then
      ng_reset=l_qsneg(i_ng) .or. (l_qsig(i_ng) .and. qg_reset)
      qg_reset=qg_reset .or. (l_qsig(i_qg) .and. ng_reset)
    end if
    ni_reset=qi_reset .and. l_qsig(i_ni)
    ns_reset=ns_reset .and. l_qsig(i_ns)
    ng_reset=ng_reset .and. l_qsig(i_ng)
    if (qi_reset .or. ni_reset) then
      CNT(41)
      dmass=q(i_qi)/dt
      pt(i_qi)=-dmass
      if (l_tidy_conserve_q) pt(i_qv)=           &
           pt(i_qv)+dmass
      if (l_tidy_conserve_E) pt(i_th)=           &
           pt(i_th)-Ls*dmass/cp/exner
      if (l_2mi) then
        dnumber=q(i_ni)/dt
        pt(i_ni)=-dnumber
      end if
    end if
    if (qs_reset .or. ns_reset) then
      CNT(42)
      dmass=q(i_qs)/dt
      pt(i_qs)=-dmass
      if (l_tidy_conserve_q) pt(i_qv)=           &
           pt(i_qv)+dmass
      if (l_tidy_conserve_E) pt(i_th)=           &
           pt(i_th)-Ls*dmass/cp/exner
      if (l_2ms) then
        dnumber=q(i_ns)/dt
        pt(i_ns)=-dnumber
      end if
    end if
    if (qg_reset .or. ng_reset) then
      CNT(43)
      dmass=q(i_qg)/dt
      pt(i_qg)=-dmass
      if (l_tidy_conserve_q)pt(i_qv)=            &
           pt(i_qv)+dmass
      if (l_tidy_conserve_E)pt(i_th)=            &
           pt(i_th)-Ls*dmass/cp/exner
      if (l_2mg) then
        dnumber=q(i_ng)/dt
        pt(i_ng)=-dnumber
      end if
    end if
  end subroutine pt_i_qtidy

end module casim_warm_pt
