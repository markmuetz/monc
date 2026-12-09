!> CASIM on the GPU, point kernels: warm CASIM (option 22000, aerosol_option=0, iopt_act=0) and ice (option 22222).
!!
!! One thread per (k, column), rates in registers, no procs array; level-parallel sedimentation. The same result as
!! microphysics_column (micro_main.F90) bit for bit on the host (cpunofma): every rate is the CASIM expression copied
!! with its kinds, the sums keep sum_procs' order, the queries happen where the reference queries. See
!! GPU_PORT.md (CASIM point kernels).
!!
!! Host-neutral: plain arrays in (CASIM levels, columns, CASIM species slots i_qv..i_nr), tendencies (per second)
!! and surface rates out, errors through mphys_flag_error (sites 90, 101, 102, 104, 106) as the column path.
!! Configuration read (never written by the kernels): mphys_switches (i_* indices, l_2mc, l_2mr, l_kk00,
!! l_preventsmall, l_inhom_revp, l_abelshipway, l_sed_icecloud_as_1m, l_sed_rain_1m, l_limit_psd, l_adjust_D0,
!! l_pos5, l_pos6, l_tidy_conserve_E/q, l_tidy_negonly, l_sed, max_step_length, max_sed_length, i_qstart, i_nstart,
!! i_m3start), thresholds (ql_small, qr_small, nl_small, nr_small, ql_tidy, qr_tidy, ss_small, thresh_tidy,
!! thresh_small), mphys_constants (Lv, cp, Rv, ka, Dv, rho0, visair, rhow, fixed_cloud_number), mphys_parameters
!! (cloud_params, rain_params, c_r, d_r, vent_1, vent_2), special (pi), process_routines (i_praut, i_pracw, i_prevp
!! %on), and this module's own process switches (pt_sw, set by casim_warm_pt_init from pswitch).
module casim_warm_pt
  use variable_precision, only: wp
  use mphys_die, only: mphys_flag_error, bad_values
  use mphys_parameters, only: hydro_params, cloud_params, rain_params, c_r, d_r, vent_1, vent_2
  use mphys_constants, only: Lv, cp, Rv, ka, Dv, rho0, visair, rhow, fixed_cloud_number
  use special, only: pi
  use mphys_switches, only: i_qv, i_th, i_ql, i_qr, i_nl, i_nr, i_qstart, i_nstart, i_m3start, ntotalq, &
       l_2mc, l_2mr, l_kk00, l_preventsmall, l_inhom_revp, l_abelshipway, l_sed_icecloud_as_1m, l_sed_rain_1m, &
       l_limit_psd, l_adjust_D0, l_pos5, l_pos6, l_tidy_conserve_E, l_tidy_conserve_q, l_tidy_negonly, l_sed, &
       max_step_length, max_sed_length, pswitch
  use thresholds, only: ql_small, qr_small, nl_small, nr_small, ql_tidy, qr_tidy, ss_small, thresh_tidy, thresh_small
  use process_routines, only: i_praut, i_pracw, i_prevp
  use lookup, only: get_slope_generic
  use qsat_funs, only: qsaturation, dqwsatdt
  implicit none
  private

  integer, parameter :: NQW=6          ! warm CASIM species slots (i_qv .. i_nr are a permutation of 1..6)
  integer, parameter :: P_AUT=1, P_ACW=2, P_ACR=3, P_EVP=4   ! gpl_18 order
  integer, parameter, public :: CASIM_PT_NCNT=20

  ! process switches (pswitch at init), on the device
  logical :: sw_praut=.false., sw_pracw=.false., sw_pracr=.false., sw_prevp=.false., sw_pcond=.false., &
       sw_psedl=.false., sw_psedr=.false., sw_tidy2=.false.
  !$acc declare create(sw_praut, sw_pracw, sw_pracr, sw_prevp, sw_pcond, sw_psedl, sw_psedr, sw_tidy2)

  ! workspace (module-owned, sized on first use; fully written every call)
  integer :: ws_nz=0, ws_nc=0
  real(wp), allocatable :: ws_q(:,:,:), ws_qm(:,:,:), ws_t(:,:,:), ws_d(:,:,:), ws_f(:,:,:), ws_pe(:,:,:)
  logical, allocatable :: ws_fo(:,:,:), ws_act(:,:)
  real(wp), allocatable :: ws_pw(:,:), ws_pc(:,:)
  !$acc declare create(ws_q, ws_qm, ws_t, ws_d, ws_f, ws_fo, ws_act, ws_pw, ws_pc, ws_pe)

  integer :: pt_cnt(CASIM_PT_NCNT)=0   ! branch counters (-DCASIM_GPU_COUNT builds)
  !$acc declare create(pt_cnt)

  public casim_warm_pt_init, casim_warm_pt_step, pt_cnt, casim_warm_pt_counts

#ifdef CASIM_GPU_COUNT
#define CNT(i) call pt_cnt_add(i)
#else
#define CNT(i)
#endif

contains

  !> Once, after CASIM's initialisation. ierr /= 0: the configuration is not covered (message in msg).
  subroutine casim_warm_pt_init(ierr, msg)
    integer, intent(out) :: ierr
    character(len=*), intent(out) :: msg
    ierr=0; msg=''
    if (ntotalq /= NQW .or. max(i_qv, i_th, i_ql, i_qr, i_nl, i_nr) > NQW .or. min(i_qv, i_th, i_ql, i_qr, i_nl, &
         i_nr) < 1 .or. i_qstart /= 1 .or. i_m3start-1 > NQW) then
      ierr=1; msg='casim_point_kernels: warm double-moment cloud and rain only (6 q slots)'; return
    end if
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
    !$acc update device(sw_praut, sw_pracw, sw_pracr, sw_prevp, sw_pcond, sw_psedl, sw_psedr, sw_tidy2)
    pt_cnt=0
    !$acc update device(pt_cnt)
  end subroutine casim_warm_pt_init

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
#endif

  subroutine ws_alloc(nz, nc)
    integer, intent(in) :: nz, nc
    if (ws_nz == nz .and. ws_nc >= nc) return
    if (allocated(ws_q)) deallocate(ws_q, ws_qm, ws_t, ws_d, ws_f, ws_fo, ws_act, ws_pw, ws_pc, ws_pe)
    allocate(ws_q(nz, nc, NQW), ws_qm(nz, nc, NQW), ws_t(nz, nc, NQW), ws_d(nz, nc, 6), ws_f(nz, nc, 4), &
         ws_fo(nz, nc, 2), ws_act(nz, nc), ws_pw(nc, 2), ws_pc(nc, 2), ws_pe(nz, nc, NQW))
    ws_nz=nz; ws_nc=nc
  end subroutine ws_alloc

  !> One CASIM call for nc columns. Arrays are present on the device (or host arrays in CPU builds).
  !! Metrics m_*(nz, nm) at CASIM levels (column c uses min(c, nm)). q_in, dq: state and source (per second) in
  !! CASIM slots; th absolute. tend out: rate per second. surf(:,1) cloud, surf(:,2) rain (= cloud + rain, as
  !! col_surf_rain). dg(nz, nc, 8): praut, pracw, -prevp, pcond, psedl, psedr, dth_ce, dqv_ce (when dg_on).
  !! Columns 1..nc of arrays declared with ncd columns. mask_mode 0: per-point mask; 1: all points. nact: active points summed over substeps (count_act).
  subroutine casim_warm_pt_step(nz, nc, ncd, nm, dt, m_rho, m_p, m_exner, m_dz, q_in, dq, tend, surf, dg_on, dg, &
       mask_mode, ws_nan, count_act, nact)
    integer, intent(in) :: nz, nc, ncd, nm, mask_mode   ! ncd: declared column extent of the arrays (>= nc)
    real(wp), intent(in) :: dt
    real(wp), intent(in) :: m_rho(nz, nm), m_p(nz, nm), m_exner(nz, nm), m_dz(nz, nm)
    real(wp), intent(in) :: q_in(nz, ncd, NQW), dq(nz, ncd, NQW)
    real(wp), intent(inout) :: tend(nz, ncd, NQW), surf(ncd, 2)
    logical, intent(in) :: dg_on, ws_nan, count_act
    real(wp), intent(inout) :: dg(nz, ncd, 8)
    integer, intent(out) :: nact
    integer :: nsubsteps, nsubseds, n, nsed, c, k, iq, mc, na
    ! CASIM_PT_ACTUALS: every scalar actual of a procedure call inside a kernel is a loop index, an array element, a
    ! constant or a loop-private variable (stl, sdl, keep1, dgl, nzl, dgo, mml). Three nvfortran 25.7 defects:
    ! (1) -acc=multicore passes a local of this routine by reference into a called procedure as 0 (firstprivate does
    ! not help); (2) the -O2 inliner loses VALUE dummies of an inlined routine that passes them on in a call, so the
    ! pt_* routines must not use VALUE dummies either; (3) -acc=multicore passes a DUMMY of this routine that is used
    ! directly in one parallel region and passed to a procedure in another as an uninitialised temporary (dg_on: all
    ! dg zero). Do not "simplify" the loop-private copies away or add VALUE.
    real(wp) :: step_length, sed_length, qnan, stl, sdl
    logical :: keep1, dgo
    integer :: nzl, mml
    real(wp) :: dgl(8)
    real :: inv_allsubs
    real(wp) :: q(NQW), qm(NQW), te(NQW), qi(NQW), dd(6), ff(4), pe(NQW), pw1, pw2
    logical :: fo(2), act, lastsed

    nsubsteps=max(1, ceiling(dt/max_step_length))
    step_length=dt/nsubsteps
    nsubseds=max(1, ceiling(step_length/max_sed_length))
    sed_length=step_length/nsubseds
    inv_allsubs = 1.0 / real( nsubseds * nsubsteps)
    call ws_alloc(nz, nc)
    nact=0

    if (ws_nan) then
      qnan=transfer(-2251799813685248_8, 1.0_wp)   ! quiet NaN
      !$acc parallel loop collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq)
      do c=1, nc
        do k=1, nz
          do iq=1, NQW
            ws_q(k,c,iq)=qnan; ws_qm(k,c,iq)=qnan; ws_t(k,c,iq)=qnan; ws_d(k,c,iq)=qnan; ws_pe(k,c,iq)=qnan
          end do
          ws_f(k,c,1)=qnan; ws_f(k,c,2)=qnan; ws_f(k,c,3)=qnan; ws_f(k,c,4)=qnan
          ws_fo(k,c,1)=.true.; ws_fo(k,c,2)=.true.; ws_act(k,c)=.true.
          if (k == 1) then
            ws_pw(c,1)=qnan; ws_pw(c,2)=qnan; ws_pc(c,1)=qnan; ws_pc(c,2)=qnan
          end if
        end do
      end do
    end if

    ! K0: qmod, tidy_qin, first queries (on qmod), state, tendency accumulators, passive check
    !$acc parallel loop collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, qm, dd)
    do c=1, nc
      do k=1, nz
        mc=min(c, nm)
        nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
        do iq=1, NQW
          qm(iq)=q_in(k,c,iq)+dt*dq(k,c,iq)
        end do
        call pt_tidy_qin(qm, m_exner(k,mc))
        call pt_query(cloud_params, qm, dd(1), dd(2), dd(3))
        call pt_query(rain_params, qm, dd(4), dd(5), dd(6))
        do iq=1, NQW
          ws_qm(k,c,iq)=qm(iq); ws_q(k,c,iq)=qm(iq); ws_t(k,c,iq)=0.0_wp
        end do
        do iq=1, 6
          ws_d(k,c,iq)=dd(iq)
        end do
        if (pt_qws(k, nzl, q_in(k,c,i_th), m_exner(k,mc), m_p(k,mc)) == 0.0) call mphys_flag_error(bad_values, 90)
        if (k == 1) then
          ws_pc(c,1)=0.0; ws_pc(c,2)=0.0
        end if
      end do
    end do

    do n=1, nsubsteps
      ! K1: mask; flux 0 and flags false where K2 does not run; dg rates of the substep reset; precip_w reset
      na=0
      !$acc parallel loop collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q) reduction(+:na)
      do c=1, nc
        do k=1, nz
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, NQW
            q(iq)=ws_q(k,c,iq)
          end do
          act=pt_active(q, m_exner(k,mc), m_p(k,mc), mml)
#ifdef CASIM_GPU_COUNT
          if (n > 1 .and. act .and. .not. ws_act(k,c)) then
            CNT(18)
          end if
#endif
          ws_act(k,c)=act
          if (act) na=na+1
          if (.not. act) then
            ws_f(k,c,1)=0.0_wp; ws_f(k,c,2)=0.0_wp; ws_f(k,c,3)=0.0_wp; ws_f(k,c,4)=0.0_wp
            ws_fo(k,c,1)=.false.; ws_fo(k,c,2)=.false.
          end if
          ! dg elements through loop-private copies (see CASIM_PT_ACTUALS)
          if (dgo) then
            dgl(1)=dg(k,c,1); dgl(2)=dg(k,c,2); dgl(3)=dg(k,c,3); dgl(4)=dg(k,c,4); dgl(5)=dg(k,c,5); dgl(6)=dg(k,c,6)
            call pt_dg_reset(dgl(1), dgl(2), dgl(3), dgl(4), dgl(5), dgl(6))
            dg(k,c,1)=dgl(1); dg(k,c,2)=dgl(2); dg(k,c,3)=dgl(3); dg(k,c,4)=dgl(4); dg(k,c,5)=dgl(5); dg(k,c,6)=dgl(6)
          end if
          if (k == 1) then
            ws_pw(c,1)=0.0; ws_pw(c,2)=0.0
          end if
        end do
      end do
      if (count_act) nact=nact+na

#ifdef CASIM_GPU_FUSED
      ! K2 (fused variant, -DCASIM_GPU_FUSED): the point kernel (active points)
      !$acc parallel loop collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q, qm, te, dd, ff, fo, pe)
      do c=1, nc
        do k=1, nz
          if (.not. ws_act(k,c)) cycle
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, NQW
            q(iq)=ws_q(k,c,iq); qm(iq)=ws_qm(k,c,iq); te(iq)=ws_t(k,c,iq)
          end do
          if (n == 1) then
            do iq=1, 6
              dd(iq)=ws_d(k,c,iq)
            end do
          else   ! the reference's query at the end of substep n-1
            call pt_query(cloud_params, q, dd(1), dd(2), dd(3))
            call pt_query(rain_params, q, dd(4), dd(5), dd(6))
          end if
          stl=step_length   ! loop-private copy, see CASIM_PT_ACTUALS
          call pt_k2e(k, nzl, stl, m_rho(k,mc), m_p(k,mc), m_exner(k,mc), q_in(k,c,i_th), q, &
               dd(4), dd(5), dd(6), pe)
          stl=step_length   ! loop-private copy, see CASIM_PT_ACTUALS
          ! dg elements through loop-private copies (see CASIM_PT_ACTUALS)
          dgl(1)=dg(k,c,1); dgl(2)=dg(k,c,2); dgl(3)=dg(k,c,3)
          call pt_k2a(stl, m_rho(k,mc), m_exner(k,mc), q, qm, te, pe, dgo, dgl(1), dgl(2), dgl(3))
          dg(k,c,1)=dgl(1); dg(k,c,2)=dgl(2); dg(k,c,3)=dgl(3)
          stl=step_length   ! loop-private copy, see CASIM_PT_ACTUALS
          ! dg elements through loop-private copies (see CASIM_PT_ACTUALS)
          dgl(4)=dg(k,c,4)
          call pt_k2b(stl, m_p(k,mc), m_exner(k,mc), q, qm, te, dgo, dgl(4))
          dg(k,c,4)=dgl(4)
          call pt_query(cloud_params, q, dd(1), dd(2), dd(3))
          call pt_query(rain_params, q, dd(4), dd(5), dd(6))
          call pt_sedflux(cloud_params, k, nzl, q, m_rho(k,mc), dd(1), dd(2), dd(3), ff(1), ff(2), fo(1), .false.)
          call pt_sedflux(rain_params, k, nzl, q, m_rho(k,mc), dd(4), dd(5), dd(6), ff(3), ff(4), fo(2), .true.)
          do iq=1, NQW
            ws_q(k,c,iq)=q(iq); ws_t(k,c,iq)=te(iq)
          end do
          ws_f(k,c,1)=ff(1); ws_f(k,c,2)=ff(2); ws_f(k,c,3)=ff(3); ws_f(k,c,4)=ff(4)
          ws_fo(k,c,1)=fo(1); ws_fo(k,c,2)=fo(2)
        end do
      end do
#else
      ! K2 split (default): K2e queries (n>1) and the rain evaporation rate; K2a other rates, ensure_positive, sum;
      ! K2b condevp + sum; K2c queries + sedimentation fluxes. q, the tendency accumulators and the evaporation rate go
      ! through ws between the stages (same operations, same order).
      !$acc parallel loop collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q, dd, pe)
      do c=1, nc
        do k=1, nz
          if (.not. ws_act(k,c)) cycle
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, NQW
            q(iq)=ws_q(k,c,iq)
          end do
          if (n == 1) then
            dd(4)=ws_d(k,c,4); dd(5)=ws_d(k,c,5); dd(6)=ws_d(k,c,6)
          else   ! the reference's query at the end of substep n-1 (limit_psd may rewrite numbers)
            call pt_query(cloud_params, q, dd(1), dd(2), dd(3))
            call pt_query(rain_params, q, dd(4), dd(5), dd(6))
          end if
          stl=step_length   ! loop-private copy, see CASIM_PT_ACTUALS
          call pt_k2e(k, nzl, stl, m_rho(k,mc), m_p(k,mc), m_exner(k,mc), q_in(k,c,i_th), q, &
               dd(4), dd(5), dd(6), pe)
          do iq=1, NQW
            ws_q(k,c,iq)=q(iq); ws_pe(k,c,iq)=pe(iq)
          end do
        end do
      end do
      !$acc parallel loop collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q, qm, te, pe)
      do c=1, nc
        do k=1, nz
          if (.not. ws_act(k,c)) cycle
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, NQW
            q(iq)=ws_q(k,c,iq); qm(iq)=ws_qm(k,c,iq); te(iq)=ws_t(k,c,iq); pe(iq)=ws_pe(k,c,iq)
          end do
          stl=step_length   ! loop-private copy, see CASIM_PT_ACTUALS
          ! dg elements through loop-private copies (see CASIM_PT_ACTUALS)
          dgl(1)=dg(k,c,1); dgl(2)=dg(k,c,2); dgl(3)=dg(k,c,3)
          call pt_k2a(stl, m_rho(k,mc), m_exner(k,mc), q, qm, te, pe, dgo, dgl(1), dgl(2), dgl(3))
          dg(k,c,1)=dgl(1); dg(k,c,2)=dgl(2); dg(k,c,3)=dgl(3)
          do iq=1, NQW
            ws_q(k,c,iq)=q(iq); ws_t(k,c,iq)=te(iq)
          end do
        end do
      end do
      !$acc parallel loop collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q, qm, te)
      do c=1, nc
        do k=1, nz
          if (.not. ws_act(k,c)) cycle
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, NQW
            q(iq)=ws_q(k,c,iq); qm(iq)=ws_qm(k,c,iq); te(iq)=ws_t(k,c,iq)
          end do
          stl=step_length   ! loop-private copy, see CASIM_PT_ACTUALS
          ! dg elements through loop-private copies (see CASIM_PT_ACTUALS)
          dgl(4)=dg(k,c,4)
          call pt_k2b(stl, m_p(k,mc), m_exner(k,mc), q, qm, te, dgo, dgl(4))
          dg(k,c,4)=dgl(4)
          do iq=1, NQW
            ws_q(k,c,iq)=q(iq); ws_t(k,c,iq)=te(iq)
          end do
        end do
      end do
      !$acc parallel loop collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q, dd)
      do c=1, nc
        do k=1, nz
          if (.not. ws_act(k,c)) cycle
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, NQW
            q(iq)=ws_q(k,c,iq)
          end do
          call pt_query(cloud_params, q, dd(1), dd(2), dd(3))
          call pt_query(rain_params, q, dd(4), dd(5), dd(6))
          call pt_sedflux(cloud_params, k, nzl, q, m_rho(k,mc), dd(1), dd(2), dd(3), ws_f(k,c,1), ws_f(k,c,2), &
               ws_fo(k,c,1), .false.)
          call pt_sedflux(rain_params, k, nzl, q, m_rho(k,mc), dd(4), dd(5), dd(6), ws_f(k,c,3), ws_f(k,c,4), &
               ws_fo(k,c,2), .true.)
          ws_q(k,c,i_nl)=q(i_nl); ws_q(k,c,i_nr)=q(i_nr)
        end do
      end do
#endif

      if (l_sed) then
        do nsed=1, nsubseds
          if (nsed > 1) then
            ! K3a: queries on q (all points) and the fluxes
            !$acc parallel loop collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q, dd)
            do c=1, nc
              do k=1, nz
                mc=min(c, nm)
                nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
                do iq=1, NQW
                  q(iq)=ws_q(k,c,iq)
                end do
                call pt_query(cloud_params, q, dd(1), dd(2), dd(3))
                call pt_query(rain_params, q, dd(4), dd(5), dd(6))
                call pt_sedflux(cloud_params, k, nzl, q, m_rho(k,mc), dd(1), dd(2), dd(3), ws_f(k,c,1), ws_f(k,c,2), &
                     ws_fo(k,c,1), .false.)
                call pt_sedflux(rain_params, k, nzl, q, m_rho(k,mc), dd(4), dd(5), dd(6), ws_f(k,c,3), ws_f(k,c,4), &
                     ws_fo(k,c,2), .true.)
                ws_q(k,c,i_nl)=q(i_nl); ws_q(k,c,i_nr)=q(i_nr)
              end do
            end do
          end if
          lastsed = nsed == nsubseds
          ! K3b: apply (reads flux and flags at k+1 only)
          !$acc parallel loop collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q, qm, te, pw1, pw2)
          do c=1, nc
            do k=1, nz
              mc=min(c, nm)
              nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
              do iq=1, NQW
                qm(iq)=ws_qm(k,c,iq); te(iq)=ws_t(k,c,iq)
              end do
              pw1=0.0_wp; pw2=0.0_wp
              if (k == 1) then
                pw1=ws_pw(c,1); pw2=ws_pw(c,2)
              end if
              sdl=sed_length   ! loop-private copy, see CASIM_PT_ACTUALS
              ! dg elements through loop-private copies (see CASIM_PT_ACTUALS)
              dgl(5)=dg(k,c,5); dgl(6)=dg(k,c,6)
              call pt_sedapply(k, nzl, sdl, m_rho(k,mc), m_dz(k,mc), ws_f(k,c,1), ws_f(min(k+1,nz),c,1), &
                   ws_f(k,c,2), ws_f(min(k+1,nz),c,2), ws_f(k,c,3), ws_f(min(k+1,nz),c,3), ws_f(k,c,4), &
                   ws_f(min(k+1,nz),c,4), ws_fo(k,c,1), ws_fo(min(k+1,nz),c,1), ws_fo(k,c,2), ws_fo(min(k+1,nz),c,2), &
                   qm, q, te, dgo, dgl(5), dgl(6), pw1, pw2)
              dg(k,c,5)=dgl(5); dg(k,c,6)=dgl(6)
              if (k == 1) then   ! level-1 precipitation accumulators: only the k = 1 thread touches ws_pw
                ws_pw(c,1)=pw1; ws_pw(c,2)=pw2
              end if
#ifdef CASIM_GPU_DEBUG
              if (.not. all(abs(te) < huge(1.0_wp))) print '(A,3I6,6ES12.4,/,6ES12.4)', 'CASIMPT_DBG K3b', k, c, mc, te, &
                   m_rho(k,mc), m_dz(k,mc), ws_f(k,c,3), ws_f(min(k+1,nz),c,3), qm(i_qr), dt
#endif
              do iq=1, NQW
                ws_q(k,c,iq)=q(iq); ws_t(k,c,iq)=te(iq)
              end do
              if (k == 1 .and. lastsed) then
                ws_pc(c,1)=ws_pc(c,1)+ws_pw(c,1)
                ws_pc(c,2)=ws_pc(c,2)+ws_pw(c,2)
              end if
            end do
          end do
        end do
      else
        !$acc parallel loop default(present)
        do c=1, nc
          ws_pc(c,1)=ws_pc(c,1)+ws_pw(c,1)
          ws_pc(c,2)=ws_pc(c,2)+ws_pw(c,2)
        end do
      end if
    end do

    ! K4a: query of the last substep (nsubsteps>1, before tidy2) and qtidy(tidy2), its sum and update_q
    if (nsubsteps > 1 .or. sw_tidy2) then
      !$acc parallel loop collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q, qm, te, dd)
      do c=1, nc
        do k=1, nz
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, NQW
            q(iq)=ws_q(k,c,iq); qm(iq)=ws_qm(k,c,iq); te(iq)=ws_t(k,c,iq)
          end do
          if (nsubsteps > 1) then
            call pt_query(cloud_params, q, dd(1), dd(2), dd(3))
            call pt_query(rain_params, q, dd(4), dd(5), dd(6))
          end if
          stl=step_length   ! loop-private copy, see CASIM_PT_ACTUALS
          if (sw_tidy2) call pt_qtidy(stl, m_exner(k,mc), q, qm, te)
          do iq=1, NQW
            ws_q(k,c,iq)=q(iq); ws_t(k,c,iq)=te(iq)
          end do
        end do
      end do
    end if

    ! K4b: final tendency, surface rates, dg cond/evap
    !$acc parallel loop collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, keep1, qm, te, qi)
    do c=1, nc
      do k=1, nz
        mc=min(c, nm)
        nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
        do iq=1, NQW
          qm(iq)=ws_qm(k,c,iq); te(iq)=ws_t(k,c,iq); qi(iq)=q_in(k,c,iq)
        end do
        do iq=1, NQW
          te(iq)=te(iq)+qm(iq)- qi(iq)-dq(k,c,iq)*dt
          te(iq)=te(iq)/dt
          tend(k,c,iq)=te(iq)
        end do
#ifdef CASIM_GPU_DEBUG
        if (.not. all(abs(te) < huge(1.0_wp))) print '(A,2I6,6ES12.4,/,6ES12.4,/,6ES12.4,/,ES12.4)', 'CASIMPT_DBG K4', k, c, &
             te, qm, qi, dt
#endif
        if (k == 1) then
          ws_pc(c,1) = ws_pc(c,1) * inv_allsubs
          ws_pc(c,2) = ws_pc(c,2) * inv_allsubs
          ws_pc(c,2) = ws_pc(c,1) + ws_pc(c,2)
          surf(c,1)=ws_pc(c,1); surf(c,2)=ws_pc(c,2)
        end if
        keep1=nsubsteps == 1 .and. nsubseds == 1   ! loop-private actual (see stl)
        ! dg elements through loop-private copies (see CASIM_PT_ACTUALS)
        if (dgo) then
          dgl(4)=dg(k,c,4); dgl(7)=dg(k,c,7); dgl(8)=dg(k,c,8)
          call pt_dg_cond(keep1, dgl(4), 1.0_wp/m_exner(k,mc), &
               dgl(7), dgl(8))
          dg(k,c,4)=dgl(4); dg(k,c,7)=dgl(7); dg(k,c,8)=dgl(8)
        end if
      end do
    end do
  end subroutine casim_warm_pt_step

  ! ---------------------------------------------------------------------------------------------- point routines

  !> qws as set_passive_column (theta of the input state; qws(nz)=1e-8)
  real(wp) function pt_qws(k, nz, th_in, exner, p)
    !$acc routine seq
    integer, intent(in) :: k, nz
    real(wp), intent(in) :: th_in, exner, p
    real(wp) :: TdegK
    TdegK=th_in*exner
    pt_qws=qsaturation(TdegK, p/100.0)
    if (k == nz) pt_qws=1.0e-8
  end function pt_qws

  !> Mask: any condensate or number, or near saturation (a superset of every K2 gate)
  logical function pt_active(q, exner, p, mask_mode)
    !$acc routine seq
    real(wp), intent(in) :: exner, p
    real(wp), intent(in) :: q(NQW)
    integer, intent(in) :: mask_mode
    real(wp) :: qs
    if (mask_mode == 1) then
      pt_active=.true.; return
    end if
    pt_active = q(i_ql) /= 0.0_wp .or. q(i_qr) /= 0.0_wp .or. q(i_nl) /= 0.0_wp .or. q(i_nr) /= 0.0_wp
#ifndef CASIM_GPU_FAULT_ACTIVE_SAT
    if (.not. pt_active) then
      qs=qsaturation(q(i_th)*exner, p/100.0)
      if (qs /= 0.0_wp) pt_active = q(i_qv)/qs > 1.0_wp - 2.0_wp*ss_small
    end if
#endif
  end function pt_active

  subroutine pt_dg_reset(d1, d2, d3, d4, d5, d6)
    !$acc routine seq
    real(wp), intent(out) :: d1, d2, d3, d4, d5, d6
    real(wp) :: pz
    pz=0.0_wp
    d1=0.0_wp; d2=0.0_wp; d3=0.0_wp; d4=0.0_wp; d5=0.0_wp; d6=0.0_wp
    if (sw_prevp) d3=-1.0 * pz    ! column_dg_gather: -1.0 * procs (= -0 where nothing ran)
  end subroutine pt_dg_reset

  !> col_dg 7-8 (microphysics_column end): the i_cond rate left in procs (zero after zero_procs with substeps)
  subroutine pt_dg_cond(l_keep, pcond, rexner, d7, d8)
    !$acc routine seq
    logical, intent(in) :: l_keep
    real(wp), intent(in) :: pcond, rexner
    real(wp), intent(out) :: d7, d8
    real(wp) :: pc
    pc=0.0_wp
    if (l_keep) pc=pcond
    d7=pc * Lv/cp * rexner
    d8=-(pc)
  end subroutine pt_dg_cond

  !> tidy_qin (mphys_tidy.F90), warm, called without l_negonly: qin_thresh = thresh_tidy
  subroutine pt_tidy_qin(q, exner)
    !$acc routine seq
    real(wp), intent(inout) :: q(NQW)
    real(wp), intent(in) :: exner
    logical :: ql_reset, nl_reset, qr_reset, nr_reset
    nl_reset=.false.
    nr_reset=.false.
    ql_reset=q(i_ql) < 0.0 .or. (q(i_ql) < thresh_tidy(i_ql) .and. q(i_ql) >0)
    if (l_2mc) then
      nl_reset=q(i_nl) < 0.0 .or. (q(i_nl) < thresh_tidy(i_nl) .and. q(i_nl) >0) .or. &
           (q(i_nl) > 0.0 .and. q(i_ql) <= 0.0)
      ql_reset=ql_reset .or. (q(i_ql) > 0.0 .and. q(i_nl) <= 0.0)
    end if
    qr_reset=q(i_qr) < 0.0 .or. (q(i_qr) < thresh_tidy(i_qr) .and. q(i_qr) > 0.0)
    if (l_2mr) then
      nr_reset=q(i_nr) < 0.0 .or. (q(i_nr) < thresh_tidy(i_nr) .and. q(i_nr) > 0.0) .or. &
           (q(i_nr) > 0.0 .and. q(i_qr) <= 0.0)
      qr_reset=qr_reset .or. (q(i_qr) > 0.0 .and. q(i_nr) <= 0.0)
    end if
    if (ql_reset .or. nl_reset) then
      CNT(1)
      if (l_tidy_conserve_E) q(i_th)=q(i_th)-Lv/cp*q(i_ql)/exner
      if (l_tidy_conserve_q) q(i_qv)=q(i_qv)+q(i_ql)
      q(i_ql)=0.0
      if (l_2mc) then
        q(i_nl)=0.0
      end if
    end if
    if (qr_reset .or. nr_reset) then
      CNT(2)
      if (l_tidy_conserve_E) q(i_th)=q(i_th)-Lv/cp*q(i_qr)/exner
      if (l_tidy_conserve_q) q(i_qv)=q(i_qv)+q(i_qr)
      q(i_qr)=0.0
      if (l_2mr) then
        q(i_nr)=0.0
      end if
    end if
  end subroutine pt_tidy_qin

  !> query_distributions (distributions.F90) for one point, 2-moment, cf=1, not l_kfsm: n0, lam, mu; limit_psd
  !! may rewrite the number in q
  subroutine pt_query(params, q, n0, lam, mu)
    !$acc routine seq
    type(hydro_params), intent(in) :: params
    real(wp), intent(inout) :: q(NQW)
    real(wp), intent(out) :: n0, lam, mu
    integer :: i1, i2
    real(wp) :: alpha, D0, cf, q1_in, m2_in, m1, m2
    i1=params%i_1m
    i2=params%i_2m
    lam=0.0
    mu=0.0
    n0=0.0
    m1=q(i1)/params%c_x
    m2=q(i2)
    cf=1.0
    q1_in=q(i1) / cf
    m2_in=m2 / cf
    if (q(i1) > 0.0) then
      call get_slope_generic(params, n0, lam, mu, q1_in, m2_in)
    end if
    if (l_limit_psd .and. params%l_2m) then
      if (l_adjust_D0) then
        if (q(i1) .gt. 0.0) then
          D0=(1+mu)/lam
          if (D0 > params%Dmax) then
            CNT(3+2*(params%id-1))
            alpha=D0/params%Dmax
            lam=alpha*lam
            n0=alpha**(params%p1)*n0
            q(i2)=n0*cf  !grid mean
          end if
          if (D0 < params%Dmin) then
            CNT(4+2*(params%id-1))
            alpha=D0/params%Dmin
            lam=alpha*lam
            n0=alpha**(params%p1)*n0
            q(i2)=n0  *cf  !grid mean
          end if
        end if
      end if
    end if
    if ( m1 > 0.0 ) then
      if (params % l_1m .and. lam <= 0.0) call mphys_flag_error(bad_values, 101)
      if (params % l_2m .and. n0 <= 0.0) call mphys_flag_error(bad_values, 102)
    end if
  end subroutine pt_query

  !> Rain evaporation rate of a point (revp with ventilation), from q before the substep's processes
  subroutine pt_k2e(k, nz, dt, rho, p, exner, th_in, q, n0r, lamr, mur, pe)
    !$acc routine seq
    integer, intent(in) :: k, nz
    real(wp), intent(in) :: dt, rho, p, exner, th_in, n0r, lamr, mur
    real(wp), intent(in) :: q(NQW)
    real(wp), intent(out) :: pe(NQW)
    real(wp) :: TdegK, qws
    integer :: iq
    TdegK=th_in*exner
    qws=pt_qws(k, nz, th_in, exner, p)
    do iq=1, NQW
      pe(iq)=0.0_wp
    end do
    if (sw_prevp) call pt_revp(dt, rho, TdegK, qws, q, n0r, lamr, mur, pe)
  end subroutine pt_k2e

  !> One process substep of a point, part a: rates (evaporation from pt_k2e), ensure_positive, the gpl_18 sum,
  !> update_q (fixneg); dg 1-3
  subroutine pt_k2a(dt, rho, exner, q, qm, te, pe, dg_on, dg1, dg2, dg3)
    !$acc routine seq
    real(wp), intent(in) :: dt, rho, exner
    real(wp), intent(in) :: pe(NQW)
    real(wp), intent(inout) :: q(NQW), te(NQW)
    real(wp), intent(in) :: qm(NQW)
    logical, intent(in) :: dg_on
    real(wp), intent(inout) :: dg1, dg2, dg3
    real(wp) :: pr(NQW, 4), tt(NQW), rexner
    integer :: iq, i
    rexner=1.0/exner
    do i=1, 4
      do iq=1, NQW
        pr(iq, i)=0.0_wp
      end do
    end do
    if (sw_praut) call pt_raut(dt, rho, q, pr(:, P_AUT))
    if (sw_pracw) call pt_racw(q, pr(:, P_ACW))
    if (sw_pracr) call pt_racr(dt, rho, q, pr(:, P_ACR))
    do iq=1, NQW
      pr(iq, P_EVP)=pe(iq)
    end do
    if (sw_praut .and. sw_pracw) then
      if (l_pos5) call pt_ensure_positive(dt, q, pr, cloud_params, .false.)
    end if
    if (sw_prevp) then
      if (l_pos6) call pt_ensure_positive(dt, q, pr, rain_params, .true.)
    end if
    ! sum_procs gpl_18 (praut, pracw, pracr, prevp), thermal exchange
    do iq=1, NQW
      tt(iq)=0.0_wp
      do i=1, 4
        tt(iq)=tt(iq)+pr(iq, i)*dt
      end do
    end do
    tt(i_th)=(tt(i_ql)+tt(i_qr))*Lv/cp * rexner
    do iq=1, NQW
      te(iq)=te(iq)+tt(iq)
    end do
    call pt_update_q(qm, q, te, .true.)
    if (dg_on) then   ! column_dg_gather(ic, 0), slots 1-3
      dg1=0.0_wp; dg2=0.0_wp; dg3=0.0_wp
      if (sw_praut) dg1=pr(rain_params%i_1m, P_AUT)
      if (sw_pracw) dg2=pr(rain_params%i_1m, P_ACW)
      if (sw_prevp) dg3=-1.0 * pr(rain_params%i_1m, P_EVP)
    end if
  end subroutine pt_k2a

  !> Part b: condevp (+activation), the gpl_22 sum, update_q (fixneg); dg 4
  subroutine pt_k2b(dt, p, exner, q, qm, te, dg_on, dg4)
    !$acc routine seq
    real(wp), intent(in) :: dt, p, exner
    real(wp), intent(in) :: qm(NQW)
    real(wp), intent(inout) :: q(NQW), te(NQW)
    logical, intent(in) :: dg_on
    real(wp), intent(inout) :: dg4
    real(wp) :: pc(NQW), tt(NQW), rexner
    integer :: iq
    rexner=1.0/exner
    do iq=1, NQW
      pc(iq)=0.0_wp
    end do
    if (sw_pcond) then
      call pt_condevp(dt, p, exner, q, pc)
      do iq=1, NQW
        tt(iq)=0.0_wp
        tt(iq)=tt(iq)+pc(iq)*dt
      end do
      tt(i_th)=(tt(i_ql)+tt(i_qr))*Lv/cp * rexner
      do iq=1, NQW
        te(iq)=te(iq)+tt(iq)
      end do
      call pt_update_q(qm, q, te, .true.)
    end if
    if (dg_on) then
      dg4=0.0_wp
      if (sw_pcond) dg4=pc(cloud_params%i_1m)
    end if
  end subroutine pt_k2b

  !> update_q (micro_main.F90): q = qmod + tend, then (l_fixneg) non-positive numbers zero number and mass
  subroutine pt_update_q(qm, q, te, l_fix)
    !$acc routine seq
    real(wp), intent(in) :: qm(NQW), te(NQW)
    real(wp), intent(inout) :: q(NQW)
    logical, intent(in) :: l_fix
    integer :: iq
    do iq=1, NQW
      q(iq)=qm(iq)+te(iq)
    end do
    if (l_fix) then
      do iq=1, NQW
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
      end do
    end if
  end subroutine pt_update_q

  !> raut (autoconversion.F90), cf=1, not l_rp2_casim
  subroutine pt_raut(dt, rho, q, pr)
    !$acc routine seq
    real(wp), intent(in) :: dt, rho
    real(wp), intent(in) :: q(NQW)
    real(wp), intent(inout) :: pr(NQW)
    real(wp) :: dmass, dnumber1, dnumber2, cloud_mass, cloud_number, mu_qc, cf_liquid
    cf_liquid = 1.0_wp
    cloud_mass=q(i_ql)/cf_liquid
    if (l_2mc) then
      cloud_number=q(i_nl)/cf_liquid
    else
      cloud_number=fixed_cloud_number
    end if
    if (cloud_mass *cf_liquid> ql_small .and. &
         cloud_number * cf_liquid > nl_small) then
      if (l_kk00) then
         dmass = 1350.*cloud_mass**2.47*  &
              (cloud_number/1.e6*rho)**(-1.79)
      else
         dmass = 7.98e10*cloud_mass**4.22*  &
              (cloud_number/1.e6*rho)**(-3.01)
      endif
      dmass=min(.25*cloud_mass/dt, dmass)
      if (l_preventsmall .and. dmass < qr_small) dmass=0.0
#ifdef CASIM_GPU_FAULT_RAUT
      dmass=dmass*(1.0_wp+1.0e-6_wp)   ! deliberate fault: point rate
#endif
      if (l_2mc) dnumber1=dmass/(cloud_mass/cloud_number)
      mu_qc=min(15.0_wp, (1000.0E6/cloud_number + 2.0))
      if (l_2mr) dnumber2=dmass/(rain_params%c_x*(mu_qc/3.0)*(50.0E-6)**3)
          if (dnumber2 > dnumber1) Then
             dnumber2 = dnumber1
          endif
      dmass=dmass*cf_liquid
      dnumber1=dnumber1*cf_liquid
      dnumber2=dnumber2*cf_liquid
      pr(i_ql)=-dmass
      pr(i_qr)=dmass
      if (cloud_params%l_2m) then
        pr(i_nl)=-dnumber1
      end if
      if (rain_params%l_2m) then
        pr(i_nr)=dnumber2
      end if
    end if
  end subroutine pt_raut

  !> racw (accretion.F90), KK (l_kk_acw), cf=1
  subroutine pt_racw(q, pr)
    !$acc routine seq
    real(wp), intent(in) :: q(NQW)
    real(wp), intent(inout) :: pr(NQW)
    real(wp) :: dmass, dnumber, cloud_mass, cloud_number, rain_mass, cf_liquid, cf_rain
    cf_liquid=1.0_wp
    cf_rain=1.0_wp
    cloud_mass = q(i_ql) / cf_liquid
    rain_mass = q(i_qr) / cf_rain
    if (l_2mc ) then
      cloud_number=q(i_nl) / cf_liquid
    else
      cloud_number=fixed_cloud_number / cf_liquid
    end if
    if (cloud_mass*cf_liquid > ql_small .and. rain_mass*cf_rain > qr_small) then
      if (l_kk00) then
        dmass = MIN(0.9*cloud_mass, 67.0*(cloud_mass*rain_mass)**1.15)
      else
        dmass = min(0.9*cloud_mass, 8.53*(cloud_mass**1.05)*(rain_mass)**0.98)
      endif
      if (l_preventsmall .and. dmass < qr_small) dmass=0.0
      if (l_2mc) dnumber=dmass/(cloud_mass/cloud_number)
      pr(i_ql)=-dmass
      pr(i_qr)=dmass
      if (l_2mc) then
        pr(i_nl)=-dnumber
      end if
    end if
  end subroutine pt_racw

  !> racr (aggregation.F90), Beheng
  subroutine pt_racr(dt, rho, q, pr)
    !$acc routine seq
    real(wp), intent(in) :: dt, rho
    real(wp), intent(in) :: q(NQW)
    real(wp), intent(inout) :: pr(NQW)
    real(wp) :: dnumber, Dr, Eff, rain_mass, rain_number
    dnumber=0.0
    if (l_2mr) then
      rain_mass=q(i_qr)
      rain_number=q(i_nr)
      if (rain_mass > qr_small .and. rain_number>nr_small) then
        CNT(14)
        Dr=(.75/pi)*(rain_mass/rain_number/rhow)**(1.0/d_r)
        if ( Dr < 600.0e-6) then
          Eff=.5
        else
          Eff=0.0
        end if
        dnumber=Eff * 8.0 * rain_number * rain_mass * rho   ! #/kg/s
        dnumber=rain_number * min( dnumber*dt/rain_number, 0.5  )/dt
        pr(i_nr)=-dnumber
      end if
    end if
  end subroutine pt_racr

  !> revp (evaporation.F90) with ventilation_1M_2M (ventfac.F90), cf=1, not l_gamma_online
  subroutine pt_revp(dt, rho, TdegK, qws, q, n0, lam, mu, pr)
    !$acc routine seq
    real(wp), intent(in) :: dt, rho, TdegK, qws, n0, lam, mu
    real(wp), intent(in) :: q(NQW)
    real(wp), intent(inout) :: pr(NQW)
    real(wp) :: m1, m2, dm1, dmass, dnumber, V_r, AB, rain_mass, rain_number, qv, cf
    logical :: l_rain_test
    qv=q(i_qv)
    rain_mass=q(i_qr)
    if (l_2mr)rain_number=q(i_nr)
    if (qv/qws < 1.0-ss_small .and. q(i_ql) < ql_tidy .and. rain_mass > qr_tidy) then
      m1=rain_mass/c_r
      if (l_2mr) m2=rain_number
      l_rain_test=.false.
      if (l_2mr) l_rain_test=rain_number>0
      if (rain_mass > qr_small .and. (.not. l_2mr .or. l_rain_test)) then
        cf=1.0_wp
        call pt_ventilation(rho, V_r, n0, lam, mu, rain_params)
        AB=1.0/(Lv**2/(Rv*ka)*rho*TdegK**(-2)+1.0/(Dv*qws))
        dmass=(1.0-qv/qws)*V_r*AB  *cf !grid mean
        dmass=MIN(dmass,rain_mass/dt)
      else
        dmass=rain_mass/dt
      end if
      dm1=dmass/c_r
      if (l_2mr) then
        dnumber=0.0
        if (l_inhom_revp) dnumber=dm1*m2/m1
      end if
      if (l_2mr) then
        if (dnumber*dt > rain_number .or. dmass*dt >= rain_mass-qr_tidy) then
          CNT(13)
          dmass=rain_mass/dt
          dnumber=rain_number/dt
        end if
      end if
      pr(i_qr)=-dmass
      pr(i_qv)=dmass
      if (l_2mr) then
        pr(i_nr)=-dnumber
      end if
    end if
  end subroutine pt_revp

  subroutine pt_ventilation(rho, V, n0, lam, mu, params)
    !$acc routine seq
    real(wp), intent(in) :: rho, n0, lam, mu
    real(wp), intent(out) :: V
    type(hydro_params), intent(in) :: params
    real(wp) :: T1, T2, Sc, a_x, b_x, f_x
    a_x=params%a_x
    b_x=params%b_x
    f_x=params%f_x
    Sc=visair/Dv
    T1=vent_1*(mu+1.0)/lam
    T2=vent_2*Sc**(1.0/3.0)*SQRT(a_x*SQRT(rho0*rho)/visair)
    V=2.0*pi*n0*rho*(T1+T2*params%gam_0p5bx_mu_2p5/params%gam_1_mu &
         *(1.0 + 0.5*f_x/lam)**(-(0.5*b_x + mu + 2.5))*lam**(-0.5*b_x-1.5))
  end subroutine pt_ventilation

  !> ensure_positive (mphys_tidy.F90), warm lists: cloud (l_rain false): scalable praut, pracw; rain (l_rain true):
  !! scalable prevp, nonscalable praut, pracw. l_rescale_on_number is .false. (parameter).
  subroutine pt_ensure_positive(dt, q, pr, params, l_rain)
    !$acc routine seq
    real(wp), intent(in) :: dt
    real(wp), intent(in) :: q(NQW)
    real(wp), intent(inout) :: pr(NQW, 4)
    type(hydro_params), intent(in) :: params
    logical, intent(in) :: l_rain
    real(wp) :: delta_scalable, delta_nonscalable, ratio
    integer :: i_1m, i_2m, iq
    logical :: l_rescaled, on1, on2
    i_1m=params%i_1m
    i_2m=params%i_2m
    on1=i_praut%on; on2=i_pracw%on
    l_rescaled=.false.
    if (q(i_1m) > 0.0) then
      delta_scalable=0.0
      delta_nonscalable=0.0
      if (l_rain) then
        if (i_prevp%on) delta_scalable=delta_scalable+pr(i_1m, P_EVP)
      else
        if (on1) delta_scalable=delta_scalable+pr(i_1m, P_AUT)
        if (on2) delta_scalable=delta_scalable+pr(i_1m, P_ACW)
      end if
      delta_scalable=delta_scalable*dt
      if (l_rain) then
        if (on1) delta_nonscalable=delta_nonscalable+pr(i_1m, P_AUT)
        if (on2) delta_nonscalable=delta_nonscalable+pr(i_1m, P_ACW)
      end if
      delta_nonscalable=delta_nonscalable*dt
      if (delta_scalable+delta_nonscalable+q(i_1m) < spacing(q(i_1m)) &
           .and. abs(delta_scalable) > epsilon(delta_scalable)) then
        CNT(7+merge(1, 0, l_rain))
        ratio=-(q(i_1m)+delta_nonscalable)/delta_scalable
        if (ratio > 1.0) call mphys_flag_error(bad_values, 106)
        if (l_rain) then
          if (i_prevp%on) then
            do iq = i_qstart, i_nstart-1
              pr(iq, P_EVP)=pr(iq, P_EVP)*ratio
            enddo
          end if
        else
          if (on1) then
            do iq = i_qstart, i_nstart-1
              pr(iq, P_AUT)=pr(iq, P_AUT)*ratio
            enddo
          end if
          if (on2) then
            do iq = i_qstart, i_nstart-1
              pr(iq, P_ACW)=pr(iq, P_ACW)*ratio
            enddo
          end if
        end if
        l_rescaled=.true.
      end if
      if (l_rescaled) then
        if (params%l_2m) then ! second moment
          delta_scalable=0.0
          delta_nonscalable=0.0
          if (l_rain) then
            if (i_prevp%on) delta_scalable=delta_scalable+pr(i_2m, P_EVP)
          else
            if (on1) delta_scalable=delta_scalable+pr(i_2m, P_AUT)
            if (on2) delta_scalable=delta_scalable+pr(i_2m, P_ACW)
          end if
          delta_scalable=delta_scalable*dt
          if (abs(delta_scalable) > epsilon(delta_scalable)) then
            if (l_rain) then
              if (on1) delta_nonscalable=delta_nonscalable+pr(i_2m, P_AUT)
              if (on2) delta_nonscalable=delta_nonscalable+pr(i_2m, P_ACW)
            end if
            delta_nonscalable=delta_nonscalable*dt
            ratio=-(q(i_2m)+delta_nonscalable)/delta_scalable
            if (l_rain) then
              if (i_prevp%on) then
                do iq = i_nstart, i_m3start-1
                  pr(iq, P_EVP)=pr(iq, P_EVP)*ratio
                enddo
              end if
            else
              if (on1) then
                do iq = i_nstart, i_m3start-1
                  pr(iq, P_AUT)=pr(iq, P_AUT)*ratio
                enddo
              end if
              if (on2) then
                do iq = i_nstart, i_m3start-1
                  pr(iq, P_ACW)=pr(iq, P_ACW)*ratio
                enddo
              end if
            end if
          end if
        end if
      end if
    end if
  end subroutine pt_ensure_positive

  !> condevp (condensation.F90), MONC parent, no diagnostic cloud scheme; activation iopt_act=0
  !! (activation.F90: dnumber = max(0, fixed_cloud_number - cloud_number_work)/dt * cf_liquid)
  subroutine pt_condevp(dt, p, exner, q, pc)
    !$acc routine seq
    real(wp), intent(in) :: dt, p, exner
    real(wp), intent(in) :: q(NQW)
    real(wp), intent(inout) :: pc(NQW)
    real(wp) :: th, qv, cloud_mass, cloud_number, qs, dqsdt, qsatfac, tau, dmass, dnumber
    real(wp) :: cf_liquid, cloud_number_work, active
    logical :: l_docloud
    tau=dt
    dnumber=0.0
    cloud_mass=q(i_ql)
    if (cloud_params%l_2m) cloud_number=q(i_nl)
    th=q(i_th)
    qv=q(i_qv)
    qs=qsaturation(th*exner, p/100.0)
    l_docloud=.true.
    if (qs==0.0) l_docloud=.false.
    if ((qv/qs > 1.0 - ss_small .or. cloud_mass > 0.0) .and. l_docloud) then
      dqsdt=dqwsatdt(qs, th*exner)
      qsatfac=1.0/(1.0 + Lv/Cp*dqsdt)
      dmass=max(-cloud_mass, (qv-qs)*qsatfac )/dt
      if (dmass > 0.0_wp) then ! condensation
        if (dmass*dt + cloud_mass > ql_small) then ! is it worth bothering with?
          CNT(19)
          if (cloud_params%l_2m) then
            ! activate(tau, cloud_mass, cloud_number, ...) with cfliq = cfrac = 1.0
            cf_liquid=1.0_wp
            cloud_number_work = cloud_number / cf_liquid
            if (cloud_number .lt. 1.0e-6) then
              cloud_number_work = 1.0e-6/cf_liquid
            end if
            active=fixed_cloud_number
            dnumber=max(0.0_wp,(active-cloud_number_work))
            dnumber=dnumber/tau * cf_liquid
          end if
        else
          CNT(12)
          dmass=0.0 ! not worth doing anything
        end if
      else  ! evaporation
        if (cloud_mass > thresh_tidy(i_ql)) then ! anything significant to remove or just noise?
          if (dmass*dt + cloud_mass < ql_small) then  ! Remove all cloud
            CNT(11)
            dmass=-cloud_mass/dt
            if (cloud_params%l_2m) then
              dnumber=-cloud_number/dt
            end if
          else ! Still some cloud will be left behind
            dnumber=0.0 ! we assume no change in number during evap
          end if
        else  ! Nothing significant here to remove - the tidying routines will deal with this
          dmass=0.0
          dnumber=0.0
        end if
      end if
      if (dmass /= 0.0_wp) then
        pc(i_qv)=-dmass
        pc(i_ql)=dmass
        if (cloud_params%l_2m) then
          pc(i_nl)=dnumber
        end if
      end if
    end if
  end subroutine pt_condevp

  !> sedr_1M_2M (sedimentation.F90), the flux of level k (k < nz; 0 at nz) and the flux-out flag (q > thresh_small;
  !! at nz the fluxin test of level nz-1). MONC parent (no l_sed_eulexp), not l_kfsm.
  subroutine pt_sedflux(params, k, nz, q, rho, n0, lam, mu, flux_n1, flux_n2, l_fluxout, l_rain)
    !$acc routine seq
    type(hydro_params), intent(in) :: params
    integer, intent(in) :: k, nz
    real(wp), intent(in) :: rho, n0, lam, mu
    real(wp), intent(in) :: q(NQW)
    real(wp), intent(out) :: flux_n1, flux_n2
    logical, intent(out) :: l_fluxout
    logical, intent(in) :: l_rain
    real :: a_x, b_x, f_x, c_x
    real(wp) :: a2_x, f2_x, m1, m2, n1, n2, hydro_mass, u1r, u2r, u1r2, u2r2, Grho
    flux_n1=0.0
    flux_n2=0.0
    n1=0.0
    n2=0.0
    m2=0.0
    hydro_mass=q(params%i_1m)
    if (params%l_2m) m2=q(params%i_2m)
    l_fluxout = hydro_mass > thresh_small(params%i_1m)
    if (k == nz) return
    a_x=params%a_x
    b_x=params%b_x
    f_x=params%f_x
    c_x=params%c_x
    a2_x=params%a2_x
    f2_x=params%f2_x
    Grho=(rho0/rho)**params%g_x
    if (l_fluxout) then
      m1=(hydro_mass/c_x)
      n1=m1*rho
      n2=m2*rho
      if (lam > 0.0_wp) then
        u1r=a_x*Grho*(lam**(params%exp_1_mu_sp1)*(lam+f_x)**(-(params%exp_1_mu_sp1_bx)))     &
            *(params%gam_1_mu_sp1_bx/params%gam_1_mu_sp1)
        if (params%l_2m)     &
            u2r=a_x*Grho*(lam**(params%exp_1_mu_sp2)*(lam+f_x)**(-(params%exp_1_mu_sp2_bx))) &
                *(params%gam_1_mu_sp2_bx/params%gam_1_mu_sp2)
        if (l_abelshipway .and. params%id==rain_params%id) then
          u1r2=a2_x*Grho*(lam**(params%exp_1_mu_sp1)*(lam+f2_x)**(-(params%exp_1_mu_sp1_b2x)))   &
               *(params%gam_1_mu_sp1_b2x/params%gam_1_mu_sp1)
          u1r=u1r+u1r2
          if (params%l_2m) then
            u2r2=a2_x*Grho*(lam**(params%exp_1_mu_sp2)*(lam+f2_x)**(-(params%exp_1_mu_sp2_b2x))) &
                 *(params%gam_1_mu_sp2_b2x/params%gam_1_mu_sp2)
            u2r=u2r+u2r2
          end if
        endif
        u1r=min(u1r,params%maxv)
        if (params%id==cloud_params%id) then
          if (l_sed_icecloud_as_1m)then
            if (params%l_2m)u2r=u1r
          else
            if (params%l_2m)u2r=min(u2r,params%maxv)
          end if
        else
          if (params%l_2m)u2r=min(u2r,params%maxv)
        end if
        if (params%id==rain_params%id .and. l_sed_rain_1m) then
          if (params%l_2m)u2r=u1r
        end if
        u1r=max(u1r,0.0_wp)
        if (params%l_2m)u2r=max(u2r,0.0_wp)
      else
        u1r=0.0_wp
        if (params%l_2m)u2r=0.0_wp
      endif
      flux_n1=n1*u1r
#ifdef CASIM_GPU_FAULT_RAIN_FLUX
      if (l_rain) flux_n1=flux_n1*(1.0_wp+1.0e-6_wp)   ! deliberate fault: rain flux
#endif
      if (params%l_2m) flux_n2=n2*u2r
    end if
  end subroutine pt_sedflux

  !> sedr_1M_2M's tendency of level k (three-way branch) for cloud then rain, sum_procs (gpl_23, gpl_24), one
  !! update_q with fixneg, dg psedl/psedr sums, the level-1 surface flux into precip_w
  subroutine pt_sedapply(k, nz, dst, rho, dz, f1c, f1c1, f2c, f2c1, f1r, f1r1, f2r, f2r1, foc, foc1, for, for1, &
       qm, q, te, dg_on, dg5, dg6, pwl, pwr)
    !$acc routine seq
    integer, intent(in) :: k, nz
    real(wp), intent(in) :: dst, rho, dz, f1c, f1c1, f2c, f2c1, f1r, f1r1, f2r, f2r1
    real(wp), intent(in) :: qm(NQW)
    logical, intent(in) :: foc, foc1, for, for1, dg_on
    real(wp), intent(inout) :: q(NQW), te(NQW), dg5, dg6, pwl, pwr
    real(wp) :: rdz_on_rho, p1, p2, tt
    rdz_on_rho=1.0/(dz*rho)
    if (sw_psedl) then
      call pt_sedrate(k, nz, real(cloud_params%c_x), rdz_on_rho, f1c, f1c1, f2c, f2c1, foc, foc1, p1, p2)
      tt=0.0_wp
      tt=tt+p1*dst
      te(i_ql)=te(i_ql)+tt
      tt=0.0_wp
      tt=tt+p2*dst
      te(i_nl)=te(i_nl)+tt
      if (dg_on) dg5=dg5+p1
      if (k == 1) then
        if (foc) then
          pwl = pwl + f1c*real(cloud_params%c_x)
        else
          pwl = pwl + 0.0_wp
        end if
      end if
    end if
    if (sw_psedr) then
      call pt_sedrate(k, nz, real(rain_params%c_x), rdz_on_rho, f1r, f1r1, f2r, f2r1, for, for1, p1, p2)
      tt=0.0_wp
      tt=tt+p1*dst
      te(i_qr)=te(i_qr)+tt
      tt=0.0_wp
      tt=tt+p2*dst
      te(i_nr)=te(i_nr)+tt
      if (dg_on) dg6=dg6+p1
      if (k == 1) then
        if (for) then
          CNT(20)
          pwr = pwr + f1r*real(rain_params%c_x)
        else
          pwr = pwr + 0.0_wp
        end if
      end if
    end if
    call pt_update_q(qm, q, te, .true.)
  end subroutine pt_sedapply

  subroutine pt_sedrate(k, nz, c_x, rdz_on_rho, f1, f1up, f2, f2up, l_fluxout, l_fluxin, p1, p2)
    !$acc routine seq
    integer, intent(in) :: k, nz
    real, intent(in) :: c_x
    real(wp), intent(in) :: rdz_on_rho, f1, f1up, f2, f2up
    logical, intent(in) :: l_fluxout, l_fluxin
    real(wp), intent(out) :: p1, p2
    real(wp) :: dn1, dn2
    p1=0.0_wp; p2=0.0_wp
    if (k == nz) return   ! procs of level nz are never written
    dn1=0.0
    dn2=0.0
    if (l_fluxout) then
      dn1=(f1up-f1)*rdz_on_rho
      dn2=(f2up-f2)*rdz_on_rho
    else if (l_fluxin) then
      CNT(15)
      dn1=f1up*rdz_on_rho
      dn2=f2up*rdz_on_rho
    end if
    p1=c_x*dn1
    p2=dn2
  end subroutine pt_sedrate

  !> qtidy (mphys_tidy.F90) with i_tidy2, l_negonly=l_tidy_negonly, its sum (gpl_28, no thermal) and update_q
  !! (no fixneg)
  subroutine pt_qtidy(dt, exner, q, qm, te)
    !$acc routine seq
    real(wp), intent(in) :: dt, exner
    real(wp), intent(in) :: qm(NQW)
    real(wp), intent(inout) :: q(NQW), te(NQW)
    real(wp) :: pt(NQW), dmass, dnumber, thresh, tt
    logical :: l_qsig(NQW), l_qsneg(NQW), l_qpos, l_qsmall, ql_reset, nl_reset, qr_reset, nr_reset
    integer :: iq
    do iq=1, NQW
      pt(iq)=0.0_wp
      if (l_tidy_negonly) then
        thresh=0.0
      else
        thresh=thresh_tidy(iq)
      end if
      l_qsig(iq)=q(iq) > thresh
      l_qpos=q(iq) > 0.0
      l_qsmall = (.not. l_qsig(iq)) .and. l_qpos
      l_qsneg(iq)=q(iq) < 0.0 .or. l_qsmall
    end do
    nl_reset=.false.
    nr_reset=.false.
    ql_reset=l_qsneg(i_ql)
    if (l_2mc) then
      nl_reset=l_qsneg(i_nl) .or. (l_qsig(i_nl) .and. ql_reset)
      ql_reset=ql_reset .or. (l_qsig(i_ql) .and. nl_reset)
    end if
    qr_reset=l_qsneg(i_qr)
    if (l_2mr) then
      nr_reset=l_qsneg(i_nr) .or. (l_qsig(i_nr) .and. qr_reset)
      qr_reset=qr_reset .or. (l_qsig(i_qr) .and. nr_reset)
    end if
    nl_reset=ql_reset .and. l_qsig(i_nl)
    nr_reset=nr_reset .and. l_qsig(i_nr)
    if (ql_reset .or. nl_reset) then
      CNT(16)
      dmass=q(i_ql)/dt
      pt(i_ql)=-dmass
      if (l_tidy_conserve_q)pt(i_qv)=dmass
      if (l_tidy_conserve_E)pt(i_th)=-Lv*dmass/cp/exner
      if (l_2mc) then
        dnumber=q(i_nl)/dt
        pt(i_nl)=-dnumber
      end if
    end if
    if (qr_reset .or. nr_reset) then
      CNT(17)
      dmass=q(i_qr)/dt
      pt(i_qr)=-dmass
      if (l_tidy_conserve_q) pt(i_qv)=             &
                                   pt(i_qv) + dmass
      if (l_tidy_conserve_E) pt(i_th)=             &
          pt(i_th) - Lv*dmass/cp/exner
      if (l_2mr) then
        dnumber=q(i_nr)/dt
        pt(i_nr)=-dnumber
      end if
    end if
#ifdef CASIM_GPU_DEBUG
    if (.not. all(abs(pt) < huge(1.0_wp)) .or. .not. all(abs(te) < huge(1.0_wp))) print '(A,L2,L2,6ES12.4,/,6ES12.4,/,6ES12.4,/,2ES12.4)', &
         'CASIMPT_DBG qtidy', ql_reset, qr_reset, pt, q, te, dt, exner
#endif
    do iq=1, NQW
      tt=0.0_wp
      tt=tt+pt(iq)*dt
      te(iq)=te(iq)+tt
    end do
    call pt_update_q(qm, q, te, .false.)
  end subroutine pt_qtidy

end module casim_warm_pt
