! [CASIM_PT_NQ] Included twice by casim_warm_pt.F90 (CASIM_PT_NQ = 12 ice, 6 warm); do not compile on its own.
! A new shared routine must be added to the #define rename list in casim_warm_pt.F90; a new ice-only routine must
! not be called from shared code (it would compile into the warm copy with 12-slot dummies).
  subroutine CASIM_PT_STEP_NAME(nz, nc, ncd, nm, nq, dt, m_rho, m_p, m_exner, m_dz, q_in, dq, w_in, tend, surf, dg_on, &
       dg, mask_mode, ws_nan, count_act, nact)
    integer, intent(in) :: nz, nc, ncd, nm, nq, mask_mode   ! ncd: declared column extent of the arrays (>= nc); nq from init
    real(wp), intent(in) :: dt
    real(wp), intent(in) :: m_rho(nz, nm), m_p(nz, nm), m_exner(nz, nm), m_dz(nz, nm)
    real(wp), intent(in) :: q_in(nz, ncd, nq), dq(nz, ncd, nq), w_in(nz, ncd)   ! w: ice only (ihom_droplets)
    real(wp), intent(inout) :: tend(nz, ncd, nq), surf(ncd, 4)   ! surf(:,3:4): ice only, see above
    logical, intent(in) :: dg_on, ws_nan, count_act
    real(wp), intent(inout) :: dg(nz, ncd, pt_ndg)
    integer, intent(out) :: nact
    integer :: nsubsteps, nsubseds, n, nsed, c, k, iq, mc, na
    ! CASIM_PT_ACTUALS: every scalar actual of a procedure call inside a kernel is a loop index, an array element, a
    ! constant or a loop-private variable (stl, sdl, keep1, dgl, nzl, dgo, mml). Three nvfortran 25.7 defects:
    ! (1) -acc=multicore passes a local of this routine by reference into a called procedure as 0 (firstprivate does
    ! not help); (2) the -O2 inliner loses VALUE dummies of an inlined routine that passes them on in a call, so the
    ! pt_* routines must not use VALUE dummies either; (3) -acc=multicore passes a DUMMY of this routine that is used
    ! directly in one parallel region and passed to a procedure in another as an uninitialised temporary (dg_on: all
    ! dg zero). Do not "simplify" the loop-private copies away or add VALUE.
    ! CASIM_PT_SCHEDULE: every point loop says "gang vector collapse(2)" explicitly. Without it nvfortran 25.7 makes the
    ! collapsed loop gang-only and spreads the inner slot loops (run-time bound pt_nq, before CASIM_PT_NQ) over vector(128): one point per
    ! 128-thread block, 10-25x slower (seen in -Minfo=accel). The inner loops must stay seq.
    real(wp) :: step_length, sed_length, qnan, stl, sdl
    logical :: keep1, dgo
    integer :: nzl, mml
    real(wp) :: dgl(8)
#if CASIM_PT_NQ == 12
    real(wp) :: dgi(9:28)
#endif
    real :: inv_allsubs
    real(wp) :: q(CASIM_PT_NQ), qm(CASIM_PT_NQ), te(CASIM_PT_NQ), qi(CASIM_PT_NQ), dd(6), ff(4), pe(CASIM_PT_NQ), pw1, pw2
    logical :: fo(2), act, lastsed
#if CASIM_PT_NQ == 12
    real(wp) :: ddi(15), pwi(5), rhol, pl, exl, thl, tkl, tcl, q0l, wl, dzl
    logical :: ltc, sig
    integer :: is, nql
    integer :: jl, ipl, ib, c0, c1, nblk, nal, jb, jv
#if defined(CASIM_PT_PRM) && defined(CASIM_GPU_COUNT)
    integer :: jw
    integer(8) :: iw1, iw2
#endif
#endif

    nsubsteps=max(1, ceiling(dt/max_step_length))
    step_length=dt/nsubsteps
    nsubseds=max(1, ceiling(step_length/max_sed_length))
    sed_length=step_length/nsubseds
    inv_allsubs = 1.0 / real( nsubseds * nsubsteps)
    call ws_alloc(nz, nc)
    nact=0

    if (ws_nan) then
      qnan=transfer(-2251799813685248_8, 1.0_wp)   ! quiet NaN
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq)
      do c=1, nc
        do k=1, nz
          do iq=1, CASIM_PT_NQ
            ws_q(k,c,iq)=qnan; ws_qm(k,c,iq)=qnan; ws_t(k,c,iq)=qnan; ws_pe(k,c,iq)=qnan
          end do
          do iq=1, pt_nd
            ws_d(k,c,iq)=qnan
          end do
          ws_f(k,c,1)=qnan; ws_f(k,c,2)=qnan; ws_f(k,c,3)=qnan; ws_f(k,c,4)=qnan
          ws_fo(k,c,1)=.true.; ws_fo(k,c,2)=.true.; ws_act(k,c)=.true.
          if (k == 1) then
            ws_pw(c,1)=qnan; ws_pw(c,2)=qnan; ws_pc(c,1)=qnan; ws_pc(c,2)=qnan
          end if
#if CASIM_PT_NQ == 12
            do iq=5, 10
              ws_f(k,c,iq)=qnan
            end do
            ws_fo(k,c,3)=.true.; ws_fo(k,c,4)=.true.; ws_fo(k,c,5)=.true.
            do iq=0, pt_nslot
              ws_pr(k,c,iq)=qnan
            end do
#ifdef CASIM_PT_PRM
            ws_pm(k,c,1)=-1; ws_pm(k,c,2)=-1   ! every bit set, so a point whose clear did not run reads the NaN slots
#endif
            ws_sig(k,c)=.true.
            if (k == 1) then
              do iq=3, 5
                ws_pw(c,iq)=qnan; ws_pc(c,iq)=qnan
              end do
            end if
#endif
        end do
      end do
    end if

    ! K0: qmod, tidy_qin, first queries (on qmod), state, tendency accumulators, passive check
#if CASIM_PT_NQ == 12
    !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, qm, dd, ddi)
#else
    !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, qm, dd)
#endif
    do c=1, nc
      do k=1, nz
        mc=min(c, nm)
        nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
        do iq=1, CASIM_PT_NQ
          qm(iq)=q_in(k,c,iq)+dt*dq(k,c,iq)
        end do
        call pt_tidy_qin(qm, m_exner(k,mc))
        call pt_query(cloud_params, qm, dd(1), dd(2), dd(3))
        call pt_query(rain_params, qm, dd(4), dd(5), dd(6))
#if CASIM_PT_NQ == 12
          call pt_query(ice_params, qm, ddi(7), ddi(8), ddi(9))
          call pt_query(snow_params, qm, ddi(10), ddi(11), ddi(12))
          call pt_query(graupel_params, qm, ddi(13), ddi(14), ddi(15))
          do iq=7, 15
            ws_d(k,c,iq)=ddi(iq)
          end do
#endif
        do iq=1, CASIM_PT_NQ
          ws_qm(k,c,iq)=qm(iq); ws_q(k,c,iq)=qm(iq); ws_t(k,c,iq)=0.0_wp
        end do
        do iq=1, 6
          ws_d(k,c,iq)=dd(iq)
        end do
        if (pt_qws(k, nzl, q_in(k,c,i_th), m_exner(k,mc), m_p(k,mc)) == 0.0) call mphys_flag_error(bad_values, 90)
        if (k == 1) then
          ws_pc(c,1)=0.0; ws_pc(c,2)=0.0
#if CASIM_PT_NQ == 12
            ws_pc(c,3)=0.0; ws_pc(c,4)=0.0; ws_pc(c,5)=0.0
#endif
        end if
      end do
    end do

    do n=1, nsubsteps
      ! K1: mask; flux 0 and flags false where K2 does not run; dg rates of the substep reset; precip_w reset
      na=0
#if CASIM_PT_NQ == 12
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q) reduction(+:na)
#else
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q) reduction(+:na)
#endif
      do c=1, nc
        do k=1, nz
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, CASIM_PT_NQ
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
#if CASIM_PT_NQ == 12
              ws_f(k,c,5)=0.0_wp; ws_f(k,c,6)=0.0_wp; ws_f(k,c,7)=0.0_wp; ws_f(k,c,8)=0.0_wp
              ws_f(k,c,9)=0.0_wp; ws_f(k,c,10)=0.0_wp
              ws_fo(k,c,3)=.false.; ws_fo(k,c,4)=.false.; ws_fo(k,c,5)=.false.
#endif
          end if
          ! dg elements through loop-private copies (see CASIM_PT_ACTUALS)
          if (dgo) then
            dgl(1)=dg(k,c,1); dgl(2)=dg(k,c,2); dgl(3)=dg(k,c,3); dgl(4)=dg(k,c,4); dgl(5)=dg(k,c,5); dgl(6)=dg(k,c,6)
            call pt_dg_reset(dgl(1), dgl(2), dgl(3), dgl(4), dgl(5), dgl(6))
            dg(k,c,1)=dgl(1); dg(k,c,2)=dgl(2); dg(k,c,3)=dgl(3); dg(k,c,4)=dgl(4); dg(k,c,5)=dgl(5); dg(k,c,6)=dgl(6)
#if CASIM_PT_NQ == 12
              call pt_i_dg_reset(dgi)
              do iq=9, 28
                dg(k,c,iq)=dgi(iq)
              end do
#endif
          end if
          if (k == 1) then
            ws_pw(c,1)=0.0; ws_pw(c,2)=0.0
#if CASIM_PT_NQ == 12
              ws_pw(c,3)=0.0; ws_pw(c,4)=0.0; ws_pw(c,5)=0.0
#endif
          end if
        end do
      end do
      if (count_act) nact=nact+na

#if CASIM_PT_NQ == 12
#ifndef CASIM_GPU_NO_COMPACT
      ! CASIM_GPU_COMPACT (-DCASIM_GPU_NO_COMPACT restores the masked collapse(2) loops): list of the active points,
      ! ascending (c,k), deterministic (integer counts and an exclusive scan, no atomics). L1 counts per column, L2a scans
      ! within blocks of LBLK columns, L2b (serial) scans the block sums and sets ws_ltot, L2c adds the block offsets, L3
      ! writes the entries. The KI kernels below run the unchanged body for list entries jl = 1..na at (k,c) = entry jl, as
      ! collapse(2) over blocks of 128 entries (a 1-D 'gang vector' loop over jl compiled with one barrier per kernel in
      ! nvfortran 25.7, the collapse(2) form with none).
      nblk=(nc+LBLK-1)/LBLK
      !$acc parallel loop gang vector default(present) private(k, jl)
      do c=1, nc
        jl=0
        do k=1, nz
          if (ws_act(k,c)) jl=jl+1
        end do
        ws_lcnt(c)=jl
      end do
      !$acc parallel loop gang vector default(present) private(c, c0, c1, jl)
      do ib=1, nblk
        c0=(ib-1)*LBLK+1; c1=min(ib*LBLK, nc); jl=0
        do c=c0, c1
          ws_loff(c)=jl; jl=jl+ws_lcnt(c)
        end do
        ws_lblk(ib)=jl
      end do
      !$acc serial default(present) private(ib, jl, ipl)
      jl=0
      do ib=1, nblk
        ipl=ws_lblk(ib); ws_lblk(ib)=jl; jl=jl+ipl
      end do
      ws_ltot=jl
      !$acc end serial
      !$acc parallel loop gang vector default(present)
      do c=1, nc
        ws_loff(c)=ws_loff(c)+ws_lblk((c-1)/LBLK+1)
      end do
      !$acc parallel loop gang vector default(present) private(k, jl)
      do c=1, nc
        jl=ws_loff(c)
        do k=1, nz
          if (ws_act(k,c)) then
            jl=jl+1; ws_list(jl)=(c-1)*nz+k
          end if
        end do
      end do
      !$acc update host(ws_ltot)
      if (ws_ltot /= na) then
        call mphys_flag_error(bad_values, 92)   ! list length /= K1's count: no KI kernel runs
        return
      end if
      nal=na
#ifdef CASIM_GPU_DEBUG
      ! host assert: strictly ascending, in range, every entry active, length = serial recount of ws_act
      ! (together: the list is exactly the active set, in ascending (c,k) order)
      ipl=0
      do c=1, nc
        do k=1, nz
          if (ws_act(k,c)) ipl=ipl+1
        end do
      end do
      if (ipl /= na) print '(A,2I9)', 'CASIMPT_DBG list recount /= na', ipl, na
      do jl=1, na
        if (ws_list(jl) < 1 .or. ws_list(jl) > nz*nc) then
          print '(A,2I9)', 'CASIMPT_DBG list entry out of range', jl, ws_list(jl)
        else
          ipl=ws_list(jl); c=(ipl-1)/nz+1; k=ipl-(c-1)*nz
          if (.not. ws_act(k,c)) print '(A,I9,2I6)', 'CASIMPT_DBG list entry not active', jl, k, c
        end if
        if (jl > 1) then
          if (ws_list(jl) <= ws_list(jl-1)) print '(A,3I9)', 'CASIMPT_DBG list not ascending', jl, ws_list(jl-1), ws_list(jl)
        end if
      end do
      if (na == 0) print '(A,I6,A,I6)', 'CASIMPT_LIST chunk with na=0: nc=', nc, ' ncd=', ncd
#endif
#ifdef CASIM_GPU_FAULT_LIST_DROP
      ! deliberate fault: entry na/2 (inside the cloud body) is dropped, the KI kernels run over na-1 entries
      if (na > 1) then
        jl=na/2; ipl=ws_list(jl); c=(ipl-1)/nz+1; k=ipl-(c-1)*nz
        print '(A,I8,A,I8,A,2I6,A,3ES12.4)', 'CASIMPT_FAULT drop entry ', jl, ' of ', na, ' (k,c)', k, c, ' qi qs qg', &
             ws_q(k,c,i_qi), ws_q(k,c,i_qs), ws_q(k,c,i_qg)
        !$acc serial default(present) private(ib)
        do ib=jl, na-1
          ws_list(ib)=ws_list(ib+1)
        end do
        !$acc end serial
        nal=na-1
      end if
#endif
#endif
      ! ---- ice (option 22222). KI0: queries (n > 1), slots and sig zeroed, warm rates into the
      ! slots and sig (revp); KI1: collection (iacc x9, sagg, sbrk); KI2: wetgrowth, hallet_mossop, inuc, saut, ihom,
      ! idep, ensure_saturated, melting (after the rates they read); KI3: ensure_positive pos1-4, sums gpl_18/19/21,
      ! update_q; KIb: condevp (pt_k2b); KIc: 5 queries and the sedimentation fluxes. Active points only.
#ifndef CASIM_GPU_NO_COMPACT
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(c, k, jl, ipl, iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, ddi, sig)
      do jb=1, (nal+127)/128
        do jv=1, 128
          jl=(jb-1)*128+jv   ! CASIM_GPU_COMPACT: list entry jl (collapse(2) blocks of 128: no barrier, see header)
          if (jl > nal) cycle
          ipl=ws_list(jl); c=(ipl-1)/nz+1; k=ipl-(c-1)*nz
#else
#if CASIM_PT_NQ == 12
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, ddi, sig)
#else
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q)
#endif
      do c=1, nc
        do k=1, nz
          if (.not. ws_act(k,c)) cycle
#endif
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, CASIM_PT_NQ
            q(iq)=ws_q(k,c,iq)
          end do
          if (n == 1) then
            do iq=1, 15
              ddi(iq)=ws_d(k,c,iq)
            end do
          else   ! the reference's queries at the end of substep n-1
            call pt_query(cloud_params, q, ddi(1), ddi(2), ddi(3))
            call pt_query(rain_params, q, ddi(4), ddi(5), ddi(6))
            call pt_query(ice_params, q, ddi(7), ddi(8), ddi(9))
            call pt_query(snow_params, q, ddi(10), ddi(11), ddi(12))
            call pt_query(graupel_params, q, ddi(13), ddi(14), ddi(15))
            do iq=1, 15
              ws_d(k,c,iq)=ddi(iq)
            end do
          end if
#ifdef CASIM_PT_PRM
#ifndef CASIM_GPU_FAULT_PRM_CLR
          ws_pm(k,c,1)=0; ws_pm(k,c,2)=0   ! no slot written yet (V = +0.0_wp, the value of the zeroing without the mask)
#else
          if (ws_pm(k,c,1) /= 0 .or. ws_pm(k,c,2) /= 0) then   ! deliberate fault: no clear; count points with stale bits
            CNT(62)
          end if
#endif
#else
          do iq=0, pt_nslot
            ws_pr(k,c,iq)=0.0_wp
          end do
#endif
          stl=step_length   ! loop-private copy, see CASIM_PT_ACTUALS
          call pt_i_warm(k, c, nzl, stl, m_rho(k,mc), m_p(k,mc), m_exner(k,mc), q_in(k,c,i_th), q, ddi, sig)
          ws_sig(k,c)=sig
          do iq=1, CASIM_PT_NQ
            ws_q(k,c,iq)=q(iq)
          end do
        end do
      end do
      ! KI1 in three kernels (iacw sacw saci; raci sacr; gacw gacr gaci gacs sagg sbrk): 255 registers and a spill as
      ! one kernel. Every collection routine reads q and the queries only and writes its own slots, so the split is exact.
#ifndef CASIM_GPU_NO_COMPACT
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(c, k, jl, ipl, iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, ddi, sig, rhol, exl, thl, tkl, tcl, ltc)
      do jb=1, (nal+127)/128
        do jv=1, 128
          jl=(jb-1)*128+jv   ! CASIM_GPU_COMPACT: list entry jl (collapse(2) blocks of 128: no barrier, see header)
          if (jl > nal) cycle
          ipl=ws_list(jl); c=(ipl-1)/nz+1; k=ipl-(c-1)*nz
#else
#if CASIM_PT_NQ == 12
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, ddi, sig, rhol, exl, thl, tkl, tcl, ltc)
#else
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q)
#endif
      do c=1, nc
        do k=1, nz
          if (.not. ws_act(k,c)) cycle
#endif
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, CASIM_PT_NQ
            q(iq)=ws_q(k,c,iq)
          end do
          do iq=1, 15
            ddi(iq)=ws_d(k,c,iq)
          end do
          sig=ws_sig(k,c)
          rhol=m_rho(k,mc); exl=m_exner(k,mc); thl=q_in(k,c,i_th)
          tkl=thl*exl
          tcl=tkl-273.15
          ltc=.not. (tkl > 273.15)
          stl=step_length   ! loop-private copy, see CASIM_PT_ACTUALS
          call pt_i_coll1(k, c, stl, ltc, sig, q, ddi, rhol, tkl, tcl)
        end do
      end do
#ifndef CASIM_GPU_NO_COMPACT
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(c, k, jl, ipl, iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, ddi, sig, rhol, exl, thl, tkl, tcl, ltc)
      do jb=1, (nal+127)/128
        do jv=1, 128
          jl=(jb-1)*128+jv   ! CASIM_GPU_COMPACT: list entry jl (collapse(2) blocks of 128: no barrier, see header)
          if (jl > nal) cycle
          ipl=ws_list(jl); c=(ipl-1)/nz+1; k=ipl-(c-1)*nz
#else
#if CASIM_PT_NQ == 12
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, ddi, sig, rhol, exl, thl, tkl, tcl, ltc)
#else
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q)
#endif
      do c=1, nc
        do k=1, nz
          if (.not. ws_act(k,c)) cycle
#endif
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, CASIM_PT_NQ
            q(iq)=ws_q(k,c,iq)
          end do
          do iq=1, 15
            ddi(iq)=ws_d(k,c,iq)
          end do
          sig=ws_sig(k,c)
          rhol=m_rho(k,mc); exl=m_exner(k,mc); thl=q_in(k,c,i_th)
          tkl=thl*exl
          tcl=tkl-273.15
          ltc=.not. (tkl > 273.15)
          stl=step_length   ! loop-private copy, see CASIM_PT_ACTUALS
          call pt_i_coll2(k, c, stl, ltc, sig, q, ddi, rhol, tkl, tcl)
        end do
      end do
#ifndef CASIM_GPU_NO_COMPACT
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(c, k, jl, ipl, iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, ddi, sig, rhol, exl, thl, tkl, tcl, ltc)
      do jb=1, (nal+127)/128
        do jv=1, 128
          jl=(jb-1)*128+jv   ! CASIM_GPU_COMPACT: list entry jl (collapse(2) blocks of 128: no barrier, see header)
          if (jl > nal) cycle
          ipl=ws_list(jl); c=(ipl-1)/nz+1; k=ipl-(c-1)*nz
#else
#if CASIM_PT_NQ == 12
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, ddi, sig, rhol, exl, thl, tkl, tcl, ltc)
#else
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q)
#endif
      do c=1, nc
        do k=1, nz
          if (.not. ws_act(k,c)) cycle
#endif
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, CASIM_PT_NQ
            q(iq)=ws_q(k,c,iq)
          end do
          do iq=1, 15
            ddi(iq)=ws_d(k,c,iq)
          end do
          sig=ws_sig(k,c)
          rhol=m_rho(k,mc); exl=m_exner(k,mc); thl=q_in(k,c,i_th)
          tkl=thl*exl
          tcl=tkl-273.15
          ltc=.not. (tkl > 273.15)
          stl=step_length   ! loop-private copy, see CASIM_PT_ACTUALS
          call pt_i_coll3(k, c, stl, ltc, sig, q, ddi, rhol, tkl, tcl)
        end do
      end do
#ifndef CASIM_GPU_NO_COMPACT
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(c, k, jl, ipl, iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, ddi, sig, rhol, pl, exl, thl, tkl, tcl, ltc, q0l, wl)
      do jb=1, (nal+127)/128
        do jv=1, 128
          jl=(jb-1)*128+jv   ! CASIM_GPU_COMPACT: list entry jl (collapse(2) blocks of 128: no barrier, see header)
          if (jl > nal) cycle
          ipl=ws_list(jl); c=(ipl-1)/nz+1; k=ipl-(c-1)*nz
#else
#if CASIM_PT_NQ == 12
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, ddi, sig, rhol, pl, exl, thl, tkl, tcl, ltc, q0l, wl)
#else
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q)
#endif
      do c=1, nc
        do k=1, nz
          if (.not. ws_act(k,c)) cycle
#endif
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, CASIM_PT_NQ
            q(iq)=ws_q(k,c,iq)
          end do
          do iq=1, 15
            ddi(iq)=ws_d(k,c,iq)
          end do
          sig=ws_sig(k,c)
          rhol=m_rho(k,mc); pl=m_p(k,mc); exl=m_exner(k,mc); thl=q_in(k,c,i_th); wl=w_in(k,c)
          tkl=thl*exl
          tcl=tkl-273.15
          ltc=.not. (tkl > 273.15)
          q0l=qsaturation(273.15_wp, pl/100.0)
          stl=step_length   ! loop-private copy, see CASIM_PT_ACTUALS
          call pt_i_thermo(k, c, stl, ltc, sig, q, ddi, rhol, pl, exl, tkl, tcl, q0l, wl)
        end do
      end do
#if defined(CASIM_PT_PRM) && defined(CASIM_GPU_COUNT) && !defined(CASIM_GPU_NO_COMPACT)
      ! mask activity (CASIM_GPU_COUNT only), at KI3 entry: 57 = set bits summed over the active points, 58 = points;
      ! 59 = bits of the union over each 32 consecutive list entries (warp proxy f), 60 = groups. Reads ws_pm only.
      !$acc parallel loop gang vector collapse(2) default(present) private(c, k, jl, ipl, jw, iw1, iw2)
      do jb=1, (nal+127)/128
        do jv=1, 128
          jl=(jb-1)*128+jv
          if (jl > nal) cycle
          ipl=ws_list(jl); c=(ipl-1)/nz+1; k=ipl-(c-1)*nz
          call pt_cnt_add_n(57, int(popcnt(ws_pm(k,c,1))+popcnt(ws_pm(k,c,2))))
          CNT(58)
          if (mod(jl-1, 32) == 0) then
            iw1=0; iw2=0
            do jw=jl, min(jl+31, nal)
              ipl=ws_list(jw); c=(ipl-1)/nz+1; k=ipl-(c-1)*nz
              iw1=ior(iw1, ws_pm(k,c,1)); iw2=ior(iw2, ws_pm(k,c,2))
            end do
            call pt_cnt_add_n(59, int(popcnt(iw1)+popcnt(iw2)))
            CNT(60)
          end if
        end do
      end do
#endif
#ifndef CASIM_GPU_NO_COMPACT
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(c, k, jl, ipl, iq, nql, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, qm, te, exl)
      do jb=1, (nal+127)/128
        do jv=1, 128
          jl=(jb-1)*128+jv   ! CASIM_GPU_COMPACT: list entry jl (collapse(2) blocks of 128: no barrier, see header)
          if (jl > nal) cycle
          ipl=ws_list(jl); c=(ipl-1)/nz+1; k=ipl-(c-1)*nz
#else
#if CASIM_PT_NQ == 12
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, nql, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, qm, te, exl)
#else
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q, qm, te)
#endif
      do c=1, nc
        do k=1, nz
          if (.not. ws_act(k,c)) cycle
#endif
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          nql=CASIM_PT_KI3_NQ   ! KI3 slot bound: NQMAX by default, pt_nq with -DCASIM_GPU_KI3RT (casim_warm_pt.F90)
          do iq=1, nql
            q(iq)=ws_q(k,c,iq); qm(iq)=ws_qm(k,c,iq); te(iq)=ws_t(k,c,iq)
          end do
          exl=m_exner(k,mc)
          stl=step_length   ! loop-private copy, see CASIM_PT_ACTUALS
          dgl(1)=dg(k,c,1); dgl(2)=dg(k,c,2); dgl(3)=dg(k,c,3)
          call pt_i_sums(k, c, stl, exl, q, qm, te, dgo, dgl(1), dgl(2), dgl(3))
          dg(k,c,1)=dgl(1); dg(k,c,2)=dgl(2); dg(k,c,3)=dgl(3)
          if (dgo) then   ! column_dg_gather(0): the process rates, read after the last rate writer (ensure_positive)
            call pt_i_dg_rates(k, c, dgi)
            do iq=9, 28
              if (iq /= 15 .and. iq /= 23 .and. iq /= 28) dg(k,c,iq)=dgi(iq)
            end do
          end if
#ifdef CASIM_GPU_DEBUG
#ifdef CASIM_PT_PRM
          if (pt_prv(k,c,0) /= 0.0_wp) print '(A,2I6,ES12.4)', 'CASIMPT_DBG slot sink not zero', k, c, pt_prv(k,c,0)
#else
          if (ws_pr(k,c,0) /= 0.0_wp) print '(A,2I6,ES12.4)', 'CASIMPT_DBG slot sink not zero', k, c, ws_pr(k,c,0)
#endif
#endif
          do iq=1, nql
            ws_q(k,c,iq)=q(iq); ws_t(k,c,iq)=te(iq)
          end do
        end do
      end do
#ifndef CASIM_GPU_NO_COMPACT
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(c, k, jl, ipl, iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, qm, te)
      do jb=1, (nal+127)/128
        do jv=1, 128
          jl=(jb-1)*128+jv   ! CASIM_GPU_COMPACT: list entry jl (collapse(2) blocks of 128: no barrier, see header)
          if (jl > nal) cycle
          ipl=ws_list(jl); c=(ipl-1)/nz+1; k=ipl-(c-1)*nz
#else
#if CASIM_PT_NQ == 12
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, qm, te)
#else
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q, qm, te)
#endif
      do c=1, nc
        do k=1, nz
          if (.not. ws_act(k,c)) cycle
#endif
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, CASIM_PT_NQ
            q(iq)=ws_q(k,c,iq); qm(iq)=ws_qm(k,c,iq); te(iq)=ws_t(k,c,iq)
          end do
          stl=step_length   ! loop-private copy, see CASIM_PT_ACTUALS
          dgl(4)=dg(k,c,4)
          call pt_k2b(stl, m_p(k,mc), m_exner(k,mc), q, qm, te, dgo, dgl(4))
          dg(k,c,4)=dgl(4)
          do iq=1, CASIM_PT_NQ
            ws_q(k,c,iq)=q(iq); ws_t(k,c,iq)=te(iq)
          end do
        end do
      end do
#ifndef CASIM_GPU_NO_COMPACT
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(c, k, jl, ipl, iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, ddi)
      do jb=1, (nal+127)/128
        do jv=1, 128
          jl=(jb-1)*128+jv   ! CASIM_GPU_COMPACT: list entry jl (collapse(2) blocks of 128: no barrier, see header)
          if (jl > nal) cycle
          ipl=ws_list(jl); c=(ipl-1)/nz+1; k=ipl-(c-1)*nz
#else
#if CASIM_PT_NQ == 12
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, ddi)
#else
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q)
#endif
      do c=1, nc
        do k=1, nz
          if (.not. ws_act(k,c)) cycle
#endif
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, CASIM_PT_NQ
            q(iq)=ws_q(k,c,iq)
          end do
          call pt_i_qflux(k, c, nzl, q, m_rho(k,mc))
          do iq=1, CASIM_PT_NQ
            ws_q(k,c,iq)=q(iq)
          end do
        end do
      end do
#else

#ifdef CASIM_GPU_FUSED
      ! K2 (fused variant, -DCASIM_GPU_FUSED): the point kernel (active points)
#if CASIM_PT_NQ == 12
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, qm, te, dd, ff, fo, pe)
#else
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q, qm, te, dd, ff, fo, pe)
#endif
      do c=1, nc
        do k=1, nz
          if (.not. ws_act(k,c)) cycle
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, CASIM_PT_NQ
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
          do iq=1, CASIM_PT_NQ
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
#if CASIM_PT_NQ == 12
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, dd, pe)
#else
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q, dd, pe)
#endif
      do c=1, nc
        do k=1, nz
          if (.not. ws_act(k,c)) cycle
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, CASIM_PT_NQ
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
          do iq=1, CASIM_PT_NQ
            ws_q(k,c,iq)=q(iq); ws_pe(k,c,iq)=pe(iq)
          end do
        end do
      end do
#if CASIM_PT_NQ == 12
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, qm, te, pe)
#else
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q, qm, te, pe)
#endif
      do c=1, nc
        do k=1, nz
          if (.not. ws_act(k,c)) cycle
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, CASIM_PT_NQ
            q(iq)=ws_q(k,c,iq); qm(iq)=ws_qm(k,c,iq); te(iq)=ws_t(k,c,iq); pe(iq)=ws_pe(k,c,iq)
          end do
          stl=step_length   ! loop-private copy, see CASIM_PT_ACTUALS
          ! dg elements through loop-private copies (see CASIM_PT_ACTUALS)
          dgl(1)=dg(k,c,1); dgl(2)=dg(k,c,2); dgl(3)=dg(k,c,3)
          call pt_k2a(stl, m_rho(k,mc), m_exner(k,mc), q, qm, te, pe, dgo, dgl(1), dgl(2), dgl(3))
          dg(k,c,1)=dgl(1); dg(k,c,2)=dgl(2); dg(k,c,3)=dgl(3)
          do iq=1, CASIM_PT_NQ
            ws_q(k,c,iq)=q(iq); ws_t(k,c,iq)=te(iq)
          end do
        end do
      end do
#if CASIM_PT_NQ == 12
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, qm, te)
#else
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q, qm, te)
#endif
      do c=1, nc
        do k=1, nz
          if (.not. ws_act(k,c)) cycle
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, CASIM_PT_NQ
            q(iq)=ws_q(k,c,iq); qm(iq)=ws_qm(k,c,iq); te(iq)=ws_t(k,c,iq)
          end do
          stl=step_length   ! loop-private copy, see CASIM_PT_ACTUALS
          ! dg elements through loop-private copies (see CASIM_PT_ACTUALS)
          dgl(4)=dg(k,c,4)
          call pt_k2b(stl, m_p(k,mc), m_exner(k,mc), q, qm, te, dgo, dgl(4))
          dg(k,c,4)=dgl(4)
          do iq=1, CASIM_PT_NQ
            ws_q(k,c,iq)=q(iq); ws_t(k,c,iq)=te(iq)
          end do
        end do
      end do
#if CASIM_PT_NQ == 12
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, dd)
#else
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q, dd)
#endif
      do c=1, nc
        do k=1, nz
          if (.not. ws_act(k,c)) cycle
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, CASIM_PT_NQ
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
#endif

      if (l_sed) then
        do nsed=1, nsubseds
          if (nsed > 1) then
            ! K3a: queries on q (all points) and the fluxes
#if CASIM_PT_NQ == 12
            !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, dd)
#else
            !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q, dd)
#endif
            do c=1, nc
              do k=1, nz
#if defined(CASIM_GPU_SEDSKIP) && !defined(CASIM_GPU_NO_SEDSKIP)
                if (pt_sedskip(k, c, k, k)) then   ! empty inactive point, no flux-out flag: no-op
                  CNT(52)
                  cycle
                end if
#endif
                mc=min(c, nm)
                nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
                do iq=1, CASIM_PT_NQ
                  q(iq)=ws_q(k,c,iq)
                end do
#if CASIM_PT_NQ == 12
                  call pt_i_qflux(k, c, nzl, q, m_rho(k,mc))
                  do iq=1, CASIM_PT_NQ
                    ws_q(k,c,iq)=q(iq)
                  end do
                  cycle
#endif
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
#if CASIM_PT_NQ == 12
          !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, qm, te, pw1, pw2, pwi, is)
#else
          !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q, qm, te, pw1, pw2)
#endif
          do c=1, nc
            do k=1, nz
#if defined(CASIM_GPU_SEDSKIP) && !defined(CASIM_GPU_NO_SEDSKIP)
              ! empty inactive point, no flux out of k or into k from k+1: rates +0, te/dg unchanged; level 1
              ! (ws_pw, ws_pc) never skipped. -DCASIM_GPU_FAULT_SEDSKIP_FLUX (deliberate fault): the k+1 term is dropped.
#ifdef CASIM_GPU_FAULT_SEDSKIP_FLUX
              if (k > 1 .and. pt_sedskip(k, c, k, k)) then
#ifdef CASIM_GPU_COUNT
                if (.not. pt_sedskip(k, c, k, min(k+1,nz))) then   ! deliberate fault active: skipped with a flux into k from k+1
                  CNT(54)
                end if
#endif
#else
              if (k > 1 .and. pt_sedskip(k, c, k, min(k+1,nz))) then
#endif
                CNT(53)
#ifdef CASIM_GPU_COUNT
                act=.false.   ! skipped point with a non-zero tendency accumulator (the non-trivial branch)
                do iq=1, CASIM_PT_NQ
                  if (ws_t(k,c,iq) /= 0.0_wp) act=.true.
                end do
                if (act) then
                  CNT(55)
                end if
#endif
                cycle
              end if
#endif
              mc=min(c, nm)
              nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
              do iq=1, CASIM_PT_NQ
                qm(iq)=ws_qm(k,c,iq); te(iq)=ws_t(k,c,iq)
              end do
              pw1=0.0_wp; pw2=0.0_wp
              if (k == 1) then
                pw1=ws_pw(c,1); pw2=ws_pw(c,2)
              end if
              sdl=sed_length   ! loop-private copy, see CASIM_PT_ACTUALS
              ! dg elements through loop-private copies (see CASIM_PT_ACTUALS)
              dgl(5)=dg(k,c,5); dgl(6)=dg(k,c,6)
#if CASIM_PT_NQ == 12
                dgi(15)=0.0_wp; dgi(23)=0.0_wp; dgi(28)=0.0_wp
                if (dgo) then
                  dgi(15)=dg(k,c,15); dgi(23)=dg(k,c,23); dgi(28)=dg(k,c,28)
                end if
                do is=1, 5
                  pwi(is)=0.0_wp
                  if (k == 1) pwi(is)=ws_pw(c,is)
                end do
                call pt_i_sedapply(k, c, nzl, sdl, m_rho(k,mc), m_dz(k,mc), qm, q, te, dgo, dgl(5), dgl(6), dgi(15), dgi(23), &
                     dgi(28), pwi)
                if (dgo) then
                  dg(k,c,15)=dgi(15); dg(k,c,23)=dgi(23); dg(k,c,28)=dgi(28)
                end if
                if (k == 1) then
                  do is=1, 5
                    ws_pw(c,is)=pwi(is)
                  end do
                end if
#else
              call pt_sedapply(k, nzl, sdl, m_rho(k,mc), m_dz(k,mc), ws_f(k,c,1), ws_f(min(k+1,nz),c,1), &
                   ws_f(k,c,2), ws_f(min(k+1,nz),c,2), ws_f(k,c,3), ws_f(min(k+1,nz),c,3), ws_f(k,c,4), &
                   ws_f(min(k+1,nz),c,4), ws_fo(k,c,1), ws_fo(min(k+1,nz),c,1), ws_fo(k,c,2), ws_fo(min(k+1,nz),c,2), &
                   qm, q, te, dgo, dgl(5), dgl(6), pw1, pw2)
              if (k == 1) then   ! level-1 precipitation accumulators: only the k = 1 thread touches ws_pw
                ws_pw(c,1)=pw1; ws_pw(c,2)=pw2
              end if
#endif
              dg(k,c,5)=dgl(5); dg(k,c,6)=dgl(6)
#ifdef CASIM_GPU_DEBUG
              if (.not. all(abs(te) < huge(1.0_wp))) print '(A,3I6,6ES12.4,/,6ES12.4)', 'CASIMPT_DBG K3b', k, c, mc, te, &
                   m_rho(k,mc), m_dz(k,mc), ws_f(k,c,3), ws_f(min(k+1,nz),c,3), qm(i_qr), dt
#endif
              do iq=1, CASIM_PT_NQ
                ws_q(k,c,iq)=q(iq); ws_t(k,c,iq)=te(iq)
              end do
              if (k == 1 .and. lastsed) then
                ws_pc(c,1)=ws_pc(c,1)+ws_pw(c,1)
                ws_pc(c,2)=ws_pc(c,2)+ws_pw(c,2)
#if CASIM_PT_NQ == 12
                  ws_pc(c,3)=ws_pc(c,3)+ws_pw(c,3)
                  ws_pc(c,4)=ws_pc(c,4)+ws_pw(c,4)
                  ws_pc(c,5)=ws_pc(c,5)+ws_pw(c,5)
#endif
              end if
            end do
          end do
        end do
      else
        !$acc parallel loop default(present)
        do c=1, nc
          ws_pc(c,1)=ws_pc(c,1)+ws_pw(c,1)
          ws_pc(c,2)=ws_pc(c,2)+ws_pw(c,2)
#if CASIM_PT_NQ == 12
            ws_pc(c,3)=ws_pc(c,3)+ws_pw(c,3)
            ws_pc(c,4)=ws_pc(c,4)+ws_pw(c,4)
            ws_pc(c,5)=ws_pc(c,5)+ws_pw(c,5)
#endif
        end do
      end if
    end do

    ! K4a: query of the last substep (nsubsteps>1, before tidy2) and qtidy(tidy2), its sum and update_q
    if (nsubsteps > 1 .or. sw_tidy2) then
#ifndef CASIM_GPU_NO_K4FUSE
      ! K4a and K4b fused per point: te and qm stay in registers; ws_q and ws_t are not stored (dead
      ! after K4b: K0 rewrites them next call, and the only other reader, pt_sedskip, runs in K3). -DCASIM_GPU_NO_K4FUSE: two kernels.
#if CASIM_PT_NQ == 12
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, keep1, q, qm, te, qi, dd)
#else
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, keep1, q, qm, te, qi, dd)
#endif
      do c=1, nc
        do k=1, nz
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, CASIM_PT_NQ
            q(iq)=ws_q(k,c,iq); qm(iq)=ws_qm(k,c,iq); te(iq)=ws_t(k,c,iq)
          end do
          CNT(CASIM_PT_NCNT)
#ifndef CASIM_GPU_FAULT_K4_QUERY
          if (nsubsteps > 1) then
            call pt_query(cloud_params, q, dd(1), dd(2), dd(3))
            call pt_query(rain_params, q, dd(4), dd(5), dd(6))
#if CASIM_PT_NQ == 12
              call pt_query(ice_params, q, dd(1), dd(2), dd(3))
              call pt_query(snow_params, q, dd(1), dd(2), dd(3))
              call pt_query(graupel_params, q, dd(1), dd(2), dd(3))
#endif
          end if
#endif
          stl=step_length   ! loop-private copy, see CASIM_PT_ACTUALS
          if (sw_tidy2) call pt_qtidy(stl, m_exner(k,mc), q, qm, te)
#ifdef CASIM_GPU_FAULT_K4
          do iq=1, CASIM_PT_NQ
            te(iq)=ws_t(k,c,iq)   ! deliberate fault: drops the tidy result
          end do
#endif
          do iq=1, CASIM_PT_NQ
            qi(iq)=q_in(k,c,iq)
          end do
#include "casim_warm_pt_k4b.inc"
        end do
      end do
#else
#if CASIM_PT_NQ == 12
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, q, qm, te, dd)
#else
      !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, q, qm, te, dd)
#endif
      do c=1, nc
        do k=1, nz
          mc=min(c, nm)
          nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
          do iq=1, CASIM_PT_NQ
            q(iq)=ws_q(k,c,iq); qm(iq)=ws_qm(k,c,iq); te(iq)=ws_t(k,c,iq)
          end do
          if (nsubsteps > 1) then
            call pt_query(cloud_params, q, dd(1), dd(2), dd(3))
            call pt_query(rain_params, q, dd(4), dd(5), dd(6))
#if CASIM_PT_NQ == 12
              call pt_query(ice_params, q, dd(1), dd(2), dd(3))
              call pt_query(snow_params, q, dd(1), dd(2), dd(3))
              call pt_query(graupel_params, q, dd(1), dd(2), dd(3))
#endif
          end if
          stl=step_length   ! loop-private copy, see CASIM_PT_ACTUALS
          if (sw_tidy2) call pt_qtidy(stl, m_exner(k,mc), q, qm, te)
          do iq=1, CASIM_PT_NQ
            ws_q(k,c,iq)=q(iq); ws_t(k,c,iq)=te(iq)
          end do
        end do
      end do
#endif
    end if

    ! K4b: final tendency, surface rates, dg cond/evap
#ifndef CASIM_GPU_NO_K4FUSE
    if (.not. (nsubsteps > 1 .or. sw_tidy2)) then   ! else the fused K4 above did it
#endif
#if CASIM_PT_NQ == 12
    !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, dgi, keep1, qm, te, qi)
#else
    !$acc parallel loop gang vector collapse(2) default(present) firstprivate(dt, step_length, sed_length, inv_allsubs, nsubsteps, nsubseds) private(iq, mc, nzl, dgo, mml, act, stl, sdl, dgl, keep1, qm, te, qi)
#endif
    do c=1, nc
      do k=1, nz
        mc=min(c, nm)
        nzl=nz; dgo=dg_on; mml=mask_mode   ! loop-private copies of dummies, see CASIM_PT_ACTUALS
        do iq=1, CASIM_PT_NQ
          qm(iq)=ws_qm(k,c,iq); te(iq)=ws_t(k,c,iq); qi(iq)=q_in(k,c,iq)
        end do
#include "casim_warm_pt_k4b.inc"
      end do
    end do
#ifndef CASIM_GPU_NO_K4FUSE
    end if
#endif
  end subroutine CASIM_PT_STEP_NAME
