!> Diagnostic: how often the TVD (ULTIMATE) limiter acts, per level and face direction, for one scalar field.
!!
!! Recomputes the face classification of gpu_tvdflux.F90 (tvd_face_fluxes: same stencils, Courant sums, gradient terms
!! and flux formula, same precision) without writing any model array, so a run with the diagnostic gives the same
!! fields as one without. Called only on sample steps (gpu_tvd_limstats_interval, gpu_tvdadvection.F90).
!!
!! Each face falls in one category:
!!   flat   the upwind-side stencil is constant (fdels == 0 and fcurvs == 0): the scheme takes the upwind value fc
!!   ext    local extremum, abs(fcurvs) >= abs(fdels), not flat: the scheme takes the upwind value fc
!!   lim    the high-order (ULTIMATE-QUICKEST) face value is clipped: ftemp = max(fncs, min(fnfs, fnrefs, 1)) /= fnfs
!!   unlim  the high-order face value is used as is
!! and the face-value change the scheme makes: d = |F_hi - F_used|, F_hi = ffs (the unlimited high-order face value,
!! = fnfs*fdels + fu), F_used = fc (flat, ext) or ftemp*fdels + fu (lim); 0 for unlim. ud = |velocity normal to the
!! face| * d (a kinematic flux change, field units * m/s).
!!
!! Faces counted once per rank (each physical face once over all ranks): x the west faces of columns xs..xe, y the south
!! faces of rows ys..ye, levels k=2..nz (scalar levels zn(k)); z the faces fz(k+1) above level k, k=2..nz-1 (w levels
!! z(k)), over columns xs..xe, ys..ye.
!!
!! st(:, k, d) for direction d = 1 (x), 2 (y), 3 (z) and level k:
!!   1 n_flat, 2 n_ext, 3 n_lim, 4 n_unlim, 5 d_flat, 6 d_ext, 7 d_lim, 8 ud_flat, 9 ud_ext, 10 ud_lim
module gpu_tvdstats_mod
  use datadefn_mod, only : DEFAULT_PRECISION, FIELD_PRECISION, TVD_PRECISION
  implicit none

#ifndef TEST_MODE
  private
#endif

  integer, parameter, public :: NSTAT=10
  real(kind=TVD_PRECISION), parameter :: r6 = 1.0_TVD_PRECISION/6.0_TVD_PRECISION
  real(kind=TVD_PRECISION), parameter :: HALF = 0.5_TVD_PRECISION, ZERO = 0.0_TVD_PRECISION

  public tvd_face_stats
contains

  subroutine tvd_face_stats(nz, ny, nx, ys, ye, xs, xe, u, v, w, zf, cx, cy, dt, rdz, rdzn, dzn, st)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=FIELD_PRECISION), dimension(nz, ny, nx), intent(in) :: u, v, w, zf
    real(kind=TVD_PRECISION), intent(in) :: cx, cy, dt
    real(kind=TVD_PRECISION), dimension(nz), intent(in) :: rdz, rdzn, dzn
    real(kind=DEFAULT_PRECISION), dimension(NSTAT, nz, 3), intent(out) :: st
    integer :: i, j, k, kp0, kp1, kposwf, ksu, ksl, jofset, jperiod, kofset, jsu, cat
    real(kind=TVD_PRECISION) :: sm, advpos, advneg, fu, fc, fd, fdels, fcurvs, s, fgt1, fgt2, sf, tmp, posuf, &
         ct, rdu, rdc, d, vel
    real(kind=DEFAULT_PRECISION) :: n0, n1, n2, n3, d0, d1, d2, u0, u1, u2

    st=0.0_DEFAULT_PRECISION

    ! ---------------------------------------------------------------- x faces (fx(k,j,i+1), i=xs-1..xe-1)
    !$acc parallel loop gang vector_length(256) default(present) copy(st) private(n0, n1, n2, n3, d0, d1, d2, u0, u1, u2)
    do k=2, nz
      n0=0; n1=0; n2=0; n3=0; d0=0; d1=0; d2=0; u0=0; u1=0; u2=0
      !$acc loop vector collapse(2) reduction(+:n0, n1, n2, n3, d0, d1, d2, u0, u1, u2) &
      !$acc private(kp0, kp1, kposwf, ksu, ksl, jsu, sm, advpos, advneg, fu, fc, fd, fdels, fcurvs, s, fgt1, fgt2, &
      !$acc sf, tmp, ct, cat, d, vel)
      do i=xs-1, xe-1
        do j=ys, ye
          kp1=min(k+1, nz)
          kp0=kp1-1
          sm=sign(real(.5, kind=TVD_PRECISION), u(k,j,i))
          advpos=HALF+sm
          advneg=HALF-sm
          fu=zf(k,j,i-1)*advpos+zf(k,j,i+2)*advneg
          fc=zf(k,j,i)*advpos+zf(k,j,i+1)*advneg
          fd=zf(k,j,i+1)*advpos+zf(k,j,i)*advneg
          fdels=fd-fu
          fcurvs=fd-2.0_TVD_PRECISION*fc+fu
          if (u(k,j,i) .gt. ZERO) then
            s=ZERO
#ifdef W_ACTIVE
            s=s+rdz(k)*(max(ZERO, w(k,j,i))+abs(min(ZERO, w(k-1,j,i))))
#endif
#ifdef V_ACTIVE
            s=s+cy*(max(ZERO, v(k,j,i))+abs(min(ZERO, v(k,j-1,i))))
#endif
#ifdef U_ACTIVE
            s=s+cx*(u(k,j,i)+abs(min(ZERO, u(k,j,i-1))))
#endif
            s=s*dt
          else
            s=ZERO
#ifdef W_ACTIVE
            s=s+rdz(k)*(max(ZERO, w(k,j,i+1))+abs(min(ZERO, w(k-1,j,i+1))))
#endif
#ifdef V_ACTIVE
            s=s+cy*(max(ZERO, v(k,j,i+1))+abs(min(ZERO, v(k,j-1,i+1))))
#endif
#ifdef U_ACTIVE
            s=s+cx*(max(ZERO, u(k,j,i+1))-u(k,j,i))
#endif
            s=s*dt
          end if
          fgt1=ZERO
#ifdef W_ACTIVE
          sf=0.125_TVD_PRECISION*(w(k,j,i)+w(k-1,j,i)+w(k,j,i+1)+w(k-1,j,i+1))
          kposwf=nint(HALF+sign(real(0.5, kind=TVD_PRECISION), sf))
          ksu=kp1*(1-kposwf)+(k-1)*kposwf
          ksl=kp0*(1-kposwf)+k*kposwf
          tmp=zf(ksl,j,i)-zf(ksu,j,i)
          tmp=tmp*advpos+(zf(ksl,j,i+1)-zf(ksu,j,i+1))*advneg
          fgt1=abs(sf)*rdz(k)*dt*tmp
#endif
          fgt2=ZERO
#ifdef V_ACTIVE
          sf=0.125_TVD_PRECISION*(v(k,j,i+1)+v(k,j,i)+v(k,j-1,i+1)+v(k,j-1,i))
          jsu=j-nint(sign(real(1.0, kind=TVD_PRECISION), sf))
          ct=zf(k,jsu,i)
          ct=ct*advpos
          ct=ct+zf(k,jsu,i+1)*advneg
          fgt2=abs(sf)*cy*dt*(fc-ct)
#endif
          call classify_xy(u(k,j,i), dt, s, fdels, fd, fc, fu, fgt1, fgt2, cx, fcurvs, cat, d)
          vel=abs(u(k,j,i))
          select case (cat)
          case (0); n0=n0+1; d0=d0+d; u0=u0+vel*d
          case (1); n1=n1+1; d1=d1+d; u1=u1+vel*d
          case (2); n2=n2+1; d2=d2+d; u2=u2+vel*d
          case default; n3=n3+1
          end select
        end do
      end do
      st(1,k,1)=n0; st(2,k,1)=n1; st(3,k,1)=n2; st(4,k,1)=n3; st(5,k,1)=d0; st(6,k,1)=d1; st(7,k,1)=d2
      st(8,k,1)=u0; st(9,k,1)=u1; st(10,k,1)=u2
    end do

    ! ---------------------------------------------------------------- y faces (fy(k,j,i), j=ys-1..ye-1)
    !$acc parallel loop gang vector_length(256) default(present) copy(st) private(n0, n1, n2, n3, d0, d1, d2, u0, u1, u2)
    do k=2, nz
      n0=0; n1=0; n2=0; n3=0; d0=0; d1=0; d2=0; u0=0; u1=0; u2=0
      !$acc loop vector collapse(2) reduction(+:n0, n1, n2, n3, d0, d1, d2, u0, u1, u2) &
      !$acc private(kp0, kp1, kposwf, ksu, ksl, jofset, jperiod, sm, advpos, advneg, fu, fc, fd, fdels, fcurvs, s, &
      !$acc fgt1, fgt2, sf, tmp, posuf, cat, d, vel)
      do i=xs, xe
        do j=ys-1, ye-1
          kp1=min(k+1, nz)
          kp0=kp1-1
          sm=sign(0.5_TVD_PRECISION, v(k,j,i))
          advpos=HALF+sm
          advneg=HALF-sm
          jofset=nint(advneg)
          jperiod=merge(0, 1, j .gt. 1)
          fu=zf(k,j-1+jperiod,i)*advpos+zf(k,j+2,i)*advneg
          fc=zf(k,j,i)*advpos+zf(k,j+1,i)*advneg
          fd=zf(k,j+1,i)*advpos+zf(k,j,i)*advneg
          fdels=fd-fu
          fcurvs=fd-2.0_TVD_PRECISION*fc+fu
          s=ZERO
#ifdef W_ACTIVE
          s=s+rdz(k)*(max(ZERO, w(k,j+jofset,i))+abs(min(ZERO, w(k-1,j+jofset,i))))
#endif
#ifdef V_ACTIVE
          s=s+cy*(max(ZERO, v(k,j+jofset,i))+abs(min(ZERO, v(k,j-1+jofset+jperiod,i))))
#endif
#ifdef U_ACTIVE
          s=s+cx*(max(ZERO, u(k,j+jofset,i))+abs(min(ZERO, u(k,j+jofset,i-1))))
#endif
          s=s*dt
          fgt1=ZERO
#ifdef W_ACTIVE
          sf=0.125_TVD_PRECISION*(w(k,j,i)+w(k-1,j,i)+w(k,j+1,i)+w(k-1,j+1,i))
          kposwf=nint(HALF+sign(real(0.5, kind=TVD_PRECISION), sf))
          ksu=kp1*(1-kposwf)+(k-1)*kposwf
          ksl=kp0*(1-kposwf)+k*kposwf
          tmp=zf(ksl,j+jofset,i)-zf(ksu,j+jofset,i)
          fgt1=abs(sf)*rdz(k)*dt*tmp
#endif
          fgt2=ZERO
#ifdef U_ACTIVE
          sf=0.125_TVD_PRECISION*(u(k,j,i-1)+u(k,j,i)+u(k,j+1,i-1)+u(k,j+1,i))
          posuf=HALF+sign(real(.5, kind=TVD_PRECISION), sf)
          fgt2=abs(sf)*cx*dt*(fc-(zf(k,j+jofset,i+1)*(1.-posuf)+zf(k,j+jofset,i-1)*posuf))
#endif
          call classify_xy(v(k,j,i), dt, s, fdels, fd, fc, fu, fgt1, fgt2, cy, fcurvs, cat, d)
          vel=abs(v(k,j,i))
          select case (cat)
          case (0); n0=n0+1; d0=d0+d; u0=u0+vel*d
          case (1); n1=n1+1; d1=d1+d; u1=u1+vel*d
          case (2); n2=n2+1; d2=d2+d; u2=u2+vel*d
          case default; n3=n3+1
          end select
        end do
      end do
      st(1,k,2)=n0; st(2,k,2)=n1; st(3,k,2)=n2; st(4,k,2)=n3; st(5,k,2)=d0; st(6,k,2)=d1; st(7,k,2)=d2
      st(8,k,2)=u0; st(9,k,2)=u1; st(10,k,2)=u2
    end do

    ! ---------------------------------------------------------------- z faces (fz(k+1,j,i), k=2..nz-1)
    !$acc parallel loop gang vector_length(256) default(present) copy(st) private(n0, n1, n2, n3, d0, d1, d2, u0, u1, u2)
    do k=2, nz-1
      n0=0; n1=0; n2=0; n3=0; d0=0; d1=0; d2=0; u0=0; u1=0; u2=0
      !$acc loop vector collapse(2) reduction(+:n0, n1, n2, n3, d0, d1, d2, u0, u1, u2) &
      !$acc private(kofset, sm, advpos, advneg, fu, fc, fd, fdels, fcurvs, s, fgt1, fgt2, rdu, rdc, cat, d, vel)
      do i=xs, xe
        do j=ys, ye
          if (k <= nz-2) then
            sm=sign(real(.5, kind=TVD_PRECISION), w(k,j,i))
            advpos=HALF+sm
            advneg=HALF-sm
            kofset=nint(advneg)
            fu=zf(k-1,j,i)*advpos+zf(k+2,j,i)*advneg
            fc=zf(k+kofset,j,i)
            fd=zf(k+1,j,i)*advpos+zf(k,j,i)*advneg
            fcurvs=fd-2.0_TVD_PRECISION*fc+fu
            fdels=fd-fu
            s=ZERO
#ifdef W_ACTIVE
            s=s+rdz(k+kofset)*(max(ZERO, w(k+kofset,j,i))+abs(min(ZERO, w(k-1+kofset,j,i))))
#endif
#ifdef V_ACTIVE
            s=s+cy*(max(ZERO, v(k+kofset,j,i))+abs(min(ZERO, v(k+kofset,j-1,i))))
#endif
#ifdef U_ACTIVE
            s=s+cx*(max(ZERO, u(k+kofset,j,i))+abs(min(ZERO, u(k+kofset,j,i-1))))
#endif
            s=s*dt
            fgt1=ZERO
#ifdef V_ACTIVE
            fgt1=grad_y_one(v(k,j-1,i), v(k,j,i), v(k+1,j-1,i), v(k+1,j,i), zf(k+kofset,j-1,i), zf(k+kofset,j+1,i), &
                 cy, dt, fc)
#endif
            fgt2=ZERO
#ifdef U_ACTIVE
            fgt2=grad_x(u(k,j,i-1), u(k,j,i), u(k+1,j,i-1), u(k+1,j,i), zf(k+kofset,j,i+1), zf(k+kofset,j,i-1), &
                 cx, dt, fc)
#endif
            rdu=rdzn(k)*advpos+rdzn(k+2)*advneg
            rdc=rdz(k)*advpos+rdz(k+1)*advneg
          else
            if (w(k,j,i) .ge. ZERO) then
              fu=zf(k-1,j,i)
              fc=zf(k,j,i)
              fd=zf(k+1,j,i)
            else
              fu=2.0_TVD_PRECISION*zf(k+1,j,i)-zf(k,j,i)
              fc=zf(k+1,j,i)
              fd=zf(k,j,i)
            end if
            fcurvs=fd-2.0_TVD_PRECISION*fc+fu
            fdels=fd-fu
            if (w(k,j,i) .ge. ZERO) then
              s=ZERO
#ifdef W_ACTIVE
              s=s+rdz(k)*(w(k,j,i)+abs(min(ZERO, w(k-1,j,i))))
#endif
#ifdef V_ACTIVE
              s=s+cy*(max(ZERO, v(k,j,i))+abs(min(ZERO, v(k,j-1,i))))
#endif
#ifdef U_ACTIVE
              s=s+cx*(max(ZERO, u(k,j,i))+abs(min(ZERO, u(k,j,i-1))))
#endif
              s=s*dt
              fgt1=ZERO
#ifdef V_ACTIVE
              fgt1=grad_y_one(v(k,j-1,i), v(k,j,i), v(k+1,j-1,i), v(k+1,j,i), zf(k,j-1,i), zf(k,j+1,i), cy, dt, fc)
#endif
              fgt2=ZERO
#ifdef U_ACTIVE
              fgt2=grad_x(u(k,j,i-1), u(k,j,i), u(k+1,j,i-1), u(k+1,j,i), zf(k,j,i+1), zf(k,j,i-1), cx, dt, fc)
#endif
              rdu=rdzn(k)
              rdc=rdz(k)
            else
              s=ZERO
#ifdef W_ACTIVE
              s=s+(-w(k,j,i)*rdz(min(nz, k+1)))
#endif
#ifdef V_ACTIVE
              s=s+cy*(max(ZERO, v(k+1,j,i))+abs(min(ZERO, v(k+1,j-1,i))))
#endif
#ifdef U_ACTIVE
              s=s+cx*(max(ZERO, u(k+1,j,i))+abs(min(ZERO, u(k+1,j,i-1))))
#endif
              s=s*dt
              fgt1=ZERO
#ifdef V_ACTIVE
              fgt1=grad_y_one(v(k,j-1,i), v(k,j,i), v(k+1,j-1,i), v(k+1,j,i), zf(k+1,j-1,i), zf(k+1,j+1,i), &
                   cy, dt, fc)
#endif
              fgt2=ZERO
#ifdef U_ACTIVE
              fgt2=grad_x(u(k,j,i-1), u(k,j,i), u(k+1,j,i-1), u(k+1,j,i), zf(k+1,j,i+1), zf(k+1,j,i-1), cx, dt, fc)
#endif
              rdu=rdzn(nz)
              rdc=rdz(min(nz, k+1))
            end if
          end if
          call classify_w(w(k,j,i), dt, s, rdc, fdels, fd, fc, fu, rdu, fgt1, fgt2, dzn(k+1), rdzn(k+1), fcurvs, &
               cat, d)
          vel=abs(w(k,j,i))
          select case (cat)
          case (0); n0=n0+1; d0=d0+d; u0=u0+vel*d
          case (1); n1=n1+1; d1=d1+d; u1=u1+vel*d
          case (2); n2=n2+1; d2=d2+d; u2=u2+vel*d
          case default; n3=n3+1
          end select
        end do
      end do
      st(1,k,3)=n0; st(2,k,3)=n1; st(3,k,3)=n2; st(4,k,3)=n3; st(5,k,3)=d0; st(6,k,3)=d1; st(7,k,3)=d2
      st(8,k,3)=u0; st(9,k,3)=u1; st(10,k,3)=u2
    end do
  end subroutine tvd_face_stats

  !> category (0 flat, 1 ext, 2 lim, 3 unlim) and d = |F_hi - F_used|, from the operations of the flux selection in
  !! tvd_face_fluxes and flux_xy
  subroutine classify_xy(data_value, dt, sum_cfl_out, fdels, fd, fc, fu, fgt1, fgt2, c, fcurvs, cat, d)
    !$acc routine seq
    real(kind=TVD_PRECISION), intent(in) :: dt, sum_cfl_out, fdels, fd, fc, fu, fgt1, fgt2, c, fcurvs
    real(kind=FIELD_PRECISION), intent(in) :: data_value
    integer, intent(out) :: cat
    real(kind=TVD_PRECISION), intent(out) :: d
    real(kind=TVD_PRECISION) :: cflmod, hrcfl, hcfl, cflcoef, rfdels, ffs, fnfs, fncs, fnrefs, ftemp
    cflmod=abs(data_value*c*dt)
    hrcfl=1.0_TVD_PRECISION/(sum_cfl_out+1.e-30_TVD_PRECISION)
    hcfl=0.5_TVD_PRECISION*cflmod
    cflcoef=r6*(1.0_TVD_PRECISION-cflmod*cflmod)
    ffs=0.5_TVD_PRECISION*(fd+fc)-hcfl*(fd-fc)-cflcoef*fcurvs - fgt1 - fgt2
    if (abs(fcurvs) .ge. abs(fdels)) then
      cat=1
      if (fdels == ZERO .and. fcurvs == ZERO) cat=0
      d=abs(ffs-fc)
    else
      rfdels=1.0_TVD_PRECISION/(fdels+1.e-30_TVD_PRECISION)
      fnfs=(ffs-fu)*rfdels
      fncs=(fc-fu)*rfdels
      fnrefs=fncs*hrcfl
      ftemp=max(fncs,min(fnfs,fnrefs,1.0_TVD_PRECISION))
      if (ftemp /= fnfs) then
        cat=2
        d=abs((fnfs-ftemp)*fdels)
      else
        cat=3
        d=ZERO
      end if
    end if
  end subroutine classify_xy

  !> as classify_xy for the vertical faces (flux_w)
  subroutine classify_w(data_value, dt, sum_cfl_out, rdc, fdels, fd, fc, fu, rdu, fgt1, fgt2, dd, rdd, fcurvs, cat, d)
    !$acc routine seq
    real(kind=TVD_PRECISION), intent(in) :: dt, sum_cfl_out, rdc, fdels, fd, fc, fu, rdu, fgt1, fgt2, dd, rdd, fcurvs
    real(kind=FIELD_PRECISION), intent(in) :: data_value
    integer, intent(out) :: cat
    real(kind=TVD_PRECISION), intent(out) :: d
    real(kind=TVD_PRECISION) :: cflmod, hrcfl, hcfl, cflcoef, rfdels, ffs, fnfs, fncs, fnrefs, ftemp
    cflmod=abs(data_value*rdd*dt)
    hrcfl=1.0_TVD_PRECISION/(sum_cfl_out+1.e-30_TVD_PRECISION)
    hcfl=0.5_TVD_PRECISION*cflmod
    cflcoef=r6*(1.0_TVD_PRECISION-cflmod*cflmod)*(dd*dd*rdc)
    ffs=0.5_TVD_PRECISION*(fd+fc)-hcfl*(fd-fc)-cflcoef*((fd-fc)*rdd-(fc-fu)*rdu) - fgt1 - fgt2
    if (abs(fcurvs) .ge. abs(fdels)) then
      cat=1
      if (fdels == ZERO .and. fcurvs == ZERO) cat=0
      d=abs(ffs-fc)
    else
      rfdels=1.0_TVD_PRECISION/(fdels+1.e-30_TVD_PRECISION)
      fnfs=(ffs-fu)*rfdels
      fncs=(fc-fu)*rfdels
      fnrefs=fncs*hrcfl
      ftemp=max(fncs,min(fnfs,fnrefs,1.0_TVD_PRECISION))
      if (ftemp /= fnfs) then
        cat=2
        d=abs((fnfs-ftemp)*fdels)
      else
        cat=3
        d=ZERO
      end if
    end if
  end subroutine classify_w

  real(kind=TVD_PRECISION) function grad_y_one(vkjm1, vkj, vk1jm1, vk1j, zjm1, zjp1, cy, dt, fc)
    !$acc routine seq
    real(kind=TVD_PRECISION), intent(in) :: cy, dt, fc
    real(kind=FIELD_PRECISION), intent(in) :: vkjm1, vkj, vk1jm1, vk1j, zjm1, zjp1
    real(kind=TVD_PRECISION) :: sf, ct
    sf=0.125_TVD_PRECISION*(vkjm1+vkj+vk1jm1+vk1j)
    if (nint(sign(real(1.0, kind=TVD_PRECISION), sf)) == 1) then
      ct=zjm1
    else
      ct=zjp1
    end if
    grad_y_one=abs(sf)*cy*dt*(fc-ct)
  end function grad_y_one

  real(kind=TVD_PRECISION) function grad_x(ukim1, uki, uk1im1, uk1i, s1, s2, cx, dt, fc)
    !$acc routine seq
    real(kind=TVD_PRECISION), intent(in) :: cx, dt, fc
    real(kind=FIELD_PRECISION), intent(in) :: ukim1, uki, uk1im1, uk1i, s1, s2
    real(kind=TVD_PRECISION) :: sf, posuf
    sf=0.125_TVD_PRECISION*(ukim1+uki+uk1im1+uk1i)
    posuf=0.5_TVD_PRECISION+sign(real(.5, kind=TVD_PRECISION), sf)
    grad_x=ABS(sf)*cx*dt*(fc-(s1*(1.-posuf)+s2*posuf))
  end function grad_x
end module gpu_tvdstats_mod
