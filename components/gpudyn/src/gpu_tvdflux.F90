!> TVD (ultimate-quickest) face fluxes for one scalar field, one thread per point, explicit-shape arrays.
!!
!! The arithmetic is that of ultimateflux.F90 (via EPCC's OpenACC version, ultimatefluxacc.F90, by Christopher Day,
!! Andrew Clarke and Nick Brown, BSD-3-Clause as MONC; see gpu_ultimateflux.F90), written out per point with the
!! stencil, gradient-term and flux helpers inlined in the same operation order, so results are bit-identical to
!! ultflx(j, i, ..., kdof=0, kmin=2, kmax=nz) called for each column (j, i), j=ys-1..ye, i=xs-1..xe:
!!   fx(k,j,i+1)  x flux (west face of column i+1), k=2..nz
!!   fy(k,j,i)    y flux (north face), k=2..nz, not on row jend (local_domain_end_index) of the last rank in y
!!   fz(k+1,j,i)  vertical flux, k=2..nz-2 (mid column), k=nz-1 (top), and fz(2,j,i)=0
!!
!! Precision: the arithmetic, the scalars cx, cy, dt, the vertical-grid factors and the fluxes are TVD_PRECISION
!! (datadefn_mod; equal to FIELD_PRECISION, so double by default and single in the mixed build). The fields u, v, w,
!! zf are FIELD_PRECISION. With the default build the code and results are unchanged.
module gpu_tvdflux_mod
  use datadefn_mod, only : FIELD_PRECISION, TVD_PRECISION
  implicit none

#ifndef TEST_MODE
  private
#endif

  real(kind=TVD_PRECISION), parameter :: r6 = 1.0_TVD_PRECISION/6.0_TVD_PRECISION
  real(kind=TVD_PRECISION), parameter :: HALF = 0.5_TVD_PRECISION, ZERO = 0.0_TVD_PRECISION

  public tvd_face_fluxes
contains

  subroutine tvd_face_fluxes(nz, ny, nx, ys, ye, xs, xe, jend, skip_last_y, u, v, w, zf, cx, cy, dt, rdz, rdzn, dzn, &
       fx, fy, fz)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe, jend
    logical, intent(in) :: skip_last_y
    real(kind=FIELD_PRECISION), dimension(nz, ny, nx), intent(in) :: u, v, w, zf
    real(kind=TVD_PRECISION), intent(in) :: cx, cy, dt
    real(kind=TVD_PRECISION), dimension(nz), intent(in) :: rdz, rdzn, dzn
    real(kind=TVD_PRECISION), dimension(nz, ny, nx), intent(inout) :: fx, fy, fz
    integer :: i, j, k, kp0, kp1, kposwf, ksu, ksl, jofset, jperiod, kofset, jsu, ki
    real(kind=TVD_PRECISION) :: sm, advpos, advneg, fu, fc, fd, fdels, fcurvs, s, fgt1, fgt2, sf, tmp, posuf, &
         ct, rdu, rdc

    ! ---------------------------------------------------------------- x fluxes (handle_x_direction_fluxes)
    !$acc parallel loop collapse(3) default(present) &
    !$acc private(kp0, kp1, kposwf, ksu, ksl, jsu, sm, advpos, advneg, fu, fc, fd, fdels, fcurvs, s, fgt1, fgt2, sf, tmp, ct)
    do i=xs-1, xe
      do j=ys-1, ye
        do k=2, nz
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
          if (abs(fcurvs) .ge. abs(fdels)) then
            fx(k,j,i+1)=fc
          else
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
            ! calculate_gradient_term_in_z with two source columns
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
            ! calculate_gradient_term_in_y with data=v(:,:,i+1), data_two=v(:,:,i), two terms
            sf=0.125_TVD_PRECISION*(v(k,j,i+1)+v(k,j,i)+v(k,j-1,i+1)+v(k,j-1,i))
            jsu=j-nint(sign(real(1.0, kind=TVD_PRECISION), sf))
            ct=zf(k,jsu,i)
            ct=ct*advpos
            ct=ct+zf(k,jsu,i+1)*advneg
            fgt2=abs(sf)*cy*dt*(fc-ct)
#endif
            fx(k,j,i+1)=flux_xy(u(k,j,i), dt, s, fdels, fd, fc, fu, fgt1, fgt2, cx, fcurvs)
          end if
        end do
      end do
    end do

    ! ---------------------------------------------------------------- y fluxes (handle_y_direction_fluxes)
    !$acc parallel loop collapse(3) default(present) &
    !$acc private(kp0, kp1, kposwf, ksu, ksl, jofset, jperiod, sm, advpos, advneg, fu, fc, fd, fdels, fcurvs, s, &
    !$acc fgt1, fgt2, sf, tmp, posuf)
    do i=xs-1, xe
      do j=ys-1, ye
        do k=2, nz
          if (skip_last_y .and. j == jend) cycle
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
          if (abs(fcurvs) .ge. abs(fdels)) then
            fy(k,j,i)=fc
          else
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
            ! calculate_gradient_term_in_z with one source column
            sf=0.125_TVD_PRECISION*(w(k,j,i)+w(k-1,j,i)+w(k,j+1,i)+w(k-1,j+1,i))
            kposwf=nint(HALF+sign(real(0.5, kind=TVD_PRECISION), sf))
            ksu=kp1*(1-kposwf)+(k-1)*kposwf
            ksl=kp0*(1-kposwf)+k*kposwf
            tmp=zf(ksl,j+jofset,i)-zf(ksu,j+jofset,i)
            fgt1=abs(sf)*rdz(k)*dt*tmp
#endif
            fgt2=ZERO
#ifdef U_ACTIVE
            ! calculate_gradient_term_in_x, kpv=0
            sf=0.125_TVD_PRECISION*(u(k,j,i-1)+u(k,j,i)+u(k,j+1,i-1)+u(k,j+1,i))
            posuf=HALF+sign(real(.5, kind=TVD_PRECISION), sf)
            fgt2=abs(sf)*cx*dt*(fc-(zf(k,j+jofset,i+1)*(1.-posuf)+zf(k,j+jofset,i-1)*posuf))
#endif
            fy(k,j,i)=flux_xy(v(k,j,i), dt, s, fdels, fd, fc, fu, fgt1, fgt2, cy, fcurvs)
          end if
        end do
      end do
    end do

    ! ---------------------------------------------------------------- vertical fluxes (middle and top of column)
    !$acc parallel loop collapse(3) default(present) &
    !$acc private(kofset, jsu, ki, sm, advpos, advneg, fu, fc, fd, fdels, fcurvs, s, fgt1, fgt2, sf, posuf, ct, rdu, rdc)
    do i=xs-1, xe
      do j=ys-1, ye
        do k=2, nz-1
          if (k == 2) fz(2,j,i)=ZERO
          if (k <= nz-2) then
            ! handle_vertical_fluxes_middleofcolumn
            sm=sign(real(.5, kind=TVD_PRECISION), w(k,j,i))
            advpos=HALF+sm
            advneg=HALF-sm
            kofset=nint(advneg)
            fu=zf(k-1,j,i)*advpos+zf(k+2,j,i)*advneg
            fc=zf(k+kofset,j,i)
            fd=zf(k+1,j,i)*advpos+zf(k,j,i)*advneg
            fcurvs=fd-2.0_TVD_PRECISION*fc+fu
            fdels=fd-fu
            if (abs(fcurvs) .ge. abs(fdels)) then
              fz(k+1,j,i)=fc
            else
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
              fz(k+1,j,i)=flux_w(w(k,j,i), dt, s, rdc, fdels, fd, fc, fu, rdu, fgt1, fgt2, dzn(k+1), rdzn(k+1))
            end if
          else
            ! handle_vertical_fluxes_topofcolumn, k=nz-1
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
            if (abs(fcurvs) .ge. abs(fdels)) then
              fz(k+1,j,i)=fc
            else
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
              fz(k+1,j,i)=flux_w(w(k,j,i), dt, s, rdc, fdels, fd, fc, fu, rdu, fgt1, fgt2, dzn(k+1), rdzn(k+1))
            end if
          end if
        end do
      end do
    end do
  end subroutine tvd_face_fluxes

  !> calculate_gradient_term_in_y without data_two/term_data_two: specific face from data(k, j-1:j), data(k+1, j-1:j);
  !! the upwind term is zf at row j+1 (face < 0) or j-1 (face >= 0), passed as zjm1, zjp1
  real(kind=TVD_PRECISION) function grad_y_one(vkjm1, vkj, vk1jm1, vk1j, zjm1, zjp1, cy, dt, fc)
    !$acc routine seq
    real(kind=TVD_PRECISION), intent(in) :: cy, dt, fc
    real(kind=FIELD_PRECISION), intent(in) :: vkjm1, vkj, vk1jm1, vk1j, zjm1, zjp1
    real(kind=TVD_PRECISION) :: sf, ct
    sf=0.125_TVD_PRECISION*(vkjm1+vkj+vk1jm1+vk1j)
    ! jsu = j - nint(sign(1, sf)): j-1 when sf >= 0, j+1 when sf < 0
    if (nint(sign(real(1.0, kind=TVD_PRECISION), sf)) == 1) then
      ct=zjm1
    else
      ct=zjp1
    end if
    grad_y_one=abs(sf)*cy*dt*(fc-ct)
  end function grad_y_one

  !> calculate_gradient_term_in_x with kpv=1 (columns i-1, i at k and k+1)
  real(kind=TVD_PRECISION) function grad_x(ukim1, uki, uk1im1, uk1i, s1, s2, cx, dt, fc)
    !$acc routine seq
    real(kind=TVD_PRECISION), intent(in) :: cx, dt, fc
    real(kind=FIELD_PRECISION), intent(in) :: ukim1, uki, uk1im1, uk1i, s1, s2
    real(kind=TVD_PRECISION) :: sf, posuf
    sf=0.125_TVD_PRECISION*(ukim1+uki+uk1im1+uk1i)
    posuf=0.5_TVD_PRECISION+sign(real(.5, kind=TVD_PRECISION), sf)
    grad_x=ABS(sf)*cx*dt*(fc-(s1*(1.-posuf)+s2*posuf))
  end function grad_x

  !> calculate_flux_in_x / calculate_flux_in_y (identical bodies; c = cx or cy)
  real(kind=TVD_PRECISION) function flux_xy(data_value, dt, sum_cfl_out, fdels, fd, fc, fu, fgt1, fgt2, c, fcurvs)
    !$acc routine seq
    real(kind=TVD_PRECISION), intent(in) :: dt, sum_cfl_out, fdels, fd, fc, fu, fgt1, fgt2, c, fcurvs
    real(kind=FIELD_PRECISION), intent(in) :: data_value
    real(kind=TVD_PRECISION) :: cflmod, hrcfl, hcfl, cflcoef, rfdels, ffs, fnfs, fncs, fnrefs, ftemp
    cflmod=abs(data_value*c*dt)
    hrcfl=1.0_TVD_PRECISION/(sum_cfl_out+1.e-30_TVD_PRECISION)
    hcfl=0.5_TVD_PRECISION*cflmod
    cflcoef=r6*(1.0_TVD_PRECISION-cflmod*cflmod)
    rfdels=1.0_TVD_PRECISION/(fdels+1.e-30_TVD_PRECISION)
    ffs=0.5_TVD_PRECISION*(fd+fc)-hcfl*(fd-fc)-cflcoef*fcurvs - fgt1 - fgt2
    fnfs=(ffs-fu)*rfdels
    fncs=(fc-fu)*rfdels
    fnrefs=fncs*hrcfl
    ftemp=max(fncs,min(fnfs,fnrefs,1.0_TVD_PRECISION))
    flux_xy=ftemp*fdels + fu
  end function flux_xy

  !> calculate_flux_in_w with dd=dzn(k+1), rdd=rdzn(k+1) passed in
  real(kind=TVD_PRECISION) function flux_w(data_value, dt, sum_cfl_out, rdc, fdels, fd, fc, fu, rdu, fgt1, fgt2, &
       dd, rdd)
    !$acc routine seq
    real(kind=TVD_PRECISION), intent(in) :: dt, sum_cfl_out, rdc, fdels, fd, fc, fu, rdu, fgt1, fgt2, dd, rdd
    real(kind=FIELD_PRECISION), intent(in) :: data_value
    real(kind=TVD_PRECISION) :: cflmod, hrcfl, hcfl, cflcoef, rfdels, ffs, fnfs, fncs, fnrefs, ftemp
    cflmod=abs(data_value*rdd*dt)
    hrcfl=1.0_TVD_PRECISION/(sum_cfl_out+1.e-30_TVD_PRECISION)
    hcfl=0.5_TVD_PRECISION*cflmod
    cflcoef=r6*(1.0_TVD_PRECISION-cflmod*cflmod)*(dd*dd*rdc)
    rfdels=1.0_TVD_PRECISION/(fdels+1.e-30_TVD_PRECISION)
    ffs=0.5_TVD_PRECISION*(fd+fc)-hcfl*(fd-fc)-cflcoef*((fd-fc)*rdd-(fc-fu)*rdu) - fgt1 - fgt2
    fnfs=(ffs-fu)*rfdels
    fncs=(fc-fu)*rfdels
    fnrefs=fncs*hrcfl
    ftemp=max(fncs,min(fnfs,fnrefs,1.0_TVD_PRECISION))
    flux_w=ftemp*fdels + fu
  end function flux_w
end module gpu_tvdflux_mod
