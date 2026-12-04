!> Whole-field (OpenACC) versions of forcing (subsidence and time-independent tendencies, the BOMEX subset) and
!! simplecloud (saturation adjustment). Interior columns only, as the originals.
module gpu_physics_mod
  use state_mod, only : model_state_type, FORWARD_STEPPING
  use datadefn_mod, only : DEFAULT_PRECISION, FIELD_PRECISION
  use logging_mod, only : LOG_ERROR, log_master_log
  use science_constants_mod, only : rlvap_over_cp
  use saturation_mod, only : qsaturation, dqwsatdt
  use gpu_pointwise_mod, only : grid_dims
  use forcing_mod, only : TENDENCY, l_subs_pl_theta, l_subs_pl_q, l_subs_local_theta, l_subs_local_q, &
       l_constant_forcing_theta, l_constant_forcing_q, l_constant_forcing_u, l_constant_forcing_v, &
       constant_forcing_type_theta, constant_forcing_type_q, use_time_varying_subsidence, use_time_varying_theta, &
       use_time_varying_q
  use simplecloud_mod, only : iqv, iql, k_cloudmax
  implicit none

#ifndef TEST_MODE
  private
#endif

  public gpu_forcing_timestep, gpu_simplecloud_timestep
contains

  ! ---------------------------------------------------------------------------------------------- forcing
  subroutine gpu_forcing_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe, n

    if (current_state%timestep < 3 .and. (.not. current_state%reconfig_run)) return
    if (use_time_varying_subsidence .or. use_time_varying_theta .or. use_time_varying_q .or. l_constant_forcing_u &
         .or. l_constant_forcing_v) call log_master_log(LOG_ERROR, "gpu_dyn forcing: only constant forcing of th and q")
    if ((l_constant_forcing_theta .and. constant_forcing_type_theta /= TENDENCY) .or. &
         (l_constant_forcing_q .and. constant_forcing_type_q /= TENDENCY)) &
         call log_master_log(LOG_ERROR, "gpu_dyn forcing: only TENDENCY forcing")
    if ((l_subs_pl_theta .and. .not. l_subs_local_theta) .or. (l_subs_pl_q .and. .not. l_subs_local_q)) &
         call log_master_log(LOG_ERROR, "gpu_dyn forcing: only local subsidence")
    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    associate(vc => current_state%global_grid%configuration%vertical)
      if (l_subs_pl_theta) then
        call subs_wind(nz, ny, nx, ys, ye, xs, xe, vc%w_subs, vc%tzc1, vc%tzc2, current_state%zu%data, &
             current_state%su%data)
        call subs_wind(nz, ny, nx, ys, ye, xs, xe, vc%w_subs, vc%tzc1, vc%tzc2, current_state%zv%data, &
             current_state%sv%data)
        call subs_scalar(nz, ny, nx, ys, ye, xs, xe, vc%w_subs, vc%rdzn, vc%thref, .true., current_state%zth%data, &
             current_state%sth%data)
      end if
      if (l_subs_pl_q) then
        do n=1, current_state%number_q_fields
          call subs_scalar(nz, ny, nx, ys, ye, xs, xe, vc%w_subs, vc%rdzn, vc%thref, .false., &
               current_state%zq(n)%data, current_state%sq(n)%data)
        end do
      end if
      if (l_constant_forcing_theta) &
           call add_profile(nz, ny, nx, ys, ye, xs, xe, vc%theta_force, current_state%sth%data)
      if (l_constant_forcing_q) then
        do n=1, current_state%number_q_fields
          if (current_state%l_forceq(n)) &
               call add_profile(nz, ny, nx, ys, ye, xs, xe, vc%q_force(:, n), current_state%sq(n)%data)
        end do
      end if
    end associate
  end subroutine gpu_forcing_timestep

  !> apply_subsidence_to_flow_fields with local gradients (forcing.F90); note the default-real literal 2.0
  subroutine subs_wind(nz, ny, nx, ys, ye, xs, xe, w_subs, tzc1, tzc2, zf, sf)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION), intent(in) :: w_subs(nz), tzc1(nz), tzc2(nz)
    real(kind=FIELD_PRECISION), intent(in) :: zf(nz, ny, nx)
    real(kind=FIELD_PRECISION), intent(inout) :: sf(nz, ny, nx)
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: usub
    !$acc parallel loop collapse(3) default(present) private(usub)
    do i=xs, xe
      do j=ys, ye
        do k=2, nz
          if (k < nz) then
            usub=2.0*(w_subs(k-1)*tzc1(k)*(zf(k,j,i)-zf(k-1,j,i))+w_subs(k)*tzc2(k)*(zf(k+1,j,i)-zf(k,j,i)))
          else
            usub=2.0*(w_subs(k-1)*tzc1(k)*(zf(k,j,i)-zf(k-1,j,i)))
          end if
          sf(k,j,i)=sf(k,j,i)-usub
        end do
      end do
    end do
  end subroutine subs_wind

  !> apply_subsidence_to_theta / _to_q_fields with local gradients; theta adds thref to the profile
  subroutine subs_scalar(nz, ny, nx, ys, ye, xs, xe, w_subs, rdzn, thref, add_ref, zf, sf)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION), intent(in) :: w_subs(nz), rdzn(nz), thref(nz)
    real(kind=FIELD_PRECISION), intent(in) :: zf(nz, ny, nx)
    logical, intent(in) :: add_ref
    real(kind=FIELD_PRECISION), intent(inout) :: sf(nz, ny, nx)
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: sub, pk, pkp1, pkm1
    !$acc parallel loop collapse(3) default(present) private(sub, pk, pkp1, pkm1)
    do i=xs, xe
      do j=ys, ye
        do k=2, nz
          if (add_ref) then
            pk=zf(k,j,i)+thref(k)
          else
            pk=zf(k,j,i)
          end if
          if (k < nz) then
            if (add_ref) then
              pkp1=zf(k+1,j,i)+thref(k+1)
            else
              pkp1=zf(k+1,j,i)
            end if
            sub=w_subs(k)*(pkp1-pk)*rdzn(k+1)
          else
            if (add_ref) then
              pkm1=zf(k-1,j,i)+thref(k-1)
            else
              pkm1=zf(k-1,j,i)
            end if
            sub=w_subs(k)*(pk-pkm1)*rdzn(k)
          end if
          sf(k,j,i)=sf(k,j,i)-sub
        end do
      end do
    end do
  end subroutine subs_scalar

  !> s(k) += 1.0*force(k), k=2..nz-1 (TENDENCY forcing; dtm_scale=1)
  subroutine add_profile(nz, ny, nx, ys, ye, xs, xe, force, sf)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION), intent(in) :: force(nz)
    real(kind=FIELD_PRECISION), intent(inout) :: sf(nz, ny, nx)
    integer :: i, j, k
    !$acc parallel loop collapse(3) default(present)
    do i=xs, xe
      do j=ys, ye
        do k=2, nz-1
          sf(k,j,i)=sf(k,j,i)+1.0_DEFAULT_PRECISION*force(k)
        end do
      end do
    end do
  end subroutine add_profile

  ! ---------------------------------------------------------------------------------------------- simplecloud
  subroutine gpu_simplecloud_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe, kcm
    real(kind=DEFAULT_PRECISION) :: dtm, one_over_exner_top
    logical :: fwd_field, fwd_scalar

    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    dtm=current_state%dtm*2.0
    if (current_state%field_stepping == FORWARD_STEPPING) dtm=current_state%dtm
    fwd_field=current_state%field_stepping == FORWARD_STEPPING
    fwd_scalar=current_state%scalar_stepping == FORWARD_STEPPING
    kcm=k_cloudmax
    ! simplecloud.F90 reuses exner and one_over_exner from the last k of its first loop (k_cloudmax) above it
    one_over_exner_top=current_state%global_grid%configuration%vertical%prefrcp(max(kcm, 2))
    call cloud_kernel(nz, ny, nx, ys, ye, xs, xe, kcm, dtm, fwd_field, fwd_scalar, one_over_exner_top, &
         current_state%global_grid%configuration%vertical%rprefrcp, &
         current_state%global_grid%configuration%vertical%prefrcp, &
         current_state%global_grid%configuration%vertical%prefn, current_state%global_grid%configuration%vertical%thref, &
         current_state%q(iqv)%data, current_state%q(iql)%data, current_state%th%data, &
         current_state%zq(iqv)%data, current_state%zq(iql)%data, current_state%zth%data, &
         current_state%sq(iqv)%data, current_state%sq(iql)%data, current_state%sth%data)
  end subroutine gpu_simplecloud_timestep

  !> simplecloud.F90 timestep for all interior columns. Below k_cloudmax: saturation adjustment from q/th (forward
  !! field step) or zq/zth; above: evaporate any cloud, choosing q or zq by scalar_stepping, with the exner factor
  !! left over from k_cloudmax (as the original).
  subroutine cloud_kernel(nz, ny, nx, ys, ye, xs, xe, kcm, dtm, fwd_field, fwd_scalar, one_over_exner_top, &
       rprefrcp, prefrcp, prefn, thref, qv0, ql0, th0, zqv, zql, zth, sqv, sql, sth)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe, kcm
    real(kind=DEFAULT_PRECISION), intent(in) :: dtm, one_over_exner_top
    logical, intent(in) :: fwd_field, fwd_scalar
    real(kind=DEFAULT_PRECISION), intent(in) :: rprefrcp(nz), prefrcp(nz), prefn(nz), thref(nz)
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: qv0, ql0, th0, zqv, zql, zth
    real(kind=FIELD_PRECISION), intent(inout), dimension(nz, ny, nx) :: sqv, sql, sth
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: exner, one_over_exner, pmb, qv, qc, tdegk, qs, dqsdt, qsatfac, dmass, rlv
    rlv=rlvap_over_cp  ! module variable: copy to a local for the device
    !$acc parallel loop collapse(3) default(present) &
    !$acc private(exner, one_over_exner, pmb, qv, qc, tdegk, qs, dqsdt, qsatfac, dmass)
    do i=xs, xe
      do j=ys, ye
        do k=2, nz
          if (k <= kcm) then
            exner=rprefrcp(k)
            one_over_exner=prefrcp(k)
            pmb=(prefn(k)/100.)
            if (fwd_field) then
              qv=qv0(k,j,i)+sqv(k,j,i)*dtm
              qc=ql0(k,j,i)+sql(k,j,i)*dtm
              tdegk=(th0(k,j,i)+sth(k,j,i)*dtm+thref(k))*exner
            else
              qv=zqv(k,j,i)+sqv(k,j,i)*dtm
              qc=zql(k,j,i)+sql(k,j,i)*dtm
              tdegk=(zth(k,j,i)+sth(k,j,i)*dtm+thref(k))*exner
            end if
            qs=qsaturation(tdegk, pmb)
            if (qv > qs .or. qc > 0.0) then
              dqsdt=dqwsatdt(qs, tdegk)
              qsatfac=1.0/(1.0+rlv*dqsdt)
              dmass=max(-qc, (qv-qs)*qsatfac)/dtm
              sqv(k,j,i)=sqv(k,j,i)-dmass
              sql(k,j,i)=sql(k,j,i)+dmass
              sth(k,j,i)=sth(k,j,i)+rlv*dmass*one_over_exner
            end if
          else
            if (fwd_scalar) then
              qc=ql0(k,j,i)+sql(k,j,i)*dtm
            else
              qc=zql(k,j,i)+sql(k,j,i)*dtm
            end if
            if (qc > 0.0) then
              dmass=-qc/dtm
              sqv(k,j,i)=sqv(k,j,i)-dmass
              sql(k,j,i)=sql(k,j,i)+dmass
              sth(k,j,i)=sth(k,j,i)+rlv*dmass*one_over_exner_top
            end if
          end if
        end do
      end do
    end do
  end subroutine cloud_kernel
end module gpu_physics_mod
