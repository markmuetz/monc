!> Whole-field (OpenACC) versions of forcing (subsidence; time-independent tendencies of th and q; time-independent
!! tendency, relaxation or increment of u and v),
!! simplecloud (saturation adjustment), lwrad_exponential (cloud-top longwave cooling): interior columns only, as
!! the originals; tracers (decay of the radioactive tracers): all columns, as the original; and the ideal_squall
!! test case's timestep (spin-up forcing of u and the sponge at the x edges): interior columns, as the original.
module gpu_physics_mod
  use state_mod, only : model_state_type, FORWARD_STEPPING
  use datadefn_mod, only : DEFAULT_PRECISION, FIELD_PRECISION
  use logging_mod, only : LOG_ERROR, log_master_log
  use science_constants_mod, only : rlvap_over_cp, pi
  use grids_mod, only : X_INDEX, Z_INDEX
  use ideal_squall_mod, only : alpha_george, force_width, force_z_centre, spinup_time, transition_time, xdmp
  use saturation_mod, only : qsaturation, dqwsatdt
  use gpu_pointwise_mod, only : grid_dims, exact_column_sums, column_part, column_part_scratch, sum_column_parts
  use forcing_mod, only : TENDENCY, l_subs_pl_theta, l_subs_pl_q, l_subs_local_theta, l_subs_local_q, &
       l_constant_forcing_theta, l_constant_forcing_q, l_constant_forcing_u, l_constant_forcing_v, &
       constant_forcing_type_theta, constant_forcing_type_q, use_time_varying_subsidence, use_time_varying_theta, &
       use_time_varying_q, RELAXATION, constant_forcing_type_u, constant_forcing_type_v, forcing_timescale_u, &
       forcing_timescale_v, du_profile_diag, dv_profile_diag, dtheta_profile_diag, dq_profile_diag, &
       du_subs_profile_diag, dv_subs_profile_diag, dtheta_subs_profile_diag, dq_subs_profile_diag, &
       l_theta_relax_upper, theta_relax_upper_z, theta_relax_upper_timescale, theta_relax_upper_gpu_scale
  use simplecloud_mod, only : iqv, iql, k_cloudmax
  use lwrad_exponential_mod, only : lw_iql => iql, lw_k_top => k_top, density_factor, radiation_factor, &
       longwave_exp_decay, cltop_longwave_flux, lw_l_tend_3d_th => l_tend_3d_th, lw_tend_3d_th => tend_3d_th
  implicit none

#ifndef TEST_MODE
  private
#endif

  real(kind=DEFAULT_PRECISION), dimension(:,:,:), allocatable, save :: lw_flux_top   ! lwrad_exponential work array

  ! source profile of the wind forcing (managed memory, so the kernels read the host copy)
  real(kind=DEFAULT_PRECISION), allocatable :: wind_profile(:)
  real(kind=DEFAULT_PRECISION), allocatable :: theta_profile(:)   ! GPU port: theta forcing with the upper relaxation
  ! subsidence source of one field at each point, kept on diagnostic sample steps for forcing's profile diagnostics
  real(kind=DEFAULT_PRECISION), allocatable :: subs_point(:,:,:)

  public gpu_forcing_timestep, gpu_simplecloud_timestep, gpu_lwrad_exponential_timestep, gpu_tracers_timestep, &
       gpu_ideal_squall_timestep
contains

  ! ---------------------------------------------------------------------------------------------- forcing
  !! On diagnostic sample steps it also fills forcing's profile diagnostics as the original's column sweep does:
  !! <field>_subsidence (d*_subs_profile_diag, the sum over the columns of the subsidence source) and
  !! <field>_large_scale (d*_profile_diag, the sum over the columns of the forcing profile).
  subroutine gpu_forcing_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe, n, ncol
    logical :: diags

    diags=current_state%diagnostic_sample_timestep
    if (diags) call zero_forcing_diagnostics()
    if (current_state%timestep < 3 .and. (.not. current_state%reconfig_run)) return
    if (use_time_varying_subsidence .or. use_time_varying_theta .or. use_time_varying_q) &
         call log_master_log(LOG_ERROR, "gpu_dyn forcing: only time-independent forcing")
    if ((l_constant_forcing_theta .and. constant_forcing_type_theta /= TENDENCY) .or. &
         (l_constant_forcing_q .and. constant_forcing_type_q /= TENDENCY)) &
         call log_master_log(LOG_ERROR, "gpu_dyn forcing: only TENDENCY forcing")
    if ((l_subs_pl_theta .and. .not. l_subs_local_theta) .or. (l_subs_pl_q .and. .not. l_subs_local_q)) &
         call log_master_log(LOG_ERROR, "gpu_dyn forcing: only local subsidence")
    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    ncol=(ye-ys+1)*(xe-xs+1)
    if ((l_subs_pl_theta .or. l_subs_pl_q) .and. .not. allocated(subs_point)) then
      allocate(subs_point(nz, ny, nx))
      subs_point=0.0_DEFAULT_PRECISION   ! level 1 is never written
    end if
    associate(vc => current_state%global_grid%configuration%vertical)
      if (l_subs_pl_theta) then
        call subs_wind(nz, ny, nx, ys, ye, xs, xe, vc%w_subs, vc%tzc1, vc%tzc2, current_state%zu%data, &
             current_state%su%data, diags, subs_point)
        if (diags) call subtract_column_sums(nz, ny, nx, ys, ye, xs, xe, subs_point, du_subs_profile_diag)
        call subs_wind(nz, ny, nx, ys, ye, xs, xe, vc%w_subs, vc%tzc1, vc%tzc2, current_state%zv%data, &
             current_state%sv%data, diags, subs_point)
        if (diags) call subtract_column_sums(nz, ny, nx, ys, ye, xs, xe, subs_point, dv_subs_profile_diag)
        call subs_scalar(nz, ny, nx, ys, ye, xs, xe, vc%w_subs, vc%rdzn, vc%thref, .true., current_state%zth%data, &
             current_state%sth%data, diags, subs_point)
        if (diags) call subtract_column_sums(nz, ny, nx, ys, ye, xs, xe, subs_point, dtheta_subs_profile_diag)
      end if
      if (l_subs_pl_q) then
        do n=1, current_state%number_q_fields
          call subs_scalar(nz, ny, nx, ys, ye, xs, xe, vc%w_subs, vc%rdzn, vc%thref, .false., &
               current_state%zq(n)%data, current_state%sq(n)%data, diags, subs_point)
          if (diags) call subtract_column_sums(nz, ny, nx, ys, ye, xs, xe, subs_point, dq_subs_profile_diag(:, n))
        end do
      end if
      if (l_constant_forcing_theta .and. l_theta_relax_upper) then
        ! as apply_time_independent_forcing_to_theta: 1.0*theta_force, plus the relaxation above theta_relax_upper_z
        call theta_relax_profile(vc%zn, vc%theta_force, vc%theta_init, vc%thref, vc%olzthbar, theta_profile)
        call add_profile(nz, ny, nx, ys, ye, xs, xe, theta_profile, current_state%sth%data)
        if (diags) call add_profile_n_times(ncol, theta_profile, dtheta_profile_diag)
      else if (l_constant_forcing_theta) then
        call add_profile(nz, ny, nx, ys, ye, xs, xe, vc%theta_force, current_state%sth%data)
        if (diags) call add_profile_n_times(ncol, vc%theta_force, dtheta_profile_diag)
      end if
#ifdef U_ACTIVE
      if (l_constant_forcing_u) then
        call wind_forcing_profile(constant_forcing_type_u, forcing_timescale_u, vc%u_force, vc%olzubar, wind_profile)
        call add_profile(nz, ny, nx, ys, ye, xs, xe, wind_profile, current_state%su%data)
        if (diags) call add_profile_n_times(ncol, wind_profile, du_profile_diag)
      end if
#endif
#ifdef V_ACTIVE
      if (l_constant_forcing_v) then
        call wind_forcing_profile(constant_forcing_type_v, forcing_timescale_v, vc%v_force, vc%olzvbar, wind_profile)
        call add_profile(nz, ny, nx, ys, ye, xs, xe, wind_profile, current_state%sv%data)
        if (diags) call add_profile_n_times(ncol, wind_profile, dv_profile_diag)
      end if
#endif
      if (l_constant_forcing_q) then
        do n=1, current_state%number_q_fields
          if (current_state%l_forceq(n)) then
            call add_profile(nz, ny, nx, ys, ye, xs, xe, vc%q_force(:, n), current_state%sq(n)%data)
            if (diags) call add_profile_n_times(ncol, vc%q_force(:, n), dq_profile_diag(:, n))
          end if
        end do
      end if
    end associate
  end subroutine gpu_forcing_timestep

  !> As the original at the first column of every step
  subroutine zero_forcing_diagnostics()
    if (allocated(du_profile_diag)) du_profile_diag=0.0_DEFAULT_PRECISION
    if (allocated(dv_profile_diag)) dv_profile_diag=0.0_DEFAULT_PRECISION
    if (allocated(dtheta_profile_diag)) dtheta_profile_diag=0.0_DEFAULT_PRECISION
    if (allocated(dq_profile_diag)) dq_profile_diag=0.0_DEFAULT_PRECISION
    if (allocated(du_subs_profile_diag)) du_subs_profile_diag=0.0_DEFAULT_PRECISION
    if (allocated(dv_subs_profile_diag)) dv_subs_profile_diag=0.0_DEFAULT_PRECISION
    if (allocated(dtheta_subs_profile_diag)) dtheta_subs_profile_diag=0.0_DEFAULT_PRECISION
    if (allocated(dq_subs_profile_diag)) dq_subs_profile_diag=0.0_DEFAULT_PRECISION
  end subroutine zero_forcing_diagnostics

  !> diag = diag + profile, once per column (on the host; the same sequence of additions as the column sweep)
  subroutine add_profile_n_times(ncol, profile, diag)
    integer, intent(in) :: ncol
    real(kind=DEFAULT_PRECISION), intent(in) :: profile(:)
    real(kind=DEFAULT_PRECISION), intent(inout) :: diag(:)
    integer :: c
    do c=1, ncol
      diag(:)=diag(:)+profile(:)
    end do
  end subroutine add_profile_n_times

  !> diag(k) = diag(k) - sum of sub(k) over the columns: in MONC's column order (x outer, y inner) with
  !! exact_column_sums, otherwise in two coalesced stages (see gpu_pointwise_mod)
  subroutine subtract_column_sums(nz, ny, nx, ys, ye, xs, xe, sub, diag)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION), intent(in) :: sub(nz, ny, nx)
    real(kind=DEFAULT_PRECISION), intent(inout) :: diag(nz)
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: t
    if (exact_column_sums) then
      !$acc parallel loop gang vector default(present) private(t)
      do k=1, nz
        t=diag(k)
        !$acc loop seq
        do i=xs, xe
          !$acc loop seq
          do j=ys, ye
            t=t-sub(k,j,i)
          end do
        end do
        diag(k)=t
      end do
    else
      call column_part_scratch(nz, xe-xs+1)
      call interior_partials(nz, ny, nx, ys, ye, xs, xe, sub, column_part)
      call sum_column_parts(nz, xe-xs+1, column_part, .true., diag)
    end if
  end subroutine subtract_column_sums

  !> part(k, i-xs+1) = sum over the interior y of a(k, :, i), one thread per (k, i)
  subroutine interior_partials(nz, ny, nx, ys, ye, xs, xe, a, part)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION), intent(in) :: a(nz, ny, nx)
    real(kind=DEFAULT_PRECISION), intent(out) :: part(nz, xe-xs+1)
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: t
    !$acc parallel loop gang vector collapse(2) default(present) private(t)
    do i=xs, xe
      do k=1, nz
        t=0.0_DEFAULT_PRECISION
        !$acc loop seq
        do j=ys, ye
          t=t+a(k,j,i)
        end do
        part(k,i-xs+1)=t
      end do
    end do
  end subroutine interior_partials

  !> forcing.F90's apply_time_independent_forcing_to_u (and _v): the source profile, on the host (one column).
  !! TENDENCY: force; RELAXATION: (force - mean of the field)/timescale; INCREMENT: force/timescale.
  !> GPU port: theta forcing profile with the upper relaxation, in the order of forcing.F90 (host; managed memory)
  subroutine theta_relax_profile(zn, force, theta_init, thref, zbar, profile)
    real(kind=DEFAULT_PRECISION), intent(in) :: zn(:), force(:), theta_init(:), thref(:), zbar(:)
    real(kind=DEFAULT_PRECISION), allocatable, intent(inout) :: profile(:)
    integer :: k
    if (.not. allocated(profile)) allocate(profile(size(force)))
    profile(:)=1.0_DEFAULT_PRECISION*force(:)
    do k=1, size(profile)
      if (zn(k) >= theta_relax_upper_z) profile(k)=profile(k)+(theta_init(k)-thref(k)-zbar(k))/(theta_relax_upper_timescale*theta_relax_upper_gpu_scale)
    end do
  end subroutine theta_relax_profile

  subroutine wind_forcing_profile(forcing_type, timescale, force, zbar, profile)
    integer, intent(in) :: forcing_type
    real(kind=DEFAULT_PRECISION), intent(in) :: timescale, force(:), zbar(:)
    real(kind=DEFAULT_PRECISION), allocatable, intent(inout) :: profile(:)
    real(kind=DEFAULT_PRECISION) :: dtm_scale

    if (.not. allocated(profile)) allocate(profile(size(force)))
    if (forcing_type == TENDENCY) then
      dtm_scale=1.0_DEFAULT_PRECISION
    else
      dtm_scale=1.0_DEFAULT_PRECISION/timescale
    end if
    if (forcing_type == RELAXATION) then
      profile(:)=dtm_scale*(force(:)-zbar(:))
    else
      profile(:)=dtm_scale*force(:)
    end if
  end subroutine wind_forcing_profile

  !> apply_subsidence_to_flow_fields with local gradients (forcing.F90); note the default-real literal 2.0
  !> keep: also store the subsidence source of each point in sub_out (diagnostic sample steps)
  subroutine subs_wind(nz, ny, nx, ys, ye, xs, xe, w_subs, tzc1, tzc2, zf, sf, keep, sub_out)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION), intent(in) :: w_subs(nz), tzc1(nz), tzc2(nz)
    real(kind=FIELD_PRECISION), intent(in) :: zf(nz, ny, nx)
    real(kind=FIELD_PRECISION), intent(inout) :: sf(nz, ny, nx)
    logical, intent(in) :: keep
    real(kind=DEFAULT_PRECISION), intent(inout) :: sub_out(nz, ny, nx)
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
          if (keep) sub_out(k,j,i)=usub
        end do
      end do
    end do
  end subroutine subs_wind

  !> apply_subsidence_to_theta / _to_q_fields with local gradients; theta adds thref to the profile
  subroutine subs_scalar(nz, ny, nx, ys, ye, xs, xe, w_subs, rdzn, thref, add_ref, zf, sf, keep, sub_out)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION), intent(in) :: w_subs(nz), rdzn(nz), thref(nz)
    real(kind=FIELD_PRECISION), intent(in) :: zf(nz, ny, nx)
    logical, intent(in) :: add_ref, keep
    real(kind=FIELD_PRECISION), intent(inout) :: sf(nz, ny, nx)
    real(kind=DEFAULT_PRECISION), intent(inout) :: sub_out(nz, ny, nx)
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
          if (keep) sub_out(k,j,i)=sub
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

  ! ---------------------------------------------------------------------------------------------- tracers
  !> tracers.F90 timestep: radioactive decay, stracer -= (decay rate per hour / 3600) * tracer, on every column
  !! (the original has no halo check) and level
  subroutine gpu_tracers_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    real(kind=DEFAULT_PRECISION), parameter :: sec_in_hour=3600.0
    real(kind=DEFAULT_PRECISION) :: kdecay
    integer :: nz, ny, nx, ys, ye, xs, xe, n

    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    do n=current_state%radioactive_tracer_index, &
         current_state%radioactive_tracer_index+current_state%n_radioactive_tracers-1
      kdecay=current_state%tracer_decay_rate(n-current_state%radioactive_tracer_index+1)/sec_in_hour
      call decay_kernel(nz, ny, nx, kdecay, current_state%tracer(n)%data, current_state%stracer(n)%data)
    end do
  end subroutine gpu_tracers_timestep

  subroutine decay_kernel(nz, ny, nx, kdecay, tr, str)
    integer, intent(in) :: nz, ny, nx
    real(kind=DEFAULT_PRECISION), intent(in) :: kdecay
    real(kind=FIELD_PRECISION), intent(in) :: tr(nz, ny, nx)
    real(kind=FIELD_PRECISION), intent(inout) :: str(nz, ny, nx)
    integer :: i, j, k
    !$acc parallel loop collapse(3) default(present)
    do i=1, nx
      do j=1, ny
        do k=1, nz
          str(k,j,i)=str(k,j,i)-kdecay*tr(k,j,i)
        end do
      end do
    end do
  end subroutine decay_kernel

  ! ---------------------------------------------------------------------------------------------- ideal_squall
  !> ideal_squall.F90 timestep: during the spin-up a u source in a region centred in x near the surface, ramped down
  !! over the transition time; at all times a sponge in the xdmp-wide strips at both x edges, relaxing q, theta, u
  !! (not v) and w towards their initial profiles (zero for w).
  subroutine gpu_ideal_squall_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe, ks, ke, x0, n
    real(kind=DEFAULT_PRECISION) :: dtm, dx, xsize, gamma_george
    logical :: spinup

    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    ks=current_state%local_grid%local_domain_start_index(Z_INDEX)
    ke=current_state%local_grid%local_domain_end_index(Z_INDEX)
    x0=current_state%local_grid%start(X_INDEX)-xs   ! global x index of local column i is x0+i
    dx=current_state%global_grid%configuration%horizontal%dx
    dtm=current_state%dtm*2.0
    if (current_state%field_stepping == FORWARD_STEPPING) dtm=current_state%dtm
    xsize=current_state%global_grid%size(X_INDEX)*dx
    spinup=current_state%time < spinup_time
    gamma_george=1.0
    if (spinup .and. current_state%time > spinup_time-transition_time) &
         gamma_george=1.0-(current_state%time+transition_time-spinup_time)/transition_time
    associate(vc => current_state%global_grid%configuration%vertical)
      do n=1, current_state%number_q_fields
        call squall_sponge_q(nz, ny, nx, ys, ye, xs, xe, ks, ke, x0, dx, xsize, dtm, vc%q_init(:, n), &
             current_state%zq(n)%data, current_state%sq(n)%data)
      end do
      call squall_kernel(nz, ny, nx, ys, ye, xs, xe, ks, ke, x0, dx, xsize, dtm, spinup, gamma_george, &
           current_state%ugal, vc%z, vc%thref, vc%theta_init, vc%u_init, current_state%zu%data, current_state%zth%data, &
           current_state%zw%data, current_state%su%data, current_state%sth%data, current_state%sw%data)
    end associate
  end subroutine gpu_ideal_squall_timestep

  !> The sponge coefficient at x (0 outside the strips); sponge tells whether x is in a strip
  real(kind=DEFAULT_PRECISION) function sponge_coefficient(x, xsize, xd, sponge) result(c)
    !$acc routine seq
    real(kind=DEFAULT_PRECISION), intent(in) :: x, xsize, xd
    logical, intent(out) :: sponge
    c=0.0_DEFAULT_PRECISION
    sponge=x < xd .or. x > xsize - xd
    if (x < xd) c=exp(-8.0*((2.*x-xd)/xd)**2)
    if (x > xsize - xd) c=exp(-8.0*((2.*(xsize-x)-xd)/xd)**2)
  end function sponge_coefficient

  subroutine squall_sponge_q(nz, ny, nx, ys, ye, xs, xe, ks, ke, x0, dx, xsize, dtm, q_init, zq, sq)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe, ks, ke, x0
    real(kind=DEFAULT_PRECISION), intent(in) :: dx, xsize, dtm, q_init(nz)
    real(kind=FIELD_PRECISION), intent(in) :: zq(nz, ny, nx)
    real(kind=FIELD_PRECISION), intent(inout) :: sq(nz, ny, nx)
    real(kind=DEFAULT_PRECISION) :: xd, x, c
    integer :: i, j, k
    logical :: sponge
    xd=xdmp
    !$acc parallel loop collapse(3) default(present) copyin(q_init) private(x, c, sponge)
    do i=xs, xe
      do j=ys, ye
        do k=ks, ke
          x=(x0+i)*dx
          c=sponge_coefficient(x, xsize, xd, sponge)
          if (sponge) sq(k,j,i)=sq(k,j,i)*(1.-c)-c*(zq(k,j,i)-q_init(k))/dtm
        end do
      end do
    end do
  end subroutine squall_sponge_q

  subroutine squall_kernel(nz, ny, nx, ys, ye, xs, xe, ks, ke, x0, dx, xsize, dtm, spinup, gamma_george, ugal, z, &
       thref, theta_init, u_init, zu, zth, zw, su, sth, sw)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe, ks, ke, x0
    real(kind=DEFAULT_PRECISION), intent(in) :: dx, xsize, dtm, gamma_george, ugal
    logical, intent(in) :: spinup
    real(kind=DEFAULT_PRECISION), intent(in), dimension(nz) :: z, thref, theta_init, u_init
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: zu, zth, zw
    real(kind=FIELD_PRECISION), intent(inout), dimension(nz, ny, nx) :: su, sth, sw
    real(kind=DEFAULT_PRECISION) :: xd, fw, fzc, alpha, x, xc, xoff, zoff, c
    integer :: i, j, k
    logical :: sponge
    xd=xdmp; fw=force_width; fzc=force_z_centre; alpha=alpha_george
    xc=0.5*xsize
    !$acc parallel loop collapse(3) default(present) private(x, xoff, zoff, c, sponge)
    do i=xs, xe
      do j=ys, ye
        do k=ks, ke
          x=(x0+i)*dx
          if (spinup) then
            xoff=(x - xc)/fw
            if (z(k) < 2.0*fzc) then
              zoff=z(k)/fzc
              if (abs(xoff) < 1.0 .and. abs(zoff) < 1.0) su(k,j,i)=su(k,j,i)+alpha*gamma_george*cos(0.5*pi*xoff)**2 &
                   /((cosh(2.5*zoff)**2)**2)
            end if
          end if
          c=sponge_coefficient(x, xsize, xd, sponge)
          if (sponge) then
            sth(k,j,i)=sth(k,j,i)*(1.-c)-c*(zth(k,j,i)+thref(k)-theta_init(k))/dtm
            su(k,j,i)=su(k,j,i)*(1.-c)-c*(zu(k,j,i)-u_init(k)+ugal)/dtm
            sw(k,j,i)=sw(k,j,i)*(1.-c)-c*(zw(k,j,i))/dtm
          end if
        end do
      end do
    end do
  end subroutine squall_kernel

  ! ---------------------------------------------------------------------------------------------- lwrad_exponential
  !> lwrad_exponential.F90 timestep for all interior columns: longwave flux from the cloud top down, attenuated
  !! exponentially by the cloud liquid above each level, and its divergence added to sth.
  subroutine gpu_lwrad_exponential_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION) :: dtm
    real(kind=DEFAULT_PRECISION), allocatable, save :: no_tendency(:,:,:)
    logical :: fwd_field, keep

    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    if (lw_k_top /= nz) call log_master_log(LOG_ERROR, "gpu_dyn lwrad_exponential: needs no vertical halo")
    if (.not. allocated(lw_flux_top)) then
      allocate(lw_flux_top(nz, ny, nx))
      !$acc enter data create(lw_flux_top)
    end if
    dtm=current_state%dtm*2.0
    if (current_state%field_stepping == FORWARD_STEPPING) dtm=current_state%dtm
    fwd_field=current_state%field_stepping == FORWARD_STEPPING
    ! on sample steps keep the heating of each point in lwrad's tend_3d_th (its tendency diagnostic)
    keep=current_state%diagnostic_sample_timestep .and. lw_l_tend_3d_th
    if (keep) then
      call lwrad_kernel(nz, ny, nx, ys, ye, xs, xe, dtm, fwd_field, longwave_exp_decay, cltop_longwave_flux, &
           density_factor, radiation_factor, current_state%q(lw_iql)%data, current_state%zq(lw_iql)%data, &
           current_state%sq(lw_iql)%data, current_state%sth%data, lw_flux_top, .true., lw_tend_3d_th)
    else
      if (.not. allocated(no_tendency)) allocate(no_tendency(1, 1, 1))
      call lwrad_kernel(nz, ny, nx, ys, ye, xs, xe, dtm, fwd_field, longwave_exp_decay, cltop_longwave_flux, &
           density_factor, radiation_factor, current_state%q(lw_iql)%data, current_state%zq(lw_iql)%data, &
           current_state%sq(lw_iql)%data, current_state%sth%data, lw_flux_top, .false., no_tendency)
    end if
  end subroutine gpu_lwrad_exponential_timestep

  !> One thread per column, two sequential passes as the original: the flux from the top down (stored), then from
  !! the bottom up the base flux, the total and its divergence. The original's base flux starts from zero and so stays
  !! zero (clbase_longwave_flux is not used); it is kept for the same arithmetic. Level 1 of sth is left alone: the
  !! original adds sth_lw(1), which it never sets (zero). keep: also store the heating in tend (interior columns,
  !! level 1 zero, as the original's sth_lw).
  subroutine lwrad_kernel(nz, ny, nx, ys, ye, xs, xe, dtm, fwd_field, decay, cltop_flux, density_factor, &
       radiation_factor, ql0, zql, sql, sth, flux_top, keep, tend)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION), intent(in) :: dtm, decay, cltop_flux, density_factor(nz), radiation_factor(nz)
    logical, intent(in) :: fwd_field
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: ql0, zql, sql
    real(kind=FIELD_PRECISION), intent(inout) :: sth(nz, ny, nx)
    real(kind=DEFAULT_PRECISION), intent(inout) :: flux_top(nz, ny, nx)
    logical, intent(in) :: keep
    real(kind=DEFAULT_PRECISION), intent(inout) :: tend(:,:,:)
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: qc, flux_base, flux, flux_below, sth_lw

    !$acc parallel loop collapse(2) default(present) private(qc, flux_base, flux, flux_below, sth_lw)
    do i=xs, xe
      do j=ys, ye
        flux_top(nz,j,i)=cltop_flux
        !$acc loop seq
        do k=nz-1, 1, -1
          if (fwd_field) then
            qc=ql0(k+1,j,i)+sql(k+1,j,i)*dtm
          else
            qc=zql(k+1,j,i)+sql(k+1,j,i)*dtm
          end if
          if (qc > 1.e-10) then
            flux_top(k,j,i)=flux_top(k+1,j,i)*exp(-qc*density_factor(k+1)*decay)
          else
            flux_top(k,j,i)=flux_top(k+1,j,i)
          end if
        end do
        flux_base=0.0_DEFAULT_PRECISION
        flux_below=flux_base+flux_top(1,j,i)
        if (keep) tend(1,j-ys+1,i-xs+1)=0.0_DEFAULT_PRECISION
        !$acc loop seq
        do k=2, nz
          if (fwd_field) then
            qc=ql0(k,j,i)+sql(k,j,i)*dtm
          else
            qc=zql(k,j,i)+sql(k,j,i)*dtm
          end if
          if (qc > 1.e-10) flux_base=flux_base*exp(-qc*density_factor(k)*decay)
          flux=flux_base+flux_top(k,j,i)
          sth_lw=-(flux-flux_below)*radiation_factor(k)
          sth(k,j,i)=sth(k,j,i)+sth_lw
          if (keep) tend(k,j-ys+1,i-xs+1)=sth_lw
          flux_below=flux
        end do
      end do
    end do
  end subroutine lwrad_kernel
end module gpu_physics_mod
