!> Whole-field (OpenACC) versions of set_consistent_lowbc, diverr and mean_profiles (no immersed boundaries).
module gpu_misc_mod
  use state_mod, only : model_state_type, FORWARD_STEPPING, PRESCRIBED_SURFACE_FLUXES, PRESCRIBED_SURFACE_VALUES
  use datadefn_mod, only : DEFAULT_PRECISION, PRECISION_TYPE
  use grids_mod, only : X_INDEX, Y_INDEX
  use logging_mod, only : LOG_ERROR, log_master_log
  use gpu_pointwise_mod, only : grid_dims
  use mpi, only : MPI_IN_PLACE, MPI_SUM
  use thadvection_mod, only : l_advect_mean_baroclinicity, fcoriol_over_G, rate_change_geostrophic_wind_x, &
       rate_change_geostrophic_wind_y, multiplicative_factor_x, multiplicative_factor_y
  implicit none

#ifndef TEST_MODE
  private
#endif

  public gpu_lowbc_timestep, gpu_diverr_timestep, gpu_meanprofiles_timestep, gpu_thadvection_timestep
contains

  ! ---------------------------------------------------------------------------------------------- set_consistent_lowbc
  subroutine gpu_lowbc_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe, n
    real(kind=DEFAULT_PRECISION) :: sgn

    if (current_state%immersed%ib_enabled) call log_master_log(LOG_ERROR, "gpu_dyn lowbc: no immersed boundaries")
    if (current_state%n_tracers > 0) call log_master_log(LOG_ERROR, "gpu_dyn lowbc: no tracers")
    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    sgn=1.0_DEFAULT_PRECISION
    if (current_state%use_viscosity_and_diffusion .and. current_state%use_surface_boundary_conditions) &
         sgn=-1.0_DEFAULT_PRECISION
    call copy_level(nz, ny, nx, ys, ye, xs, xe, sgn, current_state%su%data)
    call copy_level(nz, ny, nx, ys, ye, xs, xe, sgn, current_state%sv%data)
    if (current_state%th%active .and. current_state%use_surface_boundary_conditions) then
      sgn=-1.0_DEFAULT_PRECISION
      if (current_state%type_of_surface_boundary_conditions == PRESCRIBED_SURFACE_FLUXES) sgn=1.0_DEFAULT_PRECISION
      call copy_level(nz, ny, nx, ys, ye, xs, xe, sgn, current_state%sth%data)
    end if
    if (current_state%number_q_fields > 0) then
      if (current_state%use_surface_boundary_conditions .and. &
           current_state%type_of_surface_boundary_conditions == PRESCRIBED_SURFACE_VALUES) &
           call log_master_log(LOG_ERROR, "gpu_dyn lowbc: only prescribed surface fluxes with q")
      do n=1, current_state%number_q_fields
        call copy_level(nz, ny, nx, ys, ye, xs, xe, 1.0_DEFAULT_PRECISION, current_state%sq(n)%data)
      end do
    end if
  end subroutine gpu_lowbc_timestep

  !> s(1)=sgn*s(2) on interior columns (sgn=+-1, so exact as the original's copy or negation)
  subroutine copy_level(nz, ny, nx, ys, ye, xs, xe, sgn, s)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION), intent(in) :: sgn
    real(kind=DEFAULT_PRECISION), intent(inout) :: s(nz, ny, nx)
    integer :: i, j
    !$acc parallel loop collapse(2) default(present)
    do i=xs, xe
      do j=ys, ye
        if (sgn > 0.0_DEFAULT_PRECISION) then
          s(1,j,i)=s(2,j,i)
        else
          s(1,j,i)=-s(2,j,i)
        end if
      end do
    end do
  end subroutine copy_level

  ! ---------------------------------------------------------------------------------------------- diverr
  subroutine gpu_diverr_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION) :: timec, divmax

    if (current_state%immersed%ib_enabled) call log_master_log(LOG_ERROR, "gpu_dyn diverr: no immersed boundaries")
    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    if (current_state%field_stepping == FORWARD_STEPPING) then
      timec=1.0_DEFAULT_PRECISION/current_state%dtm
      call diverr_kernel(nz, ny, nx, ys, ye, xs, xe, timec, current_state%global_grid%configuration%horizontal%cx, &
           current_state%global_grid%configuration%horizontal%cy, current_state%global_grid%configuration%vertical%tzc1, &
           current_state%global_grid%configuration%vertical%tzc2, current_state%u%data, current_state%v%data, &
           current_state%w%data, current_state%p%data, divmax)
    else
      timec=1.0_DEFAULT_PRECISION/(2.0_DEFAULT_PRECISION*current_state%dtm)
      call diverr_kernel(nz, ny, nx, ys, ye, xs, xe, timec, current_state%global_grid%configuration%horizontal%cx, &
           current_state%global_grid%configuration%horizontal%cy, current_state%global_grid%configuration%vertical%tzc1, &
           current_state%global_grid%configuration%vertical%tzc2, current_state%zu%data, current_state%zv%data, &
           current_state%zw%data, current_state%p%data, divmax)
    end if
    ! diverr.F90 resets local_divmax only when first_timestep_column, but returns earlier on halo columns and the
    ! first column is always a halo column, so in MONC local_divmax is a running maximum over the run. Keep that.
    current_state%local_divmax=max(current_state%local_divmax, divmax)
  end subroutine gpu_diverr_timestep

  !> p=0 on all columns; interior p(k)=(cx*du+cy*dv+4*(tzc2*w(k)-tzc1*w(k-1)))*timec, k=2..nz, summed in the
  !! original's order; divmax=max|p| over the interior (a max, so order-independent)
  subroutine diverr_kernel(nz, ny, nx, ys, ye, xs, xe, timec, cx, cy, tzc1, tzc2, u, v, w, p, divmax)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION), intent(in) :: timec, cx, cy, tzc1(nz), tzc2(nz)
    real(kind=DEFAULT_PRECISION), intent(in), dimension(nz, ny, nx) :: u, v, w
    real(kind=DEFAULT_PRECISION), intent(inout) :: p(nz, ny, nx)
    real(kind=DEFAULT_PRECISION), intent(out) :: divmax
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: pk, dm
    dm=0.0_DEFAULT_PRECISION
    !$acc parallel loop collapse(3) default(present) private(pk) reduction(max:dm)
    do i=1, nx
      do j=1, ny
        do k=1, nz
          pk=0.0_DEFAULT_PRECISION
          if (k >= 2 .and. i >= xs .and. i <= xe .and. j >= ys .and. j <= ye) then
            pk=pk+cx*(u(k,j,i)-u(k,j,i-1))
            pk=pk+cy*(v(k,j,i)-v(k,j-1,i))
            pk=pk+4.0_DEFAULT_PRECISION*(tzc2(k)*w(k,j,i)-tzc1(k)*w(k-1,j,i))
            pk=pk*timec
            dm=max(dm, abs(pk))
          end if
          p(k,j,i)=pk
        end do
      end do
    end do
    divmax=dm
  end subroutine diverr_kernel

  ! ---------------------------------------------------------------------------------------------- mean_profiles
  !> Horizontal means of u, zu, v, zv, th, zth, q(n), zq(n). Each level is summed sequentially in the order of
  !! Fortran's sum over (j, i) so the result matches the original; one thread per level and field.
  subroutine gpu_meanprofiles_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe, n, nf, f, ierr
    real(kind=DEFAULT_PRECISION) :: rnhpts
    real(kind=DEFAULT_PRECISION), allocatable, save :: bar(:,:)

    if (current_state%immersed%ib_enabled) call log_master_log(LOG_ERROR, "gpu_dyn mean_profiles: no immersed boundaries")
    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    nf=4
    if (current_state%th%active) nf=nf+2
    do n=1, current_state%number_q_fields
      if (current_state%q(n)%active) nf=nf+2
    end do
    if (allocated(bar)) then
      if (size(bar, 2) /= nf .or. size(bar, 1) /= nz) deallocate(bar)
    end if
    if (.not. allocated(bar)) allocate(bar(nz, nf))
    call level_sums(nz, ny, nx, ys, ye, xs, xe, current_state%u%data, bar(:, 1))
    call level_sums(nz, ny, nx, ys, ye, xs, xe, current_state%zu%data, bar(:, 2))
    call level_sums(nz, ny, nx, ys, ye, xs, xe, current_state%v%data, bar(:, 3))
    call level_sums(nz, ny, nx, ys, ye, xs, xe, current_state%zv%data, bar(:, 4))
    f=5
    if (current_state%th%active) then
      call level_sums(nz, ny, nx, ys, ye, xs, xe, current_state%th%data, bar(:, f))
      call level_sums(nz, ny, nx, ys, ye, xs, xe, current_state%zth%data, bar(:, f+1))
      f=f+2
    end if
    do n=1, current_state%number_q_fields
      if (current_state%q(n)%active) then
        call level_sums(nz, ny, nx, ys, ye, xs, xe, current_state%q(n)%data, bar(:, f))
        call level_sums(nz, ny, nx, ys, ye, xs, xe, current_state%zq(n)%data, bar(:, f+1))
        f=f+2
      end if
    end do
    call mpi_allreduce(MPI_IN_PLACE, bar, nf*nz, PRECISION_TYPE, MPI_SUM, current_state%parallel%monc_communicator, ierr)
    rnhpts=1.0_DEFAULT_PRECISION/real(current_state%global_grid%size(X_INDEX)*current_state%global_grid%size(Y_INDEX))
    associate(vc => current_state%global_grid%configuration%vertical)
      vc%olubar(:)=bar(:, 1)*rnhpts
      vc%olzubar(:)=bar(:, 2)*rnhpts
      vc%olvbar(:)=bar(:, 3)*rnhpts
      vc%olzvbar(:)=bar(:, 4)*rnhpts
      f=5
      if (current_state%th%active) then
        vc%olthbar(:)=bar(:, f)*rnhpts
        vc%olzthbar(:)=bar(:, f+1)*rnhpts
        f=f+2
      end if
      do n=1, current_state%number_q_fields
        if (current_state%q(n)%active) then
          vc%olqbar(:, n)=bar(:, f)*rnhpts
          vc%olzqbar(:, n)=bar(:, f+1)*rnhpts
          f=f+2
        end if
      end do
    end associate
  end subroutine gpu_meanprofiles_timestep

  subroutine level_sums(nz, ny, nx, ys, ye, xs, xe, a, s)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION), intent(in) :: a(nz, ny, nx)
    real(kind=DEFAULT_PRECISION), intent(out) :: s(nz)
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: t
    !$acc parallel loop gang vector default(present) private(t)
    do k=1, nz
      t=0.0_DEFAULT_PRECISION
      !$acc loop seq
      do i=xs, xe
        !$acc loop seq
        do j=ys, ye
          t=t+a(k,j,i)
        end do
      end do
      s(k)=t
    end do
  end subroutine level_sums
  ! ---------------------------------------------------------------------------------------------- th_advection
  !> vertical advection of the reference state and advection of mean baroclinicity (thadvection.F90). The
  !! original has no halo-column check, so all columns are updated, as there.
  subroutine gpu_thadvection_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe, mode
    real(kind=DEFAULT_PRECISION) :: fa, fb, fc

    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    mode=0
    fa=0.0_DEFAULT_PRECISION; fb=0.0_DEFAULT_PRECISION; fc=0.0_DEFAULT_PRECISION
    if (l_advect_mean_baroclinicity) then
      if (current_state%use_anelastic_equations) then
        mode=1; fa=fcoriol_over_G; fb=rate_change_geostrophic_wind_x; fc=rate_change_geostrophic_wind_y
      else
        mode=2; fb=multiplicative_factor_x; fc=multiplicative_factor_y
      end if
    end if
    associate(vc => current_state%global_grid%configuration%vertical)
      call thadv_kernel(nz, ny, nx, current_state%use_anelastic_equations, mode, fa, fb, fc, current_state%ugal, &
           current_state%vgal, vc%tzc1, vc%tzc2, vc%dthref, vc%thref, current_state%u%data, current_state%v%data, &
           current_state%w%data, current_state%sth%data)
    end associate
  end subroutine gpu_thadvection_timestep

  subroutine thadv_kernel(nz, ny, nx, anelastic, mode, fa, fb, fc, ugal, vgal, tzc1, tzc2, dthref, thref, u, v, w, sth)
    integer, intent(in) :: nz, ny, nx, mode
    logical, intent(in) :: anelastic
    real(kind=DEFAULT_PRECISION), intent(in) :: fa, fb, fc, ugal, vgal
    real(kind=DEFAULT_PRECISION), intent(in), dimension(nz) :: tzc1, tzc2, dthref, thref
    real(kind=DEFAULT_PRECISION), intent(in), dimension(nz, ny, nx) :: u, v, w
    real(kind=DEFAULT_PRECISION), intent(inout) :: sth(nz, ny, nx)
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: sctmp1, sctmp2

    !$acc parallel loop collapse(3) default(present) private(sctmp1, sctmp2)
    do i=1, nx
      do j=1, ny
        do k=2, nz
          if (anelastic) then
            sctmp1=tzc1(k)*2.0_DEFAULT_PRECISION*dthref(k-1)
            sctmp2=tzc2(k)*2.0_DEFAULT_PRECISION*dthref(k)
            sth(k,j,i)=sth(k,j,i)-(sctmp1*w(k-1,j,i)+sctmp2*w(k,j,i))
          end if
          if (mode == 1) then
            sth(k,j,i)=sth(k,j,i)+thref(k)*fa*((v(k,j,i)+vgal)*fb-(u(k,j,i)+ugal)*fc)
          else if (mode == 2) then
            sth(k,j,i)=sth(k,j,i)+((v(k,j,i)+vgal)*fb-(u(k,j,i)+ugal)*fc)
          end if
        end do
      end do
    end do
  end subroutine thadv_kernel
end module gpu_misc_mod
