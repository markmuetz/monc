!> Whole-field (OpenACC) versions of set_consistent_lowbc, diverr and mean_profiles (no immersed boundaries).
module gpu_misc_mod
  use state_mod, only : model_state_type, FORWARD_STEPPING, PRESCRIBED_SURFACE_FLUXES, PRESCRIBED_SURFACE_VALUES
  use datadefn_mod, only : DEFAULT_PRECISION, PRECISION_TYPE, FIELD_PRECISION
  use grids_mod, only : X_INDEX, Y_INDEX
  use logging_mod, only : LOG_ERROR, log_master_log
  use gpu_pointwise_mod, only : grid_dims
  use set_consistent_lowbc_mod, only : lowbc_iqv => iqv
  use gpu_halo_mod, only : exchange_shift
  use mpi, only : MPI_IN_PLACE, MPI_SUM
  use optionsdatabase_mod, only : options_has_key, options_get_logical
  use thadvection_mod, only : l_advect_mean_baroclinicity, fcoriol_over_G, rate_change_geostrophic_wind_x, &
       rate_change_geostrophic_wind_y, multiplicative_factor_x, multiplicative_factor_y
  implicit none

#ifndef TEST_MODE
  private
#endif

  public gpu_lowbc_timestep, gpu_diverr_timestep, gpu_meanprofiles_timestep, gpu_thadvection_timestep, &
       gpu_psrce_timestep
  real(kind=DEFAULT_PRECISION), allocatable, save :: part(:,:)   ! mean_profiles scratch (nz, nx)
  real(kind=DEFAULT_PRECISION), allocatable, save :: psx(:,:), psy(:,:)   ! psrce send buffers

contains

  ! ---------------------------------------------------------------------------------------------- set_consistent_lowbc
  subroutine gpu_lowbc_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe, n
    real(kind=DEFAULT_PRECISION) :: sgn

    if (current_state%immersed%ib_enabled) call log_master_log(LOG_ERROR, "gpu_dyn lowbc: no immersed boundaries")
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
      do n=1, current_state%number_q_fields
        call copy_level(nz, ny, nx, ys, ye, xs, xe, 1.0_DEFAULT_PRECISION, current_state%sq(n)%data)
      end do
      ! prescribed surface values: vapour source antisymmetric about the surface (set_q_lowbc)
      if (current_state%use_surface_boundary_conditions .and. &
           current_state%type_of_surface_boundary_conditions == PRESCRIBED_SURFACE_VALUES) &
           call copy_level(nz, ny, nx, ys, ye, xs, xe, -1.0_DEFAULT_PRECISION, current_state%sq(lowbc_iqv)%data)
    end if
    do n=1, current_state%n_tracers
      call copy_level(nz, ny, nx, ys, ye, xs, xe, 1.0_DEFAULT_PRECISION, current_state%stracer(n)%data)
    end do
  end subroutine gpu_lowbc_timestep

  !> s(1)=sgn*s(2) on interior columns (sgn=+-1, so exact as the original's copy or negation)
  subroutine copy_level(nz, ny, nx, ys, ye, xs, xe, sgn, s)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION), intent(in) :: sgn
    real(kind=FIELD_PRECISION), intent(inout) :: s(nz, ny, nx)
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
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: u, v, w
    real(kind=FIELD_PRECISION), intent(inout) :: p(nz, ny, nx)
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
  !> Horizontal means of u, zu, v, zv, th, zth, q(n), zq(n). With gpu_exact_means=.true. each level is summed
  !! sequentially in the order of Fortran's sum over (j, i), so the result matches the original bit for bit (one
  !! thread per level: slow, for twin checks). Default: a parallel reduction per level (rounding differs at ULP level).
  subroutine gpu_meanprofiles_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe, n, nf, f, ierr
    real(kind=DEFAULT_PRECISION) :: rnhpts
    real(kind=DEFAULT_PRECISION), allocatable, save :: bar(:,:)
    logical, save :: exact=.false., first=.true.

    if (first) then
      if (options_has_key(current_state%options_database, "gpu_exact_means")) &
           exact=options_get_logical(current_state%options_database, "gpu_exact_means")
      first=.false.
    end if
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
    call level_sums(exact, nz, ny, nx, ys, ye, xs, xe, current_state%u%data, bar(:, 1))
    call level_sums(exact, nz, ny, nx, ys, ye, xs, xe, current_state%zu%data, bar(:, 2))
    call level_sums(exact, nz, ny, nx, ys, ye, xs, xe, current_state%v%data, bar(:, 3))
    call level_sums(exact, nz, ny, nx, ys, ye, xs, xe, current_state%zv%data, bar(:, 4))
    f=5
    if (current_state%th%active) then
      call level_sums(exact, nz, ny, nx, ys, ye, xs, xe, current_state%th%data, bar(:, f))
      call level_sums(exact, nz, ny, nx, ys, ye, xs, xe, current_state%zth%data, bar(:, f+1))
      f=f+2
    end if
    do n=1, current_state%number_q_fields
      if (current_state%q(n)%active) then
        call level_sums(exact, nz, ny, nx, ys, ye, xs, xe, current_state%q(n)%data, bar(:, f))
        call level_sums(exact, nz, ny, nx, ys, ye, xs, xe, current_state%zq(n)%data, bar(:, f+1))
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

  subroutine level_sums(exact, nz, ny, nx, ys, ye, xs, xe, a, s)
    logical, intent(in) :: exact
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=FIELD_PRECISION), intent(in) :: a(nz, ny, nx)
    real(kind=DEFAULT_PRECISION), intent(out) :: s(nz)
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: t
    if (exact) then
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
    else
      ! two stages, both coalesced: partial sums over j for each (k, i), then over i
      if (allocated(part)) then
        if (size(part, 1) /= nz .or. size(part, 2) /= nx) then
          !$acc exit data delete(part)
          deallocate(part)
        end if
      end if
      if (.not. allocated(part)) then
        allocate(part(nz, nx))
        !$acc enter data create(part)
      end if
      call partial_sums(nz, ny, nx, ys, ye, xs, xe, a, part, s)
    end if
  end subroutine level_sums

  subroutine partial_sums(nz, ny, nx, ys, ye, xs, xe, a, part, s)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=FIELD_PRECISION), intent(in) :: a(nz, ny, nx)
    real(kind=DEFAULT_PRECISION), intent(inout) :: part(nz, nx)
    real(kind=DEFAULT_PRECISION), intent(out) :: s(nz)
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: t
    !$acc parallel loop collapse(2) default(present) private(t)
    do i=xs, xe
      do k=1, nz
        t=0.0_DEFAULT_PRECISION
        !$acc loop seq
        do j=ys, ye
          t=t+a(k,j,i)
        end do
        part(k,i)=t
      end do
    end do
    !$acc parallel loop default(present) private(t)
    do k=1, nz
      t=0.0_DEFAULT_PRECISION
      !$acc loop seq
      do i=xs, xe
        t=t+part(k,i)
      end do
      s(k)=t
    end do
  end subroutine partial_sums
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
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: u, v, w
    real(kind=FIELD_PRECISION), intent(inout) :: sth(nz, ny, nx)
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
  ! ---------------------------------------------------------------------------------------------- psrce
  !> pressuresource.F90: source terms of p on the interior, and the boundary values cx*su (last column) and cy*sv
  !! (last row) that go to the plus neighbours in x and y (tag 10). If the plus neighbour is this rank the kernel
  !! writes them straight into psrce_recv_buffer_x/y (the original's local copy); else they are packed into send
  !! buffers on the device and exchanged (receiving from neighbours(dim,2), as the original), before fftsolver.
  subroutine gpu_psrce_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe, me, nbx, nby
    logical :: lx, ly

    if (current_state%immersed%ib_enabled) call log_master_log(LOG_ERROR, "gpu_dyn psrce: no immersed boundaries")
    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    me=current_state%parallel%my_rank
    lx=current_state%local_grid%neighbours(X_INDEX, 3) == me
    ly=current_state%local_grid%neighbours(Y_INDEX, 3) == me
    nbx=size(current_state%psrce_recv_buffer_x, 2); nby=size(current_state%psrce_recv_buffer_y, 2)
    if (.not. allocated(psx)) then
      allocate(psx(nz-1, nbx), psy(nz-1, nby))
      !$acc enter data create(psx, psy)
    end if
    associate(vc => current_state%global_grid%configuration%vertical, &
         hc => current_state%global_grid%configuration%horizontal)
      if (lx .and. ly) then
        call psrce_kernel(nz, ny, nx, ys, ye, xs, xe, hc%cx, hc%cy, vc%tzc1, vc%tzc2, current_state%su%data, &
             current_state%sv%data, current_state%sw%data, current_state%p%data, current_state%psrce_recv_buffer_x, &
             current_state%psrce_recv_buffer_y, nbx, nby)
      else if (lx) then
        call psrce_kernel(nz, ny, nx, ys, ye, xs, xe, hc%cx, hc%cy, vc%tzc1, vc%tzc2, current_state%su%data, &
             current_state%sv%data, current_state%sw%data, current_state%p%data, current_state%psrce_recv_buffer_x, &
             psy, nbx, nby)
      else if (ly) then
        call psrce_kernel(nz, ny, nx, ys, ye, xs, xe, hc%cx, hc%cy, vc%tzc1, vc%tzc2, current_state%su%data, &
             current_state%sv%data, current_state%sw%data, current_state%p%data, psx, &
             current_state%psrce_recv_buffer_y, nbx, nby)
      else
        call psrce_kernel(nz, ny, nx, ys, ye, xs, xe, hc%cx, hc%cy, vc%tzc1, vc%tzc2, current_state%su%data, &
             current_state%sv%data, current_state%sw%data, current_state%p%data, psx, psy, nbx, nby)
      end if
    end associate
    if (.not. lx) call psrce_send(current_state, psx, current_state%psrce_recv_buffer_x, (nz-1)*nbx, X_INDEX)
    if (.not. ly) call psrce_send(current_state, psy, current_state%psrce_recv_buffer_y, (nz-1)*nby, Y_INDEX)
  end subroutine gpu_psrce_timestep

  subroutine psrce_send(current_state, sbuf, rbuf, n, dim)
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: n, dim
    real(kind=DEFAULT_PRECISION), intent(inout) :: sbuf(n), rbuf(n)
    call exchange_shift(current_state, sbuf, n, current_state%local_grid%neighbours(dim, 3), rbuf, n, &
         current_state%local_grid%neighbours(dim, 2), 10)
  end subroutine psrce_send

  subroutine psrce_kernel(nz, ny, nx, ys, ye, xs, xe, cx, cy, tzc1, tzc2, su, sv, sw, p, bx, by, nbx, nby)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe, nbx, nby
    real(kind=DEFAULT_PRECISION), intent(in) :: cx, cy, tzc1(nz), tzc2(nz)
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: su, sv, sw
    real(kind=DEFAULT_PRECISION), intent(inout) :: bx(nz-1, nbx), by(nz-1, nby)
    real(kind=FIELD_PRECISION), intent(inout) :: p(nz, ny, nx)
    integer :: i, j, k
    !$acc parallel loop collapse(3) default(present)
    do i=xs, xe
      do j=ys, ye
        do k=2, nz
          p(k,j,i)=p(k,j,i)+4.0_DEFAULT_PRECISION*(tzc2(k)*sw(k,j,i)-tzc1(k)*sw(k-1,j,i))
          p(k,j,i)=p(k,j,i)+cx*su(k,j,i)
          p(k,j,i)=p(k,j,i)+cy*sv(k,j,i)
          if (i > 3) p(k,j,i)=p(k,j,i)-cx*su(k,j,i-1)
          if (i == xe) bx(k-1, j-2)=cx*su(k,j,i)
          if (j > 3 .and. i > 3) p(k,j,i)=p(k,j,i)-cy*sv(k,j-1,i)
          if (j == ye) by(k-1, i-2)=cy*sv(k,j,i)
        end do
      end do
    end do
  end subroutine psrce_kernel
end module gpu_misc_mod
