!> Whole-field (OpenACC) version of tvd_advection for theta and q (BOMEX: flow fields by pw_advection).
!!
!! The column sweep of tvdadvection.F90 carries the x- and y-face fluxes from one column to the next. Here face
!! fluxes are computed for every column first (one thread per column, ultflx from EPCC's OpenACC MONC, see
!! gpu_ultimateflux.F90), into 3D arrays: fx(:,j,i) is the flux through the west face of column (j,i), fy(:,j,i)
!! the north face, fz(:,j,i) the bottom faces. Then the y flux through the north face of the last row is replaced by
!! that of the south face of the first row (the original's periodic "y flux wrap"), and the divergence is added to the
!! source term point by point in the original's order. Each field has its own pass, so fields never share fluxes.
module gpu_tvdadvection_mod
  use state_mod, only : model_state_type, FORWARD_STEPPING
  use datadefn_mod, only : DEFAULT_PRECISION
  use grids_mod, only : X_INDEX, Y_INDEX, Z_INDEX
  use logging_mod, only : LOG_ERROR, log_master_log
  use gpu_pointwise_mod, only : grid_dims
  use gpu_ultimateflux_mod, only : ultflx
  use tvdadvection_mod, only : advect_flow, advect_th, advect_q, advect_tracer
  implicit none

#ifndef TEST_MODE
  private
#endif

  real(kind=DEFAULT_PRECISION), dimension(:,:,:), allocatable, save :: fx, fy, fz

  public gpu_tvdadvection_timestep
contains

  subroutine gpu_tvdadvection_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe, n
    real(kind=DEFAULT_PRECISION) :: dt

    if (advect_flow .or. (advect_tracer .and. current_state%n_tracers > 0)) &
         call log_master_log(LOG_ERROR, "gpu_dyn tvd_advection: theta and q only")
    if (.not. (advect_th .or. advect_q)) return
    if (current_state%parallel%dim_sizes(Y_INDEX) /= 1) &
         call log_master_log(LOG_ERROR, "gpu_dyn tvd_advection: y flux wrap over MPI not done yet (one rank in y)")
    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    if (.not. allocated(fx)) then
      allocate(fx(nz, ny, nx), fy(nz, ny, nx), fz(nz, ny, nx))
      fx=0.0_DEFAULT_PRECISION; fy=0.0_DEFAULT_PRECISION; fz=0.0_DEFAULT_PRECISION
      !$acc enter data copyin(fx, fy, fz)
    end if
    dt=current_state%dtm*2.0_DEFAULT_PRECISION
    if (current_state%scalar_stepping == FORWARD_STEPPING) dt=current_state%dtm
    if (advect_th .and. current_state%th%active) then
      if (current_state%field_stepping == FORWARD_STEPPING) then
        call advect_scalar(current_state, dt, current_state%th%data, current_state%sth%data)
      else
        call advect_scalar(current_state, dt, current_state%zth%data, current_state%sth%data)
      end if
    end if
    if (advect_q) then
      do n=1, current_state%number_q_fields
        if (.not. current_state%q(n)%active) cycle
        if (current_state%field_stepping == FORWARD_STEPPING) then
          call advect_scalar(current_state, dt, current_state%q(n)%data, current_state%sq(n)%data)
        else
          call advect_scalar(current_state, dt, current_state%zq(n)%data, current_state%sq(n)%data)
        end if
      end do
    end if
  end subroutine gpu_tvdadvection_timestep

  subroutine advect_scalar(current_state, dt, zf, sf)
    type(model_state_type), target, intent(inout) :: current_state
    real(kind=DEFAULT_PRECISION), intent(in) :: dt
    real(kind=DEFAULT_PRECISION), dimension(:,:,:), intent(in) :: zf
    real(kind=DEFAULT_PRECISION), dimension(:,:,:), intent(inout) :: sf
    integer :: nz, ny, nx, ys, ye, xs, xe

    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    associate(vc => current_state%global_grid%configuration%vertical, &
         hc => current_state%global_grid%configuration%horizontal)
      call face_fluxes(nz, ny, nx, ys, ye, xs, xe, current_state%u%data, current_state%v%data, current_state%w%data, &
           zf, current_state%local_grid%local_domain_end_index, current_state%local_grid%size, hc%cx, hc%cy, &
           current_state%parallel%my_coords, current_state%parallel%dim_sizes, dt, vc%rdz, vc%rdzn, vc%dzn, fx, fy, fz)
      call divergence(nz, ny, nx, ys, ye, xs, xe, current_state%u%data, current_state%v%data, current_state%w%data, &
           hc%cx, hc%cy, vc%tzc1, vc%tzc2, fx, fy, fz, sf)
    end associate
  end subroutine advect_scalar

  subroutine face_fluxes(nz, ny, nx, ys, ye, xs, xe, u, v, w, zf, end_index, grid_size, cx, cy, my_coords, dim_sizes, &
       dt, rdz, rdzn, dzn, fx, fy, fz)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION), dimension(nz, ny, nx), intent(in) :: u, v, w, zf
    integer, dimension(3), intent(in) :: end_index, grid_size, my_coords, dim_sizes
    real(kind=DEFAULT_PRECISION), intent(in) :: cx, cy, dt
    real(kind=DEFAULT_PRECISION), dimension(nz), intent(in) :: rdz, rdzn, dzn
    real(kind=DEFAULT_PRECISION), dimension(nz, ny, nx), intent(inout) :: fx, fy, fz
    integer :: i, j, ei(3), gs(3), mc(3), ds(3)

    ei=end_index; gs=grid_size; mc=my_coords; ds=dim_sizes
    ! the original's columns: the halo row ys-1 (xs-1..xe), the halo column xs-1 (ys..ye) and the interior
    !$acc parallel loop collapse(2) default(present) copyin(ei, gs, mc, ds)
    do i=xs-1, xe
      do j=ys-1, ye
        call ultflx(j, i, u, v, w, j, i, zf, ei, gs, cx, cy, mc, ds, 0, dt, fy(:, j, i), fz(:, j, i), &
             fx(:, j, i+1), rdz, rdzn, dzn, 2, nz)
      end do
    end do
    ! y flux wrap (one rank in y): north face of the last row = south face of the first row
    !$acc parallel loop collapse(2) default(present)
    do i=xs-1, xe
      do j=1, nz
        fy(j, ye, i)=fy(j, ys-1, i)
      end do
    end do
  end subroutine face_fluxes

  !> differentiate_face_values of tvdadvection.F90 (with differentiate_top) at every interior point
  subroutine divergence(nz, ny, nx, ys, ye, xs, xe, u, v, w, cx, cy, tzc1, tzc2, fx, fy, fz, sf)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION), dimension(nz, ny, nx), intent(in) :: u, v, w, fx, fy, fz
    real(kind=DEFAULT_PRECISION), intent(in) :: cx, cy
    real(kind=DEFAULT_PRECISION), dimension(nz), intent(in) :: tzc1, tzc2
    real(kind=DEFAULT_PRECISION), dimension(nz, ny, nx), intent(inout) :: sf
    integer :: i, j, k

    !$acc parallel loop collapse(3) default(present)
    do i=xs, xe
      do j=ys, ye
        do k=2, nz
          if (k < nz) then
            sf(k,j,i)=sf(k,j,i)+(v(k,j-1,i)*fy(k,j-1,i)-v(k,j,i)*fy(k,j,i))*cy
            sf(k,j,i)=sf(k,j,i)+4.0_DEFAULT_PRECISION*(w(k-1,j,i)*fz(k,j,i)*tzc1(k)-w(k,j,i)*fz(k+1,j,i)*tzc2(k))
            sf(k,j,i)=sf(k,j,i)+(u(k,j,i-1)*fx(k,j,i)-u(k,j,i)*fx(k,j,i+1))*cx
          else
            sf(k,j,i)=0.0_DEFAULT_PRECISION
            sf(k,j,i)=sf(k,j,i)+(v(k,j-1,i)*fy(k,j-1,i)-v(k,j,i)*fy(k,j,i))*cy
            sf(k,j,i)=sf(k,j,i)+4.0_DEFAULT_PRECISION*tzc1(k)*w(k-1,j,i)*fz(k,j,i)
            sf(k,j,i)=sf(k,j,i)+(u(k,j,i-1)*fx(k,j,i)-u(k,j,i)*fx(k,j,i+1))*cx
          end if
        end do
      end do
    end do
  end subroutine divergence
end module gpu_tvdadvection_mod
