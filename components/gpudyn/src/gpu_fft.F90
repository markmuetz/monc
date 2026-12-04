!> Whole-field version of fftsolver's timestep for the GPU FFT solver (built with -DMONC_GPU_FFT; fftsolver_gpu.F90 from
!! multi-rank by alltoallv). The completion of the pressure source (complete_psrce_calculation; the
!! psrce exchange is finished by gpu_psrce_timestep) and the depth-1 halo swap of p are done on the device, so p never
!! goes to the host.
module gpu_fft_mod
  use state_mod, only : model_state_type
  use datadefn_mod, only : DEFAULT_PRECISION, FIELD_PRECISION
  use grids_mod, only : X_INDEX, Y_INDEX
  use logging_mod, only : LOG_ERROR, log_master_log
  use gpu_pointwise_mod, only : grid_dims
  use gpu_halo_mod, only : halo_exchange, mpi_host_staged
#ifdef MONC_GPU_FFT
  use fftsolver_gpu_mod, only : fftsolver_gpu_solve, fftsolver_gpu_set_mpi_path
#endif
  implicit none

#ifndef TEST_MODE
  private
#endif

  public gpu_fft_available, gpu_fftsolver_timestep
contains

  logical function gpu_fft_available()
#ifdef MONC_GPU_FFT
    gpu_fft_available=.true.
#else
    gpu_fft_available=.false.
#endif
  end function gpu_fft_available

  subroutine gpu_fftsolver_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
#ifdef MONC_GPU_FFT
    integer :: nz, ny, nx, ys, ye, xs, xe

    logical, save :: path_set=.false.

    if (.not. path_set) then
      if (mpi_host_staged(current_state)) call fftsolver_gpu_set_mpi_path(1)
      path_set=.true.
    end if
    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    call complete_psrce(nz, ny, nx, ys, ye, xs, xe, current_state%global_grid%configuration%horizontal%cy, &
         current_state%sv%data, current_state%p%data, current_state%psrce_recv_buffer_x, &
         current_state%psrce_recv_buffer_y, size(current_state%psrce_recv_buffer_x, 2), &
         size(current_state%psrce_recv_buffer_y, 2))
    call fftsolver_gpu_solve(current_state%p%data, current_state%local_grid%halo_size(Y_INDEX), &
         current_state%local_grid%halo_size(X_INDEX))
    call halo_exchange(current_state, current_state%p%data, 1, .false.)
#else
    call log_master_log(LOG_ERROR, "gpu_dyn fftsolver: build with -DMONC_GPU_FFT")
#endif
  end subroutine gpu_fftsolver_timestep

  !> fftsolver.F90 complete_psrce_calculation (halo size 2): the x loop over rows, then the y loop over columns
  subroutine complete_psrce(nz, ny, nx, ys, ye, xs, xe, cy, sv, p, bx, by, nbx, nby)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe, nbx, nby
    real(kind=DEFAULT_PRECISION), intent(in) :: cy, bx(nz-1, nbx), by(nz-1, nby)
    real(kind=FIELD_PRECISION), intent(in) :: sv(nz, ny, nx)
    real(kind=FIELD_PRECISION), intent(inout) :: p(nz, ny, nx)
    integer :: i, j, k
    !$acc parallel loop collapse(2) default(present)
    do j=ys, ye
      do k=2, nz
        p(k,j,xs)=p(k,j,xs)-bx(k-1,j-2)
        if (j > ys) p(k,j,xs)=p(k,j,xs)-cy*sv(k,j-1,xs)
      end do
    end do
    !$acc parallel loop collapse(2) default(present)
    do i=xs, xe
      do k=2, nz
        p(k,ys,i)=p(k,ys,i)-by(k-1,i-2)
      end do
    end do
  end subroutine complete_psrce
end module gpu_fft_mod
