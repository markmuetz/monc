!> One scratch area shared by GPU work arrays whose contents are not needed between their uses in a timestep: the
!! TVD face fluxes (gpu_tvdadvection) and the GPU FFT solver's work arrays and cuFFT work area (fftsolver_gpu).
!! The two never run at the same time and each fills what it reads, so they can use the same memory (at 2048^2 x 400
!! on 8 GPUs: ~24 B per point saved). Under -gpu=mem:managed the area is managed memory, first touched (so made
!! resident) by the GPU kernels that use it.
!! Users call gpu_scratch_get at the start of every use and take their arrays from the returned address: the area
!! grows (and moves) when a user needs more than it holds, and its contents are not kept between users.
module gpu_scratch_mod
  use, intrinsic :: iso_c_binding, only : c_ptr, c_loc, c_int64_t, c_null_ptr
  implicit none
  private
  real(kind=8), dimension(:), allocatable, target, save :: area
  public gpu_scratch_get, gpu_scratch_size
contains

  !> Address of the scratch area, at least n8 8-byte words long
  type(c_ptr) function gpu_scratch_get(n8)
    integer(kind=c_int64_t), intent(in) :: n8
    if (allocated(area)) then
      if (size(area, kind=c_int64_t) < n8) deallocate(area)
    end if
    if (.not. allocated(area)) allocate(area(max(n8, 1_c_int64_t)))
    gpu_scratch_get=c_loc(area)
  end function gpu_scratch_get

  !> Current size of the area in 8-byte words
  integer(kind=c_int64_t) function gpu_scratch_size()
    gpu_scratch_size=0
    if (allocated(area)) gpu_scratch_size=size(area, kind=c_int64_t)
  end function gpu_scratch_size
end module gpu_scratch_mod
