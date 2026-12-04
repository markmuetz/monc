#ifdef MONC_GPU_FFT
!> Tiled (shared-memory) transposes between MONC's z-fastest layout and the x-fastest layout of the FFT work
!! arrays, for fftsolver_gpu_mod. CUDA Fortran (compile with -cuda); called with OpenACC device data under
!! host_data use_device, on the OpenACC default stream. Compiled only with -DMONC_GPU_FFT (as fftsolver_gpu.F90).
!!
!!  to_xfast:   dst(di0+i, dj0+j, k) = src(k, sj0+j, si0+i)    (src z fastest, dst x fastest)
!!  to_zfast:   dst(k, dj0+j, di0+i) = src(si0+i, sj0+j, k)    (the reverse)
!! for k = 1..nk, j = 1..nj, i = 1..ni. src/dst leading dimensions are given explicitly.
module fftsolver_gpu_transpose_mod
  use cudafor
  implicit none
  private
  integer, parameter :: dp = kind(1.0d0), sp = kind(1.0), TD = 32, TR = 8
  public :: transpose_to_xfast, transpose_to_zfast, transpose_to_xfast_s, transpose_to_zfast_s
  ! The _s variants serve the mixed build (-DMONC_MIXED): single-precision p on MONC's side, double work arrays on
  ! the FFT side (values converted on the way through the tile; same transpose order). Specific names, not a
  ! generic: the MPI path passes array elements (sequence association), which generic resolution rejects.

contains

  attributes(global) subroutine k_to_xfast(src, dst, ldk, ldsj, ldi, lddj, nk, nj, ni, sj0, si0, dj0, di0)
    integer, value :: ldk, ldsj, ldi, lddj, nk, nj, ni, sj0, si0, dj0, di0
    real(dp), device :: src(ldk, ldsj, *), dst(ldi, lddj, *)
    real(dp), shared :: tile(TD+1, TD)
    integer :: k0, i0, j, tx, ty, q
    k0 = (blockIdx%x - 1)*TD; i0 = (blockIdx%y - 1)*TD; j = blockIdx%z
    tx = threadIdx%x; ty = threadIdx%y
    do q = ty, TD, TR           ! read: k contiguous across threads
      if (k0 + tx <= nk .and. i0 + q <= ni) tile(tx, q) = src(k0 + tx, sj0 + j, si0 + i0 + q)
    end do
    call syncthreads()
    do q = ty, TD, TR           ! write: i contiguous across threads
      if (i0 + tx <= ni .and. k0 + q <= nk) dst(di0 + i0 + tx, dj0 + j, k0 + q) = tile(q, tx)
    end do
  end subroutine k_to_xfast

  attributes(global) subroutine k_to_zfast(src, dst, ldi, ldsj, ldk, lddj, nk, nj, ni, sj0, si0, dj0, di0)
    integer, value :: ldi, ldsj, ldk, lddj, nk, nj, ni, sj0, si0, dj0, di0
    real(dp), device :: src(ldi, ldsj, *), dst(ldk, lddj, *)
    real(dp), shared :: tile(TD+1, TD)
    integer :: k0, i0, j, tx, ty, q
    i0 = (blockIdx%x - 1)*TD; k0 = (blockIdx%y - 1)*TD; j = blockIdx%z
    tx = threadIdx%x; ty = threadIdx%y
    do q = ty, TD, TR           ! read: i contiguous
      if (i0 + tx <= ni .and. k0 + q <= nk) tile(tx, q) = src(si0 + i0 + tx, sj0 + j, k0 + q)
    end do
    call syncthreads()
    do q = ty, TD, TR           ! write: k contiguous
      if (k0 + tx <= nk .and. i0 + q <= ni) dst(k0 + tx, dj0 + j, di0 + i0 + q) = tile(q, tx)
    end do
  end subroutine k_to_zfast

  !> src(ldk, ldsj, *) z fastest -> dst(ldi, lddj, *) x fastest
  subroutine transpose_to_xfast(src, dst, ldk, ldsj, ldi, lddj, nk, nj, ni, sj0, si0, dj0, di0, stream)
    real(dp), device :: src(*), dst(*)
    integer, intent(in) :: ldk, ldsj, ldi, lddj, nk, nj, ni, sj0, si0, dj0, di0
    integer(kind=cuda_stream_kind), intent(in) :: stream
    type(dim3) :: grid, block
    block = dim3(TD, TR, 1)
    grid = dim3((nk + TD - 1)/TD, (ni + TD - 1)/TD, nj)
    call k_to_xfast<<<grid, block, 0, stream>>>(src, dst, ldk, ldsj, ldi, lddj, nk, nj, ni, sj0, si0, dj0, di0)
  end subroutine transpose_to_xfast

  !> src(ldi, ldsj, *) x fastest -> dst(ldk, lddj, *) z fastest
  subroutine transpose_to_zfast(src, dst, ldi, ldsj, ldk, lddj, nk, nj, ni, sj0, si0, dj0, di0, stream)
    real(dp), device :: src(*), dst(*)
    integer, intent(in) :: ldi, ldsj, ldk, lddj, nk, nj, ni, sj0, si0, dj0, di0
    integer(kind=cuda_stream_kind), intent(in) :: stream
    type(dim3) :: grid, block
    block = dim3(TD, TR, 1)
    grid = dim3((ni + TD - 1)/TD, (nk + TD - 1)/TD, nj)
    call k_to_zfast<<<grid, block, 0, stream>>>(src, dst, ldi, ldsj, ldk, lddj, nk, nj, ni, sj0, si0, dj0, di0)
  end subroutine transpose_to_zfast

  attributes(global) subroutine k_to_xfast_s(src, dst, ldk, ldsj, ldi, lddj, nk, nj, ni, sj0, si0, dj0, di0)
    integer, value :: ldk, ldsj, ldi, lddj, nk, nj, ni, sj0, si0, dj0, di0
    real(sp), device :: src(ldk, ldsj, *)
    real(dp), device :: dst(ldi, lddj, *)
    real(dp), shared :: tile(TD+1, TD)
    integer :: k0, i0, j, tx, ty, q
    k0 = (blockIdx%x - 1)*TD; i0 = (blockIdx%y - 1)*TD; j = blockIdx%z
    tx = threadIdx%x; ty = threadIdx%y
    do q = ty, TD, TR           ! read: k contiguous across threads
      if (k0 + tx <= nk .and. i0 + q <= ni) tile(tx, q) = real(src(k0 + tx, sj0 + j, si0 + i0 + q), dp)
    end do
    call syncthreads()
    do q = ty, TD, TR           ! write: i contiguous across threads
      if (i0 + tx <= ni .and. k0 + q <= nk) dst(di0 + i0 + tx, dj0 + j, k0 + q) = tile(q, tx)
    end do
  end subroutine k_to_xfast_s

  attributes(global) subroutine k_to_zfast_s(src, dst, ldi, ldsj, ldk, lddj, nk, nj, ni, sj0, si0, dj0, di0)
    integer, value :: ldi, ldsj, ldk, lddj, nk, nj, ni, sj0, si0, dj0, di0
    real(dp), device :: src(ldi, ldsj, *)
    real(sp), device :: dst(ldk, lddj, *)
    real(dp), shared :: tile(TD+1, TD)
    integer :: k0, i0, j, tx, ty, q
    i0 = (blockIdx%x - 1)*TD; k0 = (blockIdx%y - 1)*TD; j = blockIdx%z
    tx = threadIdx%x; ty = threadIdx%y
    do q = ty, TD, TR           ! read: i contiguous
      if (i0 + tx <= ni .and. k0 + q <= nk) tile(tx, q) = src(si0 + i0 + tx, sj0 + j, k0 + q)
    end do
    call syncthreads()
    do q = ty, TD, TR           ! write: k contiguous
      if (k0 + tx <= nk .and. i0 + q <= ni) dst(k0 + tx, dj0 + j, di0 + i0 + q) = real(tile(q, tx), sp)
    end do
  end subroutine k_to_zfast_s

  !> As transpose_to_xfast with single src: src(ldk, ldsj, *) z fastest -> dst(ldi, lddj, *) x fastest
  subroutine transpose_to_xfast_s(src, dst, ldk, ldsj, ldi, lddj, nk, nj, ni, sj0, si0, dj0, di0, stream)
    real(sp), device :: src(*)
    real(dp), device :: dst(*)
    integer, intent(in) :: ldk, ldsj, ldi, lddj, nk, nj, ni, sj0, si0, dj0, di0
    integer(kind=cuda_stream_kind), intent(in) :: stream
    type(dim3) :: grid, block
    block = dim3(TD, TR, 1)
    grid = dim3((nk + TD - 1)/TD, (ni + TD - 1)/TD, nj)
    call k_to_xfast_s<<<grid, block, 0, stream>>>(src, dst, ldk, ldsj, ldi, lddj, nk, nj, ni, sj0, si0, dj0, di0)
  end subroutine transpose_to_xfast_s

  !> As transpose_to_zfast with single dst: src(ldi, ldsj, *) x fastest -> dst(ldk, lddj, *) z fastest
  subroutine transpose_to_zfast_s(src, dst, ldi, ldsj, ldk, lddj, nk, nj, ni, sj0, si0, dj0, di0, stream)
    real(dp), device :: src(*)
    real(sp), device :: dst(*)
    integer, intent(in) :: ldi, ldsj, ldk, lddj, nk, nj, ni, sj0, si0, dj0, di0
    integer(kind=cuda_stream_kind), intent(in) :: stream
    type(dim3) :: grid, block
    block = dim3(TD, TR, 1)
    grid = dim3((ni + TD - 1)/TD, (nk + TD - 1)/TD, nj)
    call k_to_zfast_s<<<grid, block, 0, stream>>>(src, dst, ldi, ldsj, ldk, lddj, nk, nj, ni, sj0, si0, dj0, di0)
  end subroutine transpose_to_zfast_s
end module fftsolver_gpu_transpose_mod
#endif
