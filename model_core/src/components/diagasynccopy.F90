!> Device-to-host copy for diag_async_mod (compiled with OpenACC, unlike diagasync.F90): a GPU kernel reads the
!! (managed, device-resident) field and writes it straight into pinned, mapped host memory (zero-copy over PCIe).
!! (The 3.4 GB/s first measured for cudaMemcpy, pinned or not, came from an `acc update host` before the copy, which
!! under managed memory migrated the pages to the host; with that removed this kernel copies 2 GB in ~0.3 s.)
subroutine diag_async_d2h(src, n, dst) bind(c, name="diag_async_d2h")
  use, intrinsic :: iso_c_binding
  use datadefn_mod, only : FIELD_PRECISION   ! double, or single with -DMONC_MIXED
  implicit none
  integer(c_size_t), value :: n
  real(kind=FIELD_PRECISION), intent(in) :: src(n)
  type(c_ptr), value :: dst     ! host address of memory registered with cudaHostRegisterMapped (UVA: same on device)
  real(kind=FIELD_PRECISION), pointer :: d(:)
  integer(c_size_t) :: i
  call c_f_pointer(dst, d, (/n/))
  !$acc parallel loop deviceptr(d)
  do i=1, n
    d(i)=src(i)
  end do
end subroutine diag_async_d2h
