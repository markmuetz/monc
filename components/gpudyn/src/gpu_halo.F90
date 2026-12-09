!> Halo exchanges on the device, any number of ranks (MONC's 2-D decomposition, halo size 2 in x and y).
!!
!! halo_exchange(a, depth, corners) does y first (rows over the interior columns), then x (columns over the interior
!! rows, or over rows ys-depth..ye+depth with corners, so corners come from the diagonal neighbour via the y step).
!! Each step is a local periodic copy when the neighbour in that direction is this rank (one rank in that dimension),
!! else the boundary rows/columns are packed on the device and exchanged with MPI. Every halo point gets a copy of the
!! same interior point as in halocommunication.F90 (perform_local_data_copy_* / blocking and nonblocking swaps), so
!! the result is bit-identical to the original.
!!
!! MPI moves device buffers (CUDA-aware MPI) unless gpu_mpi_host_staged=.true. (then the buffers are copied to the
!! host around the MPI calls). On the device path MPI only sees plain device memory (cudaMalloc): the callers' buffers
!! are managed (MONC is built with mem:managed), and MPI (UCX) on managed buffers moves them by page migration and
!! host copies, so they are copied on the device into and out of the staging buffers stage_* around each call.
!! Every buffer has the kind of the data it carries: FIELD_PRECISION for fields (single in the mixed build:
!! prognostics, p, vis/diff coefficients, level-1 rows, TVD y fluxes), DEFAULT_PRECISION for the pressure-source
!! boundary values, which are double in every build. Single fields are therefore sent as single: no widening.
!! Neighbours: local_grid%neighbours(dim, 1) (minus side) and (dim, 3) (plus side) in parallel%neighbour_comm, as the
!! original.
! Plain device memory for the MPI staging buffers when built with CUDA Fortran (-cuda: every GPU build); host
! builds (CPU twin, halo test host build) keep ordinary arrays.
#ifdef _CUDA
#define DEVICE_MEMORY , device
#else
#define DEVICE_MEMORY
#endif
module gpu_halo_mod
  use state_mod, only : model_state_type
  use datadefn_mod, only : DEFAULT_PRECISION, PRECISION_TYPE, FIELD_PRECISION, FIELD_PRECISION_TYPE
  use grids_mod, only : X_INDEX, Y_INDEX
  use gpu_pointwise_mod, only : grid_dims
  use optionsdatabase_mod, only : options_has_key, options_get_logical
  use mpi
  implicit none

#ifndef TEST_MODE
  private
#endif

  ! halo pack buffers (managed) and staging buffers for CUDA-aware MPI (plain device memory), in the kind of the data
  real(kind=FIELD_PRECISION), dimension(:), allocatable, save :: sb_lo, sb_hi, rb_lo, rb_hi
  real(kind=FIELD_PRECISION), dimension(:) DEVICE_MEMORY, allocatable, save :: stage_f_slo, stage_f_shi, stage_f_rlo, &
       stage_f_rhi
#ifdef MONC_MIXED
  real(kind=DEFAULT_PRECISION), dimension(:) DEVICE_MEMORY, allocatable, save :: stage_d_s, stage_d_r
#endif

  ! By the kind of the data. In the double build FIELD_PRECISION is DEFAULT_PRECISION, so one routine serves both.
  interface exchange_shift
    module procedure exchange_shift_field
#ifdef MONC_MIXED
    module procedure exchange_shift_double
#endif
  end interface exchange_shift
  interface copy_to_staging
    module procedure copy_to_staging_field
#ifdef MONC_MIXED
    module procedure copy_to_staging_double
#endif
  end interface copy_to_staging
  interface copy_from_staging
    module procedure copy_from_staging_field
#ifdef MONC_MIXED
    module procedure copy_from_staging_double
#endif
  end interface copy_from_staging
  logical, save :: staged=.false., staged_read=.false.

  public single_rank, periodic_fill, halo_exchange, gpu_haloswapper_timestep, exchange_lo_hi, exchange_peer, exchange_shift, mpi_host_staged
contains

  logical function single_rank(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    single_rank=current_state%parallel%dim_sizes(X_INDEX) == 1 .and. current_state%parallel%dim_sizes(Y_INDEX) == 1
  end function single_rank

  logical function mpi_host_staged(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    if (.not. staged_read) then
      if (options_has_key(current_state%options_database, "gpu_mpi_host_staged")) &
           staged=options_get_logical(current_state%options_database, "gpu_mpi_host_staged")
      staged_read=.true.
    end if
    mpi_host_staged=staged
  end function mpi_host_staged

  !> Kept name: halo exchange (depth 2 with corners: every halo point, as halo_swapper and the vis/diff swaps;
  !! depth 1 without corners: rows ys-1, ye+1 over interior x and columns xs-1, xe+1 over interior y, as the p swap)
  subroutine periodic_fill(current_state, a, depth, corners)
    type(model_state_type), target, intent(inout) :: current_state
    real(kind=FIELD_PRECISION), dimension(:,:,:), intent(inout) :: a
    integer, intent(in) :: depth
    logical, intent(in) :: corners
    call halo_exchange(current_state, a, depth, corners)
  end subroutine periodic_fill

  subroutine halo_exchange(current_state, a, depth, corners)
    type(model_state_type), target, intent(inout) :: current_state
    real(kind=FIELD_PRECISION), dimension(:,:,:), intent(inout) :: a
    integer, intent(in) :: depth
    logical, intent(in) :: corners
    integer :: nz, ny, nx, ys, ye, xs, xe, j0, j1, n
    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    ! y: rows over the interior columns
    if (current_state%parallel%dim_sizes(Y_INDEX) == 1) then
      call wrap_y(nz, ny, nx, ys, ye, xs, xe, depth, a)
    else
      n=nz*depth*(xe-xs+1)
      call ensure_buffers(n)
      call pack_rows(nz, ny, nx, ys, depth, xs, xe, a, sb_lo)          ! my first rows -> minus neighbour
      call pack_rows(nz, ny, nx, ye-depth+1, depth, xs, xe, a, sb_hi)  ! my last rows -> plus neighbour
      call exchange_lo_hi(current_state, sb_lo, sb_hi, rb_lo, rb_hi, n, current_state%local_grid%neighbours(Y_INDEX, 1), &
           current_state%local_grid%neighbours(Y_INDEX, 3), 101)
      call unpack_rows(nz, ny, nx, ys-depth, depth, xs, xe, a, rb_lo)
      call unpack_rows(nz, ny, nx, ye+1, depth, xs, xe, a, rb_hi)
    end if
    ! x: columns over the interior rows (or all rows within depth, with corners)
    j0=ys; j1=ye
    if (corners) then
      j0=ys-depth; j1=ye+depth
    end if
    if (current_state%parallel%dim_sizes(X_INDEX) == 1) then
      call wrap_x(nz, ny, nx, xs, xe, j0, j1, depth, a)
    else
      n=nz*depth*(j1-j0+1)
      call ensure_buffers(n)
      call pack_cols(nz, ny, nx, xs, depth, j0, j1, a, sb_lo)
      call pack_cols(nz, ny, nx, xe-depth+1, depth, j0, j1, a, sb_hi)
      call exchange_lo_hi(current_state, sb_lo, sb_hi, rb_lo, rb_hi, n, current_state%local_grid%neighbours(X_INDEX, 1), &
           current_state%local_grid%neighbours(X_INDEX, 3), 201)
      call unpack_cols(nz, ny, nx, xs-depth, depth, j0, j1, a, rb_lo)
      call unpack_cols(nz, ny, nx, xe+1, depth, j0, j1, a, rb_hi)
    end if
  end subroutine halo_exchange

  !> Send slo to the minus neighbour and shi to the plus neighbour; receive rlo from the minus and rhi from the plus
  !! neighbour (n values each; device arrays). Tags tag (data moving to the plus side) and tag+1 (to the minus side).
  !! Halo rows/columns of FIELD_PRECISION fields, sent in that kind.
  subroutine exchange_lo_hi(current_state, slo, shi, rlo, rhi, n, nb_lo, nb_hi, tag)
    type(model_state_type), target, intent(inout) :: current_state
    real(kind=FIELD_PRECISION), dimension(:), intent(inout) :: slo, shi, rlo, rhi
    integer, intent(in) :: n, nb_lo, nb_hi, tag
    integer :: req(4), ierr, comm
    comm=current_state%parallel%neighbour_comm
    if (mpi_host_staged(current_state)) then
      !$acc update self(slo(1:n), shi(1:n))
      call mpi_irecv(rlo, n, FIELD_PRECISION_TYPE, nb_lo, tag, comm, req(1), ierr)
      call mpi_irecv(rhi, n, FIELD_PRECISION_TYPE, nb_hi, tag+1, comm, req(2), ierr)
      call mpi_isend(slo, n, FIELD_PRECISION_TYPE, nb_lo, tag+1, comm, req(3), ierr)
      call mpi_isend(shi, n, FIELD_PRECISION_TYPE, nb_hi, tag, comm, req(4), ierr)
      call mpi_waitall(4, req, MPI_STATUSES_IGNORE, ierr)
      !$acc update device(rlo(1:n), rhi(1:n))
    else
      call ensure_field_staging(n)
      call copy_to_staging(n, slo, stage_f_slo)
      call copy_to_staging(n, shi, stage_f_shi)
      call mpi_irecv(stage_f_rlo, n, FIELD_PRECISION_TYPE, nb_lo, tag, comm, req(1), ierr)
      call mpi_irecv(stage_f_rhi, n, FIELD_PRECISION_TYPE, nb_hi, tag+1, comm, req(2), ierr)
      call mpi_isend(stage_f_slo, n, FIELD_PRECISION_TYPE, nb_lo, tag+1, comm, req(3), ierr)
      call mpi_isend(stage_f_shi, n, FIELD_PRECISION_TYPE, nb_hi, tag, comm, req(4), ierr)
      call mpi_waitall(4, req, MPI_STATUSES_IGNORE, ierr)
      call copy_from_staging(n, stage_f_rlo, rlo)
      call copy_from_staging(n, stage_f_rhi, rhi)
    end if
  end subroutine exchange_lo_hi

  !> Send sbuf to peer and receive rbuf from peer (n values each, device arrays), same tag both ways.
  !! Level-1 rows of FIELD_PRECISION fields (lower_bc's wrap), sent in that kind.
  subroutine exchange_peer(current_state, sbuf, rbuf, n, peer, tag)
    type(model_state_type), target, intent(inout) :: current_state
    real(kind=FIELD_PRECISION), dimension(:), intent(inout) :: sbuf, rbuf
    integer, intent(in) :: n, peer, tag
    integer :: req(2), ierr, comm
    comm=current_state%parallel%neighbour_comm
    if (mpi_host_staged(current_state)) then
      !$acc update self(sbuf(1:n))
      call mpi_irecv(rbuf, n, FIELD_PRECISION_TYPE, peer, tag, comm, req(1), ierr)
      call mpi_isend(sbuf, n, FIELD_PRECISION_TYPE, peer, tag, comm, req(2), ierr)
      call mpi_waitall(2, req, MPI_STATUSES_IGNORE, ierr)
      !$acc update device(rbuf(1:n))
    else
      call ensure_field_staging(n)
      call copy_to_staging(n, sbuf, stage_f_slo)
      call mpi_irecv(stage_f_rlo, n, FIELD_PRECISION_TYPE, peer, tag, comm, req(1), ierr)
      call mpi_isend(stage_f_slo, n, FIELD_PRECISION_TYPE, peer, tag, comm, req(2), ierr)
      call mpi_waitall(2, req, MPI_STATUSES_IGNORE, ierr)
      call copy_from_staging(n, stage_f_rlo, rbuf)
    end if
  end subroutine exchange_peer

  !> Send sbuf (ns values) to dest and receive rbuf (nr values) from src (device arrays); dest or src < 0: skip.
  !! FIELD_PRECISION data (the TVD y-flux wrap).
  subroutine exchange_shift_field(current_state, sbuf, ns, dest, rbuf, nr, src, tag)
    type(model_state_type), target, intent(inout) :: current_state
    real(kind=FIELD_PRECISION), dimension(:), intent(inout) :: sbuf, rbuf
    integer, intent(in) :: ns, dest, nr, src, tag
    integer :: req(2), ierr, comm
    comm=current_state%parallel%neighbour_comm
    req=MPI_REQUEST_NULL
    if (mpi_host_staged(current_state)) then
      if (dest >= 0) then
        !$acc update self(sbuf(1:ns))
      end if
      if (src >= 0) call mpi_irecv(rbuf, nr, FIELD_PRECISION_TYPE, src, tag, comm, req(1), ierr)
      if (dest >= 0) call mpi_isend(sbuf, ns, FIELD_PRECISION_TYPE, dest, tag, comm, req(2), ierr)
      call mpi_waitall(2, req, MPI_STATUSES_IGNORE, ierr)
      if (src >= 0) then
        !$acc update device(rbuf(1:nr))
      end if
    else
      call ensure_field_staging(max(ns, nr))
      if (dest >= 0) call copy_to_staging(ns, sbuf, stage_f_slo)
      if (src >= 0) call mpi_irecv(stage_f_rlo, nr, FIELD_PRECISION_TYPE, src, tag, comm, req(1), ierr)
      if (dest >= 0) call mpi_isend(stage_f_slo, ns, FIELD_PRECISION_TYPE, dest, tag, comm, req(2), ierr)
      call mpi_waitall(2, req, MPI_STATUSES_IGNORE, ierr)
      if (src >= 0) call copy_from_staging(nr, stage_f_rlo, rbuf)
    end if
  end subroutine exchange_shift_field

#ifdef MONC_MIXED
  !> As exchange_shift_field, for DEFAULT_PRECISION (double) data: the pressure-source boundary values (cx*su,
  !! cy*sv), which are double even in the mixed build. In the double build exchange_shift_field covers both.
  subroutine exchange_shift_double(current_state, sbuf, ns, dest, rbuf, nr, src, tag)
    type(model_state_type), target, intent(inout) :: current_state
    real(kind=DEFAULT_PRECISION), dimension(:), intent(inout) :: sbuf, rbuf
    integer, intent(in) :: ns, dest, nr, src, tag
    integer :: req(2), ierr, comm
    comm=current_state%parallel%neighbour_comm
    req=MPI_REQUEST_NULL
    if (mpi_host_staged(current_state)) then
      if (dest >= 0) then
        !$acc update self(sbuf(1:ns))
      end if
      if (src >= 0) call mpi_irecv(rbuf, nr, PRECISION_TYPE, src, tag, comm, req(1), ierr)
      if (dest >= 0) call mpi_isend(sbuf, ns, PRECISION_TYPE, dest, tag, comm, req(2), ierr)
      call mpi_waitall(2, req, MPI_STATUSES_IGNORE, ierr)
      if (src >= 0) then
        !$acc update device(rbuf(1:nr))
      end if
    else
      call ensure_double_staging(max(ns, nr))
      if (dest >= 0) call copy_to_staging(ns, sbuf, stage_d_s)
      if (src >= 0) call mpi_irecv(stage_d_r, nr, PRECISION_TYPE, src, tag, comm, req(1), ierr)
      if (dest >= 0) call mpi_isend(stage_d_s, ns, PRECISION_TYPE, dest, tag, comm, req(2), ierr)
      call mpi_waitall(2, req, MPI_STATUSES_IGNORE, ierr)
      if (src >= 0) call copy_from_staging(nr, stage_d_r, rbuf)
    end if
  end subroutine exchange_shift_double

  subroutine ensure_double_staging(n)
    integer, intent(in) :: n
    if (allocated(stage_d_s)) then
      if (size(stage_d_s) >= n) return
      deallocate(stage_d_s, stage_d_r)
    end if
    allocate(stage_d_s(n), stage_d_r(n))
  end subroutine ensure_double_staging

  subroutine copy_to_staging_double(n, src, dst)
    integer, intent(in) :: n
    real(kind=DEFAULT_PRECISION), intent(in) :: src(:)
    real(kind=DEFAULT_PRECISION) DEVICE_MEMORY, intent(inout) :: dst(:)
    integer :: i
    !$acc parallel loop default(present)
    do i=1, n
#ifdef GPU_FAULT_HALO_KIND
      dst(i)=real(real(src(i), FIELD_PRECISION), DEFAULT_PRECISION)   ! test only: a double field sent as single
#else
      dst(i)=src(i)
#endif
    end do
  end subroutine copy_to_staging_double

  subroutine copy_from_staging_double(n, src, dst)
    integer, intent(in) :: n
    real(kind=DEFAULT_PRECISION) DEVICE_MEMORY, intent(in) :: src(:)
    real(kind=DEFAULT_PRECISION), intent(inout) :: dst(:)
    integer :: i
    !$acc parallel loop default(present)
    do i=1, n
      dst(i)=src(i)
    end do
  end subroutine copy_from_staging_double
#endif

  !> FIELD_PRECISION staging buffers for CUDA-aware MPI, at least n values each (kept for the run, grown when needed)
  subroutine ensure_field_staging(n)
    integer, intent(in) :: n
    if (allocated(stage_f_slo)) then
      if (size(stage_f_slo) >= n) return
      deallocate(stage_f_slo, stage_f_shi, stage_f_rlo, stage_f_rhi)
    end if
    allocate(stage_f_slo(n), stage_f_shi(n), stage_f_rlo(n), stage_f_rhi(n))
  end subroutine ensure_field_staging

  !> dst(1:n) = src(1:n) on the device: src a (managed, present) buffer, dst a staging buffer
  subroutine copy_to_staging_field(n, src, dst)
    integer, intent(in) :: n
    real(kind=FIELD_PRECISION), intent(in) :: src(:)
    real(kind=FIELD_PRECISION) DEVICE_MEMORY, intent(inout) :: dst(:)
    integer :: i
    !$acc parallel loop default(present)
    do i=1, n
      dst(i)=src(i)
    end do
  end subroutine copy_to_staging_field

  !> dst(1:n) = src(1:n) on the device: src a staging buffer, dst a (managed, present) buffer
  subroutine copy_from_staging_field(n, src, dst)
    integer, intent(in) :: n
    real(kind=FIELD_PRECISION) DEVICE_MEMORY, intent(in) :: src(:)
    real(kind=FIELD_PRECISION), intent(inout) :: dst(:)
    integer :: i
    !$acc parallel loop default(present)
    do i=1, n
      dst(i)=src(i)
    end do
  end subroutine copy_from_staging_field

  subroutine ensure_buffers(n)
    integer, intent(in) :: n
    if (allocated(sb_lo)) then
      if (size(sb_lo) >= n) return
      !$acc exit data delete(sb_lo, sb_hi, rb_lo, rb_hi)
      deallocate(sb_lo, sb_hi, rb_lo, rb_hi)
    end if
    allocate(sb_lo(n), sb_hi(n), rb_lo(n), rb_hi(n))
    !$acc enter data create(sb_lo, sb_hi, rb_lo, rb_hi)
  end subroutine ensure_buffers

  subroutine pack_rows(nz, ny, nx, j0, depth, i0, i1, a, buf)
    integer, intent(in) :: nz, ny, nx, j0, depth, i0, i1
    real(kind=FIELD_PRECISION), intent(in) :: a(nz, ny, nx)
    real(kind=FIELD_PRECISION), intent(inout) :: buf(nz, depth, i0:i1)
    integer :: i, d, k
    !$acc parallel loop collapse(3) default(present)
    do i=i0, i1
      do d=1, depth
        do k=1, nz
          buf(k,d,i)=a(k,j0+d-1,i)
        end do
      end do
    end do
  end subroutine pack_rows

  subroutine unpack_rows(nz, ny, nx, j0, depth, i0, i1, a, buf)
    integer, intent(in) :: nz, ny, nx, j0, depth, i0, i1
    real(kind=FIELD_PRECISION), intent(inout) :: a(nz, ny, nx)
    real(kind=FIELD_PRECISION), intent(in) :: buf(nz, depth, i0:i1)
    integer :: i, d, k
    !$acc parallel loop collapse(3) default(present)
    do i=i0, i1
      do d=1, depth
        do k=1, nz
          a(k,j0+d-1,i)=buf(k,d,i)
        end do
      end do
    end do
  end subroutine unpack_rows

  subroutine pack_cols(nz, ny, nx, i0, depth, j0, j1, a, buf)
    integer, intent(in) :: nz, ny, nx, i0, depth, j0, j1
    real(kind=FIELD_PRECISION), intent(in) :: a(nz, ny, nx)
    real(kind=FIELD_PRECISION), intent(inout) :: buf(nz, j0:j1, depth)
    integer :: j, d, k
    !$acc parallel loop collapse(3) default(present)
    do d=1, depth
      do j=j0, j1
        do k=1, nz
          buf(k,j,d)=a(k,j,i0+d-1)
        end do
      end do
    end do
  end subroutine pack_cols

  subroutine unpack_cols(nz, ny, nx, i0, depth, j0, j1, a, buf)
    integer, intent(in) :: nz, ny, nx, i0, depth, j0, j1
    real(kind=FIELD_PRECISION), intent(inout) :: a(nz, ny, nx)
    real(kind=FIELD_PRECISION), intent(in) :: buf(nz, j0:j1, depth)
    integer :: j, d, k
    !$acc parallel loop collapse(3) default(present)
    do d=1, depth
      do j=j0, j1
        do k=1, nz
          a(k,j,i0+d-1)=buf(k,j,d)
        end do
      end do
    end do
  end subroutine unpack_cols

  !> y periodic copy on one rank in y: halo rows over interior columns
  subroutine wrap_y(nz, ny, nx, ys, ye, xs, xe, depth, a)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe, depth
    real(kind=FIELD_PRECISION), intent(inout) :: a(nz, ny, nx)
    integer :: i, jj, j, sj, k, ly
    ly=ye-ys+1
    !$acc parallel loop collapse(3) default(present) private(j, sj)
    do i=xs, xe
      do jj=1, 2*depth
        do k=1, nz
          j=merge(ys-depth+jj-1, ye+jj-depth, jj <= depth)
          sj=merge(j+ly, j-ly, j < ys)
          a(k,j,i)=a(k,sj,i)
        end do
      end do
    end do
  end subroutine wrap_y

  !> x periodic copy on one rank in x: halo columns over rows j0..j1
  subroutine wrap_x(nz, ny, nx, xs, xe, j0, j1, depth, a)
    integer, intent(in) :: nz, ny, nx, xs, xe, j0, j1, depth
    real(kind=FIELD_PRECISION), intent(inout) :: a(nz, ny, nx)
    integer :: ii, i, si, j, k, lx
    lx=xe-xs+1
    !$acc parallel loop collapse(3) default(present) private(i, si)
    do ii=1, 2*depth
      do j=j0, j1
        do k=1, nz
          i=merge(xs-depth+ii-1, xe+ii-depth, ii <= depth)
          si=merge(i+lx, i-lx, i < xs)
          a(k,j,i)=a(k,j,si)
        end do
      end do
    end do
  end subroutine wrap_x

  !> halo_swapper (depth 2, corners) for all prognostic fields
  subroutine gpu_haloswapper_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: n
    call halo_exchange(current_state, current_state%u%data, 2, .true.)
    call halo_exchange(current_state, current_state%zu%data, 2, .true.)
    call halo_exchange(current_state, current_state%v%data, 2, .true.)
    call halo_exchange(current_state, current_state%zv%data, 2, .true.)
    call halo_exchange(current_state, current_state%w%data, 2, .true.)
    call halo_exchange(current_state, current_state%zw%data, 2, .true.)
    if (current_state%th%active) then
      call halo_exchange(current_state, current_state%th%data, 2, .true.)
      call halo_exchange(current_state, current_state%zth%data, 2, .true.)
    end if
    do n=1, current_state%number_q_fields
      if (current_state%q(n)%active) then
        call halo_exchange(current_state, current_state%q(n)%data, 2, .true.)
        call halo_exchange(current_state, current_state%zq(n)%data, 2, .true.)
      end if
    end do
    do n=1, current_state%n_tracers
      call halo_exchange(current_state, current_state%tracer(n)%data, 2, .true.)
      call halo_exchange(current_state, current_state%ztracer(n)%data, 2, .true.)
    end do
  end subroutine gpu_haloswapper_timestep
end module gpu_halo_mod
