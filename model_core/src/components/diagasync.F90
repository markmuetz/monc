!> Asynchronous host diagnostics for the GPU port (option diag_async=.true.).
!!
!! On a diagnostic sample step the diagnostics components (gpu_dispatch_mod's sample_only_components) are not run
!! in place. Instead, at the first of them, a host copy of the model state is made (only the fields the diagnostics
!! read are copied: u, v, w, th, q, vis/diff coefficients, plus the grids, profiles and scalars; the other large
!! fields are moved aside with move_alloc during the copy), and after the group the components' callbacks run on
!! that copy in a second (POSIX) thread, over the columns as usual, while the main thread carries on with the
!! timestep loop on the GPU. The previous sample's thread is joined at the next sample step (and at the end of the
!! run); a hook (set by diag_writer) then collects the published values from the copy, on every rank in the same
!! order, so MPI reductions stay collective.
!! Fields are read from the copy at the point of the first diagnostics component in the step, as in place (the
!! components in between, e.g. psrce, do not change u, v, w, th, q or the coefficients).
!! Compiled without OpenACC (line below, read by misc/gen_makefile_nv.py), so that its allocations (the copy's
!! fields) are plain host memory, not CUDA managed memory: cudaMemcpy into them is a fast DMA copy. Builds with
!! -DMONC_CUDA_MEMCPY (GPU builds; link with -cuda) use cudaMemcpy, others an assignment.
!nvflags: -noacc
module diag_async_mod
  use, intrinsic :: iso_c_binding
  use state_mod, only : model_state_type
  use grids_mod, only : X_INDEX, Y_INDEX
  use prognostics_mod, only : prognostic_field_type
  use datadefn_mod, only : DEFAULT_PRECISION, FIELD_PRECISION
  use monc_component_mod, only : component_timestep
  use gpu_dispatch_mod, only : kernel_entry_type
  use logging_mod, only : LOG_ERROR, log_master_log
  implicit none
  private

  abstract interface
    subroutine collect_hook_iface(state)
      import :: model_state_type
      type(model_state_type), target, intent(inout) :: state
    end subroutine collect_hook_iface
  end interface

  integer, parameter :: MAX_ENTRIES=32
  type(model_state_type), target, save :: dstate
  type(kernel_entry_type), save :: entries(MAX_ENTRIES)
  logical, save :: entry_columns(MAX_ENTRIES)
  integer, save :: nentries=0, copied_step=-1
  logical, save :: running=.false., pending=.false.
  integer(c_long), save :: thread_id
  procedure(collect_hook_iface), pointer, save :: collect_hook => null()
  double precision, save :: copy_secs=0.0d0, wait_secs=0.0d0, assign_secs=0.0d0, memcpy_secs=0.0d0
  integer, save :: ncopies=0

  interface
    integer(c_int) function pthread_create(thread, attr, start, arg) bind(c, name="pthread_create")
      import :: c_long, c_ptr, c_funptr, c_int
      integer(c_long), intent(out) :: thread
      type(c_ptr), value :: attr
      type(c_funptr), value :: start
      type(c_ptr), value :: arg
    end function pthread_create
    integer(c_int) function cudaMemcpy(dst, src, count, kind) bind(c, name="cudaMemcpy")
      import :: c_ptr, c_size_t, c_int
      type(c_ptr), value :: dst, src
      integer(c_size_t), value :: count
      integer(c_int), value :: kind
    end function cudaMemcpy
    subroutine diag_async_d2h(src, n, dst) bind(c, name="diag_async_d2h")
      import :: c_size_t, c_ptr, FIELD_PRECISION
      integer(c_size_t), value :: n
      real(kind=FIELD_PRECISION), intent(in) :: src(n)
      type(c_ptr), value :: dst
    end subroutine diag_async_d2h
    integer(c_int) function cudaHostRegister(ptr, count, flags) bind(c, name="cudaHostRegister")
      import :: c_ptr, c_size_t, c_int
      type(c_ptr), value :: ptr
      integer(c_size_t), value :: count
      integer(c_int), value :: flags
    end function cudaHostRegister
    integer(c_int) function pthread_join(thread, retval) bind(c, name="pthread_join")
      import :: c_long, c_ptr, c_int
      integer(c_long), value :: thread
      type(c_ptr), value :: retval
    end function pthread_join
  end interface

  public diag_async_add, diag_async_launch, diag_async_finish, diag_async_set_hook, diag_async_stats
contains

  subroutine diag_async_set_hook(hook)
    procedure(collect_hook_iface) :: hook
    collect_hook => hook
  end subroutine diag_async_set_hook

  !> Queues a diagnostics component for this sample step; the first call of the step joins the previous thread,
  !! collects its results and makes the copy
  subroutine diag_async_add(current_state, entry, columns)
    type(model_state_type), target, intent(inout) :: current_state
    type(kernel_entry_type), intent(in) :: entry
    logical, intent(in) :: columns
    double precision :: t0
    double precision, external :: mpi_wtime

    if (copied_step /= current_state%timestep) then
      call diag_async_finish()
      t0=mpi_wtime()
      call make_copy(current_state)
      copy_secs=copy_secs+(mpi_wtime()-t0); ncopies=ncopies+1
      copied_step=current_state%timestep
      nentries=0
    end if
    if (nentries == MAX_ENTRIES) call log_master_log(LOG_ERROR, "diag_async: too many components")
    nentries=nentries+1
    entries(nentries)%name=entry%name
    entries(nentries)%ptr => entry%ptr
    entry_columns(nentries)=columns
  end subroutine diag_async_add

  !> Starts the thread for the queued components (end of a group)
  subroutine diag_async_launch()
    integer(c_int) :: rc
    if (nentries == 0 .or. running) return
    rc=pthread_create(thread_id, c_null_ptr, c_funloc(thread_main), c_null_ptr)
    if (rc /= 0) call log_master_log(LOG_ERROR, "diag_async: pthread_create failed")
    running=.true.; pending=.true.
  end subroutine diag_async_launch

  !> Joins a running thread and hands its results to the hook (called on every rank at the same points)
  subroutine diag_async_finish()
    integer(c_int) :: rc
    double precision :: t0
    double precision, external :: mpi_wtime
    if (running) then
      t0=mpi_wtime()
      rc=pthread_join(thread_id, c_null_ptr)
      wait_secs=wait_secs+(mpi_wtime()-t0)
      running=.false.
    end if
    if (pending) then
      pending=.false.
      if (associated(collect_hook)) call collect_hook(dstate)
    end if
    nentries=0
  end subroutine diag_async_finish

  subroutine diag_async_stats(ncopy, tcopy, twait, tassign, tmemcpy)
    integer, intent(out) :: ncopy
    double precision, intent(out) :: tcopy, twait, tassign, tmemcpy
    ncopy=ncopies; tcopy=copy_secs; twait=wait_secs; tassign=assign_secs; tmemcpy=memcpy_secs
  end subroutine diag_async_stats

  function thread_main(arg) bind(c)
    type(c_ptr), value :: arg
    type(c_ptr) :: thread_main
    integer :: m
    do m=1, nentries
      if (entry_columns(m)) then
        call run_columns(entries(m))
      else
        call entries(m)%ptr(dstate)
      end if
    end do
    thread_main=c_null_ptr
  end function thread_main

  !> Same column order and flags as the timestepper's column loop, on the copy
  subroutine run_columns(entry)
    type(kernel_entry_type), intent(in) :: entry
    associate(s => dstate)
      s%column_global_x=s%local_grid%start(X_INDEX) - s%local_grid%halo_size(X_INDEX)
      s%column_local_x=1
      do while (s%column_global_x .le. s%local_grid%end(X_INDEX)+s%local_grid%halo_size(X_INDEX))
        s%column_global_y = s%local_grid%start(Y_INDEX) - s%local_grid%halo_size(Y_INDEX)
        s%column_local_y=1
        do while (s%column_global_y .le. s%local_grid%end(Y_INDEX)+s%local_grid%halo_size(Y_INDEX))
          s%first_timestep_column = (s%column_local_x == 1 .and. s%column_local_y == 1)
          s%last_timestep_column = (s%column_global_x == s%local_grid%end(X_INDEX)+s%local_grid%halo_size(X_INDEX) .and. &
               s%column_global_y == s%local_grid%end(Y_INDEX)+s%local_grid%halo_size(Y_INDEX))
          s%first_nonhalo_timestep_column = (s%column_local_x == s%local_grid%halo_size(X_INDEX)+1 &
               .and. s%column_local_y == s%local_grid%halo_size(Y_INDEX)+1)
          s%halo_column = s%column_local_y .lt. s%local_grid%local_domain_start_index(Y_INDEX) .or.&
               s%column_local_x .lt. s%local_grid%local_domain_start_index(X_INDEX) .or.&
               s%column_local_y .gt. s%local_grid%local_domain_end_index(Y_INDEX) .or.&
               s%column_local_x .gt. s%local_grid%local_domain_end_index(X_INDEX)
          call entry%ptr(s)
          s%column_global_y = s%column_global_y + 1
          s%column_local_y = s%column_local_y + 1
        end do
        s%column_global_x = s%column_global_x + 1
        s%column_local_x = s%column_local_x + 1
      end do
    end associate
  end subroutine run_columns

  !> dstate = current_state for what the diagnostics read. The large fields they do not read are moved aside
  !! (move_alloc) during the intrinsic assignment; the ones they read (u v w th q vis diff) are moved aside too and
  !! copied into dstate's own host arrays (kept between samples) with cudaMemcpy on GPU builds: a DMA copy that
  !! leaves the device copy in place, instead of host page faults that migrate the managed pages to the host and
  !! back (0.77 s per copy at 512x512x120 with plain assignment).
  subroutine make_copy(cs)
    type(model_state_type), target, intent(inout) :: cs
    type(prognostic_field_type) :: tmp(16), need(6), keep(6)
    type(prognostic_field_type), dimension(:), allocatable :: tzq, tsq, tdisq, ttr, tztr, tstr, needq, keepq
    integer :: n, nq
    double precision :: t0
    double precision, external :: mpi_wtime

    call move_alloc(cs%zu%data, tmp(1)%data); call move_alloc(cs%zv%data, tmp(2)%data)
    call move_alloc(cs%zw%data, tmp(3)%data); call move_alloc(cs%zth%data, tmp(4)%data)
    call move_alloc(cs%su%data, tmp(5)%data); call move_alloc(cs%sv%data, tmp(6)%data)
    call move_alloc(cs%sw%data, tmp(7)%data); call move_alloc(cs%sth%data, tmp(8)%data)
    call move_alloc(cs%savu%data, tmp(9)%data); call move_alloc(cs%savv%data, tmp(10)%data)
    call move_alloc(cs%savw%data, tmp(11)%data); call move_alloc(cs%dis%data, tmp(12)%data)
    call move_alloc(cs%dis_th%data, tmp(13)%data); call move_alloc(cs%p%data, tmp(14)%data)
    call move_alloc(cs%sth_lw%data, tmp(15)%data); call move_alloc(cs%sth_sw%data, tmp(16)%data)
    call move_alloc(cs%zq, tzq); call move_alloc(cs%sq, tsq); call move_alloc(cs%disq, tdisq)
    call move_alloc(cs%tracer, ttr); call move_alloc(cs%ztracer, tztr); call move_alloc(cs%stracer, tstr)
    call move_alloc(cs%u%data, need(1)%data); call move_alloc(cs%v%data, need(2)%data)
    call move_alloc(cs%w%data, need(3)%data); call move_alloc(cs%th%data, need(4)%data)
    call move_alloc(cs%vis_coefficient%data, need(5)%data); call move_alloc(cs%diff_coefficient%data, need(6)%data)
    nq=0
    if (allocated(cs%q)) nq=size(cs%q)
    allocate(needq(nq), keepq(nq))
    do n=1, nq
      call move_alloc(cs%q(n)%data, needq(n)%data)
    end do
    ! dstate's arrays from the previous sample are kept for reuse
    call move_alloc(dstate%u%data, keep(1)%data); call move_alloc(dstate%v%data, keep(2)%data)
    call move_alloc(dstate%w%data, keep(3)%data); call move_alloc(dstate%th%data, keep(4)%data)
    call move_alloc(dstate%vis_coefficient%data, keep(5)%data); call move_alloc(dstate%diff_coefficient%data, keep(6)%data)
    if (allocated(dstate%q)) then
      do n=1, min(nq, size(dstate%q))
        call move_alloc(dstate%q(n)%data, keepq(n)%data)
      end do
    end if

    t0=mpi_wtime()
    dstate=cs
    assign_secs=assign_secs+(mpi_wtime()-t0)

    call move_alloc(tmp(1)%data, cs%zu%data); call move_alloc(tmp(2)%data, cs%zv%data)
    call move_alloc(tmp(3)%data, cs%zw%data); call move_alloc(tmp(4)%data, cs%zth%data)
    call move_alloc(tmp(5)%data, cs%su%data); call move_alloc(tmp(6)%data, cs%sv%data)
    call move_alloc(tmp(7)%data, cs%sw%data); call move_alloc(tmp(8)%data, cs%sth%data)
    call move_alloc(tmp(9)%data, cs%savu%data); call move_alloc(tmp(10)%data, cs%savv%data)
    call move_alloc(tmp(11)%data, cs%savw%data); call move_alloc(tmp(12)%data, cs%dis%data)
    call move_alloc(tmp(13)%data, cs%dis_th%data); call move_alloc(tmp(14)%data, cs%p%data)
    call move_alloc(tmp(15)%data, cs%sth_lw%data); call move_alloc(tmp(16)%data, cs%sth_sw%data)
    call move_alloc(tzq, cs%zq); call move_alloc(tsq, cs%sq); call move_alloc(tdisq, cs%disq)
    call move_alloc(ttr, cs%tracer); call move_alloc(tztr, cs%ztracer); call move_alloc(tstr, cs%stracer)

    call copy_field(need(1), keep(1), cs%u, dstate%u); call copy_field(need(2), keep(2), cs%v, dstate%v)
    call copy_field(need(3), keep(3), cs%w, dstate%w); call copy_field(need(4), keep(4), cs%th, dstate%th)
    call copy_field(need(5), keep(5), cs%vis_coefficient, dstate%vis_coefficient)
    call copy_field(need(6), keep(6), cs%diff_coefficient, dstate%diff_coefficient)
    do n=1, nq
      call copy_field(needq(n), keepq(n), cs%q(n), dstate%q(n))
    end do
  end subroutine make_copy

  !> Gives the moved-aside field back to the model (src -> mf) and fills the copy (kept host array -> df)
  subroutine copy_field(src, kept, mf, df)
    type(prognostic_field_type), intent(inout) :: src, kept, mf, df
    integer(c_int) :: rc
    double precision :: t0
    double precision, external :: mpi_wtime
    if (.not. allocated(src%data)) return
    if (allocated(kept%data)) then
      if (any(shape(kept%data) /= shape(src%data))) call log_master_log(LOG_ERROR, "diag_async: field shape changed")
    end if
    if (.not. allocated(kept%data)) then
      allocate(kept%data(lbound(src%data,1):ubound(src%data,1), lbound(src%data,2):ubound(src%data,2), &
           lbound(src%data,3):ubound(src%data,3)))
      kept%data=0.0_DEFAULT_PRECISION    ! first touch on the host
#ifdef MONC_CUDA_MEMCPY
      ! pin and map it (kept for the whole run) for the zero-copy kernel in diagasynccopy.F90
      rc=cudaHostRegister(c_loc(kept%data), int(size(kept%data), c_size_t)*int(storage_size(kept%data)/8, c_size_t), 2_c_int)  ! mapped
#endif
    end if
    t0=mpi_wtime()
#ifdef MONC_CUDA_MEMCPY
    call diag_async_d2h(src%data, int(size(src%data), c_size_t), c_loc(kept%data))
#else
    kept%data=src%data
#endif
    memcpy_secs=memcpy_secs+(mpi_wtime()-t0)
    call move_alloc(src%data, mf%data)
    call move_alloc(kept%data, df%data)
  end subroutine copy_field
end module diag_async_mod
