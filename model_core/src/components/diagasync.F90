!> Asynchronous host diagnostics for the GPU port (option diag_async=.true.).
!!
!! On a diagnostic sample step the diagnostics components (gpu_dispatch_mod's sample_only_components) are not run
!! in place. Instead, at the first of them, a host copy of what the diagnostics read is made (make_copy: the fields
!! u, v, w, th, q, tracers and the vis/diff coefficients, plus scalars and mean profiles; the grids once, at the
!! first sample; no intrinsic assignment of the state), and after the group the components' callbacks run on
!! that copy in a second (POSIX) thread, over the columns as usual, while the main thread carries on with the
!! timestep loop on the GPU. The previous sample's thread is joined at the next sample step (and at the end of the
!! run); a hook (set by diag_writer) then collects the published values from the copy, on every rank in the same
!! order, so MPI reductions stay collective.
!! Fields are read from the copy at the point of the first diagnostics component in the step, as in place (the
!! components in between, e.g. psrce, do not change u, v, w, th, q or the coefficients).
!! Compiled without OpenACC (line below, read by misc/gen_makefile_nv.py): nothing here runs on the GPU. That does
!! not make its allocations plain host memory: under -gpu=mem:managed every allocate is CUDA managed memory, the
!! copy's arrays included.
!! GPU builds (-DMONC_CUDA_MEMCPY, link with -cuda) stage each field on the host: the main thread copies it from GPU
!! memory into a page-locked staging buffer (cudaMallocHost, one per copied field, kept for the run; cudaMemcpyAsync,
!! then wait), and the diagnostics thread copies the buffers into the copy arrays with a host memcpy
!! (fetch_staged_fields). The copy arrays are managed memory (as every allocate here), first touched on the host and
!! kept resident there (keep_on_host), and only the CPU ever writes or reads them, so they take no GPU memory. Before,
!! each took one field of GPU memory although advised to stay on the host (+984 MiB for 8 copies at 512x512x120):
!! their zero fill (kept%data=0, a managed memset under -cuda) populated them in GPU memory (measured).
!! The earlier direct cudaMemcpy into them was also slow (~1.3 s per sample there). The staging buffers cost host
!! memory only (one field each, ~32 B per point in the mixed build).
!! Option diag_async_stage_on_gpu=.true. restores the earlier two-stage copy: device-to-device into staging buffers in
!! GPU memory (milliseconds on the main thread), then device-to-host in the diagnostics thread; the buffers
!! (cudaMalloc, kept for the run) cost one field of GPU memory per copied field. Other builds use an assignment.
!! The thread must not issue CUDA work per column either: built with -cuda, an assignment between managed arrays is
!! a cudaMemcpy (pgf90_man_copyover), so subgrid_profile_diagnostics keeps its per-column arrays local.
!! Each sample logs, per component, the thread's time and page faults (a major fault is a managed page that had to
!! come back from the GPU), and the main thread's wait and collect at the join.
!nvflags: -noacc
module diag_async_mod
  use, intrinsic :: iso_c_binding
  use state_mod, only : model_state_type, sampling_interval_type
  use communication_types_mod, only : neighbour_description_type
  use grids_mod, only : X_INDEX, Y_INDEX
  use prognostics_mod, only : prognostic_field_type
  use datadefn_mod, only : DEFAULT_PRECISION, FIELD_PRECISION
  use monc_component_mod, only : component_timestep
  use gpu_dispatch_mod, only : kernel_entry_type
  use logging_mod, only : LOG_ERROR, LOG_INFO, log_master_log
  use optionsdatabase_mod, only : options_has_key, options_get_logical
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
  logical, save :: copy_set_up=.false.   ! dstate's fixed parts copied (setup_copy, first sample)
  ! The components that may run on dstate: make_copy copies what these read, and nothing else
  character(len=*), parameter :: SUPPORTED(3)=[character(len=27) :: "profile_diagnostics", "scalar_diagnostics", &
       "subgrid_profile_diagnostics"]

  ! Per-sample profile of the diagnostics thread, filled by the thread and logged by the main thread at the join:
  ! wall time and the thread's major/minor page faults (getrusage RUSAGE_THREAD) for each queued component, and the
  ! CPU the thread started on. Under CUDA managed memory a host read of a page resident on the GPU is a major fault.
  integer, parameter :: RUSAGE_THREAD=1
  double precision, save :: entry_secs(MAX_ENTRIES)
  integer(c_long), save :: entry_majflt(MAX_ENTRIES), entry_minflt(MAX_ENTRIES)
  integer(c_int), save :: thread_cpu=-1
  integer, save :: sample_step=-1
  double precision, save :: fetch_secs=0.0d0

  ! GPU builds: one staging buffer per copied field (page-locked host memory from cudaMallocHost, or with
  ! diag_async_stage_on_gpu GPU memory from cudaMalloc; kept for the run), the host copy array it is fetched into,
  ! and the non-blocking stream the copies run on
  integer, parameter :: MAX_FIELDS=64   ! u v w th vis diff, q, tracer and ztracer
  type staged_field_type
    type(c_ptr) :: device=c_null_ptr, pinned=c_null_ptr, host=c_null_ptr
    integer(c_size_t) :: nbytes=0
  end type staged_field_type
  type(staged_field_type), save :: staged(MAX_FIELDS)
  integer, save :: nstaged=0
  type(c_ptr), save :: copy_stream=c_null_ptr
  integer(c_int), parameter :: CUDA_DEVICE_TO_HOST=2, CUDA_DEVICE_TO_DEVICE=3, CUDA_STREAM_NON_BLOCKING=1, &
       CUDA_DEFAULT=4
  logical, save :: stage_on_gpu=.false., options_read=.false.

  interface
    integer(c_int) function pthread_create(thread, attr, start, arg) bind(c, name="pthread_create")
      import :: c_long, c_ptr, c_funptr, c_int
      integer(c_long), intent(out) :: thread
      type(c_ptr), value :: attr
      type(c_funptr), value :: start
      type(c_ptr), value :: arg
    end function pthread_create
    integer(c_int) function cudaMalloc(ptr, count) bind(c, name="cudaMalloc")
      import :: c_ptr, c_size_t, c_int
      type(c_ptr), intent(out) :: ptr
      integer(c_size_t), value :: count
    end function cudaMalloc
    integer(c_int) function cudaMallocHost(ptr, count) bind(c, name="cudaMallocHost")
      import :: c_ptr, c_size_t, c_int
      type(c_ptr), intent(out) :: ptr
      integer(c_size_t), value :: count
    end function cudaMallocHost
    type(c_ptr) function memset(dst, c, count) bind(c, name="memset")
      import :: c_ptr, c_int, c_size_t
      type(c_ptr), value :: dst
      integer(c_int), value :: c
      integer(c_size_t), value :: count
    end function memset
    type(c_ptr) function memcpy(dst, src, count) bind(c, name="memcpy")
      import :: c_ptr, c_size_t
      type(c_ptr), value :: dst, src
      integer(c_size_t), value :: count
    end function memcpy
    integer(c_int) function cudaMemcpyAsync(dst, src, count, kind, stream) bind(c, name="cudaMemcpyAsync")
      import :: c_ptr, c_size_t, c_int
      type(c_ptr), value :: dst, src, stream
      integer(c_size_t), value :: count
      integer(c_int), value :: kind
    end function cudaMemcpyAsync
    integer(c_int) function cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, stream) &
         bind(c, name="cudaMemcpy2DAsync")
      import :: c_ptr, c_size_t, c_int
      type(c_ptr), value :: dst, src, stream
      integer(c_size_t), value :: dpitch, spitch, width, height
      integer(c_int), value :: kind
    end function cudaMemcpy2DAsync
    integer(c_int) function cudaStreamCreateWithFlags(stream, flags) bind(c, name="cudaStreamCreateWithFlags")
      import :: c_ptr, c_int
      type(c_ptr), intent(out) :: stream
      integer(c_int), value :: flags
    end function cudaStreamCreateWithFlags
    integer(c_int) function cudaStreamSynchronize(stream) bind(c, name="cudaStreamSynchronize")
      import :: c_ptr, c_int
      type(c_ptr), value :: stream
    end function cudaStreamSynchronize
    integer(c_int) function cudaDeviceSynchronize() bind(c, name="cudaDeviceSynchronize")
      import :: c_int
    end function cudaDeviceSynchronize
    integer(c_int) function cudaMemAdvise(ptr, count, advice, device) bind(c, name="cudaMemAdvise")
      import :: c_ptr, c_size_t, c_int
      type(c_ptr), value :: ptr
      integer(c_size_t), value :: count
      integer(c_int), value :: advice, device
    end function cudaMemAdvise
    integer(c_int) function cudaGetDevice(device) bind(c, name="cudaGetDevice")
      import :: c_int
      integer(c_int), intent(out) :: device
    end function cudaGetDevice
    integer(c_int) function pthread_join(thread, retval) bind(c, name="pthread_join")
      import :: c_long, c_ptr, c_int
      integer(c_long), value :: thread
      type(c_ptr), value :: retval
    end function pthread_join
    integer(c_int) function getrusage(who, usage) bind(c, name="getrusage")
      import :: c_int, c_long
      integer(c_int), value :: who
      integer(c_long), intent(out) :: usage(18)   ! struct rusage: 2 timevals, then 14 longs (minflt 9, majflt 10)
    end function getrusage
    integer(c_int) function sched_getcpu() bind(c, name="sched_getcpu")
      import :: c_int
    end function sched_getcpu
  end interface

  public diag_async_add, diag_async_launch, diag_async_finish, diag_async_set_hook, diag_async_stats, diag_async_runs
contains

  !> Whether a component runs in the diagnostics thread (on the copy) under diag_async
  logical function diag_async_runs(component)
    character(len=*), intent(in) :: component
    diag_async_runs=any(SUPPORTED == trim(component))
  end function diag_async_runs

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

    if (.not. options_read) then
      options_read=.true.
      if (options_has_key(current_state%options_database, "diag_async_stage_on_gpu")) &
           stage_on_gpu=options_get_logical(current_state%options_database, "diag_async_stage_on_gpu")
    end if
    if (copied_step /= current_state%timestep) then
      call diag_async_finish()
      t0=mpi_wtime()
      call make_copy(current_state)
      copy_secs=copy_secs+(mpi_wtime()-t0); ncopies=ncopies+1
      copied_step=current_state%timestep
      sample_step=current_state%timestep
      nentries=0
    end if
    if (.not. any(SUPPORTED == trim(entry%name))) call log_master_log(LOG_ERROR, "diag_async: "//trim(entry%name)// &
         " reads parts of the state that make_copy does not copy; run it with diag_async=.false. or add them there")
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
    integer(c_long) :: ru0(18), ru1(18)
    double precision :: t0, waited, collect_secs
    double precision, external :: mpi_wtime
    waited=0.0d0
    if (running) then
      t0=mpi_wtime()
      rc=pthread_join(thread_id, c_null_ptr)
      waited=mpi_wtime()-t0
      wait_secs=wait_secs+waited
      running=.false.
    end if
    if (pending) then
      pending=.false.
      t0=mpi_wtime()
      rc=getrusage(RUSAGE_THREAD, ru0)
      if (associated(collect_hook)) call collect_hook(dstate)
      rc=getrusage(RUSAGE_THREAD, ru1)
      collect_secs=mpi_wtime()-t0
      call log_sample_profile(waited, collect_secs, ru1(10)-ru0(10))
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
    integer(c_int) :: rc
    integer(c_long) :: ru0(18), ru1(18)
    double precision :: t0
    double precision, external :: mpi_wtime
    thread_cpu=sched_getcpu()
    t0=mpi_wtime()
    call fetch_staged_fields()
    fetch_secs=mpi_wtime()-t0
    do m=1, nentries
      t0=mpi_wtime()
      rc=getrusage(RUSAGE_THREAD, ru0)
      if (entry_columns(m)) then
        call run_columns(entries(m))
      else
        call entries(m)%ptr(dstate)
      end if
      rc=getrusage(RUSAGE_THREAD, ru1)
      entry_secs(m)=mpi_wtime()-t0
      entry_minflt(m)=ru1(9)-ru0(9)
      entry_majflt(m)=ru1(10)-ru0(10)
    end do
    thread_main=c_null_ptr
  end function thread_main

  !> One log line per sample: the main thread's wait at the join and its collect (time, major faults), the
  !! thread's CPU, then per component the thread's time and major/minor page faults
  subroutine log_sample_profile(waited, collect_secs, collect_majflt)
    double precision, intent(in) :: waited, collect_secs
    integer(c_long), intent(in) :: collect_majflt
    character(len=1024) :: line
    character(len=160) :: item
    integer :: m
    write(line, '(a,i0,a,f0.3,a,f0.3,a,i0,a,i0,a)') "diag_async sample ", sample_step, ": main thread waited ", waited, &
         " s, collect ", collect_secs, " s (", collect_majflt, " major faults); thread on cpu ", thread_cpu, ";"
    write(item, '(a,f0.3,a)') " fetch ", fetch_secs, " s;"
    line=trim(line)//trim(item)
    do m=1, nentries
      write(item, '(1x,a,1x,f0.3,a,i0,a,i0,a)') trim(entries(m)%name), entry_secs(m), " s (", entry_majflt(m), &
           " major, ", entry_minflt(m), " minor faults);"
      line=trim(line)//trim(item)
    end do
    call log_master_log(LOG_INFO, trim(line))
  end subroutine log_sample_profile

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

  !> dstate = what the diagnostics read of cs (the model state, which is not changed).
  !!
  !! Not an intrinsic assignment (dstate=cs, as before). With nvfortran that deep-copies every allocatable component
  !! each sample (grids, halo swap states, lookup tables: data that the diagnostics do not read or that never
  !! changes), it does not free the components dstate already holds, and in GPU builds it leaves the components of
  !! the elements of arrays of derived type (q(n)%data, tracer(n)%data) unallocated in the destination. The same
  !! compiler behaviour broke the twin harness (twin.F90, assign_state). Instead:
  !!  - once, at the first sample (setup_copy): the parts fixed after initialisation that the diagnostics read
  !!    (global and local grid, decomposition, options, cq), and the arrays of fields;
  !!  - every sample: the scalars and mean profiles they read (copy_scalars, copy_profile), and the fields u, v, w,
  !!    th, q, tracer, ztracer and the viscosity and diffusion coefficients, into dstate's own arrays (kept for the
  !!    run, resident on the host). GPU builds stage the fields in GPU memory here and the thread fetches them
  !!    (fetch_staged_fields): the model's fields stay on the GPU, where a host copy would migrate their pages to the
  !!    host and back (0.77 s per copy at 512x512x120).
  !! "The diagnostics" are everything that reads dstate: profile_diagnostics, scalar_diagnostics and
  !! subgrid_profile_diagnostics (with smagorinsky's strain-rate, Richardson-number and dissipation functions) in the
  !! thread, and the published-field callbacks that diag_writer's collect calls on dstate (these read
  !! local_grid%size, n_tracers and fixed vertical profiles). diag_async_add stops the run if another component is
  !! queued. Left unset, because nothing there reads them: the z, s and sav fields, p, dis, dis_th, sth_lw, sth_sw,
  !! zq, sq, disq, stracer, the halo swap states, immersed, sampling, the velocity lookup tables, the psrce buffers,
  !! sw/lw_down_surf, abswmax, the tracer boundary-condition arrays, l_forceq, the other mean profiles (olz*bar,
  !! olqbar, olzqbar) and the forcing profiles. A diagnostic that starts reading another part of the state must be
  !! added here.
  !! (This replaces an earlier move_alloc version of make_copy, which kept an intrinsic
  !! assignment of the state with the arrays of derived type moved aside; its staging into page-locked host
  !! buffers and its host memset first touch are kept, in copy_field.)
  subroutine make_copy(cs)
    type(model_state_type), target, intent(inout) :: cs
    integer :: n
    integer(c_int) :: rc
    double precision :: t0
    double precision, external :: mpi_wtime

#ifdef MONC_CUDA_MEMCPY
    rc=cudaDeviceSynchronize()   ! the fields are final (any asynchronous GPU work on them is done)
    if (.not. c_associated(copy_stream)) rc=cudaStreamCreateWithFlags(copy_stream, CUDA_STREAM_NON_BLOCKING)
#endif
    t0=mpi_wtime()
    if (.not. copy_set_up) call setup_copy(cs)
    call copy_scalars(cs, dstate)
    associate(sv => cs%global_grid%configuration%vertical, dv => dstate%global_grid%configuration%vertical)
      call copy_profile(sv%olthbar, dv%olthbar)
      call copy_profile(sv%olubar, dv%olubar)
      call copy_profile(sv%olvbar, dv%olvbar)
    end associate
    assign_secs=assign_secs+(mpi_wtime()-t0)

    nstaged=0
    call copy_field(cs%u, dstate%u); call copy_field(cs%v, dstate%v); call copy_field(cs%w, dstate%w)
    call copy_field(cs%th, dstate%th)
    call copy_field(cs%vis_coefficient, dstate%vis_coefficient)
    call copy_field(cs%diff_coefficient, dstate%diff_coefficient)
    do n=1, size(dstate%q)
      call copy_field(cs%q(n), dstate%q(n))
    end do
    ! tracers: only scalar_diagnostics reads them (surface fluxes, levels 1 and 2); no diagnostic reads tracer
    ! profiles. So only those two levels are copied: with the five trajectory tracers, whole fields would add
    ! 2 x 5 x (copy array + staging buffer) = 20 fields of host memory.
    do n=1, size(dstate%tracer)
      call copy_field(cs%tracer(n), dstate%tracer(n), 2); call copy_field(cs%ztracer(n), dstate%ztracer(n), 2)
    end do
#ifdef MONC_CUDA_MEMCPY
    rc=cudaStreamSynchronize(copy_stream)   ! copied (or staged) before the main thread's next kernels change the fields
    if (rc /= 0) call log_master_log(LOG_ERROR, "diag_async: copy of the fields failed")
#endif
  end subroutine make_copy

  !> First sample: the parts of dstate that are fixed after initialisation, and its arrays of fields (their data
  !! arrays are allocated by copy_field). The four assignments below are intrinsic (deep) copies, made once, into
  !! components that dstate does not hold yet, of types that contain no arrays of derived type, so neither
  !! nvfortran problem in make_copy's comment applies.
  subroutine setup_copy(cs)
    type(model_state_type), intent(in) :: cs
    integer :: nq, nt, k

    dstate%global_grid=cs%global_grid        ! sizes, spacings, vertical grid and reference profiles
    dstate%local_grid=cs%local_grid          ! the column loop (run_columns) and array sizes
    dstate%parallel=cs%parallel              ! rank and communicator, for diag_writer's collect
    dstate%options_database=cs%options_database   ! a pointer to the same map: shared, read only
    if (allocated(cs%cq)) then               ! smagorinsky's moist Richardson number
      allocate(dstate%cq(lbound(cs%cq,1):ubound(cs%cq,1)))
      do k=lbound(cs%cq,1), ubound(cs%cq,1)
        dstate%cq(k)=cs%cq(k)
      end do
    end if
    nq=0; nt=0
    if (allocated(cs%q)) nq=size(cs%q)
    if (allocated(cs%tracer)) nt=size(cs%tracer)
    allocate(dstate%q(nq), dstate%tracer(nt), dstate%ztracer(nt))
    copy_set_up=.true.
  end subroutine setup_copy

  !> The scalars the diagnostics read that can change during a run (the column position and column flags are set
  !! per column by run_columns)
  subroutine copy_scalars(s, d)
    type(model_state_type), intent(in) :: s
    type(model_state_type), intent(inout) :: d

    d%time=s%time; d%dtm=s%dtm; d%timestep=s%timestep
    d%diagnostic_sample_timestep=s%diagnostic_sample_timestep
    d%ugal=s%ugal; d%vgal=s%vgal
    d%number_q_fields=s%number_q_fields; d%n_tracers=s%n_tracers
    d%water_vapour_mixing_ratio_index=s%water_vapour_mixing_ratio_index
    d%liquid_water_mixing_ratio_index=s%liquid_water_mixing_ratio_index
    d%rain_water_mixing_ratio_index=s%rain_water_mixing_ratio_index
    d%ice_water_mixing_ratio_index=s%ice_water_mixing_ratio_index
    d%snow_water_mixing_ratio_index=s%snow_water_mixing_ratio_index
    d%graupel_water_mixing_ratio_index=s%graupel_water_mixing_ratio_index
    d%liquid_water_nc_index=s%liquid_water_nc_index; d%rain_water_nc_index=s%rain_water_nc_index
    d%ice_water_nc_index=s%ice_water_nc_index; d%snow_water_nc_index=s%snow_water_nc_index
    d%graupel_water_nc_index=s%graupel_water_nc_index
    d%passive_q=s%passive_q; d%passive_th=s%passive_th
    d%use_anelastic_equations=s%use_anelastic_equations
    d%use_surface_boundary_conditions=s%use_surface_boundary_conditions
    d%scalar_stepping=s%scalar_stepping
  end subroutine copy_scalars

  !> dst = src element by element (in GPU builds a whole-array assignment is a cudaMemcpy, see the module comment)
  subroutine copy_profile(src, dst)
    real(kind=DEFAULT_PRECISION), dimension(:), allocatable, intent(in) :: src
    real(kind=DEFAULT_PRECISION), dimension(:), allocatable, intent(inout) :: dst
    integer :: k

    if (.not. allocated(src)) return
    if (.not. allocated(dst)) call log_master_log(LOG_ERROR, "diag_async: a mean profile was allocated after the first sample")
    if (size(dst) /= size(src)) call log_master_log(LOG_ERROR, "diag_async: mean profile size changed")
    do k=lbound(src,1), ubound(src,1)
      dst(k)=src(k)
    end do
  end subroutine copy_profile

  !> dst (dstate's field) = src (the model's field), or with nlev its lowest nlev levels only. dst's array is
  !! allocated at the first sample, kept for the run and resident on the host. GPU builds only stage the values here
  !! (into a page-locked host buffer, or with diag_async_stage_on_gpu device-to-device; asynchronous on
  !! copy_stream); the thread copies them into dst's array (fetch_staged_fields). The lowest levels of a column are
  !! contiguous, so with nlev a strided (2-D) copy gathers them, packed as dst holds them.
  subroutine copy_field(src, dst, nlev)
    type(prognostic_field_type), target, intent(in) :: src
    type(prognostic_field_type), target, intent(inout) :: dst
    integer, intent(in), optional :: nlev
    integer :: nk, k0, i, j, k
    integer(c_size_t) :: esize, ncols
    integer(c_int) :: rc
    type(c_ptr) :: pz   ! memset's result (unused)
    double precision :: t0
    double precision, external :: mpi_wtime

    dst%active=src%active; dst%halo_allocated=src%halo_allocated; dst%grid=src%grid
    if (.not. allocated(src%data)) return
    k0=lbound(src%data,1)
    nk=size(src%data,1)
    if (present(nlev)) nk=min(nlev, nk)
    if (allocated(dst%data)) then
      if (size(dst%data,1) /= nk .or. size(dst%data,2) /= size(src%data,2) .or. size(dst%data,3) /= size(src%data,3)) &
           call log_master_log(LOG_ERROR, "diag_async: field shape changed")
    else
      allocate(dst%data(k0:k0+nk-1, lbound(src%data,2):ubound(src%data,2), lbound(src%data,3):ubound(src%data,3)))
#ifdef MONC_CUDA_MEMCPY
      ! first touch on the host with a libc memset: built with -cuda, the assignment dst%data=0 is a managed memset
      ! (pgf90_man_memset4v) that populates the pages in GPU memory, one field of GPU memory per copy array (measured,
      ! +1024 MiB at 512x512x120 with the arrays otherwise touched only by the CPU)
      pz=memset(c_loc(dst%data), 0_c_int, int(size(dst%data), c_size_t)*int(storage_size(dst%data)/8, c_size_t))
      call keep_on_host(c_loc(dst%data), int(size(dst%data), c_size_t)*int(storage_size(dst%data)/8, c_size_t))
#else
      dst%data=0.0_DEFAULT_PRECISION    ! first touch on the host
#endif
    end if
    t0=mpi_wtime()
#ifdef MONC_CUDA_MEMCPY
    if (nstaged == MAX_FIELDS) call log_master_log(LOG_ERROR, "diag_async: too many fields")
    nstaged=nstaged+1
    esize=int(storage_size(src%data)/8, c_size_t)
    ncols=int(size(src%data,2), c_size_t)*int(size(src%data,3), c_size_t)
    associate(f => staged(nstaged))
      f%nbytes=int(nk, c_size_t)*ncols*esize
      f%host=c_loc(dst%data)
      if (.not. stage_on_gpu) then
        ! into a page-locked staging buffer on the main thread (make_copy waits for it); the thread copies it on
        if (.not. c_associated(f%pinned)) then
          rc=cudaMallocHost(f%pinned, f%nbytes)
          if (rc /= 0) call log_master_log(LOG_ERROR, "diag_async: cudaMallocHost of a staging buffer failed")
        end if
        rc=stage(f%pinned, CUDA_DEFAULT)
        if (rc /= 0) call log_master_log(LOG_ERROR, "diag_async: device-to-host copy failed")
      else if (.not. c_associated(f%device)) then
        rc=cudaMalloc(f%device, f%nbytes)
        if (rc /= 0) call log_master_log(LOG_ERROR, "diag_async: cudaMalloc of a staging buffer failed")
      end if
      if (stage_on_gpu) rc=stage(f%device, CUDA_DEVICE_TO_DEVICE)
    end associate
#else
    do i=lbound(src%data,3), ubound(src%data,3)
      do j=lbound(src%data,2), ubound(src%data,2)
        do k=k0, k0+nk-1
          dst%data(k,j,i)=src%data(k,j,i)
        end do
      end do
    end do
#endif
    memcpy_secs=memcpy_secs+(mpi_wtime()-t0)
#ifdef MONC_CUDA_MEMCPY
  contains
    !> The copy of the field (all levels: one block; nlev: the lowest nk of each column) into a staging buffer
    integer(c_int) function stage(buffer, direction)
      type(c_ptr), intent(in) :: buffer
      integer(c_int), intent(in) :: direction
      if (nk == size(src%data,1)) then
        stage=cudaMemcpyAsync(buffer, c_loc(src%data), int(nk, c_size_t)*ncols*esize, direction, copy_stream)
      else
        stage=cudaMemcpy2DAsync(buffer, int(nk, c_size_t)*esize, c_loc(src%data), &
             int(size(src%data,1), c_size_t)*esize, int(nk, c_size_t)*esize, ncols, direction, copy_stream)
      end if
    end function stage
#endif
  end subroutine copy_field

  !> Diagnostics thread, GPU builds: copies the staged fields into the host copy arrays (a host memcpy from the
  !! page-locked buffers, so the copy arrays are never written by the GPU; with diag_async_stage_on_gpu a
  !! device-to-host copy from the GPU buffers)
  subroutine fetch_staged_fields()
    integer :: n
    integer(c_int) :: rc
    type(c_ptr) :: dst
#ifdef MONC_CUDA_MEMCPY
    if (.not. stage_on_gpu) then
      do n=1, nstaged
        dst=memcpy(staged(n)%host, staged(n)%pinned, staged(n)%nbytes)
      end do
      return
    end if
    do n=1, nstaged
      rc=cudaMemcpyAsync(staged(n)%host, staged(n)%device, staged(n)%nbytes, CUDA_DEVICE_TO_HOST, copy_stream)
    end do
    rc=cudaStreamSynchronize(copy_stream)
    if (rc /= 0) call log_master_log(LOG_ERROR, "diag_async: device-to-host copy failed")
#endif
  end subroutine fetch_staged_fields

#ifdef MONC_CUDA_MEMCPY
  !> Advises the CUDA driver to keep a copy array (managed memory) resident on the host and mapped for this GPU,
  !! so that the device-to-host copy writes it in place and the diagnostics thread reads it without page faults.
  !! Without this the copy's writes migrate the pages to the GPU, and the thread's first reads fault them back a
  !! few hundred kB at a time: thousands of major faults per sample at 512x512x120, which cost up to ~2.7 ms each
  !! (measured on an A100 node). (cudaHostRegister, used before, fails on managed memory.)
  subroutine keep_on_host(ptr, nbytes)
    type(c_ptr), intent(in) :: ptr
    integer(c_size_t), intent(in) :: nbytes
    integer(c_int), parameter :: SET_PREFERRED_LOCATION=3, SET_ACCESSED_BY=5, CPU_DEVICE_ID=-1   ! CUDA runtime values
    integer(c_int) :: device, rc1, rc2, rc3
    rc1=cudaGetDevice(device)
    rc2=cudaMemAdvise(ptr, nbytes, SET_PREFERRED_LOCATION, CPU_DEVICE_ID)
    rc3=cudaMemAdvise(ptr, nbytes, SET_ACCESSED_BY, device)
    if (rc1 /= 0 .or. rc2 /= 0 .or. rc3 /= 0) call log_master_log(LOG_ERROR, &
         "diag_async: cudaGetDevice/cudaMemAdvise failed on a copy array")
  end subroutine keep_on_host
#endif
end module diag_async_mod
