!> Performs the actual time stepping over groups of components. Each group can be the whole (which is one call per
!! component per timestep) or column, which calls components for each column of the timestep. Groups are executed
!! sequentially in the order that they have been configured (which is already set up in the registry)
module timestepper_mod
  use state_mod, only : model_state_type
  use grids_mod, only : X_INDEX, Y_INDEX
  use registry_mod, only : GROUP_TYPE_WHOLE, GROUP_TYPE_COLUMN, group_descriptor_type, get_ordered_groups, &
       execute_timestep_callbacks, GROUP_TYPE_INTERCHANGE, get_group_timestep_callbacks
  use gpu_dispatch_mod, only : kernel_entry_type, init_dispatch, dispatch_active, dispatch_mode, get_whole_kernel, &
       is_sample_only, DISPATCH_CPU, DISPATCH_GPU, DISPATCH_TWIN
  use diag_async_mod, only : diag_async_add, diag_async_launch, diag_async_runs
  use twin_mod, only : init_twin, twin_begin, twin_after_cpu, twin_after_gpu
  use optionsdatabase_mod, only : options_get_integer, options_has_key, options_get_logical
  use datadefn_mod, only : STRING_LENGTH
  use mpi, only : MPI_COMM_WORLD, mpi_wtime
  use registry_mod, only : is_component_enabled

  implicit none

#ifndef TEST_MODE
  private
#endif

  type(group_descriptor_type), dimension(:), allocatable :: group_descriptors !< Prefetched ordered group descriptors

  !> Timestep callbacks of one group, cached at initialisation for per-component dispatch
  type group_callbacks_type
    type(kernel_entry_type), dimension(:), allocatable :: entries
  end type group_callbacks_type
  type(group_callbacks_type), dimension(:), allocatable :: group_callbacks

  integer :: radiation_interval
  ! component_timing=.true.: wall time per component (dispatched groups), printed at the end by rank 0
  logical :: timing_on=.false., diag_async=.false.
  integer, parameter :: MAX_TIMED=128
  integer :: ntimed=0
  character(len=STRING_LENGTH) :: timed_names(MAX_TIMED)
  double precision :: timed_secs(MAX_TIMED)=0.0d0
  logical :: socrates_enabled
  ! Memory probe: steps listed in the environment variable MONC_MEMPROBE_STEPS (comma separated) call
  ! memshim_probe(step) at the end of the step, if a library that defines it is preloaded. Off otherwise.
  integer, parameter :: MAX_PROBES=32
  integer :: nprobes=0, probe_steps(MAX_PROBES)

  public init_timestepper, timestep, finalise_timestepper
contains

  !> Initialises the timestepper by prefetching the groups in the order that they will be executed, this is for optimised
  !! execution in the timestep calls
  !! @param current_state The current model state
  subroutine init_timestepper(current_state)
    type(model_state_type), intent(inout) :: current_state

    integer :: i

    call get_ordered_groups(group_descriptors)
    call init_dispatch(current_state%options_database)
    call init_twin(current_state%options_database)
    allocate(group_callbacks(size(group_descriptors)))
    do i=1, size(group_descriptors)
      call get_group_timestep_callbacks(group_descriptors(i)%id, group_callbacks(i)%entries)
    end do
    radiation_interval=options_get_integer(current_state%options_database, "rad_interval")
    socrates_enabled=is_component_enabled(current_state%options_database, "socrates_couple")
    if (options_has_key(current_state%options_database, "diag_async")) &
         diag_async=options_get_logical(current_state%options_database, "diag_async")
    if (options_has_key(current_state%options_database, "component_timing")) &
         timing_on=options_get_logical(current_state%options_database, "component_timing")
    call init_mem_probe()
  end subroutine init_timestepper  

  !> Performs a timestep, which is comprised of executing each group of components in the order that they have been configured
  !! in. The components in a group can be called, depending on the type, just once per timestep (WHOLE) or per column (COLUMN).
  !! @param current_state The current model state
  subroutine timestep(current_state)
    type(model_state_type), intent(inout) :: current_state

    integer :: i

    call handle_sampling(current_state)

    do i=1,size(group_descriptors)      
      if (group_descriptors(i)%type == GROUP_TYPE_WHOLE .and. (dispatch_active() .or. timing_on)) then
        call timestep_dispatched(current_state, group_descriptors(i), group_callbacks(i)%entries)
      else if (group_descriptors(i)%type == GROUP_TYPE_INTERCHANGE) then
        call timestep_dispatched(current_state, group_descriptors(i), group_callbacks(i)%entries)
      else if (group_descriptors(i)%type == GROUP_TYPE_WHOLE) then
        call timestep_whole(current_state, group_descriptors(i))
      else if (group_descriptors(i)%type == GROUP_TYPE_COLUMN) then
        call timestep_column(current_state, group_descriptors(i))
      end if
    end do    
    if (nprobes > 0) then
      if (any(probe_steps(1:nprobes) == current_state%timestep)) call mem_probe(current_state%timestep)
    end if
  end subroutine timestep

  !> Reads MONC_MEMPROBE_STEPS (comma-separated step numbers) for mem_probe
  subroutine init_mem_probe()
    character(len=512) :: env
    integer :: n, i, j, ios
    call get_environment_variable("MONC_MEMPROBE_STEPS", env, n)
    if (n == 0) return
    i=1
    do while (i <= len_trim(env) .and. nprobes < MAX_PROBES)
      j=index(env(i:), ",")
      if (j == 0) then
        j=len_trim(env)+1
      else
        j=i+j-1
      end if
      nprobes=nprobes+1
      read(env(i:j-1), *, iostat=ios) probe_steps(nprobes)
      if (ios /= 0) nprobes=nprobes-1
      i=j+1
    end do
  end subroutine init_mem_probe

  !> Calls memshim_probe(step) from a preloaded library, if there is one (see init_mem_probe)
  subroutine mem_probe(step)
    use, intrinsic :: iso_c_binding, only : c_ptr, c_funptr, c_null_ptr, c_null_char, c_associated, c_int, &
         c_f_procpointer
    integer, intent(in) :: step
    interface
      type(c_funptr) function dlsym(handle, name) bind(c, name="dlsym")
        import :: c_ptr, c_funptr
        type(c_ptr), value :: handle
        character(len=1), dimension(*) :: name
      end function dlsym
      subroutine probe_iface(s) bind(c)
        import :: c_int
        integer(c_int), value :: s
      end subroutine probe_iface
    end interface
    type(c_funptr) :: fp
    procedure(probe_iface), pointer :: probe
    fp=dlsym(c_null_ptr, "memshim_probe"//c_null_char)   ! RTLD_DEFAULT
    if (.not. c_associated(fp)) return
    call c_f_procpointer(fp, probe)
    call probe(int(step, c_int))
  end subroutine mem_probe

  !> Finalises the timestepper by cleaning up allocated memory
  subroutine finalise_timestepper()
    integer :: i, rank, ierr
    double precision :: total

    if (timing_on) then
      call mpi_comm_rank(MPI_COMM_WORLD, rank, ierr)
      if (rank == 0) then
        total=sum(timed_secs(1:ntimed))
        do i=1, ntimed
          print "(a,a24,f12.3,a,f6.1,a)", "CTIME ", trim(timed_names(i)), timed_secs(i), " s ", &
               100.0d0*timed_secs(i)/max(total, 1.0d-30), " %"
        end do
        print "(a,a24,f12.3,a)", "CTIME ", "total", total, " s"
      end if
    end if
    deallocate(group_descriptors)
  end subroutine finalise_timestepper  

  !> Performs timestepping for a group of components on a per column basis. Each component in the group is executed 
  !! for every column.
  !! @param current_state The current model state
  !! @param group_descriptor Description of the group of components to execute
  subroutine timestep_column(current_state, group_descriptor)
    type(model_state_type), intent(inout) :: current_state
    type(group_descriptor_type), intent(in) :: group_descriptor

    current_state%column_global_x=current_state%local_grid%start(X_INDEX) - current_state%local_grid%halo_size(X_INDEX)
    current_state%column_local_x=1
    do while (current_state%column_global_x .le. &
         current_state%local_grid%end(X_INDEX)+current_state%local_grid%halo_size(X_INDEX))
      current_state%column_global_y = current_state%local_grid%start(Y_INDEX) - current_state%local_grid%halo_size(Y_INDEX)
      current_state%column_local_y=1
      do while (current_state%column_global_y .le. &
           current_state%local_grid%end(Y_INDEX)+current_state%local_grid%halo_size(Y_INDEX))
        call update_state_sitation_flags(current_state)
        call execute_timestep_callbacks(current_state, group_descriptor%id)
        current_state%column_global_y = current_state%column_global_y + 1
        current_state%column_local_y = current_state%column_local_y + 1
      end do
      current_state%column_global_x = current_state%column_global_x + 1
      current_state%column_local_x = current_state%column_local_x + 1
    end do    
  end subroutine timestep_column

  !> Runs the members of a group one at a time. An "interchange" group calls each member for every column (the
  !! same column order as timestep_column) before the next member runs; an "entire" group calls each once. Each
  !! member runs as its CPU callback, its registered whole-field kernel, or both as a twin (gpu_dispatch_mod).
  !! @param current_state The current model state
  !! @param group_descriptor Description of the group
  !! @param entries The group's timestep callbacks in order
  subroutine timestep_dispatched(current_state, group_descriptor, entries)
    type(model_state_type), intent(inout) :: current_state
    type(group_descriptor_type), intent(in) :: group_descriptor
    type(kernel_entry_type), dimension(:), intent(in) :: entries

    integer :: m
    type(kernel_entry_type) :: kernel
    double precision :: t0

    do m=1, size(entries)
      if (current_state%only_compute_on_sample_timestep .and. is_sample_only(entries(m)%name)) then
        if (.not. current_state%diagnostic_sample_timestep) cycle
        ! (no update host: under managed memory it migrates the pages to the host). Components make_copy
        ! does not cover (casim_profile_dgs, which reads CASIM's own diagnostic arrays) run in place, on the main
        ! thread; diag_writer already collects their fields there (diag_async_runs)
        if (diag_async .and. diag_async_runs(entries(m)%name)) then
          call diag_async_add(current_state, entries(m), group_descriptor%type == GROUP_TYPE_INTERCHANGE)
          cycle
        end if
        call sample_update_host(current_state)
      end if
      if (timing_on) t0=mpi_wtime()
      select case (dispatch_mode(entries(m)%name, current_state%timestep))
      case (DISPATCH_GPU)
        if (get_whole_kernel(entries(m)%name, kernel)) call kernel%ptr(current_state)
      case (DISPATCH_TWIN)
        if (get_whole_kernel(entries(m)%name, kernel)) then
          call twin_begin(current_state)
          call run_cpu_member(current_state, group_descriptor, entries(m))
          call twin_after_cpu(current_state)
          call kernel%ptr(current_state)
          call twin_after_gpu(current_state, entries(m)%name)
        end if
      case default
        call run_cpu_member(current_state, group_descriptor, entries(m))
      end select
      if (timing_on) call add_time(entries(m)%name, mpi_wtime()-t0)
    end do
    if (diag_async) call diag_async_launch()
  end subroutine timestep_dispatched

  !> Before the first host diagnostics component of a sample step: copy the fields the diagnostics read to the
  !! host (needed with explicit device data; with managed memory or on the CPU the fields are not present in the
  !! OpenACC sense and if_present makes this a no-op).
  subroutine sample_update_host(current_state)
    type(model_state_type), intent(inout) :: current_state
    integer, save :: last_step=-1
    integer :: n

    if (current_state%timestep == last_step) return
    last_step=current_state%timestep
    !$acc wait
    if (allocated(current_state%u%data)) then
      !$acc update host(current_state%u%data) if_present
    end if
    if (allocated(current_state%v%data)) then
      !$acc update host(current_state%v%data) if_present
    end if
    if (allocated(current_state%w%data)) then
      !$acc update host(current_state%w%data) if_present
    end if
    if (allocated(current_state%th%data)) then
      !$acc update host(current_state%th%data) if_present
    end if
    if (allocated(current_state%p%data)) then
      !$acc update host(current_state%p%data) if_present
    end if
    do n=1, current_state%number_q_fields
      if (allocated(current_state%q(n)%data)) then
        !$acc update host(current_state%q(n)%data) if_present
      end if
    end do
    if (allocated(current_state%vis_coefficient%data)) then
      !$acc update host(current_state%vis_coefficient%data) if_present
    end if
    if (allocated(current_state%diff_coefficient%data)) then
      !$acc update host(current_state%diff_coefficient%data) if_present
    end if
  end subroutine sample_update_host

  subroutine add_time(name, secs)
    character(len=*), intent(in) :: name
    double precision, intent(in) :: secs
    integer :: i

    do i=1, ntimed
      if (trim(timed_names(i)) == trim(name)) then
        timed_secs(i)=timed_secs(i)+secs
        return
      end if
    end do
    if (ntimed == MAX_TIMED) return
    ntimed=ntimed+1
    timed_names(ntimed)=name
    timed_secs(ntimed)=secs
  end subroutine add_time

  !> Runs one member's CPU callback: once (entire group) or for every column (interchange group)
  subroutine run_cpu_member(current_state, group_descriptor, entry)
    type(model_state_type), intent(inout) :: current_state
    type(group_descriptor_type), intent(in) :: group_descriptor
    type(kernel_entry_type), intent(in) :: entry

    if (group_descriptor%type /= GROUP_TYPE_INTERCHANGE) then
      call entry%ptr(current_state)
      return
    end if
    current_state%column_global_x=current_state%local_grid%start(X_INDEX) - current_state%local_grid%halo_size(X_INDEX)
    current_state%column_local_x=1
    do while (current_state%column_global_x .le. &
         current_state%local_grid%end(X_INDEX)+current_state%local_grid%halo_size(X_INDEX))
      current_state%column_global_y = current_state%local_grid%start(Y_INDEX) - current_state%local_grid%halo_size(Y_INDEX)
      current_state%column_local_y=1
      do while (current_state%column_global_y .le. &
           current_state%local_grid%end(Y_INDEX)+current_state%local_grid%halo_size(Y_INDEX))
        call update_state_sitation_flags(current_state)
        call entry%ptr(current_state)
        current_state%column_global_y = current_state%column_global_y + 1
        current_state%column_local_y = current_state%column_local_y + 1
      end do
      current_state%column_global_x = current_state%column_global_x + 1
      current_state%column_local_x = current_state%column_local_x + 1
    end do
  end subroutine run_cpu_member

  !> Executes a timestep for components in a group which are designed to be executed once per timestep
  !! @param current_state The current model state
  !! @param group_descriptor Description of the group of components to execute
  subroutine timestep_whole(current_state, group_descriptor)
    type(model_state_type), intent(inout) :: current_state
    type(group_descriptor_type), intent(in) :: group_descriptor

    ! For print_debug_data, the column_global fields must match the requested coordinate.
    ! This is already handled for the timestep_column, but needs to be specially set for timestep_whole.
    !  This should not affect update_state_sitation_flags, as that is only used for timestep_column.
    if (current_state%print_debug_data) then
      current_state%column_global_x = current_state%pdd_x
      current_state%column_global_y = current_state%pdd_y
    end if
    call execute_timestep_callbacks(current_state, group_descriptor%id)
  end subroutine timestep_whole

  !> Updates the states situation flags for easy retrieval in the components that are
  !! run per timestep
  !! @param state The current model state
  subroutine update_state_sitation_flags(current_state)
    type(model_state_type), intent(inout) :: current_state

    current_state%first_timestep_column = (current_state%column_local_x == 1 .and. current_state%column_local_y == 1)
    current_state%last_timestep_column = (current_state%column_global_x == &
         current_state%local_grid%end(X_INDEX) + current_state%local_grid%halo_size(X_INDEX) .and. &
         current_state%column_global_y == current_state%local_grid%end(Y_INDEX) + current_state%local_grid%halo_size(Y_INDEX))   

    current_state%first_nonhalo_timestep_column = (current_state%column_local_x == current_state%local_grid%halo_size(X_INDEX)+1 &
       .and. current_state%column_local_y == current_state%local_grid%halo_size(Y_INDEX)+1)

    current_state%halo_column = current_state%column_local_y .lt. current_state%local_grid%local_domain_start_index(Y_INDEX) .or.&
         current_state%column_local_x .lt. current_state%local_grid%local_domain_start_index(X_INDEX) .or.&
         current_state%column_local_y .gt. current_state%local_grid%local_domain_end_index(Y_INDEX) .or.&
         current_state%column_local_x .gt. current_state%local_grid%local_domain_end_index(X_INDEX)
  end subroutine update_state_sitation_flags

  !> Updates the diagnostic sampling flag for the new timestep
  !! @param state The current model state
  subroutine handle_sampling(current_state)
    type(model_state_type), intent(inout) :: current_state

    integer :: i

    current_state%diagnostic_sample_timestep = .false.
    ! %sampling is allocated by the iobridge from the intervals the IO server reports; without the IO server it is
    ! unallocated and there is nothing to sample on, so it must not be touched (see also sampling_count)
    if (allocated(current_state%sampling)) current_state%sampling(:)%active = .false.
    current_state%radiation_timestep = .false.  ! for computation timing under time_basis

    if (.not. current_state%only_compute_on_sample_timestep) then
      ! always compute the diagnostic in this case
      current_state%diagnostic_sample_timestep = .true.
    end if

    ! The following three cases will only compute diangnostics at requested intervals.
    ! However, it does ALL diagnostics regardless of specific request.
    ! MONC isn't STATSH-smart...though radiation diagnostics come close
    if (current_state%time_basis) then
      ! enable calculations and sampling at specified step only 
      ! (at sampling time interval, which is also an output or write interval)
      do i=1, sampling_count(current_state)
        if (current_state%timestep .eq. current_state%sampling(i)%next_step) then
          if (current_state%sampling(i)%radiation) then
            ! Only possible when socrates_enabled and radiation_interval .gt. 0 (iobridge)
            ! Permits radiation without needing to do all diagnostics
            ! Never set %active for the %radiation case - does not denote a iob data_definition
            current_state%radiation_timestep = .true. 
          else
            current_state%diagnostic_sample_timestep = .true.
            current_state%sampling(i)%active = .true.
          end if
        end if
      end do
    else ! timestep basis or force_output_on_interval
      ! enable radiation calculation
      if (socrates_enabled .and. radiation_interval .gt. 0) then
        if (mod(current_state%timestep, radiation_interval) == 0) &
             current_state%radiation_timestep = .true.
      end if 
      ! enable diagnostic calculation and sampling on the sampling timestep interval.
      do i=1,sampling_count(current_state)
        if (mod(current_state%timestep, current_state%sampling(i)%interval) == 0) then
          current_state%diagnostic_sample_timestep = .true.
          current_state%sampling(i)%active = .true.
        end if
      end do
    end if
  end subroutine handle_sampling

  !> The number of sampling intervals, or zero when the IO server has not supplied any (see
  !! handle_sampling).
  !! @param current_state The current model state
  integer function sampling_count(current_state)
    type(model_state_type), intent(inout) :: current_state

    if (allocated(current_state%sampling)) then
      sampling_count=size(current_state%sampling)
    else
      sampling_count=0
    end if
  end function sampling_count

end module timestepper_mod
