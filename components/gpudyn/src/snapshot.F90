!> Minimal direct NetCDF writer of the prognostic state, for runs without the IO server (GPU port).
!!
!! Put "snapshot" in the last (entire) group. One file per MONC rank and output time, interior points only:
!!   <snapshot_dir>/snap_<t:06d>_r<rank:04d>.nc   (t = model time at the end of the step, rounded to seconds)
!! Variables (NetCDF dims as seen from C/Python: x, y, z, i.e. Fortran (z, y, x)): u v w th p, q_<n>, tracer_<n>
!! (attribute tracer_name: traj_xr, ..., rad<m>), and with snapshot_full=.true. also zu zv zw zth zq_<n> ztracer_<n>
!! (for bit comparisons); 1D zn, z, thref, prefn; attributes time, timestep, dtm, ugal, vgal, x_start, y_start (global
!! index of the first interior point), dx, dy.
!!
!! Trajectory tracers (tracers_enabled, trajectories_enabled): without the IO server, this component's time-based
!! snapshots are the 3-D tracer output, so it also does the trajectory reset that MONC's iobridge does after sending
!! "3d_tracer_data" (iobridge.F90 pack_send_buffer): right after writing a time-based snapshot, if
!! mod(nint(time+dtm), traj_interval) == 0, reinitialise_trajectories (tracers.F90) and reinit_tracer=.true. Same rule
!! and same point in the step as there: the fields written are those just before the reset. With the IO server on,
!! iobridge does it and this component does not. Step-labelled snapshots (snapshot_steps) never reset: they are
!! comparison output, not the model's 3-D output. traj_interval is a time (s): set snapshot_interval to it or to a
!! divisor of it, and use a dtm that lands on it (the GPU path has time_basis=.false.: dt is not shortened to land on
!! output times); a time-based snapshot that should reset but whose nint(time+dtm) misses a multiple of
!! traj_interval is reported in the log.
!! Options:
!!   snapshot_dir="snap"          output directory (must exist)
!!   snapshot_interval=600.       first cadence (s); 0 disables time-based output
!!   snapshot_switch_time=10800.  after this time use snapshot_interval2
!!   snapshot_interval2=120.
!!   snapshot_steps=100,200       also write after these timesteps (labelled by step: snapstep_<n>_r<rank>.nc)
!!   snapshot_full=.false.
!! Fields are copied to the host with an OpenACC update (no-op under managed memory or on the CPU).
module snapshot_mod
  use monc_component_mod, only : component_descriptor_type
  use state_mod, only : model_state_type
  use grids_mod, only : X_INDEX, Y_INDEX, Z_INDEX
  use datadefn_mod, only : DEFAULT_PRECISION, STRING_LENGTH, FIELD_PRECISION
  use optionsdatabase_mod, only : options_has_key, options_get_real, options_get_string, options_get_logical, &
       options_get_integer, options_get_array_size
  use logging_mod, only : LOG_ERROR, LOG_INFO, log_master_log
  use conversions_mod, only : conv_to_string
  use tracers_mod, only : reinitialise_trajectories, traj_interval, get_tracer_name
  use netcdf
  implicit none

#ifndef TEST_MODE
  private
#endif

  character(len=STRING_LENGTH) :: snap_dir="snap"
  real(kind=DEFAULT_PRECISION) :: interval1=0.0, interval2=0.0, switch_time=1.0e30, next_time
  integer, dimension(:), allocatable :: snap_steps
  logical :: full=.false.

  public snapshot_get_descriptor
contains

  type(component_descriptor_type) function snapshot_get_descriptor()
    snapshot_get_descriptor%name="snapshot"
    snapshot_get_descriptor%version=0.1
    snapshot_get_descriptor%initialisation=>initialisation_callback
    snapshot_get_descriptor%timestep=>timestep_callback
  end function snapshot_get_descriptor

  subroutine initialisation_callback(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: n, i

    associate(db => current_state%options_database)
      if (options_has_key(db, "snapshot_dir")) snap_dir=options_get_string(db, "snapshot_dir")
      if (options_has_key(db, "snapshot_interval")) interval1=options_get_real(db, "snapshot_interval")
      if (options_has_key(db, "snapshot_interval2")) interval2=options_get_real(db, "snapshot_interval2")
      if (options_has_key(db, "snapshot_switch_time")) switch_time=options_get_real(db, "snapshot_switch_time")
      if (options_has_key(db, "snapshot_full")) full=options_get_logical(db, "snapshot_full")
      n=0
      if (options_has_key(db, "snapshot_steps")) then
        if (options_has_key(db, "snapshot_stepsa_size")) n=options_get_array_size(db, "snapshot_steps")
        if (n == 0) then
          allocate(snap_steps(1)); snap_steps(1)=options_get_integer(db, "snapshot_steps")
        else
          allocate(snap_steps(n))
          do i=1, n
            snap_steps(i)=options_get_integer(db, "snapshot_steps", i)
          end do
        end if
      else
        allocate(snap_steps(0))
      end if
    end associate
    if (interval2 <= 0.0) interval2=interval1
    next_time=interval1
    if (interval1 > 0.0) then
      do while (next_time <= current_state%time + 1.0e-6)
        next_time=next_time+merge(interval1, interval2, next_time < switch_time)
      end do
    end if
  end subroutine initialisation_callback

  subroutine timestep_callback(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    real(kind=DEFAULT_PRECISION) :: t_end
    character(len=STRING_LENGTH) :: fname

    t_end=current_state%time+current_state%dtm
    if (any(snap_steps == current_state%timestep)) then
      write(fname, "(a,a,i0.6,a,i4.4,a)") trim(snap_dir), "/snapstep_", current_state%timestep, "_r", &
           current_state%parallel%my_rank, ".nc"
      call write_snapshot(current_state, fname, t_end)
    end if
    if (interval1 > 0.0 .and. t_end >= next_time - 1.0e-6) then
      write(fname, "(a,a,i6.6,a,i4.4,a)") trim(snap_dir), "/snap_", nint(next_time), "_r", &
           current_state%parallel%my_rank, ".nc"
      call write_snapshot(current_state, fname, t_end)
      if (current_state%traj_tracer_index > 0 .and. .not. current_state%io_server_enabled) &
           call trajectory_reset(current_state, t_end, next_time)
      do while (next_time <= t_end + 1.0e-6)
        next_time=next_time+merge(interval1, interval2, next_time < switch_time)
      end do
    end if
  end subroutine timestep_callback

  !> After a time-based snapshot (written for the output time out_time, at the end of a step at model time t_end): the
  !! trajectory reset by iobridge.F90's rule (see the module comment), with its log line from reinitialise_trajectories
  subroutine trajectory_reset(current_state, t_end, out_time)
    type(model_state_type), target, intent(inout) :: current_state
    real(kind=DEFAULT_PRECISION), intent(in) :: t_end, out_time
    double precision :: t0
    double precision, external :: mpi_wtime

    if (mod(nint(t_end), traj_interval) == 0) then
      t0=mpi_wtime()
      call reinitialise_trajectories(current_state)   ! its kernels are synchronous: the time is the reset's
      current_state%reinit_tracer=.true.
      call log_master_log(LOG_INFO, "snapshot: trajectory reset took "// &
           trim(conv_to_string(real((mpi_wtime()-t0)*1.0d3)))//" ms")
    else if (mod(nint(out_time), traj_interval) == 0) then
      call log_master_log(LOG_INFO, "snapshot: no trajectory reset at the output time "// &
           trim(conv_to_string(real(out_time)))//": the step ends at "//trim(conv_to_string(real(t_end)))// &
           " (iobridge's rule needs nint(time+dtm) a multiple of traj_interval)")
    end if
  end subroutine trajectory_reset

  subroutine write_snapshot(current_state, fname, t_end)
    type(model_state_type), target, intent(inout) :: current_state
    character(len=*), intent(in) :: fname
    real(kind=DEFAULT_PRECISION), intent(in) :: t_end
    integer :: ncid, dz, dy, dx, d1, n, ys, ye, xs, xe, nz

    nz=current_state%local_grid%size(Z_INDEX)
    ys=current_state%local_grid%local_domain_start_index(Y_INDEX); ye=current_state%local_grid%local_domain_end_index(Y_INDEX)
    xs=current_state%local_grid%local_domain_start_index(X_INDEX); xe=current_state%local_grid%local_domain_end_index(X_INDEX)
    call check(nf90_create(trim(fname), ior(NF90_CLOBBER, NF90_NETCDF4), ncid))
    call check(nf90_def_dim(ncid, "z", nz, dz))
    call check(nf90_def_dim(ncid, "y", ye-ys+1, dy))
    call check(nf90_def_dim(ncid, "x", xe-xs+1, dx))
    call check(nf90_put_att(ncid, NF90_GLOBAL, "time", t_end))
    call check(nf90_put_att(ncid, NF90_GLOBAL, "timestep", current_state%timestep))
    call check(nf90_put_att(ncid, NF90_GLOBAL, "dtm", current_state%dtm))
    call check(nf90_put_att(ncid, NF90_GLOBAL, "ugal", current_state%ugal))
    call check(nf90_put_att(ncid, NF90_GLOBAL, "vgal", current_state%vgal))
    call check(nf90_put_att(ncid, NF90_GLOBAL, "x_start", current_state%local_grid%start(X_INDEX)))
    call check(nf90_put_att(ncid, NF90_GLOBAL, "y_start", current_state%local_grid%start(Y_INDEX)))
    call check(nf90_put_att(ncid, NF90_GLOBAL, "nx_global", current_state%global_grid%size(X_INDEX)))
    call check(nf90_put_att(ncid, NF90_GLOBAL, "ny_global", current_state%global_grid%size(Y_INDEX)))
    call check(nf90_put_att(ncid, NF90_GLOBAL, "dx", current_state%global_grid%configuration%horizontal%dx))
    call check(nf90_put_att(ncid, NF90_GLOBAL, "dy", current_state%global_grid%configuration%horizontal%dy))
    call check(nf90_put_att(ncid, NF90_GLOBAL, "thref0", current_state%thref0))
    call check(nf90_enddef(ncid))
    call put1(ncid, dz, "zn", current_state%global_grid%configuration%vertical%zn)
    call put1(ncid, dz, "z", current_state%global_grid%configuration%vertical%z)
    call put1(ncid, dz, "thref", current_state%global_grid%configuration%vertical%thref)
    call put1(ncid, dz, "prefn", current_state%global_grid%configuration%vertical%prefn)
    call put3(ncid, "u", current_state%u%data)
    call put3(ncid, "v", current_state%v%data)
    call put3(ncid, "w", current_state%w%data)
    if (allocated(current_state%th%data)) call put3(ncid, "th", current_state%th%data)
    call put3(ncid, "p", current_state%p%data)
    do n=1, current_state%number_q_fields
      call put3(ncid, "q_"//trim(conv_to_string(n)), current_state%q(n)%data)
    end do
    do n=1, current_state%n_tracers
      call put3(ncid, "tracer_"//trim(conv_to_string(n)), current_state%tracer(n)%data, tracer_name(n))
    end do
    if (full) then
      call put3(ncid, "zu", current_state%zu%data)
      call put3(ncid, "zv", current_state%zv%data)
      call put3(ncid, "zw", current_state%zw%data)
      if (allocated(current_state%zth%data)) call put3(ncid, "zth", current_state%zth%data)
      do n=1, current_state%number_q_fields
        call put3(ncid, "zq_"//trim(conv_to_string(n)), current_state%zq(n)%data)
      end do
      do n=1, current_state%n_tracers
        call put3(ncid, "ztracer_"//trim(conv_to_string(n)), current_state%ztracer(n)%data, tracer_name(n))
      end do
    end if
    call check(nf90_close(ncid))
  contains
    subroutine put3(ncid, name, a, tname)
      integer, intent(in) :: ncid
      character(len=*), intent(in) :: name
      real(kind=FIELD_PRECISION), dimension(:,:,:), intent(inout) :: a
      character(len=*), intent(in), optional :: tname
      integer :: varid
      !$acc update host(a)
      call check(nf90_redef(ncid))
      call check(nf90_def_var(ncid, name, NF90_DOUBLE, (/dz, dy, dx/), varid))
      if (present(tname)) call check(nf90_put_att(ncid, varid, "tracer_name", trim(tname)))
      call check(nf90_enddef(ncid))
      call check(nf90_put_var(ncid, varid, a(:, ys:ye, xs:xe)))
    end subroutine put3
    subroutine put1(ncid, d, name, a)
      integer, intent(in) :: ncid, d
      character(len=*), intent(in) :: name
      real(kind=DEFAULT_PRECISION), dimension(:), intent(in) :: a
      integer :: varid
      call check(nf90_redef(ncid))
      call check(nf90_def_var(ncid, name, NF90_DOUBLE, (/d/), varid))
      call check(nf90_enddef(ncid))
      call check(nf90_put_var(ncid, varid, a))
    end subroutine put1
    character(len=STRING_LENGTH) function tracer_name(n)
      integer, intent(in) :: n
      tracer_name=get_tracer_name(n, current_state%traj_tracer_index, current_state%radioactive_tracer_index, &
           current_state%n_radioactive_tracers, current_state%n_tracers)
    end function tracer_name
  end subroutine write_snapshot

  subroutine check(status)
    integer, intent(in) :: status
    if (status /= nf90_noerr) call log_master_log(LOG_ERROR, "snapshot: NetCDF error "//trim(nf90_strerror(status)))
  end subroutine check
end module snapshot_mod
