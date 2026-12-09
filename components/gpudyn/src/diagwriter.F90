!> Direct NetCDF writer of MONC's published diagnostics, for runs without the IO server (GPU port).
!!
!! Put "diag_writer" in the last (entire) group. Without the IO server nothing sets current_state%sampling, so
!! with only_compute_on_sample_timestep=.true. no step is ever a diagnostic sample step. This component sets one
!! sampling interval of diag_writer_interval timesteps (time_basis=.false. only). On sample steps the diagnostic
!! components (scalar_diagnostics, profile_diagnostics, subgrid_profile_diagnostics, ...) run on the host as
!! their CPU callbacks (gpu_dispatch_mod skips them on other steps), and this component then reads every enabled
!! published field and reduces it over all ranks, as the IO server's "reduction" stage would:
!!   1D fields (profiles, local horizontal sums):  global sum                    -> <name>(time, k)
!!   2D fields (per column, e.g. lwp, wmax, cltop): global sum, max, min, and the number of columns > 0
!!                                                  -> <name>_sum, <name>_max, <name>_min, <name>_npos (time)
!! 3D fields are not written here (3D prognostics come from the snapshot component). Rank 0 writes one file,
!! <diag_writer_file> with "_<first timestep>.nc" (a continuation run starts a new file). The IO server's
!! arithmetic stage (division by nx*ny etc.) and time averaging are applied afterwards from the XML definitions
!! (by a post-processing script; not part of this repository).
!! GPU path: the tendency and budget profiles (tend_*, <var>_viscosity/_diffusion/_advection/_buoyancy/_subsidence)
!! and the TVD advective fluxes (*_ad_total_local) are filled inside the CPU callbacks of the dynamics components,
!! which the GPU kernels replace, so on the GPU path they are zero or stale. They are not written when any
!! component runs on the GPU (gpu_components set), unless diag_writer_all=.true. Exception: with
!! gpu_tvd_flux_diagnostics=.true. the GPU TVD advection fills tvd_dgs_terms, so the TVD flux fields
!! (*_ad_total_local) are written (the other budget fields stay out).
!! diag_async: the diagnostics components run in a thread and their fields are collected when it is joined, at the
!! next sample. Fields published by other components (forcing profiles, ...) belong to the sample step itself, so
!! they are read on the main thread at the sample step (stash_main_thread_fields) and written from that copy;
!! read at the join they would be a sample late.
!! Options:
!!   diag_writer_interval=150    sample every this many timesteps
!!   diag_writer_file="diag/diag"
!!   diag_writer_all=.false.
!!   gpu_tvd_flux_diagnostics    (gpudyn's option) .true.: also write *_ad_total_local on the GPU path
!!   diag_async=.false.          run the diagnostics components in a second thread on a copy (diag_async_mod)
module diag_writer_mod
  use monc_component_mod, only : component_descriptor_type, component_field_value_type, &
       component_field_information_type, COMPONENT_DOUBLE_DATA_TYPE
  use state_mod, only : model_state_type
  use grids_mod, only : X_INDEX, Y_INDEX
  use datadefn_mod, only : DEFAULT_PRECISION, STRING_LENGTH
  use collections_mod, only : list_type, c_size, c_get_string
  use registry_mod, only : get_all_component_published_fields, fill_component_field_value, &
       get_component_field_information, get_component_field_owner
  use optionsdatabase_mod, only : options_has_key, options_get_integer, options_get_string, options_get_logical
  use logging_mod, only : LOG_ERROR, LOG_INFO, log_master_log
  use conversions_mod, only : conv_to_string
  use gpu_dispatch_mod, only : dispatch_active
  use diag_async_mod, only : diag_async_set_hook, diag_async_finish, diag_async_stats, diag_async_runs
  use netcdf
  use mpi
  implicit none

#ifndef TEST_MODE
  private
#endif

  type diag_field_type
    character(len=STRING_LENGTH) :: name
    integer :: ndim, n, varid(4)
    logical :: main_thread=.false.   ! diag_async: published by a component that is not in the diagnostics thread
  end type diag_field_type

  integer, save :: interval=150, ncid=-1, dim_t, var_time, var_step, var_z, var_zn, nrec=0, nfields=0
  character(len=STRING_LENGTH), save :: base_name="diag/diag"
  logical, save :: write_all=.false., async=.false., tvd_flux_dg=.false.
  type(diag_field_type), dimension(:), allocatable, save :: fields
  type(component_field_value_type), dimension(:), allocatable, target, save :: stash   ! diag_async, main_thread fields

  public diag_writer_get_descriptor
contains

  type(component_descriptor_type) function diag_writer_get_descriptor()
    diag_writer_get_descriptor%name="diag_writer"
    diag_writer_get_descriptor%version=0.1
    diag_writer_get_descriptor%initialisation=>initialisation_callback
    diag_writer_get_descriptor%timestep=>timestep_callback
    diag_writer_get_descriptor%finalisation=>finalisation_callback
  end function diag_writer_get_descriptor

  subroutine initialisation_callback(current_state)
    type(model_state_type), target, intent(inout) :: current_state

    if (options_has_key(current_state%options_database, "diag_writer_interval")) &
         interval=options_get_integer(current_state%options_database, "diag_writer_interval")
    if (options_has_key(current_state%options_database, "diag_writer_all")) &
         write_all=options_get_logical(current_state%options_database, "diag_writer_all")
    if (options_has_key(current_state%options_database, "gpu_tvd_flux_diagnostics")) &
         tvd_flux_dg=options_get_logical(current_state%options_database, "gpu_tvd_flux_diagnostics")
    if (options_has_key(current_state%options_database, "diag_async")) &
         async=options_get_logical(current_state%options_database, "diag_async")
    if (async) call diag_async_set_hook(collect)
    if (options_has_key(current_state%options_database, "diag_writer_file")) &
         base_name=options_get_string(current_state%options_database, "diag_writer_file")
    ! Only the iobridge reads this option; without it the state default (.false.) makes every step a sample step
    if (options_has_key(current_state%options_database, "only_compute_on_sample_timestep")) &
         current_state%only_compute_on_sample_timestep=options_get_logical(current_state%options_database, &
         "only_compute_on_sample_timestep")
    if (current_state%time_basis) call log_master_log(LOG_ERROR, "diag_writer: needs time_basis=.false.")
    if (allocated(current_state%sampling)) then
      call log_master_log(LOG_ERROR, "diag_writer: sampling already set (IO server on?); use one or the other")
    end if
    allocate(current_state%sampling(1))
    current_state%sampling(1)%interval=interval
    call log_master_log(LOG_INFO, "diag_writer: diagnostics sampled every "//trim(conv_to_string(interval))//" steps")
  end subroutine initialisation_callback

  subroutine timestep_callback(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    if (.not. async) then
      call collect(current_state)
    else if (current_state%diagnostic_sample_timestep) then
      call stash_main_thread_fields(current_state)   ! diag_async_mod calls collect when the thread is joined
    end if
  end subroutine timestep_callback

  !> diag_async, sample step: reads the fields published by main-thread components now, as the synchronous collect
  !! would; collect writes these values when the thread is joined
  subroutine stash_main_thread_fields(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: i
    if (nfields == 0) call define_fields(current_state)
    do i=1, nfields
      if (fields(i)%main_thread) call fill_component_field_value(current_state, trim(fields(i)%name), stash(i))
    end do
  end subroutine stash_main_thread_fields

  !> Reads, reduces and writes the published fields of one sample step
  subroutine collect(current_state)
    type(model_state_type), target, intent(inout) :: current_state

    integer :: i, k, ierr, root
    type(component_field_value_type), target :: val
    type(component_field_value_type), pointer :: v
    real(kind=DEFAULT_PRECISION), allocatable :: buf(:), gbuf(:)
    real(kind=DEFAULT_PRECISION) :: s4(4), g4(4), t_end

    if (.not. current_state%diagnostic_sample_timestep) return
    if (nfields == 0) call define_fields(current_state)
    root=0
    nrec=nrec+1
    t_end=current_state%time+current_state%dtm
    if (current_state%parallel%my_rank == root) then
      call check(nf90_put_var(ncid, var_time, t_end, start=(/nrec/)))
      call check(nf90_put_var(ncid, var_step, current_state%timestep, start=(/nrec/)))
    end if
    do i=1, nfields
      ! In place and with a loop, not by assignment: in GPU builds an assignment between (managed) arrays is a
      ! cudaMemcpy, after which every host read of the copy is a page fault (see fill_component_field_value)
      if (async .and. fields(i)%main_thread) then
        v => stash(i)        ! read at the sample step
      else
        call fill_component_field_value(current_state, trim(fields(i)%name), val)
        v => val
      end if
      if (fields(i)%ndim == 1) then
        allocate(buf(fields(i)%n), gbuf(fields(i)%n))
        if (allocated(v%real_1d_array)) then
          do k=1, fields(i)%n
            buf(k)=v%real_1d_array(k)
          end do
        else
          buf=0.0_DEFAULT_PRECISION   ! published but not computed (missing on every rank, so the sum is 0)
          if (nrec == 1) call log_master_log(LOG_INFO, "diag_writer: no value for "//trim(fields(i)%name))
        end if
        call mpi_reduce(buf, gbuf, fields(i)%n, MPI_DOUBLE_PRECISION, MPI_SUM, root, &
             current_state%parallel%monc_communicator, ierr)
        if (current_state%parallel%my_rank == root) &
             call check(nf90_put_var(ncid, fields(i)%varid(1), gbuf, start=(/1, nrec/), count=(/fields(i)%n, 1/)))
        deallocate(buf, gbuf)
      else
        if (.not. allocated(v%real_2d_array)) then
          allocate(v%real_2d_array(1, 1)); v%real_2d_array=0.0_DEFAULT_PRECISION
          if (nrec == 1) call log_master_log(LOG_INFO, "diag_writer: no value for "//trim(fields(i)%name))
        end if
        if (async .and. fields(i)%main_thread) then
          s4(1)=sum(v%real_2d_array); s4(2)=maxval(v%real_2d_array); s4(3)=-minval(v%real_2d_array)
          s4(4)=real(count(v%real_2d_array > 0.0_DEFAULT_PRECISION), DEFAULT_PRECISION)
        else
          ! Not stashed: reduce val itself. Through the pointer v nvfortran sums in a different
          ! order, and the *_sum series then differ from the synchronous path's at round-off.
          s4(1)=sum(val%real_2d_array); s4(2)=maxval(val%real_2d_array); s4(3)=-minval(val%real_2d_array)
          s4(4)=real(count(val%real_2d_array > 0.0_DEFAULT_PRECISION), DEFAULT_PRECISION)
        end if
        call mpi_reduce(s4(1), g4(1), 1, MPI_DOUBLE_PRECISION, MPI_SUM, root, current_state%parallel%monc_communicator, ierr)
        call mpi_reduce(s4(2), g4(2), 2, MPI_DOUBLE_PRECISION, MPI_MAX, root, current_state%parallel%monc_communicator, ierr)
        call mpi_reduce(s4(4), g4(4), 1, MPI_DOUBLE_PRECISION, MPI_SUM, root, current_state%parallel%monc_communicator, ierr)
        g4(3)=-g4(3)
        if (current_state%parallel%my_rank == root) then
          call check(nf90_put_var(ncid, fields(i)%varid(1), g4(1), start=(/nrec/)))
          call check(nf90_put_var(ncid, fields(i)%varid(2), g4(2), start=(/nrec/)))
          call check(nf90_put_var(ncid, fields(i)%varid(3), g4(3), start=(/nrec/)))
          call check(nf90_put_var(ncid, fields(i)%varid(4), g4(4), start=(/nrec/)))
        end if
      end if
    end do
    if (current_state%parallel%my_rank == root) call check(nf90_sync(ncid))
  end subroutine collect

  !> At the first sample: the enabled double-precision 1D and 2D (y, x) published fields; rank 0 creates the file
  subroutine define_fields(current_state)
    type(model_state_type), target, intent(inout) :: current_state

    type(list_type) :: names
    type(component_field_information_type) :: info
    type(diag_field_type), dimension(:), allocatable :: tmp
    character(len=STRING_LENGTH) :: fname, name
    integer :: i, n, dimid, nskip
    logical :: skip_gpu_unfilled
    character(len=5), parameter :: suffix(4)=(/"_sum ", "_max ", "_min ", "_npos"/)

    names=get_all_component_published_fields()
    allocate(tmp(c_size(names)))
    skip_gpu_unfilled=dispatch_active() .and. .not. write_all
    n=0; nskip=0
    do i=1, c_size(names)
      name=c_get_string(names, i)
      info=get_component_field_information(current_state, trim(name))
      if (.not. info%enabled .or. info%data_type /= COMPONENT_DOUBLE_DATA_TYPE) cycle
      if (skip_gpu_unfilled) then
        if (gpu_unfilled(name)) then
          nskip=nskip+1
          cycle
        end if
      end if
      if (info%number_dimensions == 1) then
        n=n+1; tmp(n)%name=name; tmp(n)%ndim=1; tmp(n)%n=info%dimension_sizes(1)
      else if (info%number_dimensions == 2 .and. &
           info%dimension_sizes(1) == current_state%local_grid%size(Y_INDEX) .and. &
           info%dimension_sizes(2) == current_state%local_grid%size(X_INDEX)) then
        n=n+1; tmp(n)%name=name; tmp(n)%ndim=2; tmp(n)%n=1
      end if
    end do
    allocate(fields(n)); fields=tmp(1:n); nfields=n
    do i=1, n
      fields(i)%main_thread=.not. diag_async_runs(trim(get_component_field_owner(trim(fields(i)%name))))
    end do
    allocate(stash(n))
    call log_master_log(LOG_INFO, "diag_writer: "//trim(conv_to_string(n))//" published 1D/2D fields; "// &
         trim(conv_to_string(nskip))//" budget/tendency fields not written (GPU path)")
    if (current_state%parallel%my_rank /= 0) return

    write(fname, "(a,a,i0,a)") trim(base_name), "_", current_state%timestep, ".nc"
    ! Classic (64-bit offset) format, not netCDF-4: in netCDF-4 (HDF5) each record of a (z, time) profile is a new
    ! chunk whose index stays in memory, so the process grew with every sample (~78 kB per sample with ~100 profiles,
    ! 155 MB in 2000 samples; flat in classic format, measured). No netCDF-4 feature is used.
    call check(nf90_create(trim(fname), ior(NF90_CLOBBER, NF90_64BIT_OFFSET), ncid))
    call check(nf90_def_dim(ncid, "time", NF90_UNLIMITED, dim_t))
    call check(nf90_def_var(ncid, "time", NF90_DOUBLE, (/dim_t/), var_time))
    call check(nf90_put_att(ncid, var_time, "units", "s"))
    call check(nf90_put_att(ncid, var_time, "long_name", "model time at the end of the sampled step"))
    call check(nf90_def_var(ncid, "timestep", NF90_INT, (/dim_t/), var_step))
    call check(nf90_put_att(ncid, NF90_GLOBAL, "x_size", current_state%global_grid%size(X_INDEX)))
    call check(nf90_put_att(ncid, NF90_GLOBAL, "y_size", current_state%global_grid%size(Y_INDEX)))
    call check(nf90_put_att(ncid, NF90_GLOBAL, "nranks", current_state%parallel%processes))
    call check(nf90_put_att(ncid, NF90_GLOBAL, "diag_writer_interval", interval))
    call check(nf90_put_att(ncid, NF90_GLOBAL, "note", &
         "global reductions over ranks of MONC published fields; 1D: sum; 2D: sum/max/min/count>0"))
    call check(nf90_put_var_dims(current_state%global_grid%configuration%vertical%z, "z"))
    call check(nf90_put_var_dims(current_state%global_grid%configuration%vertical%zn, "zn"))
    do i=1, nfields
      if (fields(i)%ndim == 1) then
        write(name, "(a,i0)") "k", fields(i)%n
        if (nf90_inq_dimid(ncid, trim(name), dimid) /= nf90_noerr) call check(nf90_def_dim(ncid, trim(name), fields(i)%n, dimid))
        call check(nf90_def_var(ncid, trim(fields(i)%name), NF90_DOUBLE, (/dimid, dim_t/), fields(i)%varid(1)))
      else
        do n=1, 4
          call check(nf90_def_var(ncid, trim(fields(i)%name)//trim(suffix(n)), NF90_DOUBLE, (/dim_t/), fields(i)%varid(n)))
        end do
      end if
    end do
    call check(nf90_enddef(ncid))
    call check(nf90_put_var(ncid, var_z, current_state%global_grid%configuration%vertical%z))
    call check(nf90_put_var(ncid, var_zn, current_state%global_grid%configuration%vertical%zn))
  contains
    integer function nf90_put_var_dims(a, vname)
      real(kind=DEFAULT_PRECISION), dimension(:), intent(in) :: a
      character(len=*), intent(in) :: vname
      integer :: d
      write(name, "(a,i0)") "k", size(a)
      nf90_put_var_dims=nf90_inq_dimid(ncid, trim(name), d)
      if (nf90_put_var_dims /= nf90_noerr) nf90_put_var_dims=nf90_def_dim(ncid, trim(name), size(a), d)
      if (vname == "z") then
        nf90_put_var_dims=nf90_def_var(ncid, vname, NF90_DOUBLE, (/d/), var_z)
      else
        nf90_put_var_dims=nf90_def_var(ncid, vname, NF90_DOUBLE, (/d/), var_zn)
      end if
    end function nf90_put_var_dims
  end subroutine define_fields

  !> Published fields that only the CPU callbacks of the dynamics components fill (see the module comment)
  logical function gpu_unfilled(name)
    character(len=*), intent(in) :: name
    character(len=16), parameter :: suffixes(6)=(/"_ad_total_local ", "_viscosity      ", "_diffusion      ", &
         "_advection      ", "_buoyancy       ", "_subsidence     "/)
    integer :: j, l, ls
    l=len_trim(name)
    gpu_unfilled=index(name, "tend_") == 1
    do j=1, size(suffixes)
      ls=len_trim(suffixes(j))
      if (j == 1 .and. tvd_flux_dg) cycle   ! *_ad_total_local: filled by the GPU TVD advection (tvd_dgs_terms)
      if (l > ls) then
        if (name(l-ls+1:l) == trim(suffixes(j))) gpu_unfilled=.true.
      end if
    end do
  end function gpu_unfilled

  subroutine finalisation_callback(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nc
    double precision :: tc, tw, ta, tm
    if (async) then
      call diag_async_finish()
      call diag_async_stats(nc, tc, tw, ta, tm)
      call log_master_log(LOG_INFO, "diag_async: "//trim(conv_to_string(nc))//" copies in "// &
           trim(conv_to_string(real(tc)))//" s (assignment "//trim(conv_to_string(real(ta)))// &
           " s, field copies "//trim(conv_to_string(real(tm)))//" s); main thread waited "//trim(conv_to_string(real(tw)))//" s for the thread")
    end if
    if (ncid >= 0) call check(nf90_close(ncid))
    ncid=-1
  end subroutine finalisation_callback

  subroutine check(status)
    integer, intent(in) :: status
    if (status /= nf90_noerr) call log_master_log(LOG_ERROR, "diag_writer: NetCDF error "//trim(nf90_strerror(status)))
  end subroutine check
end module diag_writer_mod
