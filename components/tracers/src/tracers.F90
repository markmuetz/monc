!> Description of what the component does.
!! Add as much information as is sensible.
module tracers_mod

  !> tracers source code for a new component
       
  use datadefn_mod, only : DEFAULT_PRECISION, FIELD_PRECISION, STRING_LENGTH
  use prognostics_mod, only : prognostic_field_type
  use logging_mod, only : LOG_INFO, LOG_ERROR, log_master_log
  use optionsdatabase_mod, only : options_get_integer, options_get_logical, options_get_real, &
       options_get_integer_array, options_get_real_array, options_get_string
  use conversions_mod, only : conv_to_string
  use monc_component_mod, only : component_descriptor_type
  use state_mod, only : model_state_type
  use grids_mod, only : X_INDEX, Y_INDEX, Z_INDEX

  implicit none

#ifndef TEST_MODE
  private
#endif
  !> Parameter values which determine type of surface bc for tracers
  integer, parameter, public :: TRACER_SURFACE_FLUX_FROM_DECAY=0, TRACER_SURFACE_FLUX_SPECIFIED=1, TRACER_SURFACE_VALUE_SPECIFIED=2
  logical, public :: tracers_enabled=.false., trajectories_enabled=.false., radioactive_tracers_enabled=.false.
  integer, public :: traj_interval 

  public tracers_get_descriptor, reinitialise_trajectories, get_tracer_name, get_tracer_options
  
contains

  !> Provides a description of this component for the core to register
  !! @returns The descriptor containing registration information for this component
  type(component_descriptor_type) function tracers_get_descriptor()
    tracers_get_descriptor%name="tracers"
    tracers_get_descriptor%version=0.1
    tracers_get_descriptor%initialisation=>initialisation_callback
    tracers_get_descriptor%timestep=>timestep_callback
    tracers_get_descriptor%finalisation=>finalisation_callback
  end function tracers_get_descriptor

  !> Initialisation callback hook which will do nothing.
  !! @param current_state The current model state
  subroutine initialisation_callback(current_state)
    type(model_state_type), intent(inout), target :: current_state
                      
  end subroutine initialisation_callback

  !> Timestep callback hook which will <DO WHAT?>
  !! @param current_state The current model state
  subroutine timestep_callback(current_state)
    type(model_state_type), intent(inout), target :: current_state
    if (current_state%n_radioactive_tracers >0) then
      call tracer_decay(current_state)
    end if
  end subroutine timestep_callback

  !> Finalisation callback hook which will <DO WHAT?>
  !! @param current_state The current model state
  subroutine finalisation_callback(current_state)
    type(model_state_type), intent(inout), target :: current_state

  end subroutine finalisation_callback

  !> Compute decay of radioactive tracers.
  !! @param current_state The current model state
  subroutine tracer_decay(current_state)
    type(model_state_type), intent(inout), target :: current_state

    REAL(kind=DEFAULT_PRECISION) :: kdecay
    REAL(kind=DEFAULT_PRECISION), PARAMETER :: sec_in_hour=3600.0

    integer :: current_y_index, current_x_index, n

    current_y_index=current_state%column_local_y
    current_x_index=current_state%column_local_x

    ! Decay of radioactive tracers
    if (current_state%n_radioactive_tracers .gt. 0) then
      do n=current_state%radioactive_tracer_index, current_state%radioactive_tracer_index + current_state%n_radioactive_tracers - 1 
        kdecay = current_state%tracer_decay_rate(n-current_state%radioactive_tracer_index+1) / sec_in_hour
        current_state%stracer(n)%data(:, current_y_index, current_x_index) = &
          current_state%stracer(n)%data(:, current_y_index, current_x_index) - &
          kdecay * current_state%tracer(n)%data(:, current_y_index, current_x_index)
      end do
    end if

  end subroutine tracer_decay
  

  !> Reinitialise trajectory tracers to position in model.
  !!
  !! The x and y tracers are set to cos and sin of the phase 2*pi*(global index)/(global size), the z tracer to the
  !! level index (starting at 0), on every point of the local arrays (halos included), so no halo swap is needed. The
  !! leapfrog offset of each tracer is kept: ztracer becomes the new value plus the old ztracer - tracer, so the
  !! centred step after the reset sees the same time difference as before it.
  !! Written as whole-field loops in which each point is independent (reset_pair, reset_height): with OpenACC (the GPU
  !! port) they run on the device where the fields are, otherwise on the host. The original kept the old offsets in
  !! two automatic 3-D arrays (diffr_copy, diffi_copy), two fields of stack (3.4 GB per rank at 210 M points) and, on
  !! the GPU, a host pass over the tracers at each reset. Here each point keeps its offset in a scalar, computed as
  !! before (ztracer - tracer in the fields' kind, held in DEFAULT_PRECISION), so the values are the same.
  !! @param current_state The current model state
  subroutine reinitialise_trajectories(current_state)
    use science_constants_mod, only : pi
    type(model_state_type), intent(inout), target :: current_state
    integer :: offset, nz, ny, nx
    REAL(kind=DEFAULT_PRECISION) :: phase_factor

    LOGICAL, PARAMETER :: usecyclic_x=.TRUE., usecyclic_y=.TRUE., usezn=.FALSE.
    INTEGER :: ixr, ixi, iyr, iyi, iz
    REAL :: reinit_time

    if (current_state%timestep == 1) then
      reinit_time = current_state%time
    else
      reinit_time = current_state%time + current_state%dtm
    end if

    call log_master_log(LOG_INFO, "[TRACERS] Reinitialise trajectories"//                  &
       " timestep: "//trim(conv_to_string(current_state%timestep))//                       &
       " time: "//trim(conv_to_string(reinit_time,5)) )

    ixr = current_state%traj_tracer_index
    ixi = ixr+1
    iyr = ixr+2
    iyi = ixr+3
    iz  = ixr+4
    nz=size(current_state%tracer(ixr)%data, 1)
    ny=size(current_state%tracer(ixr)%data, 2)
    nx=size(current_state%tracer(ixr)%data, 3)
    ! the height tracer covers levels 1..local_grid%size(Z_INDEX): all the array, as MONC has no z halo
    if (nz /= current_state%local_grid%size(Z_INDEX)) &
         call log_master_log(LOG_ERROR, "reinitialise_trajectories: tracers with a z halo are not supported")

    if (current_state%tracer(ixr)%active) then
      ! global x index of local index i, starting at 0: offset + i
      offset = current_state%local_grid%start(X_INDEX)-1-(1 + current_state%local_grid%halo_size(X_INDEX))
      phase_factor = 2.0_DEFAULT_PRECISION * pi / current_state%global_grid%size(X_INDEX)
      call reset_pair(nz, ny, nx, .true., usecyclic_x, offset, phase_factor, &
           current_state%tracer(ixr)%data, current_state%ztracer(ixr)%data, &
           current_state%tracer(ixi)%data, current_state%ztracer(ixi)%data)
      call reset_advection_fields(current_state%tracer(ixr))
      call reset_advection_fields(current_state%tracer(ixi))
    end if !tracer(ixr)%active

    if (current_state%tracer(iyr)%active) then
      ! global y index of local index j, starting at 0: offset + j
      offset = current_state%local_grid%start(Y_INDEX) -1 - (1 + current_state%local_grid%halo_size(Y_INDEX))
      phase_factor = 2.0_DEFAULT_PRECISION * pi / current_state%global_grid%size(Y_INDEX)
      call reset_pair(nz, ny, nx, .false., usecyclic_y, offset, phase_factor, &
           current_state%tracer(iyr)%data, current_state%ztracer(iyr)%data, &
           current_state%tracer(iyi)%data, current_state%ztracer(iyi)%data)
      call reset_advection_fields(current_state%tracer(iyr))
      call reset_advection_fields(current_state%tracer(iyi))
    end if !tracer(iyr)%active

    if (current_state%tracer(iz)%active)then
      call reset_height(nz, ny, nx, current_state%local_grid%local_domain_start_index(Y_INDEX), &
           current_state%local_grid%local_domain_end_index(Y_INDEX), &
           current_state%local_grid%local_domain_start_index(X_INDEX), &
           current_state%local_grid%local_domain_end_index(X_INDEX), usezn, &
           current_state%global_grid%configuration%vertical%zn, &
           current_state%tracer(iz)%data, current_state%ztracer(iz)%data)
      call reset_advection_fields(current_state%tracer(iz))
    end if !tracer(iz)%active

  end subroutine reinitialise_trajectories

  !> One horizontal pair (xr, xi along x, or yr, yi along y) at every point: the new values at position p = offset +
  !! (local index along the axis) are cos and sin of phase_factor*p (cyclic) or p itself; then ztracer = tracer + the
  !! old ztracer - tracer
  subroutine reset_pair(nz, ny, nx, along_x, cyclic, offset, phase_factor, tr, ztr, ti, zti)
    integer, intent(in) :: nz, ny, nx, offset
    logical, intent(in) :: along_x, cyclic
    REAL(kind=DEFAULT_PRECISION), intent(in) :: phase_factor
    REAL(kind=FIELD_PRECISION), dimension(nz, ny, nx), intent(inout) :: tr, ztr, ti, zti
    integer :: i, j, k, p
    REAL(kind=DEFAULT_PRECISION) :: diffr, diffi

    !$acc parallel loop collapse(3) default(present) private(p, diffr, diffi)
    do i=1, nx
      do j=1, ny
        do k=1, nz
          p = offset + merge(i, j, along_x)
          diffr = ztr(k,j,i) - tr(k,j,i)
          diffi = zti(k,j,i) - ti(k,j,i)
          if (cyclic) then
            tr(k,j,i) = COS( phase_factor * p )
            ti(k,j,i) = SIN( phase_factor * p )
          else
            tr(k,j,i) = p
            ti(k,j,i) = p
          end if
          ztr(k,j,i) = tr(k,j,i) + diffr
          zti(k,j,i) = ti(k,j,i) + diffi
        end do
      end do
    end do
  end subroutine reset_pair

  !> The height tracer: level index k-1 at every point, or with use_zn the height zn(k) on the interior columns ys..ye,
  !! xs..xe (the halo columns keep their values); then ztracer = tracer + the old ztracer - tracer everywhere
  subroutine reset_height(nz, ny, nx, ys, ye, xs, xe, use_zn, zn, tr, ztr)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    logical, intent(in) :: use_zn
    REAL(kind=DEFAULT_PRECISION), dimension(nz), intent(in) :: zn
    REAL(kind=FIELD_PRECISION), dimension(nz, ny, nx), intent(inout) :: tr, ztr
    integer :: i, j, k
    REAL(kind=DEFAULT_PRECISION) :: diff

    !$acc parallel loop collapse(3) default(present) private(diff)
    do i=1, nx
      do j=1, ny
        do k=1, nz
          diff = ztr(k,j,i) - tr(k,j,i)
          if (.not. use_zn) then
            tr(k,j,i) = k - 1
          else if (j >= ys .and. j <= ye .and. i >= xs .and. i <= xe) then
            tr(k,j,i) = zn(k)
          end if
          ztr(k,j,i) = tr(k,j,i) + diff
        end do
      end do
    end do
  end subroutine reset_height

  !> Clears the fluxes that the (CPU) TVD advection carries from one column to the next for this field
  subroutine reset_advection_fields(field)
    type(prognostic_field_type), intent(inout) :: field
    if (allocated(field%flux_previous_y)) field%flux_previous_y(:) = 0.0_DEFAULT_PRECISION
    if (allocated(field%flux_y_buffer)) field%flux_y_buffer(:) = 0.0_DEFAULT_PRECISION
    if (allocated(field%flux_previous_x)) field%flux_previous_x(:,:) = 0.0_DEFAULT_PRECISION
  end subroutine reset_advection_fields
  
  !> Get tracer options.
  !! @param current_state The current model state
  subroutine get_tracer_options(current_state)
    type(model_state_type), intent(inout), target :: current_state
    integer :: i_tracer
    current_state%n_tracers = 0
    current_state%traj_tracer_index = 0
    current_state%n_radioactive_tracers = 0    
    tracers_enabled = options_get_logical(current_state%options_database, "tracers_enabled")
    
    if (tracers_enabled) then
    
      call log_master_log(LOG_INFO, "Tracers enabled.")
    
      trajectories_enabled  = options_get_logical(current_state%options_database, "trajectories_enabled")
      if (trajectories_enabled) then
        call log_master_log(LOG_INFO, "Trajectories enabled.")    
        current_state%n_tracers = 5
        current_state%traj_tracer_index = 1
        ! Obtain the output traj_interval value
        traj_interval = nint(options_get_real(current_state%options_database, &
                             options_get_string(current_state%options_database,"traj_interval")))
      end if ! trajectories_enabled
      
      radioactive_tracers_enabled   = options_get_logical(current_state%options_database, "radioactive_tracers_enabled")

      if (radioactive_tracers_enabled) then
      
        call log_master_log(LOG_INFO, "Radioactive Tracers enabled.")    
        current_state%n_radioactive_tracers = options_get_integer(current_state%options_database, "n_radioactive_tracers")

        if (current_state%n_radioactive_tracers > 0) then
        
          current_state%radioactive_tracer_index = current_state%n_tracers + 1
          current_state%n_tracers = current_state%n_tracers + current_state%n_radioactive_tracers    
        
          allocate(current_state%tracer_decay_rate(current_state%n_radioactive_tracers))
          call options_get_real_array(current_state%options_database,"tracer_decay_rate",current_state%tracer_decay_rate)
          allocate(current_state%tracer_surf_bc_opt(current_state%n_radioactive_tracers))
          current_state%tracer_surf_bc_opt(:) = 0
          call options_get_integer_array(current_state%options_database, "tracer_surface_bc_option", &
            current_state%tracer_surf_bc_opt)          
          allocate(current_state%tracer_surf_bc(current_state%n_radioactive_tracers))
          call options_get_real_array(current_state%options_database,"tracer_surface_bc",current_state%tracer_surf_bc)
          if (current_state%parallel%my_rank == 0 ) then
            do i_tracer = 1,current_state%n_radioactive_tracers
              call log_master_log(LOG_INFO, "Tracer "//trim(conv_to_string(i_tracer))// &
                " decay rate = "//trim(conv_to_string(current_state%tracer_decay_rate(i_tracer),5))// &
                " surface bc type = "//trim(conv_to_string(current_state%tracer_surf_bc_opt(i_tracer)))// &
                " surface bc value = "//trim(conv_to_string(current_state%tracer_surf_bc(i_tracer),5)))
              if (current_state%tracer_surf_bc_opt(i_tracer) < 0 .or. current_state%tracer_surf_bc_opt(i_tracer) > 2) then
                call log_master_log(LOG_ERROR, "Radioactive tracer with illegal surface bc option.")          
              end if
            end do
          end if
        else
        
            call log_master_log(LOG_ERROR, "Cannot run with less than 1 radioactive tracer with radioactive tracers enabled")          
   
        end if ! n_radioactive_tracers > 0
                  
      end if ! radioactive_tracers_enabled
      
      if (current_state%n_tracers <= 0) then
        call log_master_log(LOG_ERROR, "Cannot run with less than 1 tracer with Tracers enabled")
      end if      
                    
    end if ! tracers_enabled   
  end subroutine get_tracer_options 
  
  function get_tracer_name(i, traj_tracer_index, radioactive_tracer_index, n_radioactive_tracers, n_tracers)
    integer, intent(in) :: i, traj_tracer_index, radioactive_tracer_index, n_radioactive_tracers, n_tracers
    character(len=STRING_LENGTH) :: get_tracer_name
    character(len=2), dimension(5), parameter :: traj_name = ["xr","xi","yr","yi","zr"] 
    if (traj_tracer_index .gt. 0 .and. i .lt. (traj_tracer_index+5)) then
      get_tracer_name = "traj_"//traj_name(i - traj_tracer_index + 1)
    else if (n_radioactive_tracers .gt. 0 .and. i .ge. radioactive_tracer_index .and. &
             i .lt. (radioactive_tracer_index + n_radioactive_tracers)) then
      get_tracer_name = "rad"//trim(conv_to_string(i-radioactive_tracer_index+1))
    else
      get_tracer_name = "_"//trim(conv_to_string(i))
    end if
  end function get_tracer_name
  
end module tracers_mod
