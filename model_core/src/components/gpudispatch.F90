!> Dispatch of timestep callbacks to whole-field (GPU) kernels, for the GPU port.
!!
!! A component's timestep callback can have a whole-field replacement ("kernel"), registered by name with
!! register_whole_kernel (the gpu_dyn component does this at initialisation). For each component, the options
!! choose how it runs:
!!   gpu_components  = list of component names (or "all"): run the registered kernel instead of the callback
!!   twin_components = list (or "all"): run the CPU callback and the kernel on the same input state and compare
!!                     (see twin_mod); twin_keep=cpu|gpu chooses which result continues (default cpu)
!! Components with no registered kernel always run their CPU callback.
!!   sample_only_components = list: diagnostics components that are skipped on steps that are not diagnostic
!!                     sample steps when only_compute_on_sample_timestep=.true. (several, e.g. profile_diagnostics,
!!                     do not check the flag themselves and would otherwise read the fields on the host every step).
!!                     Default: the diagnostics components below; "none" for an empty list.
module gpu_dispatch_mod
  use datadefn_mod, only : STRING_LENGTH
  use monc_component_mod, only : component_timestep
  use collections_mod, only : hashmap_type
  use optionsdatabase_mod, only : options_has_key, options_get_string, options_get_array_size, options_get_integer
  use logging_mod, only : LOG_INFO, LOG_ERROR, log_master_log
  implicit none

#ifndef TEST_MODE
  private
#endif

  integer, parameter, public :: DISPATCH_CPU=0, DISPATCH_GPU=1, DISPATCH_TWIN=2
  integer, parameter :: MAX_KERNELS=64

  !> A named timestep procedure: a registered kernel, or a cached CPU callback of a group
  type, public :: kernel_entry_type
    character(len=STRING_LENGTH) :: name
    procedure(component_timestep), nopass, pointer :: ptr => null()
  end type kernel_entry_type

  type(kernel_entry_type), save :: kernels(MAX_KERNELS)
  integer, save :: nkernels=0
  character(len=STRING_LENGTH), dimension(:), allocatable, save :: gpu_list, twin_list, sample_only_list
  character(len=*), parameter :: DEFAULT_SAMPLE_ONLY = "profile_diagnostics scalar_diagnostics " // &
       "subgrid_profile_diagnostics flux_budget diagnostics_3d conditional_diagnostics_column " // &
       "conditional_diagnostics_whole casim_profile_dgs pdf_analysis"

  logical, save :: dispatch_initialised=.false.
  integer, save :: twin_start_step=0, twin_every=1

  public register_whole_kernel, get_whole_kernel, dispatch_mode, init_dispatch, dispatch_active, is_sample_only
contains

  !> Reads gpu_components and twin_components from the options database
  subroutine init_dispatch(options_database)
    type(hashmap_type), intent(inout) :: options_database

    call read_list(options_database, "gpu_components", gpu_list)
    call read_list(options_database, "twin_components", twin_list)
    if (options_has_key(options_database, "sample_only_components")) then
      call read_list(options_database, "sample_only_components", sample_only_list)
    else
      call split_words(DEFAULT_SAMPLE_ONLY, sample_only_list)
    end if
    if (options_has_key(options_database, "twin_start_step")) &
         twin_start_step=options_get_integer(options_database, "twin_start_step")
    if (options_has_key(options_database, "twin_every")) twin_every=options_get_integer(options_database, "twin_every")
    dispatch_initialised=.true.
  end subroutine init_dispatch

  !> Whether any component may run other than as its CPU callback
  logical function dispatch_active()
    dispatch_active=size(gpu_list) > 0 .or. size(twin_list) > 0
  end function dispatch_active

  subroutine read_list(options_database, key, list)
    type(hashmap_type), intent(inout) :: options_database
    character(len=*), intent(in) :: key
    character(len=STRING_LENGTH), dimension(:), allocatable, intent(inout) :: list
    integer :: n, i

    if (allocated(list)) deallocate(list)
    if (options_has_key(options_database, key//"a_size")) then
      n=options_get_array_size(options_database, key)
      allocate(list(n))
      do i=1, n
        list(i)=options_get_string(options_database, key, i)
      end do
    else if (options_has_key(options_database, key)) then
      allocate(list(1))
      list(1)=options_get_string(options_database, key)
      if (len_trim(list(1)) == 0) then
        deallocate(list); allocate(list(0))
      end if
    else
      allocate(list(0))
    end if
  end subroutine read_list

  !> Registers a whole-field replacement for the timestep callback of the named component
  subroutine register_whole_kernel(entry)
    type(kernel_entry_type), intent(in) :: entry

    if (nkernels == MAX_KERNELS) call log_master_log(LOG_ERROR, "Too many whole-field kernels")
    nkernels=nkernels+1
    kernels(nkernels)%name=entry%name
    kernels(nkernels)%ptr => entry%ptr
    call log_master_log(LOG_INFO, "Whole-field kernel registered for "//trim(entry%name))
  end subroutine register_whole_kernel

  !> Looks up the kernel of a component
  logical function get_whole_kernel(name, entry)
    character(len=*), intent(in) :: name
    type(kernel_entry_type), intent(out) :: entry
    integer :: i

    get_whole_kernel=.false.
    do i=1, nkernels
      if (trim(kernels(i)%name) == trim(name)) then
        entry%name=kernels(i)%name
        entry%ptr => kernels(i)%ptr
        get_whole_kernel=.true.
        return
      end if
    end do
  end function get_whole_kernel

  !> How the named component runs: DISPATCH_CPU, DISPATCH_GPU or DISPATCH_TWIN. Twin components run as twins
  !! only from twin_start_step and every twin_every steps; on other steps as GPU kernels if also in gpu_components,
  !! else as their CPU callback.
  integer function dispatch_mode(name, timestep)
    character(len=*), intent(in) :: name
    integer, intent(in) :: timestep
    type(kernel_entry_type) :: entry

    dispatch_mode=DISPATCH_CPU
    if (.not. dispatch_initialised) return
    if (.not. get_whole_kernel(name, entry)) return
    if (in_list(twin_list, name) .and. timestep >= twin_start_step .and. mod(timestep, max(twin_every, 1)) == 0) then
      dispatch_mode=DISPATCH_TWIN
    else if (in_list(gpu_list, name)) then
      dispatch_mode=DISPATCH_GPU
    end if
  end function dispatch_mode

  !> Whether the named component only needs to run on diagnostic sample steps
  logical function is_sample_only(name)
    character(len=*), intent(in) :: name
    integer :: i
    is_sample_only=.false.
    if (.not. allocated(sample_only_list)) return
    do i=1, size(sample_only_list)
      if (trim(sample_only_list(i)) == trim(name)) then
        is_sample_only=.true.
        return
      end if
    end do
  end function is_sample_only

  subroutine split_words(s, list)
    character(len=*), intent(in) :: s
    character(len=STRING_LENGTH), dimension(:), allocatable, intent(inout) :: list
    integer :: i, n, j0
    character(len=STRING_LENGTH) :: words(32)
    n=0; j0=0
    do i=1, len(s)+1
      if (i > len(s)) then
        if (j0 > 0) then; n=n+1; words(n)=s(j0:i-1); end if
      else if (s(i:i) == " ") then
        if (j0 > 0) then; n=n+1; words(n)=s(j0:i-1); j0=0; end if
      else if (j0 == 0) then
        j0=i
      end if
    end do
    if (allocated(list)) deallocate(list)
    allocate(list(n)); list=words(1:n)
  end subroutine split_words

  logical function in_list(list, name)
    character(len=STRING_LENGTH), dimension(:), intent(in) :: list
    character(len=*), intent(in) :: name
    integer :: i

    in_list=.false.
    do i=1, size(list)
      if (trim(list(i)) == "all" .or. trim(list(i)) == trim(name)) then
        in_list=.true.
        return
      end if
    end do
  end function in_list
end module gpu_dispatch_mod
