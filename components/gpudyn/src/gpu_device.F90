!> Device selection for the GPU path: one GPU per MONC rank, device = node-local rank mod number of devices.
!! Called by every component that touches the device in its initialisation (the GPU FFT solver is initialised
!! before gpu_dyn in MONC's initialisation order), so it must come first; later calls do nothing.
module gpu_device_mod
  use state_mod, only : model_state_type
  implicit none
  private
  logical, save :: selected=.false.
  public gpu_select_device
contains

  !> One GPU per MONC rank: device = node-local rank mod number of devices (CM1 pattern)
  subroutine gpu_select_device(current_state)
#ifdef _OPENACC
    use openacc
    use mpi
#endif
    type(model_state_type), target, intent(inout) :: current_state
#ifdef _OPENACC
    integer :: local_comm, local_rank, ndev, ierr, before
    character(len=16) :: env

    if (selected) return
    selected=.true.

    call mpi_comm_split_type(current_state%parallel%monc_communicator, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &
         local_comm, ierr)
    call mpi_comm_rank(local_comm, local_rank, ierr)
    call mpi_comm_free(local_comm, ierr)
    ndev=acc_get_num_devices(acc_device_nvidia)
    if (ndev > 0) then
      ! the device the runtime is already on (managed allocations before this point use it): should equal the
      ! target, i.e. launch with ACC_DEVICE_NUM set per rank (gpu_bind.sh), else device 0 gets every rank's context
      before=acc_get_device_num(acc_device_nvidia)
      call get_environment_variable("ACC_DEVICE_NUM", env)
      call acc_set_device_num(mod(local_rank, ndev), acc_device_nvidia)
      call acc_init(acc_device_nvidia)
      print "(a,i4,a,i3,a,i3,a,i3,a,a)", "gpu_dyn: MONC rank ", current_state%parallel%my_rank, " -> device ", &
           mod(local_rank, ndev), " of ", ndev, " (runtime was on device ", before, "; ACC_DEVICE_NUM=", trim(env)
      if (before /= mod(local_rank, ndev)) print "(a,i4,a)", "gpu_dyn: WARNING rank ", &
           current_state%parallel%my_rank, " used another device before selection (launch with gpu_bind.sh)"
    end if
#endif
  end subroutine gpu_select_device
end module gpu_device_mod
