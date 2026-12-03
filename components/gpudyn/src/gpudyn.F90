!> The gpu_dyn component: registers the whole-field (OpenACC) kernels that replace the timestep callbacks of other
!! components (see model_core/src/components/gpudispatch.F90). It has no timestep callback of its own. Enable with
!! gpu_dyn_enabled=.true. and put it last in initialisation_stage_ordering (kernels read the other components' setup).
module gpudyn_mod
  use monc_component_mod, only : component_descriptor_type
  use state_mod, only : model_state_type
  use gpu_dispatch_mod, only : kernel_entry_type, register_whole_kernel
  use gpu_swapsmooth_mod, only : gpu_swapsmooth_timestep
  implicit none

#ifndef TEST_MODE
  private
#endif

  public gpudyn_get_descriptor
contains

  type(component_descriptor_type) function gpudyn_get_descriptor()
    gpudyn_get_descriptor%name="gpu_dyn"
    gpudyn_get_descriptor%version=0.1
    gpudyn_get_descriptor%initialisation=>initialisation_callback
  end function gpudyn_get_descriptor

  subroutine initialisation_callback(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    type(kernel_entry_type) :: e

    call select_device(current_state)
    e%name="swap_smooth"; e%ptr => gpu_swapsmooth_timestep; call register_whole_kernel(e)
  end subroutine initialisation_callback

  !> One GPU per MONC rank: device = node-local rank mod number of devices (CM1 pattern)
  subroutine select_device(current_state)
#ifdef _OPENACC
    use openacc
    use mpi
#endif
    type(model_state_type), target, intent(inout) :: current_state
#ifdef _OPENACC
    integer :: local_comm, local_rank, ndev, ierr

    call mpi_comm_split_type(current_state%parallel%monc_communicator, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &
         local_comm, ierr)
    call mpi_comm_rank(local_comm, local_rank, ierr)
    call mpi_comm_free(local_comm, ierr)
    ndev=acc_get_num_devices(acc_device_nvidia)
    if (ndev > 0) then
      call acc_set_device_num(mod(local_rank, ndev), acc_device_nvidia)
      call acc_init(acc_device_nvidia)
      print "(a,i4,a,i3,a,i3)", "gpu_dyn: MONC rank ", current_state%parallel%my_rank, " -> device ", &
           mod(local_rank, ndev), " of ", ndev
    end if
#endif
  end subroutine select_device
end module gpudyn_mod
