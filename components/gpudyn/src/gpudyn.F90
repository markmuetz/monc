!> The gpu_dyn component: registers the whole-field (OpenACC) kernels that replace the timestep callbacks of other
!! components (see model_core/src/components/gpudispatch.F90). It has no timestep callback of its own. Enable with
!! gpu_dyn_enabled=.true. and put it last in initialisation_stage_ordering (kernels read the other components' setup).
module gpudyn_mod
  use monc_component_mod, only : component_descriptor_type
  use state_mod, only : model_state_type
  use gpu_dispatch_mod, only : kernel_entry_type, register_whole_kernel
  use gpu_swapsmooth_mod, only : gpu_swapsmooth_timestep
  use gpu_pointwise_mod, only : gpu_clearsourceterms_timestep, gpu_buoyancy_timestep, gpu_coriolis_timestep, &
       gpu_damping_timestep, gpu_pstep_timestep, gpu_stepfields_timestep
  use gpu_physics_mod, only : gpu_forcing_timestep, gpu_simplecloud_timestep
  use gpu_misc_mod, only : gpu_lowbc_timestep, gpu_diverr_timestep, gpu_meanprofiles_timestep, &
       gpu_thadvection_timestep, gpu_psrce_timestep
  use gpu_lowerbc_mod, only : gpu_lowerbc_timestep
  use gpu_smagorinsky_mod, only : gpu_smagorinsky_timestep
  use gpu_viscdiff_mod, only : gpu_viscosity_timestep, gpu_diffusion_timestep
  use gpu_pwadvection_mod, only : gpu_pwadvection_timestep
  use gpu_tvdadvection_mod, only : gpu_tvdadvection_timestep
  use gpu_halo_mod, only : gpu_haloswapper_timestep
  use gpu_fft_mod, only : gpu_fft_available, gpu_fftsolver_timestep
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
    e%name="clearsourceterms"; e%ptr => gpu_clearsourceterms_timestep; call register_whole_kernel(e)
    e%name="buoyancy"; e%ptr => gpu_buoyancy_timestep; call register_whole_kernel(e)
    e%name="coriolis"; e%ptr => gpu_coriolis_timestep; call register_whole_kernel(e)
    e%name="damping"; e%ptr => gpu_damping_timestep; call register_whole_kernel(e)
    e%name="pstep"; e%ptr => gpu_pstep_timestep; call register_whole_kernel(e)
    e%name="stepfields"; e%ptr => gpu_stepfields_timestep; call register_whole_kernel(e)
    e%name="forcing"; e%ptr => gpu_forcing_timestep; call register_whole_kernel(e)
    e%name="simplecloud"; e%ptr => gpu_simplecloud_timestep; call register_whole_kernel(e)
    e%name="set_consistent_lowbc"; e%ptr => gpu_lowbc_timestep; call register_whole_kernel(e)
    e%name="diverr"; e%ptr => gpu_diverr_timestep; call register_whole_kernel(e)
    e%name="mean_profiles"; e%ptr => gpu_meanprofiles_timestep; call register_whole_kernel(e)
    e%name="lower_bc"; e%ptr => gpu_lowerbc_timestep; call register_whole_kernel(e)
    e%name="smagorinsky"; e%ptr => gpu_smagorinsky_timestep; call register_whole_kernel(e)
    e%name="viscosity"; e%ptr => gpu_viscosity_timestep; call register_whole_kernel(e)
    e%name="diffusion"; e%ptr => gpu_diffusion_timestep; call register_whole_kernel(e)
    e%name="th_advection"; e%ptr => gpu_thadvection_timestep; call register_whole_kernel(e)
    e%name="pw_advection"; e%ptr => gpu_pwadvection_timestep; call register_whole_kernel(e)
    e%name="tvd_advection"; e%ptr => gpu_tvdadvection_timestep; call register_whole_kernel(e)
    e%name="halo_swapper"; e%ptr => gpu_haloswapper_timestep; call register_whole_kernel(e)
    e%name="psrce"; e%ptr => gpu_psrce_timestep; call register_whole_kernel(e)
    if (gpu_fft_available()) then
      e%name="fftsolver"; e%ptr => gpu_fftsolver_timestep; call register_whole_kernel(e)
    end if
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
