!> The gpu_dyn component: registers the whole-field (OpenACC) kernels that replace the timestep callbacks of other
!! components (see model_core/src/components/gpudispatch.F90). It has no timestep callback of its own. Enable with
!! gpu_dyn_enabled=.true. and put it last in initialisation_stage_ordering (kernels read the other components' setup).
module gpudyn_mod
  use monc_component_mod, only : component_descriptor_type
  use state_mod, only : model_state_type
  use gpu_dispatch_mod, only : kernel_entry_type, register_whole_kernel
  use gpu_swapsmooth_mod, only : gpu_swapsmooth_timestep
  use gpu_pointwise_mod, only : gpu_clearsourceterms_timestep, exact_column_sums
  use optionsdatabase_mod, only : options_has_key, options_get_logical
  use gpu_physics_mod, only : gpu_tracers_timestep, gpu_ideal_squall_timestep
  use gpu_misc_mod, only : gpu_lowbc_timestep, gpu_diverr_timestep, gpu_meanprofiles_timestep, gpu_psrce_timestep
  use gpu_lowerbc_mod, only : gpu_lowerbc_timestep
  use gpu_smagorinsky_mod, only : gpu_smagorinsky_timestep
  use gpu_halo_mod, only : gpu_haloswapper_timestep
  ! the dynamics kernels with their tendency diagnostics (filled on sample steps)
  use gpu_tendency_mod, only : gpu_tend_buoyancy_timestep, gpu_tend_coriolis_timestep, gpu_tend_damping_timestep, &
       gpu_tend_pstep_timestep, gpu_tend_forcing_timestep, gpu_tend_simplecloud_timestep, gpu_tend_viscosity_timestep, &
       gpu_tend_diffusion_timestep, gpu_tend_thadvection_timestep, gpu_tend_pwadvection_timestep, &
       gpu_tend_tvdadvection_timestep, gpu_tend_stepfields_timestep, &
       gpu_tend_lwrad_exponential_timestep
  use gpu_fft_mod, only : gpu_fft_available, gpu_fftsolver_timestep
  use gpu_device_mod, only : gpu_select_device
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

    call gpu_select_device(current_state)
    if (options_has_key(current_state%options_database, "gpu_exact_means")) &
         exact_column_sums=options_get_logical(current_state%options_database, "gpu_exact_means")
    ! Only the iobridge and diag_writer read only_compute_on_sample_timestep. Without either, the state default
    ! (.false.) makes every step a sample step, and the tendency diagnostics (column sums over the whole domain)
    ! would run every step for no reader. Honour the option here too: with nothing sampling, no step is a sample step.
    if (options_has_key(current_state%options_database, "only_compute_on_sample_timestep")) &
         current_state%only_compute_on_sample_timestep=options_get_logical(current_state%options_database, &
         "only_compute_on_sample_timestep")
    e%name="swap_smooth"; e%ptr => gpu_swapsmooth_timestep; call register_whole_kernel(e)
    e%name="clearsourceterms"; e%ptr => gpu_clearsourceterms_timestep; call register_whole_kernel(e)
    e%name="buoyancy"; e%ptr => gpu_tend_buoyancy_timestep; call register_whole_kernel(e)
    e%name="coriolis"; e%ptr => gpu_tend_coriolis_timestep; call register_whole_kernel(e)
    e%name="damping"; e%ptr => gpu_tend_damping_timestep; call register_whole_kernel(e)
    e%name="pstep"; e%ptr => gpu_tend_pstep_timestep; call register_whole_kernel(e)
    e%name="stepfields"; e%ptr => gpu_tend_stepfields_timestep; call register_whole_kernel(e)
    e%name="forcing"; e%ptr => gpu_tend_forcing_timestep; call register_whole_kernel(e)
    e%name="simplecloud"; e%ptr => gpu_tend_simplecloud_timestep; call register_whole_kernel(e)
    e%name="lwrad_exponential"; e%ptr => gpu_tend_lwrad_exponential_timestep; call register_whole_kernel(e)
    e%name="tracers"; e%ptr => gpu_tracers_timestep; call register_whole_kernel(e)
    e%name="ideal_squall"; e%ptr => gpu_ideal_squall_timestep; call register_whole_kernel(e)
    e%name="set_consistent_lowbc"; e%ptr => gpu_lowbc_timestep; call register_whole_kernel(e)
    e%name="diverr"; e%ptr => gpu_diverr_timestep; call register_whole_kernel(e)
    e%name="mean_profiles"; e%ptr => gpu_meanprofiles_timestep; call register_whole_kernel(e)
    e%name="lower_bc"; e%ptr => gpu_lowerbc_timestep; call register_whole_kernel(e)
    e%name="smagorinsky"; e%ptr => gpu_smagorinsky_timestep; call register_whole_kernel(e)
    e%name="viscosity"; e%ptr => gpu_tend_viscosity_timestep; call register_whole_kernel(e)
    e%name="diffusion"; e%ptr => gpu_tend_diffusion_timestep; call register_whole_kernel(e)
    e%name="th_advection"; e%ptr => gpu_tend_thadvection_timestep; call register_whole_kernel(e)
    e%name="pw_advection"; e%ptr => gpu_tend_pwadvection_timestep; call register_whole_kernel(e)
    e%name="tvd_advection"; e%ptr => gpu_tend_tvdadvection_timestep; call register_whole_kernel(e)
    e%name="halo_swapper"; e%ptr => gpu_haloswapper_timestep; call register_whole_kernel(e)
    e%name="psrce"; e%ptr => gpu_psrce_timestep; call register_whole_kernel(e)
    if (gpu_fft_available()) then
      e%name="fftsolver"; e%ptr => gpu_fftsolver_timestep; call register_whole_kernel(e)
    end if
  end subroutine initialisation_callback

end module gpudyn_mod
