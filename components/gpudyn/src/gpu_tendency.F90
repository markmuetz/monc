!> Tendency diagnostics of the dynamics components on the GPU path.
!!
!! On diagnostic sample steps each CPU callback saves the source terms of its column before its work and stores the
!! change after it: tend_3d_<f> (the component's tendency of field f) and its horizontal sum tend_pr_tot_<f>, which
!! the component publishes (tend_<f>_<component>_3d_local, ..._profile_total_local). The GPU kernels do not. Here
!! each such kernel is wrapped: on sample steps the same two stages run over the whole field, on the component's
!! own arrays, so the published fields are filled as on the CPU; on other steps the kernel runs alone. Profiles
!! are summed column by column in MONC's column order (x outer, y inner), so in nofma builds they are
!! bit-identical to the CPU's. Damping's TKE tendency profile, pstep's (from the change of z<f>) and stepfields' total
!! tendencies (the source terms after all components) follow their originals.
!! Fields: u, v, w, th, the q fields by their state indices (vapour, liquid, ice, rain, snow, graupel), and tabs
!! (th times rprefrcp).
module gpu_tendency_mod
  use state_mod, only : model_state_type
  use datadefn_mod, only : DEFAULT_PRECISION, FIELD_PRECISION
  use state_mod, only : CENTRED_STEPPING
  use gpu_pointwise_mod, only : exact_column_sums, column_part, column_part_scratch, sum_column_parts
  use gpu_pointwise_mod, only : grid_dims, gpu_stepfields_timestep, gpu_buoyancy_timestep, gpu_coriolis_timestep, gpu_damping_timestep, &
       gpu_pstep_timestep
  use gpu_physics_mod, only : gpu_forcing_timestep, gpu_simplecloud_timestep, gpu_lwrad_exponential_timestep
  use gpu_viscdiff_mod, only : gpu_viscosity_timestep, gpu_diffusion_timestep
  use gpu_misc_mod, only : gpu_thadvection_timestep
  use gpu_pwadvection_mod, only : gpu_pwadvection_timestep
  use gpu_tvdadvection_mod, only : gpu_tvdadvection_timestep
  implicit none
  private

  integer, parameter :: BEFORE=1, AFTER=2
  integer, parameter :: F_U=1, F_V=2, F_W=3, F_TH=4, F_QV=5, F_QL=6, F_QI=7, F_QR=8, F_QS=9, F_QG=10, F_TABS=11

  public gpu_tend_buoyancy_timestep, gpu_tend_coriolis_timestep, gpu_tend_damping_timestep, &
       gpu_tend_pstep_timestep, gpu_tend_forcing_timestep, gpu_tend_simplecloud_timestep, &
       gpu_tend_viscosity_timestep, gpu_tend_diffusion_timestep, gpu_tend_thadvection_timestep, &
       gpu_tend_pwadvection_timestep, gpu_tend_tvdadvection_timestep, &
       gpu_tend_stepfields_timestep, gpu_tend_lwrad_exponential_timestep
contains

  ! ---------------------------------------------------------------------------------------------- wrapped kernels
  subroutine gpu_tend_buoyancy_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    if (current_state%diagnostic_sample_timestep) call buoyancy_tendencies(current_state, BEFORE)
    call gpu_buoyancy_timestep(current_state)
    if (current_state%diagnostic_sample_timestep) call buoyancy_tendencies(current_state, AFTER)
  end subroutine gpu_tend_buoyancy_timestep

  subroutine gpu_tend_coriolis_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    if (current_state%diagnostic_sample_timestep) call coriolis_tendencies(current_state, BEFORE)
    call gpu_coriolis_timestep(current_state)
    if (current_state%diagnostic_sample_timestep) call coriolis_tendencies(current_state, AFTER)
  end subroutine gpu_tend_coriolis_timestep

  subroutine gpu_tend_damping_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    if (current_state%diagnostic_sample_timestep) call damping_tendencies(current_state, BEFORE)
    call gpu_damping_timestep(current_state)
    if (current_state%diagnostic_sample_timestep) call damping_tendencies(current_state, AFTER)
  end subroutine gpu_tend_damping_timestep

  subroutine gpu_tend_pstep_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    if (current_state%diagnostic_sample_timestep) call pstep_tendencies(current_state, BEFORE)
    call gpu_pstep_timestep(current_state)
    if (current_state%diagnostic_sample_timestep) call pstep_tendencies(current_state, AFTER)
  end subroutine gpu_tend_pstep_timestep

  subroutine gpu_tend_forcing_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    if (current_state%diagnostic_sample_timestep) call forcing_tendencies(current_state, BEFORE)
    call gpu_forcing_timestep(current_state)
    if (current_state%diagnostic_sample_timestep) call forcing_tendencies(current_state, AFTER)
  end subroutine gpu_tend_forcing_timestep

  subroutine gpu_tend_simplecloud_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    if (current_state%diagnostic_sample_timestep) call simplecloud_tendencies(current_state, BEFORE)
    call gpu_simplecloud_timestep(current_state)
    if (current_state%diagnostic_sample_timestep) call simplecloud_tendencies(current_state, AFTER)
  end subroutine gpu_tend_simplecloud_timestep

  subroutine gpu_tend_viscosity_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    if (current_state%diagnostic_sample_timestep) call viscosity_tendencies(current_state, BEFORE)
    call gpu_viscosity_timestep(current_state)
    if (current_state%diagnostic_sample_timestep) call viscosity_tendencies(current_state, AFTER)
  end subroutine gpu_tend_viscosity_timestep

  subroutine gpu_tend_diffusion_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    if (current_state%diagnostic_sample_timestep) call diffusion_tendencies(current_state, BEFORE)
    call gpu_diffusion_timestep(current_state)
    if (current_state%diagnostic_sample_timestep) call diffusion_tendencies(current_state, AFTER)
  end subroutine gpu_tend_diffusion_timestep

  subroutine gpu_tend_thadvection_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    if (current_state%diagnostic_sample_timestep) call thadvection_tendencies(current_state, BEFORE)
    call gpu_thadvection_timestep(current_state)
    if (current_state%diagnostic_sample_timestep) call thadvection_tendencies(current_state, AFTER)
  end subroutine gpu_tend_thadvection_timestep

  subroutine gpu_tend_pwadvection_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    if (current_state%diagnostic_sample_timestep) call pwadvection_tendencies(current_state, BEFORE)
    call gpu_pwadvection_timestep(current_state)
    if (current_state%diagnostic_sample_timestep) call pwadvection_tendencies(current_state, AFTER)
  end subroutine gpu_tend_pwadvection_timestep

  subroutine gpu_tend_tvdadvection_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    if (current_state%diagnostic_sample_timestep) call tvdadvection_tendencies(current_state, BEFORE)
    call gpu_tvdadvection_timestep(current_state)
    if (current_state%diagnostic_sample_timestep) call tvdadvection_tendencies(current_state, AFTER)
  end subroutine gpu_tend_tvdadvection_timestep

  subroutine gpu_tend_lwrad_exponential_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    call gpu_lwrad_exponential_timestep(current_state)   ! keeps the heating in lwrad's tend_3d_th on sample steps
    if (current_state%diagnostic_sample_timestep) call lwrad_tendencies(current_state)
  end subroutine gpu_tend_lwrad_exponential_timestep

  subroutine gpu_tend_stepfields_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    if (current_state%diagnostic_sample_timestep) call stepfields_tendencies(current_state, BEFORE)
    call gpu_stepfields_timestep(current_state)
    if (current_state%diagnostic_sample_timestep) call stepfields_tendencies(current_state, AFTER)
  end subroutine gpu_tend_stepfields_timestep

  ! ---------------------------------------------------------------------------------------------- per component
  subroutine buoyancy_tendencies(current_state, stage)
    use buoyancy_mod, only : l_tend_3d_w, tend_3d_w, l_tend_pr_tot_w, tend_pr_tot_w
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: stage
    call field_tendency(current_state, stage, F_W, l_tend_3d_w, tend_3d_w, l_tend_pr_tot_w, tend_pr_tot_w)
  end subroutine buoyancy_tendencies

  subroutine coriolis_tendencies(current_state, stage)
    use coriolis_mod, only : l_tend_3d_u, tend_3d_u, l_tend_pr_tot_u, tend_pr_tot_u, l_tend_3d_v, tend_3d_v, &
         l_tend_pr_tot_v, tend_pr_tot_v
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: stage
    call field_tendency(current_state, stage, F_U, l_tend_3d_u, tend_3d_u, l_tend_pr_tot_u, tend_pr_tot_u)
    call field_tendency(current_state, stage, F_V, l_tend_3d_v, tend_3d_v, l_tend_pr_tot_v, tend_pr_tot_v)
  end subroutine coriolis_tendencies

  subroutine damping_tendencies(current_state, stage)
    use damping_mod, only : l_tend_3d_u, tend_3d_u, l_tend_pr_tot_u, tend_pr_tot_u, l_tend_3d_v, tend_3d_v, &
         l_tend_pr_tot_v, tend_pr_tot_v, l_tend_3d_w, tend_3d_w, l_tend_pr_tot_w, tend_pr_tot_w, l_tend_3d_th, &
         tend_3d_th, l_tend_pr_tot_th, tend_pr_tot_th, l_tend_3d_qv, tend_3d_qv, l_tend_pr_tot_qv, &
         tend_pr_tot_qv, l_tend_3d_ql, tend_3d_ql, l_tend_pr_tot_ql, tend_pr_tot_ql, l_tend_3d_qi, tend_3d_qi, &
         l_tend_pr_tot_qi, tend_pr_tot_qi, l_tend_3d_qr, tend_3d_qr, l_tend_pr_tot_qr, tend_pr_tot_qr, &
         l_tend_3d_qs, tend_3d_qs, l_tend_pr_tot_qs, tend_pr_tot_qs, l_tend_3d_qg, tend_3d_qg, l_tend_pr_tot_qg, &
         tend_pr_tot_qg, l_tend_3d_tabs, tend_3d_tabs, l_tend_pr_tot_tabs, tend_pr_tot_tabs, l_tend_pr_tot_tke, &
         tend_pr_tot_tke
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: stage
    call field_tendency(current_state, stage, F_U, l_tend_3d_u, tend_3d_u, l_tend_pr_tot_u, tend_pr_tot_u)
    call field_tendency(current_state, stage, F_V, l_tend_3d_v, tend_3d_v, l_tend_pr_tot_v, tend_pr_tot_v)
    call field_tendency(current_state, stage, F_W, l_tend_3d_w, tend_3d_w, l_tend_pr_tot_w, tend_pr_tot_w)
    call field_tendency(current_state, stage, F_TH, l_tend_3d_th, tend_3d_th, l_tend_pr_tot_th, tend_pr_tot_th)
    call field_tendency(current_state, stage, F_QV, l_tend_3d_qv, tend_3d_qv, l_tend_pr_tot_qv, tend_pr_tot_qv)
    call field_tendency(current_state, stage, F_QL, l_tend_3d_ql, tend_3d_ql, l_tend_pr_tot_ql, tend_pr_tot_ql)
    call field_tendency(current_state, stage, F_QI, l_tend_3d_qi, tend_3d_qi, l_tend_pr_tot_qi, tend_pr_tot_qi)
    call field_tendency(current_state, stage, F_QR, l_tend_3d_qr, tend_3d_qr, l_tend_pr_tot_qr, tend_pr_tot_qr)
    call field_tendency(current_state, stage, F_QS, l_tend_3d_qs, tend_3d_qs, l_tend_pr_tot_qs, tend_pr_tot_qs)
    call field_tendency(current_state, stage, F_QG, l_tend_3d_qg, tend_3d_qg, l_tend_pr_tot_qg, tend_pr_tot_qg)
    call field_tendency(current_state, stage, F_TABS, l_tend_3d_tabs, tend_3d_tabs, l_tend_pr_tot_tabs, &
       tend_pr_tot_tabs)
    if (stage == AFTER .and. l_tend_pr_tot_tke) call damping_tke(current_state, tend_3d_u, tend_3d_v, tend_3d_w, &
         tend_pr_tot_tke)
  end subroutine damping_tendencies

  !> lwrad_exponential.F90: tend_th is the heating (kept by the kernel), tend_tabs that times rprefrcp
  subroutine lwrad_tendencies(current_state)
    use lwrad_exponential_mod, only : l_tend_3d_th, tend_3d_th, l_tend_pr_tot_th, tend_pr_tot_th, l_tend_3d_tabs, &
         tend_3d_tabs, l_tend_pr_tot_tabs, tend_pr_tot_tabs
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe

    if (.not. l_tend_3d_th) return
    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    if (l_tend_3d_tabs) call scale_levels(nz, ye-ys+1, xe-xs+1, tend_3d_th, &
         current_state%global_grid%configuration%vertical%rprefrcp, tend_3d_tabs)
    if (l_tend_pr_tot_th) call column_sums(nz, ye-ys+1, xe-xs+1, tend_3d_th, tend_pr_tot_th)
    if (l_tend_pr_tot_tabs) call column_sums(nz, ye-ys+1, xe-xs+1, tend_3d_tabs, tend_pr_tot_tabs)
  end subroutine lwrad_tendencies

  !> pstep.F90 differs: tend_<f>_pstep (tendp_3d_<f>) is the change of z<f> over the step divided by the step
  !! length, and tend_<f>_total (tend_3d_<f>) the source term before the step plus that
  subroutine pstep_tendencies(current_state, stage)
    use pstep_mod, only : l_tendp_3d_u, tendp_3d_u, l_tendp_pr_tot_u, tendp_pr_tot_u, l_tendp_3d_v, tendp_3d_v, &
         l_tendp_pr_tot_v, tendp_pr_tot_v, l_tendp_3d_w, tendp_3d_w, l_tendp_pr_tot_w, tendp_pr_tot_w, l_tend_3d_u, &
         tend_3d_u, l_tend_pr_tot_u, tend_pr_tot_u, l_tend_3d_v, tend_3d_v, l_tend_pr_tot_v, tend_pr_tot_v, &
         l_tend_3d_w, tend_3d_w, l_tend_pr_tot_w, tend_pr_tot_w
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: stage
    real(kind=DEFAULT_PRECISION) :: ugal, vgal

    ! the original saves z<f> after the Galilean transformation, which the kernel applies
    ugal=0.0_DEFAULT_PRECISION; vgal=0.0_DEFAULT_PRECISION
    if (current_state%galilean_transformation) then
      ugal=current_state%ugal; vgal=current_state%vgal
    end if
    call pressure_tendency(current_state, stage, ugal, l_tendp_3d_u, current_state%zu%data, tendp_3d_u, &
         l_tendp_pr_tot_u, tendp_pr_tot_u, l_tend_3d_u, current_state%su%data, tend_3d_u, l_tend_pr_tot_u, tend_pr_tot_u)
    call pressure_tendency(current_state, stage, vgal, l_tendp_3d_v, current_state%zv%data, tendp_3d_v, &
         l_tendp_pr_tot_v, tendp_pr_tot_v, l_tend_3d_v, current_state%sv%data, tend_3d_v, l_tend_pr_tot_v, tend_pr_tot_v)
    call pressure_tendency(current_state, stage, 0.0_DEFAULT_PRECISION, l_tendp_3d_w, current_state%zw%data, &
         tendp_3d_w, l_tendp_pr_tot_w, tendp_pr_tot_w, l_tend_3d_w, current_state%sw%data, tend_3d_w, l_tend_pr_tot_w, &
         tend_pr_tot_w)
  end subroutine pstep_tendencies

  subroutine pressure_tendency(current_state, stage, gal, l_p3d, zf, p3d, l_pprof, pprof, l_t3d, sf, t3d, l_tprof, &
       tprof)
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: stage
    real(kind=DEFAULT_PRECISION), intent(in) :: gal
    logical, intent(in) :: l_p3d, l_pprof, l_t3d, l_tprof
    real(kind=FIELD_PRECISION), dimension(:,:,:), intent(in) :: zf, sf
    real(kind=DEFAULT_PRECISION), dimension(:,:,:), allocatable, intent(inout) :: p3d, t3d
    real(kind=DEFAULT_PRECISION), dimension(:), allocatable, intent(inout) :: pprof, tprof
    integer :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION) :: dtmtmp

    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    if (stage == BEFORE) then
      if (l_p3d) call save_shifted(nz, ny, nx, ys, ye, xs, xe, zf, gal, p3d)
      if (l_t3d) call save_shifted(nz, ny, nx, ys, ye, xs, xe, sf, 0.0_DEFAULT_PRECISION, t3d)
    else
      dtmtmp=2.0_DEFAULT_PRECISION*merge(current_state%dtm, 0.5_DEFAULT_PRECISION*current_state%dtm, &
           current_state%field_stepping == CENTRED_STEPPING)
      if (l_p3d) call rate_of_change(nz, ny, nx, ys, ye, xs, xe, zf, dtmtmp, p3d)
      if (l_t3d) call add_3d(nz, ye-ys+1, xe-xs+1, p3d, t3d)
      if (l_pprof) call column_sums(nz, ye-ys+1, xe-xs+1, p3d, pprof)
      if (l_tprof) call column_sums(nz, ye-ys+1, xe-xs+1, t3d, tprof)
    end if
  end subroutine pressure_tendency

  !> stepfields.F90: tend_<f>_total is the source term array when the column is visited. Levels 2 up are not changed
  !! by the step. Level 1: the step zeroes it, but the column sweep steps each column one visit late (the last of a
  !! y row at once), so the original sees the source term before the step except in the last row (zero). Here level
  !! 1 is saved before the step and zeroed in the last row.
  subroutine stepfields_tendencies(current_state, stage)
    use stepfields_mod, only : l_tend_3d_th, tend_3d_th, l_tend_pr_tot_th, tend_pr_tot_th, l_tend_3d_qv, tend_3d_qv, &
         l_tend_pr_tot_qv, tend_pr_tot_qv, l_tend_3d_ql, tend_3d_ql, l_tend_pr_tot_ql, tend_pr_tot_ql, l_tend_3d_qi, &
         tend_3d_qi, l_tend_pr_tot_qi, tend_pr_tot_qi, l_tend_3d_qr, tend_3d_qr, l_tend_pr_tot_qr, tend_pr_tot_qr, &
         l_tend_3d_qs, tend_3d_qs, l_tend_pr_tot_qs, tend_pr_tot_qs, l_tend_3d_qg, tend_3d_qg, l_tend_pr_tot_qg, &
         tend_pr_tot_qg, l_tend_3d_tabs, tend_3d_tabs, l_tend_pr_tot_tabs, tend_pr_tot_tabs
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: stage
    call source_now(current_state, stage, F_TH, l_tend_3d_th, tend_3d_th, l_tend_pr_tot_th, tend_pr_tot_th)
    call source_now(current_state, stage, F_QV, l_tend_3d_qv, tend_3d_qv, l_tend_pr_tot_qv, tend_pr_tot_qv)
    call source_now(current_state, stage, F_QL, l_tend_3d_ql, tend_3d_ql, l_tend_pr_tot_ql, tend_pr_tot_ql)
    call source_now(current_state, stage, F_QI, l_tend_3d_qi, tend_3d_qi, l_tend_pr_tot_qi, tend_pr_tot_qi)
    call source_now(current_state, stage, F_QR, l_tend_3d_qr, tend_3d_qr, l_tend_pr_tot_qr, tend_pr_tot_qr)
    call source_now(current_state, stage, F_QS, l_tend_3d_qs, tend_3d_qs, l_tend_pr_tot_qs, tend_pr_tot_qs)
    call source_now(current_state, stage, F_QG, l_tend_3d_qg, tend_3d_qg, l_tend_pr_tot_qg, tend_pr_tot_qg)
    call source_now(current_state, stage, F_TABS, l_tend_3d_tabs, tend_3d_tabs, l_tend_pr_tot_tabs, tend_pr_tot_tabs)
  end subroutine stepfields_tendencies

  !> BEFORE: tend3d = the source term of field f; AFTER: the same from level 2 up, and prof its column sums
  subroutine source_now(current_state, stage, f, l_3d, tend3d, l_prof, prof)
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: stage, f
    logical, intent(in) :: l_3d, l_prof
    real(kind=DEFAULT_PRECISION), dimension(:,:,:), allocatable, intent(inout) :: tend3d
    real(kind=DEFAULT_PRECISION), dimension(:), allocatable, intent(inout) :: prof
    real(kind=FIELD_PRECISION), dimension(:,:,:), pointer :: src
    integer :: nz, ny, nx, ys, ye, xs, xe

    if (.not. l_3d) return
    src => source_field(current_state, f)
    if (.not. associated(src)) return
    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    if (stage == BEFORE) then
      call save_source(nz, ny, nx, ys, ye, xs, xe, src, f == F_TABS, &
           current_state%global_grid%configuration%vertical%rprefrcp, tend3d, 1)
    else
      call save_source(nz, ny, nx, ys, ye, xs, xe, src, f == F_TABS, &
           current_state%global_grid%configuration%vertical%rprefrcp, tend3d, 2)
      call zero_level1_last_row(nz, ye-ys+1, xe-xs+1, tend3d)
      if (l_prof) call column_sums(nz, ye-ys+1, xe-xs+1, tend3d, prof)
    end if
  end subroutine source_now

  subroutine forcing_tendencies(current_state, stage)
    use forcing_mod, only : l_tend_3d_u, tend_3d_u, l_tend_pr_tot_u, tend_pr_tot_u, l_tend_3d_v, tend_3d_v, &
         l_tend_pr_tot_v, tend_pr_tot_v, l_tend_3d_th, tend_3d_th, l_tend_pr_tot_th, tend_pr_tot_th, &
         l_tend_3d_qv, tend_3d_qv, l_tend_pr_tot_qv, tend_pr_tot_qv, l_tend_3d_ql, tend_3d_ql, l_tend_pr_tot_ql, &
         tend_pr_tot_ql, l_tend_3d_qi, tend_3d_qi, l_tend_pr_tot_qi, tend_pr_tot_qi, l_tend_3d_qr, tend_3d_qr, &
         l_tend_pr_tot_qr, tend_pr_tot_qr, l_tend_3d_qs, tend_3d_qs, l_tend_pr_tot_qs, tend_pr_tot_qs, &
         l_tend_3d_qg, tend_3d_qg, l_tend_pr_tot_qg, tend_pr_tot_qg, l_tend_3d_tabs, tend_3d_tabs, &
         l_tend_pr_tot_tabs, tend_pr_tot_tabs
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: stage
    call field_tendency(current_state, stage, F_U, l_tend_3d_u, tend_3d_u, l_tend_pr_tot_u, tend_pr_tot_u)
    call field_tendency(current_state, stage, F_V, l_tend_3d_v, tend_3d_v, l_tend_pr_tot_v, tend_pr_tot_v)
    call field_tendency(current_state, stage, F_TH, l_tend_3d_th, tend_3d_th, l_tend_pr_tot_th, tend_pr_tot_th)
    call field_tendency(current_state, stage, F_QV, l_tend_3d_qv, tend_3d_qv, l_tend_pr_tot_qv, tend_pr_tot_qv)
    call field_tendency(current_state, stage, F_QL, l_tend_3d_ql, tend_3d_ql, l_tend_pr_tot_ql, tend_pr_tot_ql)
    call field_tendency(current_state, stage, F_QI, l_tend_3d_qi, tend_3d_qi, l_tend_pr_tot_qi, tend_pr_tot_qi)
    call field_tendency(current_state, stage, F_QR, l_tend_3d_qr, tend_3d_qr, l_tend_pr_tot_qr, tend_pr_tot_qr)
    call field_tendency(current_state, stage, F_QS, l_tend_3d_qs, tend_3d_qs, l_tend_pr_tot_qs, tend_pr_tot_qs)
    call field_tendency(current_state, stage, F_QG, l_tend_3d_qg, tend_3d_qg, l_tend_pr_tot_qg, tend_pr_tot_qg)
    call field_tendency(current_state, stage, F_TABS, l_tend_3d_tabs, tend_3d_tabs, l_tend_pr_tot_tabs, &
       tend_pr_tot_tabs)
  end subroutine forcing_tendencies

  subroutine simplecloud_tendencies(current_state, stage)
    use simplecloud_mod, only : l_tend_3d_th, tend_3d_th, l_tend_pr_tot_th, tend_pr_tot_th, l_tend_3d_qv, &
         tend_3d_qv, l_tend_pr_tot_qv, tend_pr_tot_qv, l_tend_3d_ql, tend_3d_ql, l_tend_pr_tot_ql, &
         tend_pr_tot_ql, l_tend_3d_tabs, tend_3d_tabs, l_tend_pr_tot_tabs, tend_pr_tot_tabs
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: stage
    call field_tendency(current_state, stage, F_TH, l_tend_3d_th, tend_3d_th, l_tend_pr_tot_th, tend_pr_tot_th)
    call field_tendency(current_state, stage, F_QV, l_tend_3d_qv, tend_3d_qv, l_tend_pr_tot_qv, tend_pr_tot_qv)
    call field_tendency(current_state, stage, F_QL, l_tend_3d_ql, tend_3d_ql, l_tend_pr_tot_ql, tend_pr_tot_ql)
    call field_tendency(current_state, stage, F_TABS, l_tend_3d_tabs, tend_3d_tabs, l_tend_pr_tot_tabs, &
       tend_pr_tot_tabs)
  end subroutine simplecloud_tendencies

  subroutine viscosity_tendencies(current_state, stage)
    use viscosity_mod, only : l_tend_3d_u, tend_3d_u, l_tend_pr_tot_u, tend_pr_tot_u, l_tend_3d_v, tend_3d_v, &
         l_tend_pr_tot_v, tend_pr_tot_v, l_tend_3d_w, tend_3d_w, l_tend_pr_tot_w, tend_pr_tot_w
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: stage
    call field_tendency(current_state, stage, F_U, l_tend_3d_u, tend_3d_u, l_tend_pr_tot_u, tend_pr_tot_u)
    call field_tendency(current_state, stage, F_V, l_tend_3d_v, tend_3d_v, l_tend_pr_tot_v, tend_pr_tot_v)
    call field_tendency(current_state, stage, F_W, l_tend_3d_w, tend_3d_w, l_tend_pr_tot_w, tend_pr_tot_w)
  end subroutine viscosity_tendencies

  subroutine diffusion_tendencies(current_state, stage)
    use diffusion_mod, only : l_tend_3d_th, tend_3d_th, l_tend_pr_tot_th, tend_pr_tot_th, l_tend_3d_qv, &
         tend_3d_qv, l_tend_pr_tot_qv, tend_pr_tot_qv, l_tend_3d_ql, tend_3d_ql, l_tend_pr_tot_ql, &
         tend_pr_tot_ql, l_tend_3d_qi, tend_3d_qi, l_tend_pr_tot_qi, tend_pr_tot_qi, l_tend_3d_qr, tend_3d_qr, &
         l_tend_pr_tot_qr, tend_pr_tot_qr, l_tend_3d_qs, tend_3d_qs, l_tend_pr_tot_qs, tend_pr_tot_qs, &
         l_tend_3d_qg, tend_3d_qg, l_tend_pr_tot_qg, tend_pr_tot_qg, l_tend_3d_tabs, tend_3d_tabs, &
         l_tend_pr_tot_tabs, tend_pr_tot_tabs
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: stage
    call field_tendency(current_state, stage, F_TH, l_tend_3d_th, tend_3d_th, l_tend_pr_tot_th, tend_pr_tot_th)
    call field_tendency(current_state, stage, F_QV, l_tend_3d_qv, tend_3d_qv, l_tend_pr_tot_qv, tend_pr_tot_qv)
    call field_tendency(current_state, stage, F_QL, l_tend_3d_ql, tend_3d_ql, l_tend_pr_tot_ql, tend_pr_tot_ql)
    call field_tendency(current_state, stage, F_QI, l_tend_3d_qi, tend_3d_qi, l_tend_pr_tot_qi, tend_pr_tot_qi)
    call field_tendency(current_state, stage, F_QR, l_tend_3d_qr, tend_3d_qr, l_tend_pr_tot_qr, tend_pr_tot_qr)
    call field_tendency(current_state, stage, F_QS, l_tend_3d_qs, tend_3d_qs, l_tend_pr_tot_qs, tend_pr_tot_qs)
    call field_tendency(current_state, stage, F_QG, l_tend_3d_qg, tend_3d_qg, l_tend_pr_tot_qg, tend_pr_tot_qg)
    call field_tendency(current_state, stage, F_TABS, l_tend_3d_tabs, tend_3d_tabs, l_tend_pr_tot_tabs, &
       tend_pr_tot_tabs)
  end subroutine diffusion_tendencies

  subroutine thadvection_tendencies(current_state, stage)
    use thadvection_mod, only : l_tend_3d_th, tend_3d_th, l_tend_pr_tot_th, tend_pr_tot_th, l_tend_3d_tabs, &
         tend_3d_tabs, l_tend_pr_tot_tabs, tend_pr_tot_tabs
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: stage
    call field_tendency(current_state, stage, F_TH, l_tend_3d_th, tend_3d_th, l_tend_pr_tot_th, tend_pr_tot_th)
    call field_tendency(current_state, stage, F_TABS, l_tend_3d_tabs, tend_3d_tabs, l_tend_pr_tot_tabs, &
       tend_pr_tot_tabs)
  end subroutine thadvection_tendencies

  subroutine pwadvection_tendencies(current_state, stage)
    use pwadvection_mod, only : l_tend_3d_u, tend_3d_u, l_tend_pr_tot_u, tend_pr_tot_u, l_tend_3d_v, tend_3d_v, &
         l_tend_pr_tot_v, tend_pr_tot_v, l_tend_3d_w, tend_3d_w, l_tend_pr_tot_w, tend_pr_tot_w, l_tend_3d_th, &
         tend_3d_th, l_tend_pr_tot_th, tend_pr_tot_th, l_tend_3d_qv, tend_3d_qv, l_tend_pr_tot_qv, &
         tend_pr_tot_qv, l_tend_3d_ql, tend_3d_ql, l_tend_pr_tot_ql, tend_pr_tot_ql, l_tend_3d_qi, tend_3d_qi, &
         l_tend_pr_tot_qi, tend_pr_tot_qi, l_tend_3d_qr, tend_3d_qr, l_tend_pr_tot_qr, tend_pr_tot_qr, &
         l_tend_3d_qs, tend_3d_qs, l_tend_pr_tot_qs, tend_pr_tot_qs, l_tend_3d_qg, tend_3d_qg, l_tend_pr_tot_qg, &
         tend_pr_tot_qg, l_tend_3d_tabs, tend_3d_tabs, l_tend_pr_tot_tabs, tend_pr_tot_tabs
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: stage
    call field_tendency(current_state, stage, F_U, l_tend_3d_u, tend_3d_u, l_tend_pr_tot_u, tend_pr_tot_u)
    call field_tendency(current_state, stage, F_V, l_tend_3d_v, tend_3d_v, l_tend_pr_tot_v, tend_pr_tot_v)
    call field_tendency(current_state, stage, F_W, l_tend_3d_w, tend_3d_w, l_tend_pr_tot_w, tend_pr_tot_w)
    call field_tendency(current_state, stage, F_TH, l_tend_3d_th, tend_3d_th, l_tend_pr_tot_th, tend_pr_tot_th)
    call field_tendency(current_state, stage, F_QV, l_tend_3d_qv, tend_3d_qv, l_tend_pr_tot_qv, tend_pr_tot_qv)
    call field_tendency(current_state, stage, F_QL, l_tend_3d_ql, tend_3d_ql, l_tend_pr_tot_ql, tend_pr_tot_ql)
    call field_tendency(current_state, stage, F_QI, l_tend_3d_qi, tend_3d_qi, l_tend_pr_tot_qi, tend_pr_tot_qi)
    call field_tendency(current_state, stage, F_QR, l_tend_3d_qr, tend_3d_qr, l_tend_pr_tot_qr, tend_pr_tot_qr)
    call field_tendency(current_state, stage, F_QS, l_tend_3d_qs, tend_3d_qs, l_tend_pr_tot_qs, tend_pr_tot_qs)
    call field_tendency(current_state, stage, F_QG, l_tend_3d_qg, tend_3d_qg, l_tend_pr_tot_qg, tend_pr_tot_qg)
    call field_tendency(current_state, stage, F_TABS, l_tend_3d_tabs, tend_3d_tabs, l_tend_pr_tot_tabs, &
       tend_pr_tot_tabs)
  end subroutine pwadvection_tendencies

  subroutine tvdadvection_tendencies(current_state, stage)
    use tvdadvection_mod, only : l_tend_3d_u, tend_3d_u, l_tend_pr_tot_u, tend_pr_tot_u, l_tend_3d_v, tend_3d_v, &
         l_tend_pr_tot_v, tend_pr_tot_v, l_tend_3d_w, tend_3d_w, l_tend_pr_tot_w, tend_pr_tot_w, l_tend_3d_th, &
         tend_3d_th, l_tend_pr_tot_th, tend_pr_tot_th, l_tend_3d_qv, tend_3d_qv, l_tend_pr_tot_qv, &
         tend_pr_tot_qv, l_tend_3d_ql, tend_3d_ql, l_tend_pr_tot_ql, tend_pr_tot_ql, l_tend_3d_qi, tend_3d_qi, &
         l_tend_pr_tot_qi, tend_pr_tot_qi, l_tend_3d_qr, tend_3d_qr, l_tend_pr_tot_qr, tend_pr_tot_qr, &
         l_tend_3d_qs, tend_3d_qs, l_tend_pr_tot_qs, tend_pr_tot_qs, l_tend_3d_qg, tend_3d_qg, l_tend_pr_tot_qg, &
         tend_pr_tot_qg, l_tend_3d_tabs, tend_3d_tabs, l_tend_pr_tot_tabs, tend_pr_tot_tabs
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: stage
    call field_tendency(current_state, stage, F_U, l_tend_3d_u, tend_3d_u, l_tend_pr_tot_u, tend_pr_tot_u)
    call field_tendency(current_state, stage, F_V, l_tend_3d_v, tend_3d_v, l_tend_pr_tot_v, tend_pr_tot_v)
    call field_tendency(current_state, stage, F_W, l_tend_3d_w, tend_3d_w, l_tend_pr_tot_w, tend_pr_tot_w)
    call field_tendency(current_state, stage, F_TH, l_tend_3d_th, tend_3d_th, l_tend_pr_tot_th, tend_pr_tot_th)
    call field_tendency(current_state, stage, F_QV, l_tend_3d_qv, tend_3d_qv, l_tend_pr_tot_qv, tend_pr_tot_qv)
    call field_tendency(current_state, stage, F_QL, l_tend_3d_ql, tend_3d_ql, l_tend_pr_tot_ql, tend_pr_tot_ql)
    call field_tendency(current_state, stage, F_QI, l_tend_3d_qi, tend_3d_qi, l_tend_pr_tot_qi, tend_pr_tot_qi)
    call field_tendency(current_state, stage, F_QR, l_tend_3d_qr, tend_3d_qr, l_tend_pr_tot_qr, tend_pr_tot_qr)
    call field_tendency(current_state, stage, F_QS, l_tend_3d_qs, tend_3d_qs, l_tend_pr_tot_qs, tend_pr_tot_qs)
    call field_tendency(current_state, stage, F_QG, l_tend_3d_qg, tend_3d_qg, l_tend_pr_tot_qg, tend_pr_tot_qg)
    call field_tendency(current_state, stage, F_TABS, l_tend_3d_tabs, tend_3d_tabs, l_tend_pr_tot_tabs, &
       tend_pr_tot_tabs)
  end subroutine tvdadvection_tendencies

  ! ---------------------------------------------------------------------------------------------- shared stages
  !> BEFORE: tend3d = source term of field f (interior columns); AFTER: tend3d = source term - tend3d, and with
  !! l_prof, prof(k) = sum over the columns of tend3d(k)
  subroutine field_tendency(current_state, stage, f, l_3d, tend3d, l_prof, prof)
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: stage, f
    logical, intent(in) :: l_3d, l_prof
    real(kind=DEFAULT_PRECISION), dimension(:,:,:), allocatable, intent(inout) :: tend3d
    real(kind=DEFAULT_PRECISION), dimension(:), allocatable, intent(inout) :: prof
    real(kind=FIELD_PRECISION), dimension(:,:,:), pointer :: src
    integer :: nz, ny, nx, ys, ye, xs, xe

    if (.not. l_3d) return
    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    src => source_field(current_state, f)
    if (.not. associated(src)) return
    associate(rprefrcp => current_state%global_grid%configuration%vertical%rprefrcp)
      if (stage == BEFORE) then
        call save_source(nz, ny, nx, ys, ye, xs, xe, src, f == F_TABS, rprefrcp, tend3d, 1)
      else
        call change_in_source(nz, ny, nx, ys, ye, xs, xe, src, f == F_TABS, rprefrcp, tend3d)
        if (l_prof) call column_sums(nz, ye-ys+1, xe-xs+1, tend3d, prof)
      end if
    end associate
  end subroutine field_tendency

  function source_field(current_state, f) result(src)
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: f
    real(kind=FIELD_PRECISION), dimension(:,:,:), pointer :: src
    integer :: iq

    src => null()
    iq=0
    select case (f)
    case (F_U)
      src => current_state%su%data
    case (F_V)
      src => current_state%sv%data
    case (F_W)
      src => current_state%sw%data
    case (F_TH, F_TABS)
      src => current_state%sth%data
    case (F_QV)
      iq=current_state%water_vapour_mixing_ratio_index
    case (F_QL)
      iq=current_state%liquid_water_mixing_ratio_index
    case (F_QI)
      iq=current_state%ice_water_mixing_ratio_index
    case (F_QR)
      iq=current_state%rain_water_mixing_ratio_index
    case (F_QS)
      iq=current_state%snow_water_mixing_ratio_index
    case (F_QG)
      iq=current_state%graupel_water_mixing_ratio_index
    end select
    if (iq > 0) src => current_state%sq(iq)%data
  end function source_field

  !> tend3d = src (times rprefrcp for tabs) from level k0 up, on the interior columns
  subroutine save_source(nz, ny, nx, ys, ye, xs, xe, src, tabs, rprefrcp, tend3d, k0)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe, k0
    real(kind=FIELD_PRECISION), intent(in) :: src(nz, ny, nx)
    logical, intent(in) :: tabs
    real(kind=DEFAULT_PRECISION), intent(in) :: rprefrcp(nz)
    real(kind=DEFAULT_PRECISION), intent(inout) :: tend3d(nz, ye-ys+1, xe-xs+1)
    integer :: i, j, k
    !$acc parallel loop collapse(3) default(present)
    do i=xs, xe
      do j=ys, ye
        do k=k0, nz
          if (tabs) then
            tend3d(k,j-ys+1,i-xs+1)=src(k,j,i)*rprefrcp(k)
          else
            tend3d(k,j-ys+1,i-xs+1)=src(k,j,i)
          end if
        end do
      end do
    end do
  end subroutine save_source

  subroutine change_in_source(nz, ny, nx, ys, ye, xs, xe, src, tabs, rprefrcp, tend3d)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=FIELD_PRECISION), intent(in) :: src(nz, ny, nx)
    logical, intent(in) :: tabs
    real(kind=DEFAULT_PRECISION), intent(in) :: rprefrcp(nz)
    real(kind=DEFAULT_PRECISION), intent(inout) :: tend3d(nz, ye-ys+1, xe-xs+1)
    integer :: i, j, k
    !$acc parallel loop collapse(3) default(present)
    do i=xs, xe
      do j=ys, ye
        do k=1, nz
          if (tabs) then
            tend3d(k,j-ys+1,i-xs+1)=src(k,j,i)*rprefrcp(k)-tend3d(k,j-ys+1,i-xs+1)
          else
            tend3d(k,j-ys+1,i-xs+1)=src(k,j,i)-tend3d(k,j-ys+1,i-xs+1)
          end if
        end do
      end do
    end do
  end subroutine change_in_source

  !> prof(k) = sum of tend3d(k) over the columns: in MONC's column order (as the callbacks accumulate it) with
  !! exact_column_sums, otherwise in two coalesced stages (see gpu_pointwise_mod)
  subroutine column_sums(nz, nyl, nxl, tend3d, prof)
    integer, intent(in) :: nz, nyl, nxl
    real(kind=DEFAULT_PRECISION), intent(in) :: tend3d(nz, nyl, nxl)
    real(kind=DEFAULT_PRECISION), intent(out) :: prof(nz)
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: t
    if (exact_column_sums) then
      !$acc parallel loop gang vector default(present) private(t)
      do k=1, nz
        t=0.0_DEFAULT_PRECISION
        !$acc loop seq
        do i=1, nxl
          !$acc loop seq
          do j=1, nyl
            t=t+tend3d(k,j,i)
          end do
        end do
        prof(k)=t
      end do
    else
      call column_part_scratch(nz, nxl)
      call column_partials(nz, nyl, nxl, tend3d, column_part)
      call sum_column_parts(nz, nxl, column_part, .false., prof)
    end if
  end subroutine column_sums

  !> First stage of column_sums: part(k, i) = sum over y of a(k, :, i), one thread per (k, i)
  subroutine column_partials(nz, nyl, nxl, a, part)
    integer, intent(in) :: nz, nyl, nxl
    real(kind=DEFAULT_PRECISION), intent(in) :: a(nz, nyl, nxl)
    real(kind=DEFAULT_PRECISION), intent(out) :: part(nz, nxl)
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: t
    !$acc parallel loop gang vector collapse(2) default(present) private(t)
    do i=1, nxl
      do k=1, nz
        t=0.0_DEFAULT_PRECISION
        !$acc loop seq
        do j=1, nyl
          t=t+a(k,j,i)
        end do
        part(k,i)=t
      end do
    end do
  end subroutine column_partials

  !> a3d = f - shift on the interior columns
  subroutine save_shifted(nz, ny, nx, ys, ye, xs, xe, f, shift, a3d)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=FIELD_PRECISION), intent(in) :: f(nz, ny, nx)
    real(kind=DEFAULT_PRECISION), intent(in) :: shift
    real(kind=DEFAULT_PRECISION), intent(inout) :: a3d(nz, ye-ys+1, xe-xs+1)
    integer :: i, j, k
    !$acc parallel loop collapse(3) default(present)
    do i=xs, xe
      do j=ys, ye
        do k=1, nz
          if (shift == 0.0_DEFAULT_PRECISION) then
            a3d(k,j-ys+1,i-xs+1)=f(k,j,i)
          else
            a3d(k,j-ys+1,i-xs+1)=f(k,j,i)-shift
          end if
        end do
      end do
    end do
  end subroutine save_shifted

  !> a3d = (f - a3d)/dt on the interior columns
  subroutine rate_of_change(nz, ny, nx, ys, ye, xs, xe, f, dt, a3d)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=FIELD_PRECISION), intent(in) :: f(nz, ny, nx)
    real(kind=DEFAULT_PRECISION), intent(in) :: dt
    real(kind=DEFAULT_PRECISION), intent(inout) :: a3d(nz, ye-ys+1, xe-xs+1)
    integer :: i, j, k
    !$acc parallel loop collapse(3) default(present)
    do i=xs, xe
      do j=ys, ye
        do k=1, nz
          a3d(k,j-ys+1,i-xs+1)=(f(k,j,i)-a3d(k,j-ys+1,i-xs+1))/dt
        end do
      end do
    end do
  end subroutine rate_of_change

  subroutine zero_level1_last_row(nz, nyl, nxl, a)
    integer, intent(in) :: nz, nyl, nxl
    real(kind=DEFAULT_PRECISION), intent(inout) :: a(nz, nyl, nxl)
    integer :: i
    !$acc parallel loop default(present)
    do i=1, nxl
      a(1,nyl,i)=0.0_DEFAULT_PRECISION
    end do
  end subroutine zero_level1_last_row

  !> b(k) = a(k) * s(k)
  subroutine scale_levels(nz, nyl, nxl, a, s, b)
    integer, intent(in) :: nz, nyl, nxl
    real(kind=DEFAULT_PRECISION), intent(in) :: a(nz, nyl, nxl), s(nz)
    real(kind=DEFAULT_PRECISION), intent(inout) :: b(nz, nyl, nxl)
    integer :: i, j, k
    !$acc parallel loop collapse(3) default(present)
    do i=1, nxl
      do j=1, nyl
        do k=1, nz
          b(k,j,i)=a(k,j,i)*s(k)
        end do
      end do
    end do
  end subroutine scale_levels

  !> b = b + a
  subroutine add_3d(nz, nyl, nxl, a, b)
    integer, intent(in) :: nz, nyl, nxl
    real(kind=DEFAULT_PRECISION), intent(in) :: a(nz, nyl, nxl)
    real(kind=DEFAULT_PRECISION), intent(inout) :: b(nz, nyl, nxl)
    integer :: i, j, k
    !$acc parallel loop collapse(3) default(present)
    do i=1, nxl
      do j=1, nyl
        do k=1, nz
          b(k,j,i)=b(k,j,i)+a(k,j,i)
        end do
      end do
    end do
  end subroutine add_3d

  !> damping.F90's TKE tendency profile: the change of the resolved velocity variances that the damping
  !! tendencies would make over one leapfrog step (about the mean profiles at the start of the step), on w levels
  subroutine damping_tke(current_state, tu, tv, tw, prof)
    type(model_state_type), target, intent(inout) :: current_state
    real(kind=DEFAULT_PRECISION), dimension(:,:,:), intent(in) :: tu, tv, tw
    real(kind=DEFAULT_PRECISION), dimension(:), intent(inout) :: prof
    integer :: nz, ny, nx, ys, ye, xs, xe

    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    associate(vc => current_state%global_grid%configuration%vertical)
      call tke_sums(nz, ny, nx, ys, ye, xs, xe, current_state%dtm, current_state%zu%data, current_state%zv%data, &
           current_state%zw%data, vc%olzubar, vc%olzvbar, tu, tv, tw, prof)
    end associate
  end subroutine damping_tke

  !> prof(k) on w levels 2..nz-1: the column sum of tke_change (as damping.F90 accumulates it); exact_column_sums
  !! selects MONC's column order or the two coalesced stages (see gpu_pointwise_mod)
  subroutine tke_sums(nz, ny, nx, ys, ye, xs, xe, dtm, zu, zv, zw, olzubar, olzvbar, tu, tv, tw, prof)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION), intent(in) :: dtm, olzubar(nz), olzvbar(nz)
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: zu, zv, zw
    real(kind=DEFAULT_PRECISION), intent(in), dimension(nz, ye-ys+1, xe-xs+1) :: tu, tv, tw
    real(kind=DEFAULT_PRECISION), intent(out) :: prof(nz)
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: t

    if (exact_column_sums) then
      !$acc parallel loop gang vector default(present) private(t)
      do k=2, nz-1
        t=0.0_DEFAULT_PRECISION
        !$acc loop seq
        do i=xs, xe
          !$acc loop seq
          do j=ys, ye
            t=t+tke_change(nz, ny, nx, ys, ye, xs, xe, k, j, i, dtm, zu, zv, zw, olzubar, olzvbar, tu, tv, tw)
          end do
        end do
        prof(k)=t
      end do
    else
      call column_part_scratch(nz, xe-xs+1)
      call tke_partials(nz, ny, nx, ys, ye, xs, xe, dtm, zu, zv, zw, olzubar, olzvbar, tu, tv, tw, column_part)
      call sum_column_parts(nz, xe-xs+1, column_part, .false., prof)
    end if
    ! levels 1 and nz are not summed (part(1, :) and part(nz, :) are zero in the two-stage path)
    prof(1)=0.0_DEFAULT_PRECISION
    prof(nz)=0.0_DEFAULT_PRECISION
  end subroutine tke_sums

  !> First stage of tke_sums: part(k, i-xs+1) = sum over y of tke_change, one thread per (k, i)
  subroutine tke_partials(nz, ny, nx, ys, ye, xs, xe, dtm, zu, zv, zw, olzubar, olzvbar, tu, tv, tw, part)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION), intent(in) :: dtm, olzubar(nz), olzvbar(nz)
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: zu, zv, zw
    real(kind=DEFAULT_PRECISION), intent(in), dimension(nz, ye-ys+1, xe-xs+1) :: tu, tv, tw
    real(kind=DEFAULT_PRECISION), intent(out) :: part(nz, xe-xs+1)
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: t
    !$acc parallel loop gang vector collapse(2) default(present) private(t)
    do i=xs, xe
      do k=1, nz
        t=0.0_DEFAULT_PRECISION
        if (k >= 2 .and. k <= nz-1) then
          !$acc loop seq
          do j=ys, ye
            t=t+tke_change(nz, ny, nx, ys, ye, xs, xe, k, j, i, dtm, zu, zv, zw, olzubar, olzvbar, tu, tv, tw)
          end do
        end if
        part(k,i-xs+1)=t
      end do
    end do
  end subroutine tke_partials

  !> damping.F90's TKE change at w level k of column (j, i): the change of the resolved velocity variances over one
  !! leapfrog step (2 dtm) that tu, tv, tw would make, about the mean profiles, u and v averaged onto w levels
  real(kind=DEFAULT_PRECISION) function tke_change(nz, ny, nx, ys, ye, xs, xe, k, j, i, dtm, zu, zv, zw, &
       olzubar, olzvbar, tu, tv, tw)
    !$acc routine seq
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe, k, j, i
    real(kind=DEFAULT_PRECISION), intent(in) :: dtm, olzubar(nz), olzvbar(nz)
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: zu, zv, zw
    real(kind=DEFAULT_PRECISION), intent(in), dimension(nz, ye-ys+1, xe-xs+1) :: tu, tv, tw
    integer :: tj, ti
    real(kind=DEFAULT_PRECISION) :: uu_k, uu_kp1, vv_k, vv_kp1, ww_k
    tj=j-ys+1; ti=i-xs+1
    uu_k=((zu(k,j,i)+tu(k,tj,ti)*dtm*2.0_DEFAULT_PRECISION-olzubar(k))**2-(zu(k,j,i)-olzubar(k))**2)/ &
         (dtm*2.0_DEFAULT_PRECISION)
    uu_kp1=((zu(k+1,j,i)+tu(k+1,tj,ti)*dtm*2.0_DEFAULT_PRECISION-olzubar(k+1))**2- &
         (zu(k+1,j,i)-olzubar(k+1))**2)/(dtm*2.0_DEFAULT_PRECISION)
    vv_k=((zv(k,j,i)+tv(k,tj,ti)*dtm*2.0_DEFAULT_PRECISION-olzvbar(k))**2-(zv(k,j,i)-olzvbar(k))**2)/ &
         (dtm*2.0_DEFAULT_PRECISION)
    vv_kp1=((zv(k+1,j,i)+tv(k+1,tj,ti)*dtm*2.0_DEFAULT_PRECISION-olzvbar(k+1))**2- &
         (zv(k+1,j,i)-olzvbar(k+1))**2)/(dtm*2.0_DEFAULT_PRECISION)
    ww_k=((zw(k,j,i)+tw(k,tj,ti)*dtm*2.0_DEFAULT_PRECISION)**2-zw(k,j,i)**2)/(dtm*2.0_DEFAULT_PRECISION)
    tke_change=0.5_DEFAULT_PRECISION*(0.5_DEFAULT_PRECISION*(uu_k+uu_kp1)+0.5_DEFAULT_PRECISION*(vv_k+vv_kp1)+ww_k)
  end function tke_change
end module gpu_tendency_mod