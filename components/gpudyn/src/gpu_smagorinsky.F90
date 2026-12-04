!> Whole-field (OpenACC) version of smagorinsky: strain rate, moist Richardson number (method 2) and the
!! viscosity and diffusion coefficients, point by point over the interior. The point body is generated from
!! smagorinsky.F90 (gen/gen_smagorinsky.py) so the arithmetic is the original's. The halo swap of the coefficients:
!! one rank, the original's initiate (flags only; viscosity/diffusion then fill the halos on the device); several
!! ranks, the device halo exchange is done here at once (same values as the original nonblocking swap) and no swap is
!! left in progress, so a CPU viscosity/diffusion (or a twin of them) sees swapped coefficients.
module gpu_smagorinsky_mod
  use state_mod, only : model_state_type, FORWARD_STEPPING
  use prognostics_mod, only : prognostic_field_type
  use datadefn_mod, only : DEFAULT_PRECISION, FIELD_PRECISION
  use logging_mod, only : LOG_ERROR, log_master_log
  use science_constants_mod, only : smallp, rlvap_over_cp, ratio_mol_wts
  use registry_mod, only : is_component_enabled
  use halo_communication_mod, only : initiate_nonblocking_halo_swap
  use gpu_pointwise_mod, only : grid_dims
  use gpu_halo_mod, only : halo_exchange
  use smagorinsky_mod, only : m_eps => eps, m_repsh => repsh, m_thcona => thcona, m_thconb => thconb, &
       m_thconap1 => thconap1, m_suba => suba, m_subb => subb, m_subc => subc, m_subg => subg, m_subh => subh, &
       m_ric => ric, m_ricinv => ricinv, copy_diff_to_halo_buffer, copy_diff_corners_to_halo_buffer, &
       copy_vis_to_halo_buffer, copy_vis_corners_to_halo_buffer
  implicit none

#ifndef TEST_MODE
  private
#endif

  logical, save :: cfltest_checked=.false., cfltest_on=.false.

  public gpu_smagorinsky_timestep
contains

  subroutine gpu_smagorinsky_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe, ct
    logical :: do_cvis
    real(kind=DEFAULT_PRECISION) :: cvis_k

    if (current_state%immersed%ib_enabled) call log_master_log(LOG_ERROR, "gpu_dyn smagorinsky: no immersed boundaries")
    if (.not. current_state%use_viscosity_and_diffusion) &
         call log_master_log(LOG_ERROR, "gpu_dyn smagorinsky: needs viscosity and diffusion")
    if (.not. cfltest_checked) then
      cfltest_on=is_component_enabled(current_state%options_database, "cfltest")
      cfltest_checked=.true.
    end if
    ct=current_state%timestep+current_state%reconfig_timestep_offset
    do_cvis=.false.   ! cfl_frequency is 0 with cfltest off (no short-circuit in Fortran: guard the mod)
    if (cfltest_on) do_cvis=(mod(ct, current_state%cfl_frequency) == 1 .or. &
         ct-current_state%start_timestep <= current_state%cfl_frequency) .or. &
         ct >= (current_state%last_cfl_timestep+current_state%cfl_frequency)
    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    if (current_state%field_stepping == FORWARD_STEPPING) then
      call smag(current_state, current_state%u, current_state%v, current_state%w, current_state%th, current_state%q, &
           do_cvis, cvis_k)
    else
      call smag(current_state, current_state%zu, current_state%zv, current_state%zw, current_state%zth, &
           current_state%zq, do_cvis, cvis_k)
    end if
    if (do_cvis) current_state%cvis=max(current_state%cvis, cvis_k)
    if (current_state%parallel%dim_sizes(1) * current_state%parallel%dim_sizes(2) * &
         current_state%parallel%dim_sizes(3) == 1) then
      call initiate_nonblocking_halo_swap(current_state, current_state%diffusion_halo_swap_state, &
           copy_diff_to_halo_buffer, copy_diff_corners_to_halo_buffer)
      call initiate_nonblocking_halo_swap(current_state, current_state%viscosity_halo_swap_state, &
           copy_vis_to_halo_buffer, copy_vis_corners_to_halo_buffer)
    else
      call halo_exchange(current_state, current_state%diff_coefficient%data, 2, .true.)
      call halo_exchange(current_state, current_state%vis_coefficient%data, 2, .true.)
    end if
  end subroutine gpu_smagorinsky_timestep

  subroutine smag(current_state, u, v, w, th, q, do_cvis, cvis_k)
    type(model_state_type), target, intent(inout) :: current_state
    type(prognostic_field_type), intent(inout) :: u, v, w, th
    type(prognostic_field_type), dimension(:), intent(inout) :: q
    logical, intent(in) :: do_cvis
    real(kind=DEFAULT_PRECISION), intent(out) :: cvis_k
    integer :: nz, ny, nx, ys, ye, xs, xe

    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    ! Passive q (dry Ri) has no q fields to pass, passive th (Ri=0) may have no th: stand-ins, never read
    if (current_state%passive_q .or. current_state%passive_th) then
      if (allocated(current_state%th%data)) then
        call smag_args(th%data, current_state%th%data, th%data, th%data)
      else
        call smag_args(u%data, u%data, u%data, u%data)
      end if
    else
      call smag_args(th%data, current_state%th%data, q(current_state%water_vapour_mixing_ratio_index)%data, &
           q(current_state%liquid_water_mixing_ratio_index)%data)
    end if
  contains
    subroutine smag_args(tha, ctha, qva, qla)
      real(kind=FIELD_PRECISION), dimension(:,:,:), intent(in) :: tha, ctha, qva, qla
    associate(vc => current_state%global_grid%configuration%vertical, &
         hc => current_state%global_grid%configuration%horizontal)
      call smag_kernel(nz, ny, nx, ys, ye, xs, xe, u%data, v%data, w%data, tha, ctha, qva, qla, &
           current_state%vis_coefficient%data, current_state%diff_coefficient%data, &
           vc%rdz, vc%rdzn, vc%buoy_co, vc%thref, vc%prefrcp, vc%rprefrcp, vc%qsat, vc%dqsatdt, vc%tstarpr, vc%tref, &
           vc%qsatfac, vc%dthref, vc%rneutml_sq, hc%cx, hc%cy, hc%cx2, hc%cy2, current_state%passive_th, &
           current_state%passive_q, current_state%use_anelastic_equations, m_eps, m_repsh, m_thcona, m_thconb, m_thconap1, m_suba, m_subb, &
           m_subc, m_subg, m_subh, m_ric, m_ricinv, do_cvis, cvis_k)
    end associate
    end subroutine smag_args
  end subroutine smag

  subroutine smag_kernel(nz, ny, nx, ys, ye, xs, xe, u, v, w, th, cth, qv, ql, vis, diff, &
       rdz, rdzn, buoy_co, thref, prefrcp, rprefrcp, qsat, dqsatdt, tstarpr, tref, qsatfac, dthref, rneutml_sq, &
       cx, cy, cx2, cy2, passive_th, passive_q, anelastic, eps, repsh, thcona0, thconb0, thconap10, suba, subb, subc, subg, &
       subh, ric, ricinv, do_cvis, cvis_k)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: u, v, w, th, cth, qv, ql
    real(kind=FIELD_PRECISION), intent(inout), dimension(nz, ny, nx) :: vis, diff
    real(kind=DEFAULT_PRECISION), intent(in), dimension(nz) :: rdz, rdzn, buoy_co, thref, prefrcp, rprefrcp, qsat, &
         dqsatdt, tstarpr, tref, qsatfac, dthref, rneutml_sq
    real(kind=DEFAULT_PRECISION), intent(in) :: cx, cy, cx2, cy2, eps, repsh, thcona0, thconb0, thconap10, suba, &
         subb, subc, subg, subh, ric, ricinv
    logical, intent(in) :: passive_th, passive_q, anelastic, do_cvis
    real(kind=DEFAULT_PRECISION), intent(out) :: cvis_k
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: ssqk, rik, ssq11, ssq22, ssq33, ssq13, ssq23, ssq12, tmpinv, scltmp, qt_k, &
         qt_kp1, thlpr_k, thlpr_kp1, qlli, qlui, thvli, thvui, thlpr_un, thlpr_ln, qtun, qtln, thvln, thvun, qlln, &
         qlun, rifac, sctmp, thcona, thconb, thconap1, cv, rlv, rmw, sp

    rlv=rlvap_over_cp; rmw=ratio_mol_wts; sp=smallp
    cv=0.0_DEFAULT_PRECISION
    !$acc parallel loop collapse(3) default(present) reduction(max:cv) &
    !$acc private(ssqk, rik, ssq11, ssq22, ssq33, ssq13, ssq23, ssq12, tmpinv, scltmp, qt_k, qt_kp1, thlpr_k, &
    !$acc thlpr_kp1, qlli, qlui, thvli, thvui, thlpr_un, thlpr_ln, qtun, qtln, thvln, thvun, qlln, qlun, rifac, &
    !$acc sctmp, thcona, thconb, thconap1)
    do i=xs, xe
      do j=ys, ye
        do k=2, nz-1
          thcona=thcona0; thconb=thconb0; thconap1=thconap10
#define rlvap_over_cp rlv
#define ratio_mol_wts rmw
#define smallp sp
#include "gpu_smagorinsky_body.inc"
#undef rlvap_over_cp
#undef ratio_mol_wts
#undef smallp
          if (do_cvis) cv=max(cv, max(vis(k,j,i), diff(k,j,i))*(rdzn(k+1)**2+cx2+cy2))
        end do
      end do
    end do
    !$acc parallel loop collapse(2) default(present)
    do i=xs, xe
      do j=ys, ye
        vis(nz,j,i)=0.0_DEFAULT_PRECISION
        diff(nz,j,i)=0.0_DEFAULT_PRECISION
      end do
    end do
    cvis_k=cv
  end subroutine smag_kernel
end module gpu_smagorinsky_mod
