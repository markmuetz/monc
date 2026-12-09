!> Whole-field (OpenACC) versions of viscosity and diffusion, point by point over the interior. The point bodies are
!! generated from viscosity.F90 and diffusion.F90 (gen/gen_viscdiff.py), so the arithmetic is the original's. The
!! stresses at k-1 and k+1 that a point needs are recomputed there (tau_at), not stored. The halo swaps of vis and
!! diff coefficients: one rank, smagorinsky's flagged swap is a device fill here; several ranks, the GPU smagorinsky
!! has already exchanged them, and a swap still in progress (CPU smagorinsky) is completed with the original host code.
module gpu_viscdiff_mod
  use state_mod, only : model_state_type, FORWARD_STEPPING
  use datadefn_mod, only : DEFAULT_PRECISION, FIELD_PRECISION
  use logging_mod, only : LOG_ERROR, log_master_log
  use gpu_pointwise_mod, only : grid_dims
  use gpu_halo_mod, only : halo_exchange, single_rank
  use halo_communication_mod, only : complete_nonblocking_halo_swap
  use viscosity_mod, only : perform_local_data_copy_for_vis, copy_halo_buffer_to_vis, copy_halo_buffer_to_vis_corners
  use diffusion_mod, only : perform_local_data_copy_for_diff, copy_halo_buffer_to_diff, &
       copy_halo_buffer_to_diff_corners
  implicit none

#ifndef TEST_MODE
  private
#endif

  public gpu_viscosity_timestep, gpu_diffusion_timestep
contains

  ! ---------------------------------------------------------------------------------------------- viscosity
  subroutine gpu_viscosity_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe

    if (.not. current_state%use_viscosity_and_diffusion) return
    if (current_state%viscosity_halo_swap_state%swap_in_progress) then
      if (single_rank(current_state)) then
        call halo_exchange(current_state, current_state%vis_coefficient%data, 2, .true.)
        current_state%viscosity_halo_swap_state%swap_in_progress=.false.
      else
        call complete_nonblocking_halo_swap(current_state, current_state%viscosity_halo_swap_state, &
             perform_local_data_copy_for_vis, copy_halo_buffer_to_vis, copy_halo_buffer_to_vis_corners)
      end if
    end if
    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    associate(vc => current_state%global_grid%configuration%vertical, &
         hc => current_state%global_grid%configuration%horizontal)
      if (current_state%field_stepping == FORWARD_STEPPING) then
        call viscosity_kernel(nz, ny, nx, ys, ye, xs, xe, current_state%u%data, current_state%v%data, &
             current_state%w%data, current_state%zu%data, current_state%vis_coefficient%data, vc%rhon, vc%rho, &
             vc%rdz, vc%rdzn, hc%cx, hc%cy, current_state%su%data, current_state%sv%data, current_state%sw%data)
      else
        call viscosity_kernel(nz, ny, nx, ys, ye, xs, xe, current_state%zu%data, current_state%zv%data, &
             current_state%zw%data, current_state%zu%data, current_state%vis_coefficient%data, vc%rhon, vc%rho, &
             vc%rdz, vc%rdzn, hc%cx, hc%cy, current_state%su%data, current_state%sv%data, current_state%sw%data)
      end if
    end associate
  end subroutine gpu_viscosity_timestep

  !> zu, zv, zw: the velocities used (u, v, w on forward steps); czu: current_state%zu, which the original uses in
  !! tau11p1 whatever the stepping
  subroutine viscosity_kernel(nz, ny, nx, ys, ye, xs, xe, zu, zv, zw, czu, vis, rhon, rho, rdz, rdzn, cx, cy, su, sv, sw)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: zu, zv, zw, czu, vis
    real(kind=DEFAULT_PRECISION), intent(in), dimension(nz) :: rhon, rho, rdz, rdzn
    real(kind=DEFAULT_PRECISION), intent(in) :: cx, cy
    real(kind=FIELD_PRECISION), intent(inout), dimension(nz, ny, nx) :: su, sv, sw
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: a12, a12_ym1, a12m1, a11, a22, a22_yp1, a33, a11p1, a13, a13m1, a23, a23_ym1, &
         b12, b12_ym1, b12m1, b11, b22, b22_yp1, b33, b11p1, b13, b13m1, b23, b23_ym1, &
         c12, c12_ym1, c12m1, c11, c22, c22_yp1, c33, c11p1, c13, c13m1, c23, c23_ym1, u_visc, v_visc, w_visc

    !$acc parallel loop collapse(3) default(present) &
    !$acc private(a12, a12_ym1, a12m1, a11, a22, a22_yp1, a33, a11p1, a13, a13m1, a23, a23_ym1, &
    !$acc b12, b12_ym1, b12m1, b11, b22, b22_yp1, b33, b11p1, b13, b13m1, b23, b23_ym1, &
    !$acc c12, c12_ym1, c12m1, c11, c22, c22_yp1, c33, c11p1, c13, c13m1, c23, c23_ym1, u_visc, v_visc, w_visc)
    do i=xs, xe
      do j=ys, ye
        do k=2, nz
          call tau_at(k, j, i, nz, ny, nx, zu, zv, zw, czu, vis, rhon, rho, rdz, rdzn, cx, cy, &
               a12, a12_ym1, a12m1, a11, a22, a22_yp1, a33, a11p1, a13, a13m1, a23, a23_ym1)
          call tau_at(k-1, j, i, nz, ny, nx, zu, zv, zw, czu, vis, rhon, rho, rdz, rdzn, cx, cy, &
               b12, b12_ym1, b12m1, b11, b22, b22_yp1, b33, b11p1, b13, b13m1, b23, b23_ym1)
          c33=0.0_DEFAULT_PRECISION
          if (k < nz) call tau_at(k+1, j, i, nz, ny, nx, zu, zv, zw, czu, vis, rhon, rho, rdz, rdzn, cx, cy, &
               c12, c12_ym1, c12m1, c11, c22, c22_yp1, c33, c11p1, c13, c13m1, c23, c23_ym1)
#include "gpu_viscosity_src.inc"
        end do
      end do
    end do
  end subroutine viscosity_kernel

  !> The stresses of calculate_tau at one level k of column (j, i)
  subroutine tau_at(k, j, i, nz, ny, nx, zu, zv, zw, czu, vis, rhon, rho, rdz, rdzn, cx, cy, &
       t12, t12_ym1, t12m1, t11, t22, t22_yp1, t33, t11p1, t13, t13m1, t23, t23_ym1)
    !$acc routine seq
    integer, intent(in) :: k, j, i, nz, ny, nx
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: zu, zv, zw, czu, vis
    real(kind=DEFAULT_PRECISION), intent(in), dimension(nz) :: rhon, rho, rdz, rdzn
    real(kind=DEFAULT_PRECISION), intent(in) :: cx, cy
    real(kind=DEFAULT_PRECISION), intent(out) :: t12, t12_ym1, t12m1, t11, t22, t22_yp1, t33, t11p1, t13, t13m1, &
         t23, t23_ym1
    real(kind=DEFAULT_PRECISION) :: vistmp, vis12, vis12a, visonp2, visonp2a, vis13, vis23
#include "gpu_viscosity_tau.inc"
  end subroutine tau_at

  ! ---------------------------------------------------------------------------------------------- diffusion
  subroutine gpu_diffusion_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe, n

    if (.not. current_state%use_viscosity_and_diffusion) return
    if (current_state%diffusion_halo_swap_state%swap_in_progress) then
      if (single_rank(current_state)) then
        call halo_exchange(current_state, current_state%diff_coefficient%data, 2, .true.)
        current_state%diffusion_halo_swap_state%swap_in_progress=.false.
      else
        call complete_nonblocking_halo_swap(current_state, current_state%diffusion_halo_swap_state, &
             perform_local_data_copy_for_diff, copy_halo_buffer_to_diff, copy_halo_buffer_to_diff_corners)
      end if
    end if
    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    associate(vc => current_state%global_grid%configuration%vertical, &
         hc => current_state%global_grid%configuration%horizontal)
      if (current_state%th%active) &
           call diffusion_kernel(nz, ny, nx, ys, ye, xs, xe, current_state%zth%data, current_state%diff_coefficient%data, &
           vc%cza, vc%czb, vc%dthref, hc%cx2, hc%cy2, current_state%use_anelastic_equations, current_state%sth%data)
      do n=1, current_state%number_q_fields
        call diffusion_kernel(nz, ny, nx, ys, ye, xs, xe, current_state%zq(n)%data, &
             current_state%diff_coefficient%data, vc%cza, vc%czb, vc%dthref, hc%cx2, hc%cy2, .false., &
             current_state%sq(n)%data)
      end do
      do n=current_state%radioactive_tracer_index, &
           current_state%radioactive_tracer_index+current_state%n_radioactive_tracers-1
        call diffusion_kernel(nz, ny, nx, ys, ye, xs, xe, current_state%ztracer(n)%data, &
             current_state%diff_coefficient%data, vc%cza, vc%czb, vc%dthref, hc%cx2, hc%cy2, .false., &
             current_state%stracer(n)%data)
      end do
    end associate
  end subroutine gpu_diffusion_timestep

  !> general_diffusion for one field; anelastic adds perform_th_diffusion's reference-profile adjustment (theta)
  subroutine diffusion_kernel(nz, ny, nx, ys, ye, xs, xe, f, diff, cza, czb, dthref, cx2, cy2, anelastic_th, s)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: f, diff
    real(kind=DEFAULT_PRECISION), intent(in), dimension(nz) :: cza, czb, dthref
    real(kind=DEFAULT_PRECISION), intent(in) :: cx2, cy2
    logical, intent(in) :: anelastic_th
    real(kind=FIELD_PRECISION), intent(inout), dimension(nz, ny, nx) :: s
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: term, adjustment

    !$acc parallel loop collapse(3) default(present) private(term, adjustment)
    do i=xs, xe
      do j=ys, ye
        do k=2, nz
#include "gpu_diffusion_term.inc"
          s(k,j,i)=s(k,j,i)+term
          if (anelastic_th) then
            adjustment=(cza(k)*dthref(k)*diff(k,j,i)-czb(k)*dthref(k-1)*diff(k-1,j,i))
            s(k,j,i)=s(k,j,i)+adjustment
          end if
        end do
      end do
    end do
  end subroutine diffusion_kernel
end module gpu_viscdiff_mod
