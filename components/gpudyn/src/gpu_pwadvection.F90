!> Whole-field (OpenACC) version of pw_advection for the flow fields (advect_flow_fields). The point bodies are
!! generated from pwadvection.F90 (gen/gen_pw.py). As the original, it overwrites su, sv, sw on the interior.
module gpu_pwadvection_mod
  use state_mod, only : model_state_type
  use datadefn_mod, only : DEFAULT_PRECISION, FIELD_PRECISION
  use logging_mod, only : LOG_ERROR, log_master_log
  use gpu_pointwise_mod, only : grid_dims
  use pwadvection_mod, only : advect_flow, advect_th, advect_q, l_toplevel
  implicit none

#ifndef TEST_MODE
  private
#endif

  public gpu_pwadvection_timestep
contains

  subroutine gpu_pwadvection_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe

    ! pw theta/q advection is a no-op without theta / q fields (drybl): only those are out of scope
    if ((advect_th .and. current_state%th%active) .or. (advect_q .and. current_state%number_q_fields > 0)) &
         call log_master_log(LOG_ERROR, "gpu_dyn pw_advection: flow fields only")
    if (.not. advect_flow) return
    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    associate(vc => current_state%global_grid%configuration%vertical, &
         hc => current_state%global_grid%configuration%horizontal)
      call pw_kernel(nz, ny, nx, ys, ye, xs, xe, l_toplevel, hc%tcx, hc%tcy, vc%tzc1, vc%tzc2, vc%tzd1, vc%tzd2, &
           current_state%u%data, current_state%v%data, current_state%w%data, current_state%su%data, &
           current_state%sv%data, current_state%sw%data)
    end associate
  end subroutine gpu_pwadvection_timestep

  subroutine pw_kernel(nz, ny, nx, ys, ye, xs, xe, toplevel, tcx, tcy, tzc1, tzc2, tzd1, tzd2, u, v, w, su, sv, sw)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    logical, intent(in) :: toplevel
    real(kind=DEFAULT_PRECISION), intent(in) :: tcx, tcy
    real(kind=DEFAULT_PRECISION), intent(in), dimension(nz) :: tzc1, tzc2, tzd1, tzd2
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: u, v, w
    real(kind=FIELD_PRECISION), intent(inout), dimension(nz, ny, nx) :: su, sv, sw
    integer :: i, j, k

    !$acc parallel loop collapse(3) default(present)
    do i=xs, xe
      do j=ys, ye
        do k=2, nz
          if (k < nz) then
#include "gpu_pw_body.inc"
          else if (toplevel) then
#include "gpu_pw_top.inc"
          end if
        end do
      end do
    end do
  end subroutine pw_kernel
end module gpu_pwadvection_mod
