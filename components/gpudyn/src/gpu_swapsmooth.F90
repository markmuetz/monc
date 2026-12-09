!> Whole-field (OpenACC) version of swap_smooth: the swap and Robert filter over all interior columns.
!! Same arithmetic as components/swapsmooth/src/swapsmooth.F90; the mean-profile part (1D) runs on the host.
module gpu_swapsmooth_mod
  use state_mod, only : model_state_type, FORWARD_STEPPING
  use grids_mod, only : X_INDEX, Y_INDEX, Z_INDEX
  use datadefn_mod, only : DEFAULT_PRECISION, FIELD_PRECISION
  use logging_mod, only : LOG_ERROR, log_master_log
  implicit none

#ifndef TEST_MODE
  private
#endif

  public gpu_swapsmooth_timestep
contains

  subroutine gpu_swapsmooth_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state

    integer :: nz, ny, nx, ys, ye, xs, xe, n
    real(kind=DEFAULT_PRECISION) :: tsmth, ugal, vgal
    logical :: mean_profiles_active

    nz=size(current_state%u%data, 1); ny=size(current_state%u%data, 2); nx=size(current_state%u%data, 3)
    ys=current_state%local_grid%local_domain_start_index(Y_INDEX); ye=current_state%local_grid%local_domain_end_index(Y_INDEX)
    xs=current_state%local_grid%local_domain_start_index(X_INDEX); xe=current_state%local_grid%local_domain_end_index(X_INDEX)
    tsmth=current_state%tsmth; ugal=current_state%ugal; vgal=current_state%vgal

    if (current_state%field_stepping == FORWARD_STEPPING) then
      call classic_wind(nz, ny, nx, ys, ye, xs, xe, current_state%u%data, current_state%zu%data)
      call classic_wind(nz, ny, nx, ys, ye, xs, xe, current_state%v%data, current_state%zv%data)
      call classic_wind(nz, ny, nx, ys, ye, xs, xe, current_state%w%data, current_state%zw%data)
      if (current_state%th%active) &
           call classic_wind(nz, ny, nx, ys, ye, xs, xe, current_state%th%data, current_state%zth%data)
      do n=1, current_state%number_q_fields
        if (current_state%q(n)%active) &
             call classic_wind(nz, ny, nx, ys, ye, xs, xe, current_state%q(n)%data, current_state%zq(n)%data)
      end do
      do n=1, current_state%n_tracers
        call classic_wind(nz, ny, nx, ys, ye, xs, xe, current_state%tracer(n)%data, current_state%ztracer(n)%data)
      end do
    else
      call robert_wind(nz, ny, nx, ys, ye, xs, xe, tsmth, ugal, current_state%u%data, current_state%zu%data, &
           current_state%savu%data)
      call robert_wind(nz, ny, nx, ys, ye, xs, xe, tsmth, vgal, current_state%v%data, current_state%zv%data, &
           current_state%savv%data)
      call robert_wind(nz, ny, nx, ys, ye, xs, xe, tsmth, 0.0_DEFAULT_PRECISION, current_state%w%data, &
           current_state%zw%data, current_state%savw%data)
      if (current_state%th%active) &
           call robert_scalar(nz, ny, nx, ys, ye, xs, xe, tsmth, current_state%th%data, current_state%zth%data)
      do n=1, current_state%number_q_fields
        if (current_state%q(n)%active) &
             call robert_scalar(nz, ny, nx, ys, ye, xs, xe, tsmth, current_state%q(n)%data, current_state%zq(n)%data)
      end do
      do n=1, current_state%n_tracers
        call robert_scalar(nz, ny, nx, ys, ye, xs, xe, tsmth, current_state%tracer(n)%data, &
             current_state%ztracer(n)%data)
      end do
    end if

    mean_profiles_active=allocated(current_state%global_grid%configuration%vertical%olubar)
    if (mean_profiles_active) then
      if (current_state%field_stepping == FORWARD_STEPPING) then
        call classic_profiles(current_state)
      else
        call robert_profiles(current_state)
      end if
    end if
  end subroutine gpu_swapsmooth_timestep

  !> Classic swap (no smoothing: c1=1, c2=-1), as swap_and_smooth_classic with old_smoother=.false.
  subroutine classic_wind(nz, ny, nx, ys, ye, xs, xe, f, zf)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=FIELD_PRECISION), intent(inout) :: f(nz, ny, nx), zf(nz, ny, nx)
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: existing_value, c1, c2

    c1=1.0_DEFAULT_PRECISION; c2=-1.0_DEFAULT_PRECISION
    !$acc parallel loop collapse(3) default(present) private(existing_value)
    do i=xs, xe
      do j=ys, ye
        do k=1, nz
          existing_value=f(k,j,i)+zf(k,j,i)
          f(k,j,i)=existing_value*c1+f(k,j,i)*c2
          zf(k,j,i)=existing_value-f(k,j,i)
        end do
      end do
    end do
  end subroutine classic_wind

  subroutine robert_wind(nz, ny, nx, ys, ye, xs, xe, tsmth, gal, f, zf, savf)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION), intent(in) :: tsmth, gal
    real(kind=FIELD_PRECISION), intent(inout) :: f(nz, ny, nx), zf(nz, ny, nx)
    real(kind=FIELD_PRECISION), intent(in) :: savf(nz, ny, nx)
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: existing_value, c1, c2

    c1=1.0_DEFAULT_PRECISION-2.0_DEFAULT_PRECISION*tsmth
    c2=tsmth
    !$acc parallel loop collapse(3) default(present) private(existing_value)
    do i=xs, xe
      do j=ys, ye
        do k=1, nz
          existing_value=f(k,j,i)
          f(k,j,i)=zf(k,j,i)
          zf(k,j,i)=c1*existing_value+c2*(f(k,j,i)+savf(k,j,i)-gal)
        end do
      end do
    end do
  end subroutine robert_wind

  subroutine robert_scalar(nz, ny, nx, ys, ye, xs, xe, tsmth, f, zf)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION), intent(in) :: tsmth
    real(kind=FIELD_PRECISION), intent(inout) :: f(nz, ny, nx), zf(nz, ny, nx)
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: existing_value

    !$acc parallel loop collapse(3) default(present) private(existing_value)
    do i=xs, xe
      do j=ys, ye
        do k=1, nz
          existing_value=zf(k,j,i)
          zf(k,j,i)=f(k,j,i)+tsmth*existing_value
          f(k,j,i)=existing_value
        end do
      end do
    end do
  end subroutine robert_scalar

  !> Host: classic_for_average_profiles with old_smoother=.false. (swapsmooth.F90)
  subroutine classic_profiles(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: k, n
    real(kind=DEFAULT_PRECISION) :: c1, c2

    c1=1.0_DEFAULT_PRECISION; c2=-1.0_DEFAULT_PRECISION
    associate(vc => current_state%global_grid%configuration%vertical)
      do k=1, current_state%global_grid%size(Z_INDEX)
        vc%olzubar(k)=vc%olubar(k)+vc%olzubar(k)
        vc%olubar(k)=vc%olzubar(k)*c1+vc%olubar(k)*c2
        vc%olzubar(k)=vc%olzubar(k)-vc%olubar(k)
        vc%olzvbar(k)=vc%olvbar(k)+vc%olzvbar(k)
        vc%olvbar(k)=vc%olzvbar(k)*c1+vc%olvbar(k)*c2
        vc%olzvbar(k)=vc%olzvbar(k)-vc%olvbar(k)
        if (current_state%th%active) then
          vc%olzthbar(k)=vc%olthbar(k)+vc%olzthbar(k)
          vc%olthbar(k)=vc%olzthbar(k)*c1+vc%olthbar(k)*c2
          vc%olzthbar(k)=vc%olzthbar(k)-vc%olthbar(k)
        end if
        do n=1, current_state%number_q_fields
          vc%olzqbar(k,n)=vc%olqbar(k,n)+vc%olzqbar(k,n)
          vc%olqbar(k,n)=vc%olzqbar(k,n)*c1+vc%olqbar(k,n)*c2
          vc%olzqbar(k,n)=vc%olzqbar(k,n)-vc%olqbar(k,n)
        end do
      end do
    end associate
  end subroutine classic_profiles

  !> Host: robert_filter_for_average_profiles (swapsmooth.F90)
  subroutine robert_profiles(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: k, n
    real(kind=DEFAULT_PRECISION) :: c1, c2, existing_value

    c1=1.0_DEFAULT_PRECISION-2.0_DEFAULT_PRECISION*current_state%tsmth
    c2=current_state%tsmth
    associate(vc => current_state%global_grid%configuration%vertical)
      do k=1, current_state%global_grid%size(Z_INDEX)
        existing_value=vc%olubar(k)
        vc%olubar(k)=vc%olzubar(k)
        vc%olzubar(k)=c1*existing_value+c2*(vc%olubar(k)+vc%savolubar(k))
        existing_value=vc%olvbar(k)
        vc%olvbar(k)=vc%olzvbar(k)
        vc%olzvbar(k)=c1*existing_value+c2*(vc%olvbar(k)+vc%savolvbar(k))
        if (current_state%th%active) then
          existing_value=vc%olzthbar(k)
          vc%olzthbar(k)=vc%olthbar(k)+current_state%tsmth*existing_value
          vc%olthbar(k)=existing_value
        end if
        do n=1, current_state%number_q_fields
          existing_value=vc%olzqbar(k,n)
          vc%olzqbar(k,n)=vc%olqbar(k,n)+current_state%tsmth*existing_value
          vc%olqbar(k,n)=existing_value
        end do
      end do
    end associate
  end subroutine robert_profiles
end module gpu_swapsmooth_mod
