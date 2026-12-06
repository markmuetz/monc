!> Whole-field (OpenACC) version of lower_bc: prescribed surface fluxes, convective case (BOMEX), and the simple
!! (no surface boundary conditions) case. The periodic wrapping of level 1 of th and q after the kernel is
!! lowerbc_mod's complete_async_wrapping on the device (level1_wrap_any: same edges, same order, MPI or local copies).
module gpu_lowerbc_mod
  use state_mod, only : model_state_type, FORWARD_STEPPING, PRESCRIBED_SURFACE_FLUXES
  use prognostics_mod, only : prognostic_field_type
  use datadefn_mod, only : DEFAULT_PRECISION, FIELD_PRECISION
  use logging_mod, only : LOG_ERROR, log_master_log
  use optionsdatabase_mod, only : options_get_logical
  use science_constants_mod, only : von_karman_constant, smallp, alphah, z0, z0th, convective_limit, gammah
  use gpu_pointwise_mod, only : grid_dims
  use gpu_halo_mod, only : single_rank, exchange_peer
  use grids_mod, only : X_INDEX, Y_INDEX
  use lowerbc_mod, only : iqv, viscous_courant_coefficient, max_diff_or_visc
  implicit none

#ifndef TEST_MODE
  private
#endif

  logical, save :: rcemip_read=.false., l_rcemip=.false.
  real(kind=FIELD_PRECISION), dimension(:), allocatable, save :: wsy, wry, wsx, wrx   ! level-1 wrap buffers

  public gpu_lowerbc_timestep, level1_wrap_any   ! level1_wrap_any public for the standalone halo test
contains

  subroutine gpu_lowerbc_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state

    if (current_state%immersed%ib_enabled) return
    if (current_state%n_tracers > 0) call log_master_log(LOG_ERROR, "gpu_dyn lower_bc: no tracers")
    if (current_state%field_stepping == FORWARD_STEPPING) then
      call lower_bc(current_state, current_state%u, current_state%v, current_state%th, current_state%th, &
           current_state%q, current_state%q)
    else if (current_state%scalar_stepping == FORWARD_STEPPING) then
      call lower_bc(current_state, current_state%zu, current_state%zv, current_state%th, current_state%zth, &
           current_state%q, current_state%zq)
    else
      call lower_bc(current_state, current_state%zu, current_state%zv, current_state%zth, current_state%zth, &
           current_state%zq, current_state%zq)
    end if
  end subroutine gpu_lowerbc_timestep

  !> Arguments as lowerbc's compute_lower_boundary_conditions: th and q are written, zth and zq are wrapped
  subroutine lower_bc(current_state, zu, zv, zth, th, zq, q)
    type(model_state_type), target, intent(inout) :: current_state
    type(prognostic_field_type), intent(inout) :: zu, zv, zth, th
    type(prognostic_field_type), dimension(:), intent(inout) :: zq, q
    integer :: nz, ny, nx, ys, ye, xs, xe, n, nq
    real(kind=DEFAULT_PRECISION) :: cvis_col
    logical :: do_q

    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    nq=current_state%number_q_fields
    if (.not. current_state%use_viscosity_and_diffusion .or. .not. current_state%use_surface_boundary_conditions) then
      call simple_level1(nz, ny, nx, current_state%backscatter, current_state%vis_coefficient%data, &
           current_state%diff_coefficient%data, current_state%dis%data)
      if (current_state%backscatter .and. current_state%th%active) &
           call set_level1(1, ny, nx, current_state%dis_th%data)
      if (current_state%th%active) call copy_level2(nz, ny, nx, th%data)
      do n=1, nq
        call copy_level2(nz, ny, nx, q(n)%data)
        if (current_state%backscatter) call set_level1(1, ny, nx, current_state%disq(n)%data)
      end do
      return
    end if
    if (current_state%type_of_surface_boundary_conditions /= PRESCRIBED_SURFACE_FLUXES .or. &
         current_state%fbuoy < 0.0_DEFAULT_PRECISION) &
         call log_master_log(LOG_ERROR, "gpu_dyn lower_bc: only prescribed surface fluxes, convective or neutral case")
    if (.not. rcemip_read) then
      l_rcemip=options_get_logical(current_state%options_database, "l_rcemip_lowerbc")
      rcemip_read=.true.
    end if
    do_q=nq > 0
    if (do_q) then
      call convective(nz, ny, nx, ys-1, ye+1, xs-1, xe+1, current_state, current_state%zu%data, zu%data, zv%data, &
           th%data, q(iqv)%data, do_q, cvis_col)
    else
      if (allocated(th%data)) then
        call convective(nz, ny, nx, ys-1, ye+1, xs-1, xe+1, current_state, current_state%zu%data, zu%data, zv%data, &
             th%data, th%data, do_q, cvis_col)
      else   ! no theta (enable_theta=.false.): stand-in, never read or written (th_active false, do_q false)
        call convective(nz, ny, nx, ys-1, ye+1, xs-1, xe+1, current_state, current_state%zu%data, zu%data, zv%data, &
             current_state%vis_coefficient%data, current_state%vis_coefficient%data, do_q, cvis_col)
      end if
    end if
    current_state%cvis=max(current_state%cvis, cvis_col)
    ! dis, dis_th, disq have one level (lowerbc.F90 allocate_applicable_fields)
    call set_level1_region(1, ny, nx, ys-1, ye+1, xs-1, xe+1, current_state%dis%data)
    call set_level1_region(1, ny, nx, ys-1, ye+1, xs-1, xe+1, current_state%dis_th%data)
    if (current_state%backscatter) then
      do n=1, nq
        call set_level1_region(1, ny, nx, ys-1, ye+1, xs-1, xe+1, current_state%disq(n)%data)
      end do
    end if
    if (single_rank(current_state)) then
      ! complete_async_wrapping on one rank: level-1 periodic copies, y rows over all x, then x columns over all y
      if (current_state%th%active) call level1_wrap(nz, ny, nx, ys, ye, xs, xe, zth%data)
      do n=1, nq
        call level1_wrap(nz, ny, nx, ys, ye, xs, xe, zq(n)%data)
      end do
    else
      if (current_state%th%active) call level1_wrap_any(current_state, nz, ny, nx, ys, ye, xs, xe, zth%data)
      do n=1, nq
        call level1_wrap_any(current_state, nz, ny, nx, ys, ye, xs, xe, zq(n)%data)
      end do
    end if
  end subroutine lower_bc

  !> lowerbc.F90 complete_async_wrapping for one field, any decomposition: ranks on the first/last row (column) of
  !! the process grid exchange level 1 of two rows (columns) over all x (y) with the rank at the other end; both
  !! buffers are packed before either is unpacked; MPI unpacks (y, x) come before the local copies (y, x), which are
  !! done where the other end is this rank.
  subroutine level1_wrap_any(current_state, nz, ny, nx, ys, ye, xs, xe, a)
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=FIELD_PRECISION), intent(inout) :: a(nz, ny, nx)
    integer :: me, yt, xt, yc, xc, r0, c0, i, j
    logical :: ympi, xmpi
    me=current_state%parallel%my_rank
    yc=current_state%parallel%my_coords(Y_INDEX); xc=current_state%parallel%my_coords(X_INDEX)
    yt=-1; xt=-1
    if (yc == 0 .or. yc == current_state%parallel%dim_sizes(Y_INDEX)-1) &
         yt=merge(current_state%local_grid%neighbours(Y_INDEX, 1), current_state%local_grid%neighbours(Y_INDEX, 3), yc == 0)
    if (xc == 0 .or. xc == current_state%parallel%dim_sizes(X_INDEX)-1) &
         xt=merge(current_state%local_grid%neighbours(X_INDEX, 1), current_state%local_grid%neighbours(X_INDEX, 3), xc == 0)
    ympi=yt >= 0 .and. yt /= me
    xmpi=xt >= 0 .and. xt /= me
    if (.not. allocated(wsy)) then
      allocate(wsy(2*nx), wry(2*nx), wsx(2*ny), wrx(2*ny))
      !$acc enter data create(wsy, wry, wsx, wrx)
    end if
    if (ympi) then
      r0=merge(ys, ye-1, yc == 0)
      !$acc parallel loop default(present)
      do i=1, nx
        wsy(i)=a(1,r0,i)
        wsy(nx+i)=a(1,r0+1,i)
      end do
    end if
    if (xmpi) then
      c0=merge(xs, xe-1, xc == 0)
      !$acc parallel loop default(present)
      do j=1, ny
        wsx(j)=a(1,j,c0)
        wsx(ny+j)=a(1,j,c0+1)
      end do
    end if
    if (ympi) call exchange_peer(current_state, wsy, wry, 2*nx, yt, 301)
    if (xmpi) call exchange_peer(current_state, wsx, wrx, 2*ny, xt, 302)
    if (ympi) then
      r0=merge(1, ye+1, yc == 0)
      !$acc parallel loop default(present)
      do i=1, nx
        a(1,r0,i)=wry(i)
        a(1,r0+1,i)=wry(nx+i)
      end do
    end if
    if (xmpi) then
      c0=merge(1, xe+1, xc == 0)
      !$acc parallel loop default(present)
      do j=1, ny
        a(1,j,c0)=wrx(j)
        a(1,j,c0+1)=wrx(ny+j)
      end do
    end if
    if (yt == me) then
      !$acc parallel loop default(present)
      do i=1, nx
        a(1,1,i)=a(1,ye-1,i)
        a(1,2,i)=a(1,ye,i)
        a(1,ye+1,i)=a(1,ys,i)
        a(1,ye+2,i)=a(1,ys+1,i)
      end do
    end if
    if (xt == me) then
      !$acc parallel loop default(present)
      do j=1, ny
        a(1,j,1)=a(1,j,xe-1)
        a(1,j,2)=a(1,j,xe)
        a(1,j,xe+1)=a(1,j,xs)
        a(1,j,xe+2)=a(1,j,xs+1)
      end do
    end if
  end subroutine level1_wrap_any

  subroutine level1_wrap(nz, ny, nx, ys, ye, xs, xe, a)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=FIELD_PRECISION), intent(inout) :: a(nz, ny, nx)
    integer :: i, j
    !$acc parallel loop default(present)
    do i=1, nx
      a(1,1,i)=a(1,ye-1,i)
      a(1,2,i)=a(1,ye,i)
      a(1,ye+1,i)=a(1,ys,i)
      a(1,ye+2,i)=a(1,ys+1,i)
    end do
    !$acc parallel loop default(present)
    do j=1, ny
      a(1,j,1)=a(1,j,xe-1)
      a(1,j,2)=a(1,j,xe)
      a(1,j,xe+1)=a(1,j,xs)
      a(1,j,xe+2)=a(1,j,xs+1)
    end do
  end subroutine level1_wrap

  !> handle_convective_fluxes (fbuoy > 0) or handle_neutral_fluxes (fbuoy = 0) for columns ys..ye, xs..xe (interior plus one halo ring).
  !! czu is current_state%zu (the original takes the u at i from it and the u at i-1 from the zu argument).
  subroutine convective(nz, ny, nx, ys, ye, xs, xe, current_state, czu, zu, zv, th, qv, do_q, cvis_out)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    type(model_state_type), target, intent(inout) :: current_state
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: czu, zu, zv
    real(kind=FIELD_PRECISION), intent(inout), dimension(nz, ny, nx) :: th, qv
    logical, intent(in) :: do_q
    real(kind=DEFAULT_PRECISION), intent(out) :: cvis_out

    call convective_kernel(nz, ny, nx, ys, ye, xs, xe, czu, zu, zv, th, qv, do_q, &
         current_state%vis_coefficient%data, current_state%diff_coefficient%data, current_state%ugal, &
         current_state%vgal, l_rcemip, current_state%fbuoy, current_state%global_grid%configuration%vertical%czn, &
         current_state%global_grid%configuration%vertical%zlogth, current_state%global_grid%configuration%vertical%zn(2), &
         current_state%global_grid%configuration%vertical%dzn(2), current_state%global_grid%configuration%vertical%thref(1), &
         current_state%global_grid%configuration%vertical%thref(2), current_state%surface_temperature_flux, &
         current_state%surface_vapour_flux, current_state%th%active, current_state%lookup_table_entries, &
         current_state%lookup_table_ustr, current_state%velmin, current_state%aloginv, current_state%cneut, &
         current_state%cfc, von_karman_constant, smallp, alphah, z0, z0th, convective_limit, gammah, &
         max_diff_or_visc, viscous_courant_coefficient, current_state%fbuoy == 0.0_DEFAULT_PRECISION, &
         current_state%global_grid%configuration%vertical%vk_on_zlogm, &
         current_state%global_grid%configuration%vertical%zlogm, cvis_out)
  end subroutine convective

  subroutine convective_kernel(nz, ny, nx, ys, ye, xs, xe, czu, zu, zv, th, qv, do_q, vis, diff, ugal, vgal, &
       l_rcemip, fbuoy, czn, zlogth, zn2, dzn2, thref1, thref2, stf, svf, th_active, nlook, lookup, velmin, aloginv, &
       cneut, cfc, vk, smallp, alphah, z0, z0th, convective_limit, gammah, max_dv, vcc, neutral, vk_on_zlogm, zlogm, &
       cvis_out)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe, nlook
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: czu, zu, zv
    real(kind=FIELD_PRECISION), intent(inout), dimension(nz, ny, nx) :: th, qv, vis, diff
    logical, intent(in) :: do_q, l_rcemip, th_active, neutral
    real(kind=DEFAULT_PRECISION), intent(in) :: ugal, vgal, fbuoy, czn, zlogth, zn2, dzn2, thref1, thref2, stf, svf, &
         lookup(nlook), velmin, aloginv, cneut, cfc, vk, smallp, alphah, z0, z0th, convective_limit, gammah, max_dv, vcc, &
         vk_on_zlogm, zlogm
    real(kind=DEFAULT_PRECISION), intent(out) :: cvis_out
    integer :: i, j, ilook
    real(kind=DEFAULT_PRECISION) :: hv, ustr, rpos, vc, dc, cv

    cv=0.0_DEFAULT_PRECISION
    !$acc parallel loop collapse(2) default(present) private(hv, ustr, rpos, ilook, vc, dc) &
    !$acc reduction(max:cv)
    do i=xs, xe
      do j=ys, ye
        hv=0.0_DEFAULT_PRECISION
        hv=(0.5_DEFAULT_PRECISION*(czu(2,j,i)+zu(2,j,i-1))+ugal)**2
        hv=hv+(0.5_DEFAULT_PRECISION*(zv(2,j,i)+zv(2,j-1,i))+vgal)**2
        hv=sqrt(hv)+smallp
        if (l_rcemip) hv=max(hv, 1.0_DEFAULT_PRECISION)
        if (neutral) then
          ! handle_neutral_fluxes
          ustr=hv*vk_on_zlogm
          vc=czn*ustr**2/hv
          dc=vc*zlogm/(alphah*zlogth)
        else
        ! look(): ustar from the lookup table
        rpos=1.0_DEFAULT_PRECISION+real(nlook-1)*log(hv/velmin)*aloginv
        ilook=int(rpos)
        if (ilook >= 1) then
          if (ilook < nlook) then
            ustr=lookup(ilook)+(rpos-real(ilook))*(lookup(ilook+1)-lookup(ilook))
          else
            ustr=hv*cneut
          end if
        else
          ustr=hv**(-convective_limit)*cfc
        end if
        vc=czn*ustr**2/hv
        dc=(vk*czn*ustr/alphah)/(zlogth-2.*log((1.+sqrt(1.+gammah*vk*fbuoy*(zn2+z0)/ustr**3))/ &
             (1.+sqrt(1.+gammah*vk*fbuoy*z0th/ustr**3))))
        end if
        vc=min(vc, max_dv)
        dc=min(dc, max_dv)
        vis(1,j,i)=vc
        diff(1,j,i)=dc
        if (th_active) th(1,j,i)=(stf*dzn2/dc)+th(2,j,i)-thref1+thref2
        if (do_q) qv(1,j,i)=qv(2,j,i)+svf*dzn2/dc
        cv=max(cv, max(vc, dc)*vcc)
      end do
    end do
    cvis_out=cv
  end subroutine convective_kernel

  subroutine set_level1_region(nz, ny, nx, ys, ye, xs, xe, a)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=FIELD_PRECISION), intent(inout) :: a(nz, ny, nx)
    integer :: i, j
    !$acc parallel loop collapse(2) default(present)
    do i=xs, xe
      do j=ys, ye
        a(1,j,i)=0.0_DEFAULT_PRECISION
      end do
    end do
  end subroutine set_level1_region

  subroutine set_level1(nz, ny, nx, a)
    integer, intent(in) :: nz, ny, nx
    real(kind=FIELD_PRECISION), intent(inout) :: a(nz, ny, nx)
    call set_level1_region(nz, ny, nx, 1, ny, 1, nx, a)
  end subroutine set_level1

  subroutine copy_level2(nz, ny, nx, a)
    integer, intent(in) :: nz, ny, nx
    real(kind=FIELD_PRECISION), intent(inout) :: a(nz, ny, nx)
    integer :: i, j
    !$acc parallel loop collapse(2) default(present)
    do i=1, nx
      do j=1, ny
        a(1,j,i)=a(2,j,i)
      end do
    end do
  end subroutine copy_level2

  subroutine simple_level1(nz, ny, nx, backscatter, vis, diff, dis)
    integer, intent(in) :: nz, ny, nx
    logical, intent(in) :: backscatter
    real(kind=FIELD_PRECISION), intent(inout), dimension(nz, ny, nx) :: vis, diff
    real(kind=FIELD_PRECISION), intent(inout), dimension(1, ny, nx) :: dis   ! one level (lowerbc.F90)
    call set_level1(nz, ny, nx, vis)
    call set_level1(nz, ny, nx, diff)
    if (backscatter) call set_level1(1, ny, nx, dis)
  end subroutine simple_level1
end module gpu_lowerbc_mod
