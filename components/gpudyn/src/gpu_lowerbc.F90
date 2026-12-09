!> Whole-field (OpenACC) version of lower_bc: prescribed surface fluxes (convective, neutral and stable cases),
!! prescribed surface values (temperature and vapour, Monin-Obukhov solve per column; stratocumulus, RCE) and the
!! simple (no surface boundary conditions) case, and the tracer surface conditions (trajectory and radioactive
!! tracers). The periodic wrapping of level 1 of th, q and the tracers after the kernel is lowerbc_mod's
!! complete_async_wrapping on the device (level1_wrap_any: same edges, same order, MPI or local copies).
module gpu_lowerbc_mod
  use state_mod, only : model_state_type, FORWARD_STEPPING, PRESCRIBED_SURFACE_FLUXES, PRESCRIBED_SURFACE_VALUES
  use prognostics_mod, only : prognostic_field_type
  use datadefn_mod, only : DEFAULT_PRECISION, FIELD_PRECISION
  use logging_mod, only : LOG_ERROR, log_master_log
  use optionsdatabase_mod, only : options_get_logical
  use science_constants_mod, only : von_karman_constant, smallp, alphah, z0, z0th, convective_limit, gammah, G, &
       betam, betah, pi
  use tracers_mod, only : TRACER_SURFACE_FLUX_FROM_DECAY, TRACER_SURFACE_FLUX_SPECIFIED, TRACER_SURFACE_VALUE_SPECIFIED
  use gpu_pointwise_mod, only : grid_dims
  use gpu_halo_mod, only : single_rank, exchange_peer
  use grids_mod, only : X_INDEX, Y_INDEX
  use lowerbc_mod, only : iqv, viscous_courant_coefficient, max_diff_or_visc, CONVERGENCE_SUCCESS, &
       CONVERGENCE_RICHARDSON_TOO_LARGE, CONVERGENCE_FAILURE, smth, tolm, tolt, tstrcona, tstrconb, x4con, xx0con, &
       y2con, yy0con, eecon, rhmbc, ddbc, ddbc_x4, r2ddbc, rcmbc
  implicit none

#ifndef TEST_MODE
  private
#endif

  ! Monin-Obukhov constants for prescribed surface values, packed into one array for the device (copyin): lowerbc_mod's
  ! module variables (set in its initialisation) and the grid and state values its mostbc reads.
  integer, parameter :: MO_VK=1, MO_VK_ON_ZLOGM=2, MO_ZLOGM=3, MO_ZLOGTH=4, MO_ELLMOCON=5, MO_CMBC=6, &
       MO_TSTRCONA=7, MO_TSTRCONB=8, MO_X4CON=9, MO_XX0CON=10, MO_Y2CON=11, MO_YY0CON=12, MO_EECON=13, MO_RHMBC=14, &
       MO_DDBC=15, MO_DDBC_X4=16, MO_R2DDBC=17, MO_RCMBC=18, MO_SMALLP=19, NMO=19
  ! Status of the per-column solve beyond lowerbc_mod's CONVERGENCE_* codes: a negative square root in the unstable
  ! iteration (the original stops with "Negative square root in x4/y2")
  integer, parameter :: MO_NEGATIVE_SQRT=4
  ! Prescribed surface fluxes: lowerbc.F90's handle_convective_fluxes (fbuoy > 0), handle_neutral_fluxes (fbuoy = 0)
  ! and handle_stable_fluxes (fbuoy < 0)
  integer, parameter :: FLUX_CONVECTIVE=1, FLUX_NEUTRAL=0, FLUX_STABLE=-1

  logical, save :: rcemip_read=.false., l_rcemip=.false.
  real(kind=FIELD_PRECISION), dimension(:), allocatable, save :: wsy, wry, wsx, wrx   ! level-1 wrap buffers

  public gpu_lowerbc_timestep, level1_wrap_any   ! level1_wrap_any public for the standalone halo test
contains

  subroutine gpu_lowerbc_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state

    if (current_state%immersed%ib_enabled) return
    if (current_state%field_stepping == FORWARD_STEPPING) then
      call lower_bc(current_state, current_state%u, current_state%v, current_state%th, current_state%th, &
           current_state%q, current_state%q, current_state%tracer, current_state%tracer)
    else if (current_state%scalar_stepping == FORWARD_STEPPING) then
      call lower_bc(current_state, current_state%zu, current_state%zv, current_state%th, current_state%zth, &
           current_state%q, current_state%zq, current_state%tracer, current_state%ztracer)
    else
      call lower_bc(current_state, current_state%zu, current_state%zv, current_state%zth, current_state%zth, &
           current_state%zq, current_state%zq, current_state%ztracer, current_state%ztracer)
    end if
  end subroutine gpu_lowerbc_timestep

  !> Arguments as lowerbc's compute_lower_boundary_conditions: th, q and tracer are written, zth, zq and ztracer are
  !! wrapped (ztracer is also written for tracers with a prescribed surface value)
  subroutine lower_bc(current_state, zu, zv, zth, th, zq, q, ztracer, tracer)
    type(model_state_type), target, intent(inout) :: current_state
    type(prognostic_field_type), intent(inout) :: zu, zv, zth, th
    type(prognostic_field_type), dimension(:), intent(inout) :: zq, q, ztracer, tracer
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
    if (.not. rcemip_read) then
      l_rcemip=options_get_logical(current_state%options_database, "l_rcemip_lowerbc")
      rcemip_read=.true.
    end if
    do_q=nq > 0
    if (current_state%type_of_surface_boundary_conditions == PRESCRIBED_SURFACE_VALUES) then
      call fixed_surface_values(current_state, nz, ny, nx, ys-1, ye+1, xs-1, xe+1, zu, zv, zth, th, zq, q, cvis_col)
    else if (do_q) then
      call convective(nz, ny, nx, ys-1, ye+1, xs-1, xe+1, current_state, current_state%zu%data, zu%data, zv%data, &
           th%data, q(iqv)%data, do_q, cvis_col)
      if (current_state%fbuoy < 0.0_DEFAULT_PRECISION) then
        ! too stable for turbulence: handle_stable_fluxes also sets level 1 of the other q fields
        do n=1, nq
          if (n /= iqv) call stable_level1_q(nz, ny, nx, ys-1, ye+1, xs-1, xe+1, current_state%zu%data, zu%data, &
               zv%data, current_state%ugal, current_state%vgal, l_rcemip, smallp, current_state%fbuoy, &
               von_karman_constant, betam, current_state%global_grid%configuration%vertical%zn(2), &
               current_state%global_grid%configuration%vertical%zlogm, q(n)%data)
        end do
      end if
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
    if (current_state%n_tracers > 0) call tracer_surface(current_state, nz, ny, nx, ys-1, ye+1, xs-1, xe+1, ztracer, tracer)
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
      do n=1, current_state%n_tracers
        call level1_wrap(nz, ny, nx, ys, ye, xs, xe, ztracer(n)%data)
      end do
    else
      if (current_state%th%active) call level1_wrap_any(current_state, nz, ny, nx, ys, ye, xs, xe, zth%data)
      do n=1, nq
        call level1_wrap_any(current_state, nz, ny, nx, ys, ye, xs, xe, zq(n)%data)
      end do
      do n=1, current_state%n_tracers
        call level1_wrap_any(current_state, nz, ny, nx, ys, ye, xs, xe, ztracer(n)%data)
      end do
    end if
  end subroutine lower_bc

  !> lowerbc.F90 compute_tracer_lower_boundary_conditions for columns ys..ye, xs..xe: the trajectory tracers have no
  !! surface flux (level 1 = level 2); each radioactive tracer has a surface flux from its decay, a specified surface
  !! flux, or a specified surface value, where the diffusion coefficient at level 1 is not small, else no flux.
  subroutine tracer_surface(current_state, nz, ny, nx, ys, ye, xs, xe, ztracer, tracer)
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    type(prognostic_field_type), dimension(:), intent(inout) :: ztracer, tracer
    real(kind=DEFAULT_PRECISION), parameter :: sec_in_hour=3600.0
    real(kind=DEFAULT_PRECISION) :: flux
    integer :: n, i

    if (current_state%traj_tracer_index > 0) then
      do n=1, 5
        i=n+current_state%traj_tracer_index-1
        call copy_level2_region(nz, ny, nx, ys, ye, xs, xe, tracer(i)%data)
      end do
    end if
    do n=1, current_state%n_radioactive_tracers
      i=n+current_state%radioactive_tracer_index-1
      flux=0.0_DEFAULT_PRECISION
      if (current_state%tracer_surf_bc_opt(n) == TRACER_SURFACE_FLUX_FROM_DECAY) then
        flux=current_state%tracer_decay_rate(n)*current_state%surface_pressure/(G*sec_in_hour)
      else if (current_state%tracer_surf_bc_opt(n) == TRACER_SURFACE_FLUX_SPECIFIED) then
        flux=current_state%tracer_surf_bc(n)
      else if (current_state%tracer_surf_bc_opt(n) == TRACER_SURFACE_VALUE_SPECIFIED) then
        flux=current_state%tracer_surf_bc(n)   ! here the surface value
      end if
      call radioactive_level1(nz, ny, nx, ys, ye, xs, xe, current_state%tracer_surf_bc_opt(n), flux, &
           current_state%global_grid%configuration%vertical%dzn(2), current_state%global_grid%configuration%vertical%rhon(1), &
           current_state%diff_coefficient%data, ztracer(i)%data, tracer(i)%data)
    end do
  end subroutine tracer_surface

  !> Level 1 of one radioactive tracer, per column, as compute_tracer_lower_boundary_conditions: bc is the surface flux
  !! (from decay or specified) or the surface value, by option. ztr and tr may be the same array.
  subroutine radioactive_level1(nz, ny, nx, ys, ye, xs, xe, option, bc, dzn2, rhon1, diff, ztr, tr)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe, option
    real(kind=DEFAULT_PRECISION), intent(in) :: bc, dzn2, rhon1
    real(kind=FIELD_PRECISION), intent(in) :: diff(nz, ny, nx)
    real(kind=FIELD_PRECISION), intent(inout) :: ztr(nz, ny, nx), tr(nz, ny, nx)
    real, parameter :: SMALL=1.E-18
    integer :: i, j

    !$acc parallel loop collapse(2) default(present)
    do i=xs, xe
      do j=ys, ye
        if (abs(diff(1,j,i)) .gt. SMALL) then
          if (option == TRACER_SURFACE_FLUX_FROM_DECAY) then
            tr(1,j,i)=tr(2,j,i)+bc*dzn2/diff(1,j,i)
          else if (option == TRACER_SURFACE_FLUX_SPECIFIED) then
            tr(1,j,i)=tr(2,j,i)+bc*dzn2/(rhon1*diff(1,j,i))
          else if (option == TRACER_SURFACE_VALUE_SPECIFIED) then
            ztr(1,j,i)=2.0*bc-ztr(2,j,i)
            tr(1,j,i)=2.0*bc-tr(2,j,i)
          end if
        else
          tr(1,j,i)=tr(2,j,i)
        end if
      end do
    end do
  end subroutine radioactive_level1

  subroutine copy_level2_region(nz, ny, nx, ys, ye, xs, xe, a)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=FIELD_PRECISION), intent(inout) :: a(nz, ny, nx)
    integer :: i, j
    !$acc parallel loop collapse(2) default(present)
    do i=xs, xe
      do j=ys, ye
        a(1,j,i)=a(2,j,i)
      end do
    end do
  end subroutine copy_level2_region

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

  !> compute_using_fixed_surface_temperature (prescribed surface temperature and vapour) for columns ys..ye, xs..xe
  !! (interior plus one halo ring). Arguments as lower_bc. Stops the run where the original's mostbc would.
  subroutine fixed_surface_values(current_state, nz, ny, nx, ys, ye, xs, xe, zu, zv, zth, th, zq, q, cvis_out)
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    type(prognostic_field_type), intent(inout) :: zu, zv, zth, th
    type(prognostic_field_type), dimension(:), intent(inout) :: zq, q
    real(kind=DEFAULT_PRECISION), intent(out) :: cvis_out
    real(kind=DEFAULT_PRECISION) :: mo(NMO), cqv
    integer :: iwv, worst_status

    associate(vc => current_state%global_grid%configuration%vertical)
      mo(MO_VK)=von_karman_constant; mo(MO_VK_ON_ZLOGM)=vc%vk_on_zlogm; mo(MO_ZLOGM)=vc%zlogm
      mo(MO_ZLOGTH)=vc%zlogth; mo(MO_ELLMOCON)=current_state%ellmocon; mo(MO_CMBC)=current_state%cmbc
      mo(MO_TSTRCONA)=tstrcona; mo(MO_TSTRCONB)=tstrconb; mo(MO_X4CON)=x4con; mo(MO_XX0CON)=xx0con
      mo(MO_Y2CON)=y2con; mo(MO_YY0CON)=yy0con; mo(MO_EECON)=eecon; mo(MO_RHMBC)=rhmbc; mo(MO_DDBC)=ddbc
      mo(MO_DDBC_X4)=ddbc_x4; mo(MO_R2DDBC)=r2ddbc; mo(MO_RCMBC)=rcmbc; mo(MO_SMALLP)=smallp
      if (current_state%number_q_fields > 0) then
        iwv=current_state%water_vapour_mixing_ratio_index
        cqv=0.0_DEFAULT_PRECISION
        if (.not. current_state%passive_q) cqv=current_state%cq(iwv)
        call fixed_values_kernel(nz, ny, nx, ys, ye, xs, xe, current_state%zu%data, zu%data, zv%data, zth%data, &
             th%data, zq(iqv)%data, q(iqv)%data, zq(iwv)%data, q(iwv)%data, .true., .not. current_state%passive_q, &
             current_state%vis_coefficient%data, current_state%diff_coefficient%data, current_state%ugal, &
             current_state%vgal, l_rcemip, mo, vc%czn, vc%zn(2), vc%thref(1), vc%thref(2), cqv, &
             current_state%theta_surf, current_state%theta_virtual_surf, current_state%surface_vapour_mixing_ratio, &
             smallp, viscous_courant_coefficient, cvis_out, worst_status)
      else   ! no q: stand-ins for the q arguments, never read or written
        call fixed_values_kernel(nz, ny, nx, ys, ye, xs, xe, current_state%zu%data, zu%data, zv%data, zth%data, &
             th%data, th%data, th%data, th%data, th%data, .false., .false., &
             current_state%vis_coefficient%data, current_state%diff_coefficient%data, current_state%ugal, &
             current_state%vgal, l_rcemip, mo, vc%czn, vc%zn(2), vc%thref(1), vc%thref(2), 0.0_DEFAULT_PRECISION, &
             current_state%theta_surf, current_state%theta_virtual_surf, current_state%surface_vapour_mixing_ratio, &
             smallp, viscous_courant_coefficient, cvis_out, worst_status)
      end if
    end associate
    if (worst_status == CONVERGENCE_FAILURE) &
         call log_master_log(LOG_ERROR, "gpu_dyn lower_bc: Convergence failure after 200 iterations")
    if (worst_status == MO_NEGATIVE_SQRT) &
         call log_master_log(LOG_ERROR, "gpu_dyn lower_bc: Negative square root in the Monin-Obukhov solve")
  end subroutine fixed_surface_values

  !> One thread per column: wind speed at k=2, virtual-theta difference to the surface, mostbc, then level 1 of the
  !! coefficients, th and vapour as compute_using_fixed_surface_temperature (same expressions, same order).
  !! zth and th (zq and q) are the same array on forward and fully centred steps; both are then given the same value.
  subroutine fixed_values_kernel(nz, ny, nx, ys, ye, xs, xe, czu, zu, zv, zth, th, zqi, qi, zqw, qw, do_q, active_q, &
       vis, diff, ugal, vgal, l_rcemip, mo, czn, zn2, thref1, thref2, cqv, theta_surf, theta_virtual_surf, svmr, &
       smallp, vcc, cvis_out, worst_status)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: czu, zu, zv
    real(kind=FIELD_PRECISION), intent(inout), dimension(nz, ny, nx) :: zth, th, zqi, qi, zqw, qw, vis, diff
    logical, intent(in) :: do_q, active_q, l_rcemip
    real(kind=DEFAULT_PRECISION), intent(in) :: ugal, vgal, mo(NMO), czn, zn2, thref1, thref2, cqv, theta_surf, &
         theta_virtual_surf, svmr, smallp, vcc
    real(kind=DEFAULT_PRECISION), intent(out) :: cvis_out
    integer, intent(out) :: worst_status
    integer :: i, j, st, ws
    real(kind=DEFAULT_PRECISION) :: hv, dthv_surf, ustr, thvstr, cv

    cv=0.0_DEFAULT_PRECISION
    ws=CONVERGENCE_SUCCESS
    !$acc parallel loop collapse(2) default(present) copyin(mo) private(hv, dthv_surf, ustr, thvstr, st) &
    !$acc reduction(max:cv, ws)
    do i=xs, xe
      do j=ys, ye
        hv=0.0_DEFAULT_PRECISION
        hv=(0.5_DEFAULT_PRECISION*(czu(2,j,i)+zu(2,j,i-1))+ugal)**2
        hv=hv+(0.5_DEFAULT_PRECISION*(zv(2,j,i)+zv(2,j-1,i))+vgal)**2
        hv=sqrt(hv)+smallp
        if (l_rcemip) hv=max(hv, 1.0_DEFAULT_PRECISION)
        if (active_q) then
          dthv_surf=zth(2,j,i)+thref2*(1.0_DEFAULT_PRECISION+cqv*zqw(2,j,i))-theta_virtual_surf
        else   ! q passive or absent: no liquid water at level 2 assumed, as the original
          dthv_surf=zth(2,j,i)+thref2-theta_virtual_surf
        end if
        call mostbc_col(hv, dthv_surf, zn2, mo, ustr, thvstr, st)
        ws=max(ws, st)
        vis(1,j,i)=czn*ustr**2/hv
        diff(1,j,i)=czn*ustr*thvstr/(dthv_surf+smallp)
        zth(1,j,i)=2.0*theta_surf-zth(2,j,i)-(thref2+thref1)
        th(1,j,i)=2.0*theta_surf-th(2,j,i)-(thref2+thref1)
        if (do_q) then
          zqi(1,j,i)=zqi(2,j,i)
          qi(1,j,i)=qi(2,j,i)
          if (active_q) then
            zqw(1,j,i)=2.0_DEFAULT_PRECISION*svmr-zqw(2,j,i)
            qw(1,j,i)=2.0_DEFAULT_PRECISION*svmr-qw(2,j,i)
          end if
        end if
        cv=max(cv, max(vis(1,j,i), diff(1,j,i))*vcc)
      end do
    end do
    cvis_out=cv
    worst_status=ws
  end subroutine fixed_values_kernel

  !> lowerbc_mod's mostbc for one column: friction velocity ustrdg and virtual temperature scale tstrdg from the
  !! wind speed delu and the virtual-theta difference delt at height z1 (unstable iteration, stable quadratic, or
  !! neutral). status: CONVERGENCE_* or MO_NEGATIVE_SQRT (CONVERGENCE_RICHARDSON_TOO_LARGE only warns, as the original).
  subroutine mostbc_col(delu, delt, z1, mo, ustrdg, tstrdg, status)
    !$acc routine seq
    real(kind=DEFAULT_PRECISION), intent(in) :: delu, delt, z1, mo(NMO)
    real(kind=DEFAULT_PRECISION), intent(out) :: ustrdg, tstrdg
    integer, intent(out) :: status

    if (delt .lt. 0.0_DEFAULT_PRECISION) then
      if (delu .le. mo(MO_SMALLP)) then
        ustrdg=0.0_DEFAULT_PRECISION
        tstrdg=mo(MO_TSTRCONA)*delt
        status=CONVERGENCE_SUCCESS
      else
        call mo_unstable(delu, delt, mo, ustrdg, tstrdg, status)
      end if
    else if (delt .gt. 0.0_DEFAULT_PRECISION) then
      call mo_stable(delu, delt, mo, ustrdg, tstrdg, status)
    else
      ustrdg=mo(MO_VK_ON_ZLOGM)*delu
      tstrdg=0.0_DEFAULT_PRECISION
      status=CONVERGENCE_SUCCESS
    end if
  end subroutine mostbc_col

  !> solve_monin_obukhov_unstable_case (same iteration, same expressions)
  subroutine mo_unstable(delu, delt, mo, ustrdg, tstrdg, status)
    !$acc routine seq
    real(kind=DEFAULT_PRECISION), intent(in) :: delu, delt, mo(NMO)
    real(kind=DEFAULT_PRECISION), intent(out) :: ustrdg, tstrdg
    integer, intent(out) :: status
    integer :: i
    real(kind=DEFAULT_PRECISION) :: ellmo, psim, psih, x4, xx, xx0, y2, yy, yy0, err_ustr, err_tstr, ustrl, tstrl, &
         ustrpl, tstrpl

    ustrl=mo(MO_VK_ON_ZLOGM)*delu
    tstrl=mo(MO_TSTRCONA)*delt
    ustrdg=0.0_DEFAULT_PRECISION
    tstrdg=0.0_DEFAULT_PRECISION
    do i=1, 200
      ellmo=ustrl*ustrl*mo(MO_ELLMOCON)/tstrl
      x4=1.0_DEFAULT_PRECISION-mo(MO_X4CON)/ellmo
      if (x4 .lt. 0.0_DEFAULT_PRECISION) then
        status=MO_NEGATIVE_SQRT
        return
      end if
      xx=sqrt(sqrt(x4))
      xx0=sqrt(sqrt(1.0_DEFAULT_PRECISION-mo(MO_XX0CON)/ellmo))
      psim=2.*( log((xx+1.0_DEFAULT_PRECISION)/(xx0+1.0_DEFAULT_PRECISION))-atan(xx)+atan(xx0) )+&
           log((xx*xx+1.0_DEFAULT_PRECISION)/(xx0*xx0+1.0_DEFAULT_PRECISION))
      ustrpl=mo(MO_VK)*delu/(mo(MO_ZLOGM)-psim)
      y2=1.-mo(MO_Y2CON)/ellmo
      if (y2 .lt. 0.0_DEFAULT_PRECISION) then
        status=MO_NEGATIVE_SQRT
        return
      end if
      yy=sqrt(y2)
      yy0=sqrt(1.0_DEFAULT_PRECISION-mo(MO_YY0CON)/ellmo)
      psih=2.*log((1.0_DEFAULT_PRECISION+yy)/(1.0_DEFAULT_PRECISION+yy0))
      tstrpl=mo(MO_TSTRCONB)*delt/(mo(MO_ZLOGTH)-psih)
      err_ustr=abs((ustrpl-ustrl)/ ustrl)
      err_tstr=abs((tstrpl-tstrl)/ tstrl)
      if ((err_tstr .lt. tolt) .and. (err_ustr .lt. tolm)) then
        ustrdg=ustrpl
        tstrdg=tstrpl
        status=CONVERGENCE_SUCCESS
        return
      else
        ustrl=(1.0_DEFAULT_PRECISION-smth)*ustrpl+smth*ustrl
        tstrl=(1.0_DEFAULT_PRECISION-smth)*tstrpl+smth*tstrl
      end if
    end do
    status=CONVERGENCE_FAILURE
  end subroutine mo_unstable

  !> solve_monin_obukhov_stable_case (same expressions)
  subroutine mo_stable(delu, delt, mo, ustrdg, tstrdg, status)
    !$acc routine seq
    real(kind=DEFAULT_PRECISION), intent(in) :: delu, delt, mo(NMO)
    real(kind=DEFAULT_PRECISION), intent(out) :: ustrdg, tstrdg
    integer, intent(out) :: status
    real(kind=DEFAULT_PRECISION) :: am, ah, ee, ff, det

    am=mo(MO_VK)*delu
    ah=mo(MO_VK)*delt
    ee=am*mo(MO_EECON)
    ff=ah*mo(MO_CMBC)-mo(MO_RHMBC)*am*am
    det=ee*ee-mo(MO_DDBC_X4)*ff
    status=CONVERGENCE_SUCCESS
    if (ff .gt. 0.0_DEFAULT_PRECISION) then
      if ((ee .lt. 0.0_DEFAULT_PRECISION).and.(det .gt. 0.0_DEFAULT_PRECISION)) then
        ustrdg=(-ee+sqrt(det))*mo(MO_R2DDBC)
        tstrdg=ustrdg*(am-mo(MO_ZLOGM)*ustrdg)*mo(MO_RCMBC)
      else
        status=CONVERGENCE_RICHARDSON_TOO_LARGE
        ustrdg=0.0_DEFAULT_PRECISION
        tstrdg=0.0_DEFAULT_PRECISION
      end if
    else if (mo(MO_DDBC) .eq. 0.0_DEFAULT_PRECISION) then
      ustrdg=-ff/ee
      tstrdg=delt*ustrdg/delu
    else
      ustrdg=(-ee+sqrt(det))*mo(MO_R2DDBC)
      tstrdg=ustrdg*(am-mo(MO_ZLOGM)*ustrdg)*mo(MO_RCMBC)
    end if
  end subroutine mo_stable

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
         max_diff_or_visc, viscous_courant_coefficient, flux_regime(current_state%fbuoy), &
         current_state%global_grid%configuration%vertical%vk_on_zlogm, &
         current_state%global_grid%configuration%vertical%zlogm, betam, betah, pi, cvis_out)
  end subroutine convective

  integer function flux_regime(fbuoy)
    real(kind=DEFAULT_PRECISION), intent(in) :: fbuoy
    if (fbuoy > 0.0_DEFAULT_PRECISION) then
      flux_regime=FLUX_CONVECTIVE
    else if (fbuoy == 0.0_DEFAULT_PRECISION) then
      flux_regime=FLUX_NEUTRAL
    else
      flux_regime=FLUX_STABLE
    end if
  end function flux_regime

  !> lowerbc.F90's horizontal_velocity_at_k2 (smallp added; at least 1 m/s for RCEMIP)
  real(kind=DEFAULT_PRECISION) function speed_at_k2(nz, ny, nx, czu, zu, zv, j, i, ugal, vgal, l_rcemip, smallp) &
       result(hv)
    !$acc routine seq
    integer, intent(in) :: nz, ny, nx, j, i
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: czu, zu, zv
    real(kind=DEFAULT_PRECISION), intent(in) :: ugal, vgal, smallp
    logical, intent(in) :: l_rcemip
    hv=0.0_DEFAULT_PRECISION
    hv=(0.5_DEFAULT_PRECISION*(czu(2,j,i)+zu(2,j,i-1))+ugal)**2
    hv=hv+(0.5_DEFAULT_PRECISION*(zv(2,j,i)+zv(2,j-1,i))+vgal)**2
    hv=sqrt(hv)+smallp
    if (l_rcemip) hv=max(hv, 1.0_DEFAULT_PRECISION)
  end function speed_at_k2

  !> handle_stable_fluxes' test: too stable for turbulence
  logical function too_stable(fbuoy, hv, vk, betam, zn2, zlogm)
    !$acc routine seq
    real(kind=DEFAULT_PRECISION), intent(in) :: fbuoy, hv, vk, betam, zn2, zlogm
    too_stable=(fbuoy - 1.E-9_DEFAULT_PRECISION) .lt. -4.0_DEFAULT_PRECISION*vk**2*hv**3/ &
         (27.0_DEFAULT_PRECISION*betam*zn2*zlogm**2)
  end function too_stable

  !> Level 1 of a q field other than vapour where the surface layer is too stable for turbulence (handle_stable_fluxes)
  subroutine stable_level1_q(nz, ny, nx, ys, ye, xs, xe, czu, zu, zv, ugal, vgal, l_rcemip, smallp, fbuoy, vk, &
       betam, zn2, zlogm, q)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: czu, zu, zv
    real(kind=DEFAULT_PRECISION), intent(in) :: ugal, vgal, smallp, fbuoy, vk, betam, zn2, zlogm
    logical, intent(in) :: l_rcemip
    real(kind=FIELD_PRECISION), intent(inout), dimension(nz, ny, nx) :: q
    integer :: i, j
    real(kind=DEFAULT_PRECISION) :: hv
    !$acc parallel loop collapse(2) default(present) private(hv)
    do i=xs, xe
      do j=ys, ye
        hv=speed_at_k2(nz, ny, nx, czu, zu, zv, j, i, ugal, vgal, l_rcemip, smallp)
        if (too_stable(fbuoy, hv, vk, betam, zn2, zlogm)) q(1,j,i)=q(2,j,i)
      end do
    end do
  end subroutine stable_level1_q

  subroutine convective_kernel(nz, ny, nx, ys, ye, xs, xe, czu, zu, zv, th, qv, do_q, vis, diff, ugal, vgal, &
       l_rcemip, fbuoy, czn, zlogth, zn2, dzn2, thref1, thref2, stf, svf, th_active, nlook, lookup, velmin, aloginv, &
       cneut, cfc, vk, smallp, alphah, z0, z0th, convective_limit, gammah, max_dv, vcc, regime, vk_on_zlogm, zlogm, &
       betam, betah, pi, cvis_out)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe, nlook, regime
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: czu, zu, zv
    real(kind=FIELD_PRECISION), intent(inout), dimension(nz, ny, nx) :: th, qv, vis, diff
    logical, intent(in) :: do_q, l_rcemip, th_active
    real(kind=DEFAULT_PRECISION), intent(in) :: ugal, vgal, fbuoy, czn, zlogth, zn2, dzn2, thref1, thref2, stf, svf, &
         lookup(nlook), velmin, aloginv, cneut, cfc, vk, smallp, alphah, z0, z0th, convective_limit, gammah, max_dv, vcc, &
         vk_on_zlogm, zlogm, betam, betah, pi
    real(kind=DEFAULT_PRECISION), intent(out) :: cvis_out
    integer :: i, j, ilook
    real(kind=DEFAULT_PRECISION) :: hv, ustr, rpos, vc, dc, cv
    logical :: no_turbulence

    cv=0.0_DEFAULT_PRECISION
    !$acc parallel loop collapse(2) default(present) private(hv, ustr, rpos, ilook, vc, dc, no_turbulence) &
    !$acc reduction(max:cv)
    do i=xs, xe
      do j=ys, ye
        hv=speed_at_k2(nz, ny, nx, czu, zu, zv, j, i, ugal, vgal, l_rcemip, smallp)
        no_turbulence=.false.
        if (regime == FLUX_STABLE) then
          ! handle_stable_fluxes
          no_turbulence=too_stable(fbuoy, hv, vk, betam, zn2, zlogm)
          if (no_turbulence) then
            vc=0.0_DEFAULT_PRECISION
            dc=0.0_DEFAULT_PRECISION
          else
            ustr=hv*vk_on_zlogm
            ustr=ustr/3.0_DEFAULT_PRECISION*(1.0_DEFAULT_PRECISION-2.0_DEFAULT_PRECISION*cos((acos(-27.0_DEFAULT_PRECISION* &
                 betam*vk*zn2*fbuoy/(zlogm*2.0_DEFAULT_PRECISION*ustr**3)-1.0_DEFAULT_PRECISION)+ &
                 2.0_DEFAULT_PRECISION*pi)/3.0_DEFAULT_PRECISION))
            vc=czn*ustr**2/hv
            dc=vc*(zlogm-betam*zn2*vk*fbuoy/ustr**3)/(alphah*zlogth-betah*vk*fbuoy*(zn2+z0-z0th)/ustr**3)
          end if
        else if (regime == FLUX_NEUTRAL) then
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
        if (no_turbulence) then
          ! level 1 of th and q set to be harmless for the advection scheme (no limiter, as the original)
          vis(1,j,i)=vc
          diff(1,j,i)=dc
          if (th_active) th(1,j,i)=th(2,j,i)
          if (do_q) qv(1,j,i)=qv(2,j,i)
        else
          vc=min(vc, max_dv)
          dc=min(dc, max_dv)
          vis(1,j,i)=vc
          diff(1,j,i)=dc
          if (th_active) th(1,j,i)=(stf*dzn2/dc)+th(2,j,i)-thref1+thref2
          if (do_q) qv(1,j,i)=qv(2,j,i)+svf*dzn2/dc
        end if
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
