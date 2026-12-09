!> Whole-field (OpenACC) versions of the pointwise components: clearsourceterms, buoyancy, coriolis, damping,
!! pstep, stepfields. Each reproduces the arithmetic and the column coverage (halo columns or not) of the original
!! column callback. Tendency diagnostics (l_tend_*) are not computed: the diagnostics components must be off.
!! Kernels take plain arrays (explicit shape) and scalars; current_state is only read on the host.
module gpu_pointwise_mod
  use state_mod, only : model_state_type, FORWARD_STEPPING, CENTRED_STEPPING
  use grids_mod, only : X_INDEX, Y_INDEX, Z_INDEX
  use datadefn_mod, only : DEFAULT_PRECISION, FIELD_PRECISION
  use logging_mod, only : LOG_ERROR, log_master_log
  use science_constants_mod, only : rlargep, G
  use coriolis_mod, only : fcoriol, geostrophic_wind_x, geostrophic_wind_y
  use stepfields_mod, only : cfl_is_enabled, l_nonconservative_positive_q
  implicit none

#ifndef TEST_MODE
  private
#endif

  !> Horizontal sums of the tendency diagnostics (gpu_tendency, gpu_physics). .true. (gpu_exact_means=.true.): one
  !! thread per level sums the columns in MONC's column order (x outer, y inner), bit-identical to the CPU callbacks
  !! in nofma builds but serial over the whole horizontal domain (about 0.5 s per profile at 512^2). .false.
  !! (default): two coalesced stages, partial sums over y for each (level, x), then over x; rounding differs from
  !! the CPU at round-off level. Set by gpu_dyn's initialisation.
  logical, save :: exact_column_sums=.false.
  real(kind=DEFAULT_PRECISION), allocatable, save :: column_part(:,:)   ! the partial sums, (nz, number of x)

  public gpu_clearsourceterms_timestep, gpu_buoyancy_timestep, gpu_coriolis_timestep, gpu_damping_timestep, &
       gpu_pstep_timestep, gpu_stepfields_timestep, grid_dims, exact_column_sums, column_part, &
       column_part_scratch, sum_column_parts
contains

  !> Makes column_part (nz, nxl) on the device; kept between calls
  subroutine column_part_scratch(nz, nxl)
    integer, intent(in) :: nz, nxl
    if (allocated(column_part)) then
      if (size(column_part, 1) /= nz .or. size(column_part, 2) /= nxl) then
        !$acc exit data delete(column_part)
        deallocate(column_part)
      end if
    end if
    if (.not. allocated(column_part)) then
      allocate(column_part(nz, nxl))
      !$acc enter data create(column_part)
    end if
  end subroutine column_part_scratch

  !> Second stage: s = the sum over x of part(k, :); prof(k) = s, or prof(k) - s with subtract=.true.
  subroutine sum_column_parts(nz, nxl, part, subtract, prof)
    integer, intent(in) :: nz, nxl
    real(kind=DEFAULT_PRECISION), intent(in) :: part(nz, nxl)
    logical, intent(in) :: subtract
    real(kind=DEFAULT_PRECISION), intent(inout) :: prof(nz)
    integer :: i, k
    real(kind=DEFAULT_PRECISION) :: t
    !$acc parallel loop gang vector default(present) private(t)
    do k=1, nz
      t=0.0_DEFAULT_PRECISION
      !$acc loop seq
      do i=1, nxl
        t=t+part(k,i)
      end do
      if (subtract) then
        prof(k)=prof(k)-t
      else
        prof(k)=t
      end if
    end do
  end subroutine sum_column_parts

  !> Array sizes and interior index ranges of the local domain
  subroutine grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(out) :: nz, ny, nx, ys, ye, xs, xe
    nz=size(current_state%u%data, 1); ny=size(current_state%u%data, 2); nx=size(current_state%u%data, 3)
    ys=current_state%local_grid%local_domain_start_index(Y_INDEX); ye=current_state%local_grid%local_domain_end_index(Y_INDEX)
    xs=current_state%local_grid%local_domain_start_index(X_INDEX); xe=current_state%local_grid%local_domain_end_index(X_INDEX)
  end subroutine grid_dims

  ! ---------------------------------------------------------------------------------------------- clearsourceterms
  subroutine gpu_clearsourceterms_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe, n

    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    call zero3(nz, ny, nx, current_state%su%data)
    call zero3(nz, ny, nx, current_state%sv%data)
    call zero3(nz, ny, nx, current_state%sw%data)
    if (current_state%sth%active) call zero3(nz, ny, nx, current_state%sth%data)
    do n=1, current_state%number_q_fields
      call zero3(nz, ny, nx, current_state%sq(n)%data)
    end do
    do n=1, current_state%n_tracers
      call zero3(nz, ny, nx, current_state%stracer(n)%data)
    end do
    if (current_state%n_tracers > 0 .and. current_state%traj_tracer_index > 0) current_state%reinit_tracer=.false.
  end subroutine gpu_clearsourceterms_timestep

  subroutine zero3(nz, ny, nx, a)
    integer, intent(in) :: nz, ny, nx
    real(kind=FIELD_PRECISION), intent(out) :: a(nz, ny, nx)
    integer :: i, j, k
    !$acc parallel loop collapse(3) default(present)
    do i=1, nx
      do j=1, ny
        do k=1, nz
          a(k,j,i)=0.0_DEFAULT_PRECISION
        end do
      end do
    end do
  end subroutine zero3

  ! ---------------------------------------------------------------------------------------------- buoyancy
  !> All columns (halos included), k=2..nz-1; theta term first, then each q in order (as buoyancy.F90)
  subroutine gpu_buoyancy_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe, n
    real(kind=DEFAULT_PRECISION) :: cqn

    if (current_state%immersed%ib_enabled) call log_master_log(LOG_ERROR, "gpu_dyn: immersed boundary not supported")
    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    associate(vc => current_state%global_grid%configuration%vertical)
      if (.not. current_state%passive_th .and. current_state%th%active) &
           call buoy_th(nz, ny, nx, vc%buoy_co, current_state%th%data, current_state%sw%data)
      if (.not. current_state%passive_q .and. current_state%number_q_fields .gt. 0) then
        do n=1, current_state%number_q_fields
          cqn=current_state%cq(n)
          if (current_state%use_anelastic_equations) then
            call buoy_q(nz, ny, nx, cqn, vc%buoy_co, vc%thref, current_state%q(n)%data, current_state%sw%data)
          else   ! Boussinesq: buoyancy.F90's G_over_2*cq(n)*(q(k)+q(k+1)); the product of the first two is formed first
            call buoy_q_boussinesq(nz, ny, nx, (0.5_DEFAULT_PRECISION*G)*cqn, current_state%q(n)%data, &
                 current_state%sw%data)
          end if
        end do
      end if
    end associate
  end subroutine gpu_buoyancy_timestep

  subroutine buoy_th(nz, ny, nx, buoy_co, th, sw)
    integer, intent(in) :: nz, ny, nx
    real(kind=DEFAULT_PRECISION), intent(in) :: buoy_co(nz)
    real(kind=FIELD_PRECISION), intent(in) :: th(nz, ny, nx)
    real(kind=FIELD_PRECISION), intent(inout) :: sw(nz, ny, nx)
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: w_buoyancy
    !$acc parallel loop collapse(3) default(present) private(w_buoyancy)
    do i=1, nx
      do j=1, ny
        do k=2, nz-1
          w_buoyancy=(0.5_DEFAULT_PRECISION*buoy_co(k))*(th(k,j,i)+th(k+1,j,i))
          sw(k,j,i)=sw(k,j,i)+w_buoyancy
        end do
      end do
    end do
  end subroutine buoy_th

  subroutine buoy_q(nz, ny, nx, cqn, buoy_co, thref, q, sw)
    integer, intent(in) :: nz, ny, nx
    real(kind=DEFAULT_PRECISION), intent(in) :: cqn, buoy_co(nz), thref(nz)
    real(kind=FIELD_PRECISION), intent(in) :: q(nz, ny, nx)
    real(kind=FIELD_PRECISION), intent(inout) :: sw(nz, ny, nx)
    integer :: i, j, k
    !$acc parallel loop collapse(3) default(present)
    do i=1, nx
      do j=1, ny
        do k=2, nz-1
          sw(k,j,i)=sw(k,j,i)+(0.5_DEFAULT_PRECISION*buoy_co(k))*cqn*(thref(k)*q(k,j,i)+thref(k+1)*q(k+1,j,i))
        end do
      end do
    end do
  end subroutine buoy_q

  subroutine buoy_q_boussinesq(nz, ny, nx, g_over_2_cqn, q, sw)
    integer, intent(in) :: nz, ny, nx
    real(kind=DEFAULT_PRECISION), intent(in) :: g_over_2_cqn
    real(kind=FIELD_PRECISION), intent(in) :: q(nz, ny, nx)
    real(kind=FIELD_PRECISION), intent(inout) :: sw(nz, ny, nx)
    integer :: i, j, k
    !$acc parallel loop collapse(3) default(present)
    do i=1, nx
      do j=1, ny
        do k=2, nz-1
          sw(k,j,i)=sw(k,j,i)+g_over_2_cqn*(q(k,j,i)+q(k+1,j,i))
        end do
      end do
    end do
  end subroutine buoy_q_boussinesq

  ! ---------------------------------------------------------------------------------------------- coriolis
  !> Interior columns plus the halo row y=halo (x from xs-1 to xe) and the halo column x=halo (y interior)
  subroutine gpu_coriolis_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe, hy, hx
    real(kind=DEFAULT_PRECISION) :: fc, ugal, vgal

    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    hy=current_state%local_grid%halo_size(Y_INDEX); hx=current_state%local_grid%halo_size(X_INDEX)
    fc=fcoriol; ugal=current_state%ugal; vgal=current_state%vgal
    call coriolis_kernel(nz, ny, nx, ys, ye, xs, xe, hy, hx, fc, ugal, vgal, geostrophic_wind_x, geostrophic_wind_y, &
         current_state%u%data, current_state%v%data, current_state%su%data, current_state%sv%data)
  end subroutine gpu_coriolis_timestep

  subroutine coriolis_kernel(nz, ny, nx, ys, ye, xs, xe, hy, hx, fc, ugal, vgal, gwx, gwy, u, v, su, sv)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe, hy, hx
    real(kind=DEFAULT_PRECISION), intent(in) :: fc, ugal, vgal, gwx(nz), gwy(nz)
    real(kind=FIELD_PRECISION), intent(in) :: u(nz, ny, nx), v(nz, ny, nx)
    real(kind=FIELD_PRECISION), intent(inout) :: su(nz, ny, nx), sv(nz, ny, nx)
    integer :: i, j, k
    logical :: halo, keep
    !$acc parallel loop collapse(3) default(present) private(halo, keep)
    do i=1, nx
      do j=1, ny
        do k=2, nz
          halo=j < ys .or. i < xs .or. j > ye .or. i > xe
          keep=.not. halo .or. (j == hy .and. i <= xe .and. i >= xs-1) .or. (i == hx .and. j >= ys .and. j <= ye)
          if (keep) then
            su(k,j,i)=su(k,j,i)+fc*(0.25_DEFAULT_PRECISION*(v(k,j,i)+v(k,j,i+1)+v(k,j-1,i)+v(k,j-1,i+1))+vgal-gwy(k))
            sv(k,j,i)=sv(k,j,i)-fc*(0.25_DEFAULT_PRECISION*(u(k,j,i)+u(k,j,i-1)+u(k,j+1,i)+u(k,j+1,i-1))+ugal-gwx(k))
          end if
        end do
      end do
    end do
  end subroutine coriolis_kernel

  ! ---------------------------------------------------------------------------------------------- damping
  subroutine gpu_damping_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe, n, kmin

    if (current_state%timestep < 3 .and. (.not. current_state%reconfig_run)) return
    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    associate(vc => current_state%global_grid%configuration%vertical)
      kmin=vc%kdmpmin
      call damp_field(nz, ny, nx, ys, ye, xs, xe, kmin, nz, vc%dmpco, current_state%zu%data, vc%olzubar, &
           current_state%ugal, current_state%su%data)
      call damp_field(nz, ny, nx, ys, ye, xs, xe, kmin, nz, vc%dmpco, current_state%zv%data, vc%olzvbar, &
           current_state%vgal, current_state%sv%data)
      if (current_state%th%active) call damp_field(nz, ny, nx, ys, ye, xs, xe, kmin, nz, vc%dmpco, &
           current_state%zth%data, vc%olzthbar, 0.0_DEFAULT_PRECISION, current_state%sth%data, .false.)
      do n=1, current_state%number_q_fields
        if (current_state%q(n)%active) call damp_field(nz, ny, nx, ys, ye, xs, xe, kmin, nz, vc%dmpco, &
             current_state%zq(n)%data, vc%olzqbar(:, n), 0.0_DEFAULT_PRECISION, current_state%sq(n)%data, .false.)
      end do
      call damp_w(nz, ny, nx, ys, ye, xs, xe, kmin, vc%dmpcoz, current_state%zw%data, current_state%sw%data)
    end associate
  end subroutine gpu_damping_timestep

  !> s -= dmpco*(z - (bar - gal)) for wind (with_gal), s -= dmpco*(z - bar) for scalars, k=kmin..kmax
  subroutine damp_field(nz, ny, nx, ys, ye, xs, xe, kmin, kmax, dmpco, zf, bar, gal, sf, with_gal)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe, kmin, kmax
    real(kind=DEFAULT_PRECISION), intent(in) :: dmpco(nz), bar(nz), gal
    real(kind=FIELD_PRECISION), intent(in) :: zf(nz, ny, nx)
    real(kind=FIELD_PRECISION), intent(inout) :: sf(nz, ny, nx)
    logical, intent(in), optional :: with_gal
    integer :: i, j, k
    logical :: wg
    wg=.true.
    if (present(with_gal)) wg=with_gal
    if (wg) then
      !$acc parallel loop collapse(3) default(present)
      do i=xs, xe
        do j=ys, ye
          do k=kmin, kmax
            sf(k,j,i)=sf(k,j,i)-dmpco(k)*(zf(k,j,i)-(bar(k)-gal))
          end do
        end do
      end do
    else
      !$acc parallel loop collapse(3) default(present)
      do i=xs, xe
        do j=ys, ye
          do k=kmin, kmax
            sf(k,j,i)=sf(k,j,i)-dmpco(k)*(zf(k,j,i)-bar(k))
          end do
        end do
      end do
    end if
  end subroutine damp_field

  subroutine damp_w(nz, ny, nx, ys, ye, xs, xe, kmin, dmpcoz, zw, sw)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe, kmin
    real(kind=DEFAULT_PRECISION), intent(in) :: dmpcoz(nz)
    real(kind=FIELD_PRECISION), intent(in) :: zw(nz, ny, nx)
    real(kind=FIELD_PRECISION), intent(inout) :: sw(nz, ny, nx)
    integer :: i, j, k
    !$acc parallel loop collapse(3) default(present)
    do i=xs, xe
      do j=ys, ye
        do k=kmin, nz-1
          sw(k,j,i)=sw(k,j,i)-dmpcoz(k)*zw(k,j,i)
        end do
      end do
    end do
  end subroutine damp_w

  ! ---------------------------------------------------------------------------------------------- pstep
  !> Galilean transformation on all columns, then the pressure step on interior columns (pstep.F90, no IB)
  subroutine gpu_pstep_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION) :: dtmtmp
    logical :: sbc

    if (current_state%immersed%ib_enabled) call log_master_log(LOG_ERROR, "gpu_dyn: immersed boundary not supported")
    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    if (current_state%galilean_transformation) call galilean(nz, ny, nx, current_state%ugal, current_state%vgal, &
         current_state%u%data, current_state%zu%data, current_state%v%data, current_state%zv%data)
    dtmtmp=merge(current_state%dtm, 0.5_DEFAULT_PRECISION*current_state%dtm, &
         current_state%field_stepping == CENTRED_STEPPING)
    sbc=current_state%use_viscosity_and_diffusion .and. current_state%use_surface_boundary_conditions
    call pstep_kernel(nz, ny, nx, ys, ye, xs, xe, dtmtmp, current_state%global_grid%configuration%horizontal%cx, &
         current_state%global_grid%configuration%horizontal%cy, current_state%global_grid%configuration%vertical%rdzn, &
         sbc, current_state%ugal, current_state%vgal, current_state%p%data, current_state%zu%data, &
         current_state%zv%data, current_state%zw%data)
  end subroutine gpu_pstep_timestep

  subroutine galilean(nz, ny, nx, ugal, vgal, u, zu, v, zv)
    integer, intent(in) :: nz, ny, nx
    real(kind=DEFAULT_PRECISION), intent(in) :: ugal, vgal
    real(kind=FIELD_PRECISION), intent(inout) :: u(nz, ny, nx), zu(nz, ny, nx), v(nz, ny, nx), zv(nz, ny, nx)
    integer :: i, j, k
    !$acc parallel loop collapse(3) default(present)
    do i=1, nx
      do j=1, ny
        do k=1, nz
          u(k,j,i)=u(k,j,i)-ugal
          zu(k,j,i)=zu(k,j,i)-ugal
          v(k,j,i)=v(k,j,i)-vgal
          zv(k,j,i)=zv(k,j,i)-vgal
        end do
      end do
    end do
  end subroutine galilean

  subroutine pstep_kernel(nz, ny, nx, ys, ye, xs, xe, dtmtmp, cx, cy, rdzn, sbc, ugal, vgal, p, zu, zv, zw)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION), intent(in) :: dtmtmp, cx, cy, rdzn(nz), ugal, vgal
    real(kind=FIELD_PRECISION), intent(in) :: p(nz, ny, nx)
    logical, intent(in) :: sbc
    real(kind=FIELD_PRECISION), intent(inout) :: zu(nz, ny, nx), zv(nz, ny, nx), zw(nz, ny, nx)
    integer :: i, j, k
    !$acc parallel loop collapse(3) default(present)
    do i=xs, xe
      do j=ys, ye
        do k=2, nz
          zu(k,j,i)=zu(k,j,i)+2.0_DEFAULT_PRECISION*cx*dtmtmp*(p(k,j,i)-p(k,j,i+1))
          zv(k,j,i)=zv(k,j,i)+2.0_DEFAULT_PRECISION*cy*dtmtmp*(p(k,j,i)-p(k,j+1,i))
          if (k .lt. nz) zw(k,j,i)=zw(k,j,i)+2.0_DEFAULT_PRECISION*rdzn(k+1)*dtmtmp*(p(k,j,i)-p(k+1,j,i))
        end do
      end do
    end do
    !$acc parallel loop collapse(2) default(present)
    do i=xs, xe
      do j=ys, ye
        if (sbc) then
          zu(1,j,i)=-zu(2,j,i)-2.0_DEFAULT_PRECISION*ugal
          zv(1,j,i)=-zv(2,j,i)-2.0_DEFAULT_PRECISION*vgal
        else
          zu(1,j,i)=zu(2,j,i)
          zv(1,j,i)=zv(2,j,i)
        end if
      end do
    end do
  end subroutine pstep_kernel

  ! ---------------------------------------------------------------------------------------------- stepfields
  !> stepfields.F90 on all interior columns at once: CFL min/max of the pre-step zu, zv, zw (when due), the
  !! (optional) time smoothing and step of each field, then the removal of negative q.
  subroutine gpu_stepfields_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe, n, compare_timestep
    real(kind=DEFAULT_PRECISION) :: c1, c2, dtm, zumin, zumax, zvmin, zvmax
    logical :: centred, minmax

    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    compare_timestep=current_state%timestep+current_state%reconfig_timestep_offset
    minmax=.false.
    if (cfl_is_enabled) then
      minmax=(mod(compare_timestep, current_state%cfl_frequency) == 1 &
           .or. compare_timestep - current_state%start_timestep .le. current_state%cfl_frequency) &
           .or. compare_timestep .ge. (current_state%last_cfl_timestep + current_state%cfl_frequency)
    end if
    if (minmax) then
      current_state%abswmax=-rlargep
      call flow_minmax(nz, ny, nx, ys, ye, xs, xe, current_state%zu%data, current_state%zv%data, &
           current_state%zw%data, zumin, zumax, zvmin, zvmax, current_state%abswmax)
      current_state%local_zumin=min(rlargep, zumin)
      current_state%local_zumax=max(-rlargep, zumax)
      current_state%local_zvmin=min(rlargep, zvmin)
      current_state%local_zvmax=max(-rlargep, zvmax)
    end if

    c1=1.0_DEFAULT_PRECISION-2.0_DEFAULT_PRECISION*current_state%tsmth
    c2=current_state%tsmth
    dtm=current_state%dtm
    centred=current_state%field_stepping == CENTRED_STEPPING
    current_state%global_grid%configuration%vertical%savolubar=current_state%global_grid%configuration%vertical%olzubar
    current_state%global_grid%configuration%vertical%savolvbar=current_state%global_grid%configuration%vertical%olzvbar
    call step_kernel(nz, ny, nx, ys, ye, xs, xe, .true., .true., .false., centred, dtm, current_state%ugal, c1, c2, &
         current_state%u%data, current_state%zu%data, current_state%su%data, current_state%savu%data)
    call step_kernel(nz, ny, nx, ys, ye, xs, xe, .true., .true., .false., centred, dtm, current_state%vgal, c1, c2, &
         current_state%v%data, current_state%zv%data, current_state%sv%data, current_state%savv%data)
    call step_kernel(nz, ny, nx, ys, ye, xs, xe, .false., .true., .false., centred, dtm, 0.0_DEFAULT_PRECISION, c1, c2, &
         current_state%w%data, current_state%zw%data, current_state%sw%data, current_state%savw%data)
    if (current_state%th%active) call step_kernel(nz, ny, nx, ys, ye, xs, xe, .false., .false., centred, centred, dtm, &
         0.0_DEFAULT_PRECISION, c1, c2, current_state%th%data, current_state%zth%data, current_state%sth%data, &
         current_state%sth%data)
    do n=1, current_state%number_q_fields
      if (current_state%q(n)%active) call step_kernel(nz, ny, nx, ys, ye, xs, xe, .false., .false., centred, centred, &
           dtm, 0.0_DEFAULT_PRECISION, c1, c2, current_state%q(n)%data, current_state%zq(n)%data, &
           current_state%sq(n)%data, current_state%sq(n)%data)
    end do
    do n=1, current_state%n_tracers
      call step_kernel(nz, ny, nx, ys, ye, xs, xe, .false., .false., centred, centred, dtm, 0.0_DEFAULT_PRECISION, &
           c1, c2, current_state%tracer(n)%data, current_state%ztracer(n)%data, current_state%stracer(n)%data, &
           current_state%stracer(n)%data)
    end do
    if (l_nonconservative_positive_q) then
      do n=1, current_state%number_q_fields
        call clip_negative(nz, ny, nx, ys, ye, xs, xe, current_state%zq(n)%data)
      end do
    end if
  end subroutine gpu_stepfields_timestep

  subroutine flow_minmax(nz, ny, nx, ys, ye, xs, xe, zu, zv, zw, zumin, zumax, zvmin, zvmax, abswmax)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=FIELD_PRECISION), intent(in) :: zu(nz, ny, nx), zv(nz, ny, nx), zw(nz, ny, nx)
    real(kind=DEFAULT_PRECISION), intent(out) :: zumin, zumax, zvmin, zvmax
    real(kind=DEFAULT_PRECISION), intent(inout) :: abswmax(nz)
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: wm, wpart(nz, nx)

    zumin=rlargep; zumax=-rlargep; zvmin=rlargep; zvmax=-rlargep
    !$acc parallel loop collapse(3) default(present) reduction(min:zumin, zvmin) reduction(max:zumax, zvmax)
    do i=xs, xe
      do j=ys, ye
        do k=2, nz
          zumax=max(zumax, zu(k,j,i)); zumin=min(zumin, zu(k,j,i))
          zvmax=max(zvmax, zv(k,j,i)); zvmin=min(zvmin, zv(k,j,i))
        end do
      end do
    end do
    ! |w| max per level in two coalesced stages (max is exact in any order)
    !$acc data create(wpart)
    !$acc parallel loop gang vector collapse(2) default(present) private(wm)
    do i=xs, xe
      do k=2, nz-1
        wm=-rlargep
        !$acc loop seq
        do j=ys, ye
          wm=max(wm, abs(zw(k,j,i)))
        end do
        wpart(k,i)=wm
      end do
    end do
    !$acc parallel loop default(present) private(wm)
    do k=2, nz-1
      wm=abswmax(k)
      !$acc loop seq
      do i=xs, xe
        wm=max(wm, wpart(k,i))
      end do
      abswmax(k)=wm
    end do
    !$acc end data
  end subroutine flow_minmax

  !> One field, all interior columns: stepfields.F90 step_column_in_slice + step_field (sav used if with_sav)
  subroutine step_kernel(nz, ny, nx, ys, ye, xs, xe, flow_field, with_sav, smooth, centred, dtm, gal, c1, c2, &
       f, zf, sf, sav)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    logical, intent(in) :: flow_field, with_sav, smooth, centred
    real(kind=DEFAULT_PRECISION), intent(in) :: dtm, gal, c1, c2
    real(kind=FIELD_PRECISION), intent(inout) :: f(nz, ny, nx), zf(nz, ny, nx), sf(nz, ny, nx), sav(nz, ny, nx)
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: actual_gal, dtm_x2

    dtm_x2=2.0_DEFAULT_PRECISION*dtm
    actual_gal=merge(gal, real(0.0_DEFAULT_PRECISION, kind=DEFAULT_PRECISION), flow_field)
    !$acc parallel loop collapse(3) default(present)
    do i=xs, xe
      do j=ys, ye
        do k=1, nz
          if (smooth) f(k,j,i)=c1*f(k,j,i)+c2*zf(k,j,i)
          if (k == 1) sf(1,j,i)=0.0_DEFAULT_PRECISION
          if (with_sav .and. centred) sav(k,j,i)=zf(k,j,i)+actual_gal
          if (flow_field) f(k,j,i)=actual_gal+f(k,j,i)
          if (.not. centred) then
            zf(k,j,i)=f(k,j,i)+dtm*sf(k,j,i)
          else
            zf(k,j,i)=actual_gal+zf(k,j,i)+dtm_x2*sf(k,j,i)
          end if
        end do
      end do
    end do
  end subroutine step_kernel

  subroutine clip_negative(nz, ny, nx, ys, ye, xs, xe, zq)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=FIELD_PRECISION), intent(inout) :: zq(nz, ny, nx)
    integer :: i, j, k
    !$acc parallel loop collapse(3) default(present)
    do i=xs, xe
      do j=ys, ye
        do k=1, nz
          if (zq(k,j,i) < 0.0_DEFAULT_PRECISION) zq(k,j,i)=0.0_DEFAULT_PRECISION
        end do
      end do
    end do
  end subroutine clip_negative
end module gpu_pointwise_mod
