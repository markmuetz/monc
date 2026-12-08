!> Whole-field (OpenACC) version of tvd_advection: flow fields (u, v, w), theta, q and tracers.
!!
!! Flow fields (advect_u/v/w of tvdadvection.F90): the original interpolates u, v, w to the dual grid of the field
!! being advected (stencil_mod's interpolate_to_dual, calculate_interpolated_cell_value) for each column and passes
!! the interpolated stencil to ultflx and differentiate_face_values with flow index (1,1). Here the interpolated
!! velocities are formed for every point into whole-field arrays iu, iv, iw (same expression and boundary rule), and
!! the scalar machinery runs with them as the flow: u and v exactly as a scalar (kdof=0, k=2..nz, tzc1/tzc2 with the
!! top level); w as advect_w (ultflx per column with kdof=1, k=1..nz-1, rdzn/rdz/dz in place of rdz/rdzn/dzn,
!! tzd1/tzd2, no top level).
!!
!! The column sweep of tvdadvection.F90 carries the x- and y-face fluxes from one column to the next. Here face
!! fluxes are computed for every column first, into 3D arrays (default: one thread per point, gpu_tvdflux.F90, the
!! same arithmetic; gpu_tvd_ultflx=.true.: one thread per column, ultflx from EPCC's OpenACC MONC, gpu_ultimateflux.F90): fx(:,j,i) is the flux through the west face of column (j,i), fy(:,j,i)
!! the north face, fz(:,j,i) the bottom faces. Then the y flux through the north face of the last row is replaced by
!! that of the south face of the first row (the original's periodic "y flux wrap", over MPI with several y ranks), and the divergence is added to the
!! source term point by point in the original's order. Each field has its own pass, so fields never share fluxes.
!!
!! Precision: the face fluxes fx, fy, fz and the stencil arithmetic are TVD_PRECISION (single in the mixed build;
!! datadefn_mod), with single copies of cx, cy, dt and the vertical-grid factors. The divergence is formed in
!! DEFAULT_PRECISION and stored once into the source term. The y-flux wrap buffers are TVD_PRECISION too, so the
!! fluxes cross MPI in the kind they are stored in.
!!
!! Memory: fx, fy, fz live in the scratch area shared with the GPU FFT solver (gpu_scratch_mod; the FFT runs later in
!! the step and fills its own work arrays). They are taken from it at every timestep and not zeroed: every element
!! divergence reads (k=2..nz; fx i=xs..xe+1, fy j=ys-1..ye, fz j=ys..ye) is written in the same step by
!! tvd_face_fluxes (or ultflx; w_face_fluxes for w) and y_flux_wrap. gpu_tvd_zero_fluxes=.true. zeroes them each step
!! (3 % of a step at 512x512x120).
!!
!! Diagnostics: on sample steps, with profile_diagnostics enabled, the vertical face fluxes fz of theta and each q
!! field are copied into tvd_dgs_terms (adv_th_dgs, adv_q_dgs), as the original stores flux_z per column; from these
!! profile_diagnostics forms the resolved advective fluxes (wtheta_ad_total_local, wqv_ad_total_local, ...). fz(1) is
!! never written (the shared scratch area holds other data there), so the copy sets level 1 to zero.
!!
!! Limiter diagnostic (gpu_tvd_limstats_interval=N, default 0 = off): on steps with mod(timestep, N) == 0, per level,
!! face direction and field, how many faces are flat / local extrema (upwind value) / clipped by the limiter /
!! unlimited, and the face-value change the limiter makes (gpu_tvdstats.F90). Summed over ranks; rank 0 appends them
!! to a text file (gpu_tvd_limstats_file, default tvd_limstats.txt, in the run directory; format in its header). The
!! diagnostic writes no model array, so the fields are the same with it on or off. Theta and q only (not tracers).
module gpu_tvdadvection_mod
  use, intrinsic :: iso_c_binding, only : c_ptr, c_f_pointer, c_int64_t, c_intptr_t
  use gpu_scratch_mod, only : gpu_scratch_get
  use state_mod, only : model_state_type, FORWARD_STEPPING
  use datadefn_mod, only : DEFAULT_PRECISION, FIELD_PRECISION, TVD_PRECISION
  use grids_mod, only : X_INDEX, Y_INDEX, Z_INDEX
  use logging_mod, only : LOG_ERROR, LOG_WARN, log_master_log
  use diag_async_mod, only : diag_async_finish
  use gpu_pointwise_mod, only : grid_dims
  use gpu_ultimateflux_mod, only : ultflx
  use gpu_tvdflux_mod, only : tvd_face_fluxes
  use tvdadvection_mod, only : advect_flow, advect_th, advect_q, advect_tracer
  use optionsdatabase_mod, only : options_has_key, options_get_logical, options_get_integer, options_get_string
  use gpu_halo_mod, only : exchange_shift
  use def_tvd_diagnostic_terms, only : tvd_dgs_terms, allocate_tvd_diagnostic_terms
  use registry_mod, only : is_component_enabled
  use prognostics_mod, only : prognostic_field_type, get_field_interpolation_index
  use gpu_tvdstats_mod, only : tvd_face_stats, NSTAT
  use q_indices_mod, only : get_indices_descriptor, q_metadata_type
  use mpi, only : MPI_DOUBLE_PRECISION, MPI_SUM
  implicit none

#ifndef TEST_MODE
  private
#endif

  real(kind=TVD_PRECISION), dimension(:,:,:), pointer, contiguous, save :: fx=>null(), fy=>null(), fz=>null()
  logical, save :: tvd_initialised=.false.
  ! gpu_tvd_zero_fluxes=.true.: zero fx, fy, fz every step (off by default: tvd_face_fluxes and y_flux_wrap write every
  ! element divergence reads, k=2..nz, so whatever the FFT left in the shared scratch area is never read; bit-identical)
  logical, save :: zero_fluxes=.false.
  real(kind=TVD_PRECISION), dimension(:), allocatable, save :: rdz_t, rdzn_t, dzn_t   ! vertical grid in TVD_PRECISION
  real(kind=FIELD_PRECISION), dimension(:,:,:), allocatable, save :: iu, iv, iw   ! flow on the advected field's dual grid
  real(kind=TVD_PRECISION), dimension(:), allocatable, save :: wsb, wrb   ! y flux wrap buffers (several y ranks)
  logical, save :: use_ultflx=.false.   ! gpu_tvd_ultflx=.true.: EPCC's column-per-thread ultflx (slower)
  ! limiter diagnostic: interval in steps (0 = off), output file, per-step statistics (NSTAT, nz, 3 directions, field
  ! 0 = theta, n = q(n)), the field being advected (-1: a tracer, not sampled) and whether it was sampled this step
  integer, save :: lim_interval=0, lim_field=0
  character(len=256), save :: lim_file="tvd_limstats.txt"
  real(kind=DEFAULT_PRECISION), dimension(:,:,:,:), allocatable, save :: lst
  logical, dimension(:), allocatable, save :: lim_done
  logical, save :: lim_sample=.false.

  public gpu_tvdadvection_timestep, y_flux_wrap   ! y_flux_wrap public for the standalone halo test
contains

  subroutine gpu_tvdadvection_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe, n
    real(kind=DEFAULT_PRECISION) :: dt
    logical :: keep_flux

    if (.not. (advect_flow .or. advect_th .or. advect_q .or. (advect_tracer .and. current_state%n_tracers > 0))) return
    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    if (.not. tvd_initialised) then
      tvd_initialised=.true.
      associate(vc => current_state%global_grid%configuration%vertical)
        allocate(rdz_t(nz), rdzn_t(nz), dzn_t(nz))
        rdz_t=real(vc%rdz(1:nz), TVD_PRECISION); rdzn_t=real(vc%rdzn(1:nz), TVD_PRECISION)
        dzn_t=real(vc%dzn(1:nz), TVD_PRECISION)
      end associate
      !$acc enter data copyin(rdz_t, rdzn_t, dzn_t)
      if (options_has_key(current_state%options_database, "gpu_tvd_ultflx")) &
           use_ultflx=options_get_logical(current_state%options_database, "gpu_tvd_ultflx")
      if (options_has_key(current_state%options_database, "gpu_tvd_zero_fluxes")) &
           zero_fluxes=options_get_logical(current_state%options_database, "gpu_tvd_zero_fluxes")
      ! gpu_tvd_flux_diagnostics=.true.: allocate the TVD diagnostic terms here, as the CPU TVD
      ! advection does at its first call (moved there from profile_diagnostics' initialisation), so the
      ! GPU path fills them. Off by default: they cost 4+nq 3-D double arrays (32+8*nq B per point),
      ! and without them profile_diagnostics skips the TVD flux terms (as in the production builds).
      if (options_has_key(current_state%options_database, "gpu_tvd_flux_diagnostics")) then
        if (options_get_logical(current_state%options_database, "gpu_tvd_flux_diagnostics") .and. &
             is_component_enabled(current_state%options_database, "profile_diagnostics")) then
          if (.not. allocated(tvd_dgs_terms%adv_u_dgs)) call allocate_tvd_diagnostic_terms(current_state, tvd_dgs_terms)
        end if
      end if
      if (.not. allocated(tvd_dgs_terms%adv_u_dgs) .and. (advect_th .or. advect_q .or. advect_flow) .and. &
           is_component_enabled(current_state%options_database, "profile_diagnostics")) &
           call log_master_log(LOG_WARN, "gpu_dyn tvd_advection: gpu_tvd_flux_diagnostics off, so the GPU path's "// &
           "resolved TVD flux diagnostics (wtheta_ad, wqv_ad, ...) lack the advective part (the CPU path has it)")
      if (options_has_key(current_state%options_database, "gpu_tvd_limstats_interval")) &
           lim_interval=options_get_integer(current_state%options_database, "gpu_tvd_limstats_interval")
      if (options_has_key(current_state%options_database, "gpu_tvd_limstats_file")) &
           lim_file=options_get_string(current_state%options_database, "gpu_tvd_limstats_file")
      if (lim_interval > 0) then
        allocate(lst(NSTAT, nz, 3, 0:current_state%number_q_fields), lim_done(0:current_state%number_q_fields))
        if (use_ultflx) call log_master_log(LOG_ERROR, "gpu_tvd_limstats_interval needs the default TVD path")
      end if
    end if
    lim_sample=.false.
    if (lim_interval > 0) lim_sample=mod(current_state%timestep, lim_interval) == 0
    if (lim_sample) then
      lst=0.0_DEFAULT_PRECISION; lim_done=.false.
    end if
    call bind_fluxes(nz, ny, nx)
    dt=current_state%dtm*2.0_DEFAULT_PRECISION
    if (current_state%scalar_stepping == FORWARD_STEPPING) dt=current_state%dtm
    keep_flux=current_state%diagnostic_sample_timestep
    if (keep_flux) keep_flux=is_component_enabled(current_state%options_database, "profile_diagnostics")
    ! With diag_async the previous sample's thread may still read tvd_dgs_terms (module arrays, not in its copy of the
    ! state): join it before they are overwritten (same point on every rank, so its collect stays collective; the
    ! join in diag_async_add is then a no-op). Only when the arrays exist (gpu_tvd_flux_diagnostics, or a twin whose
    ! CPU TVD callback allocated them): the default path, without them, is unchanged.
    if (keep_flux .and. allocated(tvd_dgs_terms%adv_u_dgs)) call diag_async_finish()
    if (advect_flow) call advect_flow_fields(current_state, keep_flux)
    keep_flux=keep_flux .and. allocated(tvd_dgs_terms%adv_th_dgs)
    if (advect_th .and. current_state%th%active) then
      lim_field=0
      if (current_state%field_stepping == FORWARD_STEPPING) then
        call advect_scalar(current_state, dt, current_state%th%data, current_state%sth%data)
      else
        call advect_scalar(current_state, dt, current_state%zth%data, current_state%sth%data)
      end if
      if (keep_flux) call keep_vertical_flux(nz, ny, nx, ys, ye, xs, xe, fz, tvd_dgs_terms%adv_th_dgs)
    end if
    if (advect_q) then
      do n=1, current_state%number_q_fields
        if (.not. current_state%q(n)%active) cycle
        lim_field=n
        if (current_state%field_stepping == FORWARD_STEPPING) then
          call advect_scalar(current_state, dt, current_state%q(n)%data, current_state%sq(n)%data)
        else
          call advect_scalar(current_state, dt, current_state%zq(n)%data, current_state%sq(n)%data)
        end if
        if (keep_flux) call keep_vertical_flux(nz, ny, nx, ys, ye, xs, xe, fz, tvd_dgs_terms%adv_q_dgs(:,:,:,n))
      end do
    end if
    if (advect_tracer) then
      lim_field=-1   ! tracers: no limiter statistics
      do n=1, current_state%n_tracers
        if (current_state%field_stepping == FORWARD_STEPPING) then
          call advect_scalar(current_state, dt, current_state%tracer(n)%data, current_state%stracer(n)%data)
        else
          call advect_scalar(current_state, dt, current_state%ztracer(n)%data, current_state%stracer(n)%data)
        end if
      end do
    end if
    if (lim_sample) call write_limstats(current_state, nz)
  end subroutine gpu_tvdadvection_timestep

  !> fx, fy, fz from the shared scratch area (gpu_scratch_mod); zeroed only with gpu_tvd_zero_fluxes=.true.
  subroutine bind_fluxes(nz, ny, nx)
    integer, intent(in) :: nz, ny, nx
    integer(kind=c_int64_t) :: n, nbytes
    type(c_ptr) :: p
    n=int(nz, c_int64_t)*int(ny, c_int64_t)*int(nx, c_int64_t)
    nbytes=n*int(storage_size(1.0_TVD_PRECISION)/8, c_int64_t)
    p=gpu_scratch_get((3*nbytes+7)/8)
    call c_f_pointer(p, fx, [nz, ny, nx])
    call c_f_pointer(transfer(transfer(p, 0_c_intptr_t)+nbytes, p), fy, [nz, ny, nx])
    call c_f_pointer(transfer(transfer(p, 0_c_intptr_t)+2*nbytes, p), fz, [nz, ny, nx])
    if (zero_fluxes) call zero3(n, fx, fy, fz)
  end subroutine bind_fluxes

  subroutine zero3(n, a, b, c)
    integer(kind=c_int64_t), intent(in) :: n
    real(kind=TVD_PRECISION), dimension(n), intent(inout) :: a, b, c
    integer(kind=c_int64_t) :: i
    !$acc parallel loop default(present)
    do i=1, n
      a(i)=0.0_TVD_PRECISION; b(i)=0.0_TVD_PRECISION; c(i)=0.0_TVD_PRECISION
    end do
  end subroutine zero3

  !> advect_flow_fields of tvdadvection.F90: u, v (as scalars, with the interpolated flow) and w (advect_w)
  subroutine advect_flow_fields(current_state, keep_flux)
    type(model_state_type), target, intent(inout) :: current_state
    logical, intent(in) :: keep_flux
    integer :: nz, ny, nx, ys, ye, xs, xe
    real(kind=DEFAULT_PRECISION) :: dtm

    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    if (.not. allocated(iu)) then
      allocate(iu(nz, ny, nx), iv(nz, ny, nx), iw(nz, ny, nx))
      !$acc enter data create(iu, iv, iw)
    end if
    dtm=current_state%dtm*2.0_DEFAULT_PRECISION
    if (current_state%momentum_stepping == FORWARD_STEPPING) dtm=current_state%dtm
    associate(vc => current_state%global_grid%configuration%vertical, &
         hc => current_state%global_grid%configuration%horizontal)
#ifdef U_ACTIVE
      call interpolate_flow(current_state, current_state%u)
      if (current_state%field_stepping == FORWARD_STEPPING) then
        call advect_scalar_flow(current_state, dtm, current_state%u%data, current_state%su%data)
      else
        call advect_scalar_flow(current_state, dtm, current_state%zu%data, current_state%su%data)
      end if
      if (keep_flux .and. allocated(tvd_dgs_terms%adv_u_dgs)) &
           call keep_vertical_flux(nz, ny, nx, ys, ye, xs, xe, fz, tvd_dgs_terms%adv_u_dgs)
#endif
#ifdef V_ACTIVE
      call interpolate_flow(current_state, current_state%v)
      if (current_state%field_stepping == FORWARD_STEPPING) then
        call advect_scalar_flow(current_state, dtm, current_state%v%data, current_state%sv%data)
      else
        call advect_scalar_flow(current_state, dtm, current_state%zv%data, current_state%sv%data)
      end if
      if (keep_flux .and. allocated(tvd_dgs_terms%adv_v_dgs)) &
           call keep_vertical_flux(nz, ny, nx, ys, ye, xs, xe, fz, tvd_dgs_terms%adv_v_dgs)
#endif
#ifdef W_ACTIVE
      call interpolate_flow(current_state, current_state%w)
      if (current_state%field_stepping == FORWARD_STEPPING) then
        call w_face_fluxes(nz, ny, nx, ys, ye, xs, xe, iu, iv, iw, current_state%w%data, &
             current_state%local_grid%local_domain_end_index, current_state%local_grid%size, hc%cx, hc%cy, &
             current_state%parallel%my_coords, current_state%parallel%dim_sizes, dtm, vc%rdzn, vc%rdz, vc%dz, fx, fy, fz)
      else
        call w_face_fluxes(nz, ny, nx, ys, ye, xs, xe, iu, iv, iw, current_state%zw%data, &
             current_state%local_grid%local_domain_end_index, current_state%local_grid%size, hc%cx, hc%cy, &
             current_state%parallel%my_coords, current_state%parallel%dim_sizes, dtm, vc%rdzn, vc%rdz, vc%dz, fx, fy, fz)
      end if
      call y_flux_wrap(current_state, nz, ny, nx, ys, ye, xs, xe, fy)
      call divergence(nz, ny, nx, ys, ye, xs, xe, iu, iv, iw, hc%cx, hc%cy, vc%tzd1, vc%tzd2, fx, fy, fz, &
           current_state%sw%data, .false.)
      if (keep_flux .and. allocated(tvd_dgs_terms%adv_w_dgs)) &
           call keep_vertical_flux(nz, ny, nx, ys, ye, xs, xe, fz, tvd_dgs_terms%adv_w_dgs)
#endif
    end associate
  end subroutine advect_flow_fields

  !> iu, iv, iw = u, v, w interpolated to the dual grid of field (calculate_interpolated_cell_value of stencil_mod
  !! at every point; get_field_interpolation_index(field) gives the dimensions to interpolate in)
  subroutine interpolate_flow(current_state, field)
    type(model_state_type), target, intent(inout) :: current_state
    type(prognostic_field_type), intent(inout) :: field
    integer :: nz, ny, nx, ys, ye, xs, xe, jmax, imax
    logical :: dim3(3)

    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    dim3=get_field_interpolation_index(field)
    jmax=current_state%local_grid%local_domain_end_index(Y_INDEX)+current_state%local_grid%halo_size(Y_INDEX)
    imax=current_state%local_grid%local_domain_end_index(X_INDEX)+current_state%local_grid%halo_size(X_INDEX)
    call interp_dual(nz, ny, nx, jmax, imax, dim3(1), dim3(2), dim3(3), current_state%u%data, iu)
    call interp_dual(nz, ny, nx, jmax, imax, dim3(1), dim3(2), dim3(3), current_state%v%data, iv)
    call interp_dual(nz, ny, nx, jmax, imax, dim3(1), dim3(2), dim3(3), current_state%w%data, iw)
  end subroutine interpolate_flow

  subroutine interp_dual(nz, ny, nx, jmax, imax, dz, dy, dx, f, fi)
    integer, intent(in) :: nz, ny, nx, jmax, imax
    logical, intent(in) :: dz, dy, dx
    real(kind=FIELD_PRECISION), dimension(nz, ny, nx), intent(in) :: f
    real(kind=FIELD_PRECISION), dimension(nz, ny, nx), intent(inout) :: fi
    integer :: i, j, k, yi, xi
    !$acc parallel loop collapse(3) default(present) private(yi, xi)
    do i=1, nx
      do j=1, ny
        do k=1, nz
          yi=merge(j+1, j, dy)
          xi=merge(i+1, i, dx)
          if (yi .lt. 1 .or. yi .gt. jmax .or. xi .lt. 1 .or. xi .gt. imax .or. (dz .and. k == nz)) then
            fi(k,j,i)=f(k,j,i)
          else
            fi(k,j,i)=0.5_DEFAULT_PRECISION*(f(k,j,i) + f(merge(k+1, k, dz), yi, xi))
          end if
        end do
      end do
    end do
  end subroutine interp_dual

  !> advect_u / advect_v: the scalar path with the interpolated flow iu, iv, iw
  subroutine advect_scalar_flow(current_state, dt, zf, sf)
    type(model_state_type), target, intent(inout) :: current_state
    real(kind=DEFAULT_PRECISION), intent(in) :: dt
    real(kind=FIELD_PRECISION), dimension(:,:,:), intent(in) :: zf
    real(kind=FIELD_PRECISION), dimension(:,:,:), intent(inout) :: sf
    integer :: nz, ny, nx, ys, ye, xs, xe

    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    associate(vc => current_state%global_grid%configuration%vertical, &
         hc => current_state%global_grid%configuration%horizontal)
      call face_fluxes(nz, ny, nx, ys, ye, xs, xe, iu, iv, iw, &
           zf, current_state%local_grid%local_domain_end_index, current_state%local_grid%size, hc%cx, hc%cy, &
           current_state%parallel%my_coords, current_state%parallel%dim_sizes, dt, vc%rdz, vc%rdzn, vc%dzn, rdz_t, &
           rdzn_t, dzn_t, fx, fy, fz)
      call y_flux_wrap(current_state, nz, ny, nx, ys, ye, xs, xe, fy)
      call divergence(nz, ny, nx, ys, ye, xs, xe, iu, iv, iw, hc%cx, hc%cy, vc%tzc1, vc%tzc2, fx, fy, fz, sf, .true.)
    end associate
  end subroutine advect_scalar_flow

  !> advect_w's ultflx: kdof=1, kmin=1, kmax=nz-1, vertical factors rdzn, rdz, dz (in the rdz, rdzn, dzn slots)
  subroutine w_face_fluxes(nz, ny, nx, ys, ye, xs, xe, u, v, w, zf, end_index, grid_size, cx, cy, my_coords, &
       dim_sizes, dt, rdzn, rdz, dz, fx, fy, fz)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=FIELD_PRECISION), dimension(nz, ny, nx), intent(in) :: u, v, w, zf
    integer, dimension(3), intent(in) :: end_index, grid_size, my_coords, dim_sizes
    real(kind=DEFAULT_PRECISION), intent(in) :: cx, cy, dt
    real(kind=DEFAULT_PRECISION), dimension(nz), intent(in) :: rdzn, rdz, dz
    real(kind=TVD_PRECISION), dimension(nz, ny, nx), intent(inout) :: fx, fy, fz
    integer :: i, j, ei(3), gs(3), mc(3), ds(3)

    ei=end_index; gs=grid_size; mc=my_coords; ds=dim_sizes
    !$acc parallel loop collapse(2) default(present) copyin(ei, gs, mc, ds)
    do i=xs-1, xe
      do j=ys-1, ye
        call ultflx(j, i, u, v, w, j, i, zf, ei, gs, cx, cy, mc, ds, 1, dt, fy(:, j, i), fz(:, j, i), &
             fx(:, j, i+1), rdzn, rdz, dz, 1, nz-1)
      end do
    end do
  end subroutine w_face_fluxes

  !> dgs(:,j,i) = fz(:,j,i) on the interior columns (dgs: a tvd_dgs_terms array, same local indexing)
  subroutine keep_vertical_flux(nz, ny, nx, ys, ye, xs, xe, fz, dgs)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=TVD_PRECISION), intent(in) :: fz(nz, ny, nx)
    real(kind=DEFAULT_PRECISION), intent(inout) :: dgs(:,:,:)
    integer :: i, j, k
    !$acc parallel loop collapse(2) default(present)
    do i=xs, xe
      do j=ys, ye
        dgs(1,j,i)=0.0_DEFAULT_PRECISION   ! fz(1) is never written (shared scratch area, not zeroed)
        do k=2, nz
          dgs(k,j,i)=fz(k,j,i)
        end do
      end do
    end do
  end subroutine keep_vertical_flux

  !> Limiter statistics of this step: sum over ranks, rank 0 appends to lim_file. One line per field, direction and
  !! level; the header (written when the file is created) gives the columns.
  subroutine write_limstats(current_state, nz)
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: nz
    real(kind=DEFAULT_PRECISION), dimension(:,:,:,:), allocatable :: g
    integer :: ierr, u, f, d, k, ktop
    logical :: ex
    character(len=100) :: name
    type(q_metadata_type) :: qd
    character(len=1), parameter :: dirc(3)=(/"x", "y", "z"/)
    real(kind=DEFAULT_PRECISION) :: h

    allocate(g(NSTAT, nz, 3, 0:ubound(lst, 4)))
    call mpi_reduce(lst, g, size(lst), MPI_DOUBLE_PRECISION, MPI_SUM, 0, current_state%parallel%monc_communicator, &
         ierr)
    if (current_state%parallel%my_rank /= 0) return
    inquire(file=trim(lim_file), exist=ex)
    open(newunit=u, file=trim(lim_file), position="append", action="write", status="unknown")
    if (.not. ex) then
      write(u, "(a)") "# MONC GPU TVD limiter statistics (gpu_tvdstats.F90), summed over ranks, one line per sample "// &
           "step, field, face direction and level"
      write(u, "(a)") "# faces: x west faces, y south faces (levels k=2..nz, height zn(k)); z faces above level k "// &
           "(k=2..nz-1, height z(k))"
      write(u, "(a)") "# n_flat: constant stencil (upwind value); n_ext: local extremum (upwind value); n_lim: "// &
           "high-order value clipped; n_unlim: high-order value used"
      write(u, "(a)") "# d_*: sum over faces of |F_hi - F_used| (face value, field units); ud_*: the same times "// &
           "|normal velocity| (field units m/s); F_hi = unlimited high-order face value"
      write(u, "(a)") "# step time field dir k height n_flat n_ext n_lim n_unlim d_flat d_ext d_lim ud_flat ud_ext ud_lim"
    end if
    associate(vc => current_state%global_grid%configuration%vertical)
      do f=0, ubound(lst, 4)
        if (.not. lim_done(f)) cycle
        if (f == 0) then
          name="th"
        else
          qd=get_indices_descriptor(f)
          name=trim(adjustl(qd%name))
          if (len_trim(name) == 0) write(name, "(a,i0)") "q", f
        end if
        do d=1, 3
          ktop=nz
          if (d == 3) ktop=nz-1
          do k=2, ktop
            h=vc%zn(k)
            if (d == 3) h=vc%z(k)
            write(u, "(i0,1x,f0.3,1x,a,1x,a1,1x,i0,1x,f0.2,4(1x,i0),6(1x,es14.6e3))") current_state%timestep, &
                 current_state%time, trim(name), dirc(d), k, h, nint(g(1:4,k,d,f), kind=8), g(5:10,k,d,f)
          end do
        end do
      end do
    end associate
    close(u)
  end subroutine write_limstats

  subroutine advect_scalar(current_state, dt, zf, sf)
    type(model_state_type), target, intent(inout) :: current_state
    real(kind=DEFAULT_PRECISION), intent(in) :: dt
    real(kind=FIELD_PRECISION), dimension(:,:,:), intent(in) :: zf
    real(kind=FIELD_PRECISION), dimension(:,:,:), intent(inout) :: sf
    integer :: nz, ny, nx, ys, ye, xs, xe

    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    associate(vc => current_state%global_grid%configuration%vertical, &
         hc => current_state%global_grid%configuration%horizontal)
      if (lim_sample .and. lim_field >= 0) then
        call tvd_face_stats(nz, ny, nx, ys, ye, xs, xe, current_state%u%data, current_state%v%data, &
             current_state%w%data, zf, real(hc%cx, TVD_PRECISION), real(hc%cy, TVD_PRECISION), real(dt, TVD_PRECISION), &
             rdz_t, rdzn_t, dzn_t, lst(:,:,:,lim_field))
        lim_done(lim_field)=.true.
      end if
      call face_fluxes(nz, ny, nx, ys, ye, xs, xe, current_state%u%data, current_state%v%data, current_state%w%data, &
           zf, current_state%local_grid%local_domain_end_index, current_state%local_grid%size, hc%cx, hc%cy, &
           current_state%parallel%my_coords, current_state%parallel%dim_sizes, dt, vc%rdz, vc%rdzn, vc%dzn, rdz_t, &
           rdzn_t, dzn_t, fx, fy, fz)
      call y_flux_wrap(current_state, nz, ny, nx, ys, ye, xs, xe, fy)
      call divergence(nz, ny, nx, ys, ye, xs, xe, current_state%u%data, current_state%v%data, current_state%w%data, &
           hc%cx, hc%cy, vc%tzc1, vc%tzc2, fx, fy, fz, sf, .true.)
    end associate
  end subroutine advect_scalar

  !> rdz, rdzn, dzn: DEFAULT_PRECISION (ultflx path); rdz_t, rdzn_t, dzn_t: the same in TVD_PRECISION (default path)
  subroutine face_fluxes(nz, ny, nx, ys, ye, xs, xe, u, v, w, zf, end_index, grid_size, cx, cy, my_coords, dim_sizes, &
       dt, rdz, rdzn, dzn, rdz_t, rdzn_t, dzn_t, fx, fy, fz)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=FIELD_PRECISION), dimension(nz, ny, nx), intent(in) :: u, v, w, zf
    integer, dimension(3), intent(in) :: end_index, grid_size, my_coords, dim_sizes
    real(kind=DEFAULT_PRECISION), intent(in) :: cx, cy, dt
    real(kind=DEFAULT_PRECISION), dimension(nz), intent(in) :: rdz, rdzn, dzn
    real(kind=TVD_PRECISION), dimension(nz), intent(in) :: rdz_t, rdzn_t, dzn_t
    real(kind=TVD_PRECISION), dimension(nz, ny, nx), intent(inout) :: fx, fy, fz
    integer :: i, j, ei(3), gs(3), mc(3), ds(3)

    ei=end_index; gs=grid_size; mc=my_coords; ds=dim_sizes
    ! the original's columns: the halo row ys-1 (xs-1..xe), the halo column xs-1 (ys..ye) and the interior
    if (use_ultflx) then
      !$acc parallel loop collapse(2) default(present) copyin(ei, gs, mc, ds)
      do i=xs-1, xe
        do j=ys-1, ye
          call ultflx(j, i, u, v, w, j, i, zf, ei, gs, cx, cy, mc, ds, 0, dt, fy(:, j, i), fz(:, j, i), &
               fx(:, j, i+1), rdz, rdzn, dzn, 2, nz)
        end do
      end do
    else
      call tvd_face_fluxes(nz, ny, nx, ys, ye, xs, xe, end_index(Y_INDEX), my_coords(Y_INDEX) == dim_sizes(Y_INDEX)-1, &
           u, v, w, zf, real(cx, TVD_PRECISION), real(cy, TVD_PRECISION), real(dt, TVD_PRECISION), rdz_t, rdzn_t, &
           dzn_t, fx, fy, fz)
    end if
  end subroutine face_fluxes

  !> y flux wrap: the north face of the last row of the last y rank = the south face of the first row of y rank 0
  !! (columns xs-1..xe, levels 1..nz). One rank in y: a local copy; else rank y=0 sends to neighbours(Y,1), the last
  !! y rank receives from neighbours(Y,3) (tvdadvection.F90 register/complete_y_flux_wrap_*).
  subroutine y_flux_wrap(current_state, nz, ny, nx, ys, ye, xs, xe, fy)
    type(model_state_type), target, intent(inout) :: current_state
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=TVD_PRECISION), dimension(nz, ny, nx), intent(inout) :: fy
    integer :: i, j, n, yc, last, dest, src
    yc=current_state%parallel%my_coords(Y_INDEX)
    last=current_state%parallel%dim_sizes(Y_INDEX)-1
    if (last == 0) then
      !$acc parallel loop collapse(2) default(present)
      do i=xs-1, xe
        do j=1, nz
          fy(j, ye, i)=fy(j, ys-1, i)
        end do
      end do
      return
    end if
    if (yc /= 0 .and. yc /= last) return
    n=nz*(xe-xs+2)
    if (.not. allocated(wsb)) then
      allocate(wsb(n), wrb(n))
      !$acc enter data create(wsb, wrb)
    end if
    dest=-1; src=-1
    if (yc == 0) then
      dest=current_state%local_grid%neighbours(Y_INDEX, 1)
      call row_to_buf(nz, ny, nx, ys-1, xs, xe, fy, wsb)
    end if
    if (yc == last) src=current_state%local_grid%neighbours(Y_INDEX, 3)
    call exchange_shift(current_state, wsb, n, dest, wrb, n, src, 401)
    if (yc == last) call buf_to_row(nz, ny, nx, ye, xs, xe, fy, wrb)
  end subroutine y_flux_wrap

  subroutine row_to_buf(nz, ny, nx, j0, xs, xe, a, buf)
    integer, intent(in) :: nz, ny, nx, j0, xs, xe
    real(kind=TVD_PRECISION), intent(in) :: a(nz, ny, nx)
    real(kind=TVD_PRECISION), intent(inout) :: buf(nz, xs-1:xe)
    integer :: i, k
    !$acc parallel loop collapse(2) default(present)
    do i=xs-1, xe
      do k=1, nz
        buf(k,i)=a(k,j0,i)
      end do
    end do
  end subroutine row_to_buf

  subroutine buf_to_row(nz, ny, nx, j0, xs, xe, a, buf)
    integer, intent(in) :: nz, ny, nx, j0, xs, xe
    real(kind=TVD_PRECISION), intent(inout) :: a(nz, ny, nx)
    real(kind=TVD_PRECISION), intent(in) :: buf(nz, xs-1:xe)
    integer :: i, k
    !$acc parallel loop collapse(2) default(present)
    do i=xs-1, xe
      do k=1, nz
        a(k,j0,i)=buf(k,i)
      end do
    end do
  end subroutine buf_to_row

  !> differentiate_face_values of tvdadvection.F90 at every interior point (top: differentiate_top; without it,
  !! k=2..nz-1 and level nz untouched, as advect_w). The fluxes are
  !! TVD_PRECISION; each is loaded into a DEFAULT_PRECISION local so the divergence is formed in DEFAULT_PRECISION, as
  !! when the fluxes were double, and the sum is stored into sf once (same operation order as the original).
  subroutine divergence(nz, ny, nx, ys, ye, xs, xe, u, v, w, cx, cy, tzc1, tzc2, fx, fy, fz, sf, top)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    logical, intent(in) :: top
    real(kind=TVD_PRECISION), dimension(nz, ny, nx), intent(in) :: fx, fy, fz
    real(kind=FIELD_PRECISION), dimension(nz, ny, nx), intent(in) :: u, v, w
    real(kind=DEFAULT_PRECISION), intent(in) :: cx, cy
    real(kind=DEFAULT_PRECISION), dimension(nz), intent(in) :: tzc1, tzc2
    real(kind=FIELD_PRECISION), dimension(nz, ny, nx), intent(inout) :: sf
    integer :: i, j, k, kmax
    real(kind=DEFAULT_PRECISION) :: s, fs, fn, fb, ft, fw, fe

    kmax=merge(nz, nz-1, top)
    !$acc parallel loop collapse(3) default(present) private(s, fs, fn, fb, ft, fw, fe)
    do i=xs, xe
      do j=ys, ye
        do k=2, kmax
          fs=fy(k,j-1,i); fn=fy(k,j,i); fb=fz(k,j,i); fw=fx(k,j,i); fe=fx(k,j,i+1)
          if (k < nz) then
            ft=fz(k+1,j,i)
            s=sf(k,j,i)
            s=s+(v(k,j-1,i)*fs-v(k,j,i)*fn)*cy
            s=s+4.0_DEFAULT_PRECISION*(w(k-1,j,i)*fb*tzc1(k)-w(k,j,i)*ft*tzc2(k))
            s=s+(u(k,j,i-1)*fw-u(k,j,i)*fe)*cx
          else
            s=0.0_DEFAULT_PRECISION
            s=s+(v(k,j-1,i)*fs-v(k,j,i)*fn)*cy
            s=s+4.0_DEFAULT_PRECISION*tzc1(k)*w(k-1,j,i)*fb
            s=s+(u(k,j,i-1)*fw-u(k,j,i)*fe)*cx
          end if
          sf(k,j,i)=s
        end do
      end do
    end do
  end subroutine divergence
end module gpu_tvdadvection_mod
