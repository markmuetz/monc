!> Whole-field (OpenACC) version of tvd_advection for theta and q (BOMEX: flow fields by pw_advection).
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
!! tvd_face_fluxes and y_flux_wrap. gpu_tvd_zero_fluxes=.true. zeroes them each step (3 % of a step at 512x512x120).
module gpu_tvdadvection_mod
  use, intrinsic :: iso_c_binding, only : c_ptr, c_f_pointer, c_int64_t, c_intptr_t
  use gpu_scratch_mod, only : gpu_scratch_get
  use state_mod, only : model_state_type, FORWARD_STEPPING
  use datadefn_mod, only : DEFAULT_PRECISION, FIELD_PRECISION, TVD_PRECISION
  use grids_mod, only : X_INDEX, Y_INDEX, Z_INDEX
  use logging_mod, only : LOG_ERROR, log_master_log
  use gpu_pointwise_mod, only : grid_dims
  use gpu_ultimateflux_mod, only : ultflx
  use gpu_tvdflux_mod, only : tvd_face_fluxes
  use tvdadvection_mod, only : advect_flow, advect_th, advect_q, advect_tracer
  use optionsdatabase_mod, only : options_has_key, options_get_logical
  use gpu_halo_mod, only : exchange_shift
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
  real(kind=TVD_PRECISION), dimension(:), allocatable, save :: wsb, wrb   ! y flux wrap buffers (several y ranks)
  logical, save :: use_ultflx=.false.   ! gpu_tvd_ultflx=.true.: EPCC's column-per-thread ultflx (slower)

  public gpu_tvdadvection_timestep, y_flux_wrap   ! y_flux_wrap public for the standalone halo test
contains

  subroutine gpu_tvdadvection_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nz, ny, nx, ys, ye, xs, xe, n
    real(kind=DEFAULT_PRECISION) :: dt

    if (advect_flow .or. (advect_tracer .and. current_state%n_tracers > 0)) &
         call log_master_log(LOG_ERROR, "gpu_dyn tvd_advection: theta and q only")
    if (.not. (advect_th .or. advect_q)) return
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
    end if
    call bind_fluxes(nz, ny, nx)
    dt=current_state%dtm*2.0_DEFAULT_PRECISION
    if (current_state%scalar_stepping == FORWARD_STEPPING) dt=current_state%dtm
    if (advect_th .and. current_state%th%active) then
      if (current_state%field_stepping == FORWARD_STEPPING) then
        call advect_scalar(current_state, dt, current_state%th%data, current_state%sth%data)
      else
        call advect_scalar(current_state, dt, current_state%zth%data, current_state%sth%data)
      end if
    end if
    if (advect_q) then
      do n=1, current_state%number_q_fields
        if (.not. current_state%q(n)%active) cycle
        if (current_state%field_stepping == FORWARD_STEPPING) then
          call advect_scalar(current_state, dt, current_state%q(n)%data, current_state%sq(n)%data)
        else
          call advect_scalar(current_state, dt, current_state%zq(n)%data, current_state%sq(n)%data)
        end if
      end do
    end if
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

  subroutine advect_scalar(current_state, dt, zf, sf)
    type(model_state_type), target, intent(inout) :: current_state
    real(kind=DEFAULT_PRECISION), intent(in) :: dt
    real(kind=FIELD_PRECISION), dimension(:,:,:), intent(in) :: zf
    real(kind=FIELD_PRECISION), dimension(:,:,:), intent(inout) :: sf
    integer :: nz, ny, nx, ys, ye, xs, xe

    call grid_dims(current_state, nz, ny, nx, ys, ye, xs, xe)
    associate(vc => current_state%global_grid%configuration%vertical, &
         hc => current_state%global_grid%configuration%horizontal)
      call face_fluxes(nz, ny, nx, ys, ye, xs, xe, current_state%u%data, current_state%v%data, current_state%w%data, &
           zf, current_state%local_grid%local_domain_end_index, current_state%local_grid%size, hc%cx, hc%cy, &
           current_state%parallel%my_coords, current_state%parallel%dim_sizes, dt, vc%rdz, vc%rdzn, vc%dzn, rdz_t, &
           rdzn_t, dzn_t, fx, fy, fz)
      call y_flux_wrap(current_state, nz, ny, nx, ys, ye, xs, xe, fy)
      call divergence(nz, ny, nx, ys, ye, xs, xe, current_state%u%data, current_state%v%data, current_state%w%data, &
           hc%cx, hc%cy, vc%tzc1, vc%tzc2, fx, fy, fz, sf)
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

  !> differentiate_face_values of tvdadvection.F90 (with differentiate_top) at every interior point. The fluxes are
  !! TVD_PRECISION; each is loaded into a DEFAULT_PRECISION local so the divergence is formed in DEFAULT_PRECISION, as
  !! when the fluxes were double, and the sum is stored into sf once (same operation order as the original).
  subroutine divergence(nz, ny, nx, ys, ye, xs, xe, u, v, w, cx, cy, tzc1, tzc2, fx, fy, fz, sf)
    integer, intent(in) :: nz, ny, nx, ys, ye, xs, xe
    real(kind=TVD_PRECISION), dimension(nz, ny, nx), intent(in) :: fx, fy, fz
    real(kind=FIELD_PRECISION), dimension(nz, ny, nx), intent(in) :: u, v, w
    real(kind=DEFAULT_PRECISION), intent(in) :: cx, cy
    real(kind=DEFAULT_PRECISION), dimension(nz), intent(in) :: tzc1, tzc2
    real(kind=FIELD_PRECISION), dimension(nz, ny, nx), intent(inout) :: sf
    integer :: i, j, k
    real(kind=DEFAULT_PRECISION) :: s, fs, fn, fb, ft, fw, fe

    !$acc parallel loop collapse(3) default(present) private(s, fs, fn, fb, ft, fw, fe)
    do i=xs, xe
      do j=ys, ye
        do k=2, nz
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
