!> Standalone validation and timing driver for the GPU pressure solver.
!! Feeds the same source term to MONC's CPU solver (pencil_fft_mod + fftsolver_mod's tridiagonal_solver, compiled
!! with -DTEST_MODE) and to fftsolver_gpu_mod, compares p, and checks the divergence after the pressure correction.
!!
!! Usage: fft_gpu_test nx ny nz [mode] [niter] [mpi_path] [layout]
!!   layout (1 rank): 0 transposes + contiguous FFTs, 1 strided FFTs in place on p
!!   mode: both (default) | cpu | gpu ; niter: timed repetitions (default 10) ; mpi_path: 0 device, 1 host-staged
!! The decomposition is MONC's: mpi_dims_create over (y, x), z not split.
program fft_gpu_test
  use mpi
  use datadefn_mod, only : DEFAULT_PRECISION, init_data_defn
  use grids_mod, only : X_INDEX, Y_INDEX, Z_INDEX
  use state_mod, only : model_state_type
  use logging_mod, only : initialise_logging
  use pencil_fft_mod, only : initialise_pencil_fft, finalise_pencil_fft, perform_forward_3dfft, perform_backwards_3dfft
  use fftsolver_mod, only : tridiagonal_solver, cos_x, cos_y, pt, fourier_space_sizes
#ifdef _OPENACC
  use fftsolver_gpu_mod, only : fftsolver_gpu_init, fftsolver_gpu_solve, fftsolver_gpu_finalise, &
       fftsolver_gpu_set_mpi_path, fftsolver_gpu_set_layout, &
       fftsolver_gpu_set_timing, fftsolver_gpu_get_timers
  use openacc
#endif
  implicit none

  integer, parameter :: dp = DEFAULT_PRECISION, h = 2
  type(model_state_type), target :: st
  integer :: nx, ny, nz, niter, ierr, rank, nprocs, dims(2), coords(2), i, j, k, it, nargs, mpi_path, layout
  integer :: my_y_start, my_x_start, nyl, nxl, ys, xs
  character(len=32) :: arg, mode
  real(dp) :: dx, dy, pi
  real(dp), allocatable :: z(:), zn(:), dz(:), dzn(:), rho(:), rhon(:), rdz(:), rdzn(:)
  real(dp), allocatable :: src(:,:,:), pc(:,:,:), pg(:,:,:), pw(:,:,:)
  real(dp), allocatable :: tc(:), tg(:)
  real(dp) :: tph(7)
  character(len=32) :: meanenv
  integer :: meanlen
  real(dp) :: meanamp
  real(dp) :: t0, t1, e_max, p_max, e_l2, p_l2, g(4), dmax0, dmaxc, dmaxg
  logical :: do_cpu, do_gpu

  call mpi_init(ierr)
  call mpi_comm_rank(MPI_COMM_WORLD, rank, ierr)
  call mpi_comm_size(MPI_COMM_WORLD, nprocs, ierr)
  call initialise_logging(rank)
  call init_data_defn()   ! sets PRECISION_TYPE for the pencil alltoallv

  nargs = command_argument_count()
  call get_command_argument(1, arg); read(arg, *) nx
  call get_command_argument(2, arg); read(arg, *) ny
  call get_command_argument(3, arg); read(arg, *) nz
  mode = "both"; niter = 10; mpi_path = 0; layout = 0
  if (nargs >= 4) call get_command_argument(4, mode)
  if (nargs >= 5) then; call get_command_argument(5, arg); read(arg, *) niter; end if
  if (nargs >= 6) then; call get_command_argument(6, arg); read(arg, *) mpi_path; end if
  if (nargs >= 7) then; call get_command_argument(7, arg); read(arg, *) layout; end if
  do_cpu = trim(mode) /= "gpu"
  do_gpu = trim(mode) /= "cpu"
#ifndef _OPENACC
  do_gpu = .false.
#endif

  ! ---- decomposition as MONC's two_dim_decomposition
  dims = 0
  call mpi_dims_create(nprocs, 2, dims, ierr)
  st%parallel%processes = nprocs
  st%parallel%my_rank = rank
  st%parallel%monc_communicator = MPI_COMM_WORLD
  st%parallel%dim_sizes(Z_INDEX) = 1; st%parallel%dim_sizes(Y_INDEX) = dims(1); st%parallel%dim_sizes(X_INDEX) = dims(2)
  if (nprocs > 1) then
    call mpi_cart_create(MPI_COMM_WORLD, 2, dims, (/.false., .false./), .false., st%parallel%neighbour_comm, ierr)
    call mpi_cart_coords(st%parallel%neighbour_comm, rank, 2, coords, ierr)
  else
    st%parallel%neighbour_comm = MPI_COMM_WORLD
    coords = 0
  end if
  st%global_grid%size = (/ nz, ny, nx /)
  call bounds(Y_INDEX, ny, dims(1), coords(1))
  call bounds(X_INDEX, nx, dims(2), coords(2))
  st%local_grid%start(Z_INDEX) = 1; st%local_grid%end(Z_INDEX) = nz; st%local_grid%size(Z_INDEX) = nz
  st%parallel%my_coords(Z_INDEX) = 0
  st%local_grid%halo_size = (/ 0, h, h /)
  do i = 1, 3
    st%local_grid%local_domain_start_index(i) = st%local_grid%halo_size(i) + 1
    st%local_grid%local_domain_end_index(i) = st%local_grid%halo_size(i) + st%local_grid%size(i)
  end do
  nyl = st%local_grid%size(Y_INDEX); nxl = st%local_grid%size(X_INDEX)
  ys = st%local_grid%start(Y_INDEX); xs = st%local_grid%start(X_INDEX)

  ! ---- grid: dx = dy = 50 m, stretched z (dz 20 m at the bottom to 40 m at the top), rho ~ exp(-z/8 km)
  dx = 50.0_dp; dy = 50.0_dp
  st%global_grid%configuration%horizontal%dx = dx
  st%global_grid%configuration%horizontal%dy = dy
  st%global_grid%configuration%horizontal%cx = 1.0_dp/dx
  st%global_grid%configuration%horizontal%cy = 1.0_dp/dy
  allocate(z(nz), zn(nz), dz(nz), dzn(nz), rho(nz), rhon(nz), rdz(nz), rdzn(nz))
  z(1) = 0.0_dp
  do k = 2, nz
    z(k) = z(k-1) + 20.0_dp*(1.0_dp + real(k-2, dp)/real(max(nz-2, 1), dp))
  end do
  do k = 2, nz
    zn(k) = 0.5_dp*(z(k) + z(k-1))
  end do
  zn(1) = -zn(2)
  do k = 2, nz
    dz(k) = z(k) - z(k-1); dzn(k) = zn(k) - zn(k-1)
  end do
  dz(1) = dz(2); dzn(1) = dzn(2)
  rho = exp(-z/8000.0_dp); rhon = exp(-zn/8000.0_dp)
  rdz = 1.0_dp/dz; rdzn = 1.0_dp/dzn
  associate(v => st%global_grid%configuration%vertical)
    allocate(v%cza(nz), v%czb(nz), v%czg(nz), v%czh(nz))
    v%cza = 0; v%czb = 0; v%czg = 0; v%czh = 0
    do k = 2, nz-1   ! as gridmanager
      v%czb(k) = (rho(k-1)/rhon(k))/(dz(k)*dzn(k))
      v%cza(k) = (rho(k)/rhon(k))/(dz(k)*dzn(k+1))
      v%czg(k) = -v%czb(k) - v%cza(k)
      if (k > 2) v%czh(k) = v%czb(k)*v%cza(k-1)
    end do
    k = nz
    v%czb(k) = (rho(k-1)/rhon(k))/(dz(k)*dzn(k))
    v%cza(k) = 0.0_dp
    v%czg(k) = -v%czb(k)
    v%czh(k) = v%czb(k)*v%cza(k-1)
  end associate

  ! ---- source: divergence of pseudo-random (su, sv, sw), sw = 0 at k = 1 and nz; level 1 random (passed through)
  allocate(src(nz, nyl, nxl))
  do i = 1, nxl
    do j = 1, nyl
      call divergence_column(i+xs-1, j+ys-1, src(:, j, i), .false.)
    end do
  end do
  ! FFT_TEST_MEAN=<amp>: add a horizontally uniform source amp*k at levels 2..nz. This exercises the (0,0) mode,
  ! which the divergence of periodic fields barely touches (MONC's real source has a large horizontal mean).
  call get_environment_variable("FFT_TEST_MEAN", meanenv, meanlen)
  if (meanlen > 0) then
    read(meanenv, *) meanamp
    do k = 2, nz
      src(k, :, :) = src(k, :, :) + meanamp*real(k, dp)
    end do
    if (rank == 0) write(*, "(a,es10.3)") "  source with a horizontal mean amp*k, amp=", meanamp
  end if
  dmax0 = local_max_abs_div(.false.)   ! max |D(s)| over levels 2..nz

  ! ---- CPU (MONC) solver
  allocate(tc(niter), tg(niter))
  tc = 0; tg = 0
  if (do_cpu) then
    pi = 4.0_dp*atan(1.0_dp)
    fourier_space_sizes = initialise_pencil_fft(st, my_y_start, my_x_start)
    allocate(pt(fourier_space_sizes(Z_INDEX), fourier_space_sizes(Y_INDEX), fourier_space_sizes(X_INDEX)))
    ! as fftsolver initialisation_callback
    allocate(cos_x(fourier_space_sizes(X_INDEX)), cos_y(fourier_space_sizes(Y_INDEX)))
    do i = 1, fourier_space_sizes(X_INDEX)
      cos_x(i) = (2.0_dp/(dx*dx))*(cos(2.0_dp*pi*real(((i-1)+(my_x_start-1))/2, kind=dp)/real(nx, kind=dp)) - 1.0_dp)
    end do
    do i = 1, fourier_space_sizes(Y_INDEX)
      cos_y(i) = (2.0_dp/(dy*dy))*(cos(2.0_dp*pi*real(((i-1)+(my_y_start-1))/2, kind=dp)/real(ny, kind=dp)) - 1.0_dp)
    end do
    allocate(pc(nz, nyl, nxl))
    do it = 0, niter
      pc = src
      call mpi_barrier(MPI_COMM_WORLD, ierr)
      t0 = mpi_wtime()
      call perform_forward_3dfft(st, pc, pt)
      call tridiagonal_solver(st, pt, fourier_space_sizes)
      call perform_backwards_3dfft(st, pt, pc)
      call mpi_barrier(MPI_COMM_WORLD, ierr)
      t1 = mpi_wtime()
      if (it > 0) tc(it) = t1 - t0
    end do
  end if

  ! ---- GPU solver
#ifdef _OPENACC
  if (do_gpu) then
    call select_device()
    call fftsolver_gpu_set_mpi_path(mpi_path)
    call fftsolver_gpu_set_layout(layout)
    allocate(pg(nz, nyl+2*h, nxl+2*h))
    pg = 0.0_dp
    !$acc enter data copyin(pg, src)
    call fftsolver_gpu_init(nx, ny, nz, dx, dy, st%global_grid%configuration%vertical%cza, &
         st%global_grid%configuration%vertical%czb, st%global_grid%configuration%vertical%czg, &
         st%global_grid%configuration%vertical%czh, ys, nyl, xs, nxl, MPI_COMM_WORLD, h, h)
    do it = 0, niter
      call load_source(pg, src)
      !$acc wait
      call mpi_barrier(MPI_COMM_WORLD, ierr)
      t0 = mpi_wtime()
      call fftsolver_gpu_solve(pg, h, h)
      !$acc wait
      call mpi_barrier(MPI_COMM_WORLD, ierr)
      t1 = mpi_wtime()
      if (it > 0) tg(it) = t1 - t0
    end do
    ! phase breakdown (separate pass: the timers synchronise between phases)
    call fftsolver_gpu_set_timing(.true.)
    do it = 1, niter
      call load_source(pg, src)
      call fftsolver_gpu_solve(pg, h, h)
    end do
    call fftsolver_gpu_get_timers(tph)
    call fftsolver_gpu_set_timing(.false.)
    call mpi_allreduce(MPI_IN_PLACE, tph, 7, MPI_DOUBLE_PRECISION, MPI_MAX, MPI_COMM_WORLD, ierr)
    if (rank == 0) write(*, '(a,7f9.3)') "  gpu phases ms (to-slab fwdFFT to-modes solve to-slab invFFT to-block):", &
         1e3*tph/niter
    !$acc update self(pg)
    call fftsolver_gpu_finalise()
    !$acc exit data delete(pg, src)
  end if
#endif

  ! ---- compare and check divergence
  allocate(pw(nz, nyl, nxl))
  e_max = 0; p_max = 0; e_l2 = 0; p_l2 = 0; dmaxc = -1; dmaxg = -1
  if (do_cpu) then
    dmaxc = divergence_after_correction(pc)
  end if
  if (do_gpu) then
    pw = pg(:, h+1:h+nyl, h+1:h+nxl)
    dmaxg = divergence_after_correction(pw)
    if (do_cpu) then
      e_max = maxval(abs(pw - pc)); p_max = maxval(abs(pc))
      e_l2 = sum((pw - pc)**2); p_l2 = sum(pc**2)
    end if
  end if
  g = (/ e_max, p_max, dmaxc, dmaxg /)
  call mpi_allreduce(MPI_IN_PLACE, g, 4, MPI_DOUBLE_PRECISION, MPI_MAX, MPI_COMM_WORLD, ierr)
  call mpi_allreduce(MPI_IN_PLACE, e_l2, 1, MPI_DOUBLE_PRECISION, MPI_SUM, MPI_COMM_WORLD, ierr)
  call mpi_allreduce(MPI_IN_PLACE, p_l2, 1, MPI_DOUBLE_PRECISION, MPI_SUM, MPI_COMM_WORLD, ierr)
  call mpi_allreduce(MPI_IN_PLACE, dmax0, 1, MPI_DOUBLE_PRECISION, MPI_MAX, MPI_COMM_WORLD, ierr)
  call mpi_allreduce(MPI_IN_PLACE, tc, niter, MPI_DOUBLE_PRECISION, MPI_MAX, MPI_COMM_WORLD, ierr)
  call mpi_allreduce(MPI_IN_PLACE, tg, niter, MPI_DOUBLE_PRECISION, MPI_MAX, MPI_COMM_WORLD, ierr)
  if (rank == 0) then
    write(*, '(a,i0,"x",i0,"x",i0,a,i0,a,i0,"x",i0,a,a)') "RESULT grid=", nx, ny, nz, " nprocs=", nprocs, &
         " dims(y,x)=", dims(1), dims(2), " mode=", trim(mode)
    write(*, '(a,i0,a,i0)') "  mpi_path=", mpi_path, " layout=", layout
    if (do_cpu) write(*, '(a,es12.5,a,es12.5,a,es12.5)') "  cpu_ms median=", 1e3*median(tc), " min=", &
         1e3*minval(tc), " max=", 1e3*maxval(tc)
    if (do_gpu) write(*, '(a,es12.5,a,es12.5,a,es12.5)') "  gpu_ms median=", 1e3*median(tg), " min=", &
         1e3*minval(tg), " max=", 1e3*maxval(tg)
    if (do_cpu .and. do_gpu) write(*, '(a,es12.5,a,es12.5)') "  p rel err max=", g(1)/g(2), "  l2=", sqrt(e_l2/p_l2)
    write(*, '(a,es12.5,a,es12.5,a,es12.5)') "  max|div| before=", dmax0, "  after cpu (rel)=", g(3)/dmax0, &
         "  after gpu (rel)=", g(4)/dmax0
    if (nprocs > 1) write(*, '(a)') "  (multi-rank divergence check skips each block's outer 1-cell ring)"
  end if

  if (do_cpu) call finalise_pencil_fft(MPI_COMM_WORLD)
  call mpi_finalize(ierr)

contains

  subroutine bounds(dim, n, np, c)
    integer, intent(in) :: dim, n, np, c
    integer :: dd, de
    dd = n/np; de = n - dd*np
    st%local_grid%start(dim) = dd*c + merge(de, c, de .lt. c) + 1
    st%local_grid%end(dim) = (st%local_grid%start(dim)-1) + dd + merge(1, 0, c .lt. de)
    st%local_grid%size(dim) = st%local_grid%end(dim) - st%local_grid%start(dim) + 1
    st%parallel%my_coords(dim) = c
  end subroutine bounds

  !> pseudo-random value in [-1, 1] for field f at global (k, j, i), periodic in i and j
  real(dp) function hv(f, k, jj, ii)
    integer, intent(in) :: f, k, jj, ii
    integer :: i2, j2
    real(dp) :: x
    i2 = modulo(ii-1, nx) + 1; j2 = modulo(jj-1, ny) + 1
    x = sin(real(i2, dp)*12.9898_dp + real(j2, dp)*78.233_dp + real(k, dp)*37.719_dp + real(f, dp)*4.581_dp)
    x = x*43758.5453_dp
    hv = 2.0_dp*(x - floor(x)) - 1.0_dp
  end function hv

  real(dp) function swv(k, jj, ii)
    integer, intent(in) :: k, jj, ii
    if (k == 1 .or. k == nz) then
      swv = 0.0_dp
    else
      swv = hv(3, k, jj, ii)
    end if
  end function swv

  !> D(s) at global column (ig, jg); level 1 gets a random value
  subroutine divergence_column(ig, jg, col, dummy)
    integer, intent(in) :: ig, jg
    real(dp), intent(out) :: col(nz)
    logical, intent(in) :: dummy
    integer :: kk
    col(1) = hv(4, 1, jg, ig)
    do kk = 2, nz
      col(kk) = (1.0_dp/dx)*(hv(1, kk, jg, ig) - hv(1, kk, jg, ig-1)) + (1.0_dp/dy)*(hv(2, kk, jg, ig) - &
           hv(2, kk, jg-1, ig)) + rdz(kk)*(rho(kk)/rhon(kk)*swv(kk, jg, ig) - rho(kk-1)/rhon(kk)*swv(kk-1, jg, ig))
    end do
  end subroutine divergence_column

  real(dp) function local_max_abs_div(dummy)
    logical, intent(in) :: dummy
    local_max_abs_div = maxval(abs(src(2:nz, :, :)))
  end function local_max_abs_div

  !> Apply s' = s - grad p (pstep's stencil) and return max |D(s')| over levels 2..nz. With one rank p is wrapped
  !! periodically; with several ranks only cells whose stencil is local are checked.
  real(dp) function divergence_after_correction(p)
    real(dp), intent(in) :: p(nz, nyl, nxl)
    real(dp), allocatable :: pe(:,:,:)
    integer :: ii, jj, kk, ilo, ihi, jlo, jhi
    real(dp) :: dmx, su_c, su_w, sv_c, sv_s, sw_c, sw_b, d
    allocate(pe(nz, 0:nyl+1, 0:nxl+1))
    pe = 0.0_dp
    pe(:, 1:nyl, 1:nxl) = p
    if (nprocs == 1) then
      pe(:, 0, 1:nxl) = p(:, nyl, :); pe(:, nyl+1, 1:nxl) = p(:, 1, :)
      pe(:, :, 0) = pe(:, :, nxl); pe(:, :, nxl+1) = pe(:, :, 1)
      ilo = 1; ihi = nxl; jlo = 1; jhi = nyl
    else
      ilo = 2; ihi = nxl-1; jlo = 2; jhi = nyl-1
    end if
    dmx = 0.0_dp
    do ii = ilo, ihi
      do jj = jlo, jhi
        do kk = 2, nz
          su_c = hv(1, kk, jj+ys-1, ii+xs-1) - (pe(kk, jj, ii+1) - pe(kk, jj, ii))/dx
          su_w = hv(1, kk, jj+ys-1, ii+xs-2) - (pe(kk, jj, ii) - pe(kk, jj, ii-1))/dx
          sv_c = hv(2, kk, jj+ys-1, ii+xs-1) - (pe(kk, jj+1, ii) - pe(kk, jj, ii))/dy
          sv_s = hv(2, kk, jj+ys-2, ii+xs-1) - (pe(kk, jj, ii) - pe(kk, jj-1, ii))/dy
          if (kk < nz) then
            sw_c = swv(kk, jj+ys-1, ii+xs-1) - rdzn(kk+1)*(pe(kk+1, jj, ii) - pe(kk, jj, ii))
          else
            sw_c = 0.0_dp
          end if
          if (kk-1 > 1) then
            sw_b = swv(kk-1, jj+ys-1, ii+xs-1) - rdzn(kk)*(pe(kk, jj, ii) - pe(kk-1, jj, ii))
          else
            sw_b = 0.0_dp
          end if
          d = (su_c - su_w)/dx + (sv_c - sv_s)/dy + rdz(kk)*(rho(kk)/rhon(kk)*sw_c - rho(kk-1)/rhon(kk)*sw_b)
          dmx = max(dmx, abs(d))
        end do
      end do
    end do
    divergence_after_correction = dmx
  end function divergence_after_correction

  real(dp) function median(a)
    real(dp), intent(in) :: a(:)
    real(dp) :: b(size(a)), t
    integer :: m, n2
    b = a
    do m = 2, size(b)
      t = b(m); n2 = m - 1
      do while (n2 >= 1)
        if (b(n2) <= t) exit
        b(n2+1) = b(n2); n2 = n2 - 1
      end do
      b(n2+1) = t
    end do
    if (mod(size(b), 2) == 1) then
      median = b(size(b)/2 + 1)
    else
      median = 0.5_dp*(b(size(b)/2) + b(size(b)/2 + 1))
    end if
  end function median

#ifdef _OPENACC
  subroutine select_device()
    integer :: lcomm, lrank, ndev
    call mpi_comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, lcomm, ierr)
    call mpi_comm_rank(lcomm, lrank, ierr)
    ndev = acc_get_num_devices(acc_device_nvidia)
    call acc_set_device_num(mod(lrank, max(ndev, 1)), acc_device_nvidia)
    call acc_init(acc_device_nvidia)
  end subroutine select_device

  subroutine load_source(p, s)
    real(dp), intent(inout) :: p(:,:,:)
    real(dp), intent(in) :: s(:,:,:)
    integer :: a, b, c, n1, n2, n3
    n1 = size(s, 1); n2 = size(s, 2); n3 = size(s, 3)
    !$acc parallel loop collapse(3) present(p, s)
    do c = 1, n3
      do b = 1, n2
        do a = 1, n1
          p(a, b+h, c+h) = s(a, b, c)
        end do
      end do
    end do
  end subroutine load_source
#endif
end program fft_gpu_test
