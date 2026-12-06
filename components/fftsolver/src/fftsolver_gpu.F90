#ifdef MONC_GPU_FFT
!> GPU pressure solver for MONC (OpenACC + cuFFT), a drop-in for the FFT/tridiagonal/inverse-FFT core of fftsolver.
!!
!! Solves, for the interior of p (halos untouched), the same problem as fftsolver's
!! perform_forward_3dfft + tridiagonal_solver + perform_backwards_3dfft:
!!   - horizontal 2D real-to-complex FFT of each level (cuFFT D2Z, batched over k),
!!   - per horizontal wavenumber a tridiagonal (Thomas) solve in z with MONC's coefficients
!!     (cza, czb, czg, czh and cos_x + cos_y), level k=1 left as transformed,
!!   - the (0,0) mode integrated upward from p(1)=p(2)=0 as in MONC,
!!   - the inverse 2D FFT (cuFFT Z2D) scaled by 1/(nx*ny).
!! MONC packs its spectral data as real pairs from two successive 1D real FFTs (y then x); here the spectral
!! data are cuFFT's complex (nx/2+1, ny) half-spectrum. The operator is diagonal per wavenumber with the same real
!! coefficient (cos_x(|kx|) + cos_y(|ky|)), so the two give the same p up to rounding.
!!
!! Kernels take plain arrays, never current_state. All arrays passed in must be present on the device
!! (or the build must use -gpu=mem:managed).
!!
!! Single GPU: one rank holds the whole horizontal domain.
!! Multi-GPU (slab): see fftsolver_gpu_init's comm argument; data are redistributed from MONC's 2D (y, x) block
!! decomposition to z-slabs for the 2D FFTs, then to mode slabs for the z solve, and back (4 alltoallv per solve).
!! Compiled only with -DMONC_GPU_FFT (empty otherwise, so plain CPU builds need no cuFFT).
module fftsolver_gpu_mod
  use, intrinsic :: iso_c_binding
  use cufft
  use openacc
  use mpi
  use fftsolver_gpu_transpose_mod, only : transpose_to_xfast, transpose_to_zfast, transpose_to_xfast_s, &
       transpose_to_zfast_s
  use cudafor, only : cudaStreamSynchronize
  use gpu_scratch_mod, only : gpu_scratch_get
  implicit none
  private

  integer, parameter :: dp = kind(1.0d0)
  !> Kind of MONC's p field. -DMONC_MIXED: single precision p, converted to/from the double work arrays (the solve
  !! itself stays double; the direct layout, which transforms p in place, is not available).
#ifdef MONC_MIXED
  integer, parameter :: fp = kind(1.0)
#else
  integer, parameter :: fp = dp
#endif

  ! Global sizes and local block (MONC decomposition: z full, y and x split)
  integer :: nx, ny, nz, nkx, nmodes
  integer :: nyl, nxl, y0, x0          ! local block sizes and global start (1-based) of my block
  real(dp) :: scale_inv

  ! cuFFT plans (z-slab: batch = number of levels I own)
  integer :: plan_fwd = -1, plan_inv = -1

  ! Work arrays (device). Their contents are not needed between solves: they live in the scratch area shared with
  ! the GPU TVD advection's face fluxes (gpu_scratch_mod) and are taken from it at every solve (bind_work).
  real(dp), pointer, contiguous :: rwork(:,:,:) => null()     ! (nx, ny, nzs) real levels I own, x fastest
  complex(dp), pointer, contiguous :: cwork(:,:,:) => null()  ! (nkx, ny, nzs) half spectrum of my levels
  complex(dp), pointer, contiguous :: mwork(:,:) => null()    ! (nml, nz) my modes, all levels (multi-GPU only)
  integer :: rdims(3), cdims(3), mdims(2)                    ! their shapes (mdims 0: no mwork)
  real(dp), allocatable :: b1w(:,:)         ! (nml, nz) Thomas 1/pivot, precomputed at init
  real(dp), allocatable :: czav(:), czbv(:), czgv(:)

  ! Parallel layout
  logical :: multi = .false.
  integer :: comm = MPI_COMM_NULL, nranks = 1, myrank = 0
  integer :: nzs, z0                     ! my z-slab: levels z0 .. z0+nzs-1
  integer :: nml, m0                     ! my mode slab: modes m0 .. m0+nml-1 (m = ikx + (iky-1)*nkx)
  integer, allocatable :: blk_y0(:), blk_ny(:), blk_x0(:), blk_nx(:)   ! every rank's (y, x) block
  integer, allocatable :: slab_z0(:), slab_nz(:), mode_m0(:), mode_nm(:)
  ! alltoallv counts/displacements (in reals; complex counted as 2 reals)
  integer, allocatable :: sc_a(:), sd_a(:), rc_a(:), rd_a(:)   ! block -> z-slab (real)
  integer, allocatable :: sc_b(:), sd_b(:), rc_b(:), rd_b(:)   ! z-slab spectrum -> mode slab (complex as 2 reals)
  ! alltoallv buffers in plain device memory (cudaMalloc), not managed memory: MONC is built with mem:managed, and
  ! MPI (UCX) on managed buffers moves them by page migration and host copies (128^2 on 2 GPUs: ~100 ms per
  ! alltoallv, the pack kernels ~5 ms each from page faults). In OpenACC regions device arrays count as present.
  real(dp), device, allocatable :: sbuf(:), rbuf(:)
  real(dp), pinned, allocatable :: hsbuf(:), hrbuf(:)   ! host copies for the host-staged path
  integer :: mpi_path = 0   ! 0 = CUDA-aware device buffers, 1 = host-staged buffers
  ! Single GPU only: direct = cuFFT reads/writes p's interior in place with strides (no transpose kernels);
  ! the half spectrum is then over y: modes (nky, nx), m = iky + (ikx-1)*nky.
  logical :: direct = .false.
  ! Optional phase timers (device synchronised between phases; for diagnosis only):
  ! 1 to slabs (incl. exchange), 2 forward FFT, 3 to modes, 4 z solve, 5 to slabs, 6 inverse FFT, 7 to blocks
  logical :: timing = .false.
  real(dp) :: tph(7) = 0.0_dp, tlast = 0.0_dp
  integer :: nky

  public :: fftsolver_gpu_init, fftsolver_gpu_solve, fftsolver_gpu_finalise, fftsolver_gpu_set_mpi_path, &
       fftsolver_gpu_set_layout, fftsolver_gpu_set_timing, fftsolver_gpu_get_timers

contains

  !> Selects how the multi-GPU alltoallv moves data: 0 = device buffers (CUDA-aware MPI), 1 = host-staged.
  subroutine fftsolver_gpu_set_mpi_path(path)
    integer, intent(in) :: path
    mpi_path = path
  end subroutine fftsolver_gpu_set_mpi_path

  !> Phase timers on/off (resets them). Each phase is followed by an acc wait when on.
  subroutine fftsolver_gpu_set_timing(on)
    logical, intent(in) :: on
    timing = on; tph = 0.0_dp
  end subroutine fftsolver_gpu_set_timing

  subroutine fftsolver_gpu_get_timers(t)
    real(dp), intent(out) :: t(7)
    t = tph
  end subroutine fftsolver_gpu_get_timers

  subroutine tick(i)
    integer, intent(in) :: i
    real(dp) :: t
    if (.not. timing) return
    !$acc wait
    t = mpi_wtime()
    if (i > 0) tph(i) = tph(i) + (t - tlast)
    tlast = t
  end subroutine tick

  !> Single GPU layout: 0 = transpose to (x, y, z) then contiguous 2D FFTs (default); 1 = strided FFTs straight
  !! on p (halo sizes must then be fixed: the ones passed to init). Call before fftsolver_gpu_init.
  subroutine fftsolver_gpu_set_layout(layout)
    integer, intent(in) :: layout
    direct = layout == 1
  end subroutine fftsolver_gpu_set_layout

  !> Initialise. Sizes are global; the y/x block arguments describe this rank's interior block (as MONC's
  !! local_grid%start/size). cza..czh are MONC's vertical coefficients (global_grid%configuration%vertical).
  !! comm: MPI communicator of all ranks taking part (MPI_COMM_SELF or a 1-rank comm for single GPU); every rank
  !! passes its own block, which is gathered here.
  subroutine fftsolver_gpu_init(nx_in, ny_in, nz_in, dx, dy, cza, czb, czg, czh, y_start, ny_local, x_start, &
       nx_local, comm_in, hy, hx)
    integer, intent(in) :: nx_in, ny_in, nz_in, y_start, ny_local, x_start, nx_local, comm_in
    real(dp), intent(in) :: dx, dy, cza(:), czb(:), czg(:), czh(:)
    integer, intent(in), optional :: hy, hx      ! halo sizes of p (needed for the direct layout)

    integer :: ierr, istat, m, ikx, iky, k, kk, r, mrem, zrem
    integer :: n2(2), inemb(2), onemb(2)
    real(dp) :: pi, cij, b1
    real(dp), allocatable :: ckx(:), cky(:)
    integer :: info(4)
    integer, allocatable :: allinfo(:,:)

    nx = nx_in; ny = ny_in; nz = nz_in
    nkx = nx/2 + 1
    nky = ny/2 + 1
    nmodes = nkx*ny
    scale_inv = 1.0_dp/(real(nx, dp)*real(ny, dp))
    y0 = y_start; nyl = ny_local; x0 = x_start; nxl = nx_local

    comm = comm_in
    call mpi_comm_size(comm, nranks, ierr)
    call mpi_comm_rank(comm, myrank, ierr)
    multi = nranks > 1
    if (multi) direct = .false.
#ifdef MONC_MIXED
    direct = .false.
#endif
    if (direct) then
      if (.not. (present(hy) .and. present(hx))) stop "fftsolver_gpu: direct layout needs hy, hx at init"
      nmodes = nky*nx
    end if

    allocate(blk_y0(0:nranks-1), blk_ny(0:nranks-1), blk_x0(0:nranks-1), blk_nx(0:nranks-1))
    allocate(slab_z0(0:nranks-1), slab_nz(0:nranks-1), mode_m0(0:nranks-1), mode_nm(0:nranks-1))
    info = (/ y0, nyl, x0, nxl /)
    allocate(allinfo(4, 0:nranks-1))
    call mpi_allgather(info, 4, MPI_INTEGER, allinfo, 4, MPI_INTEGER, comm, ierr)
    blk_y0 = allinfo(1,:); blk_ny = allinfo(2,:); blk_x0 = allinfo(3,:); blk_nx = allinfo(4,:)
    deallocate(allinfo)

    ! Even splits of levels and of modes over ranks (first ranks take the remainder)
    zrem = mod(nz, nranks); mrem = mod(nmodes, nranks)
    kk = 1; m = 1
    do r = 0, nranks-1
      slab_z0(r) = kk; slab_nz(r) = nz/nranks + merge(1, 0, r < zrem); kk = kk + slab_nz(r)
      mode_m0(r) = m;  mode_nm(r) = nmodes/nranks + merge(1, 0, r < mrem); m = m + mode_nm(r)
    end do
    z0 = slab_z0(myrank); nzs = slab_nz(myrank)
    m0 = mode_m0(myrank); nml = mode_nm(myrank)
    if (nzs < 1) stop "fftsolver_gpu: more ranks than levels"

    ! Horizontal eigenvalues, computed exactly as fftsolver's cos_x/cos_y (wavenumber |k| = min(k, n-k))
    pi = 4.0_dp*atan(1.0_dp)
    allocate(ckx(nx), cky(ny))
    do ikx = 1, nx
      k = ikx - 1
      if (k > nx/2) k = nx - k
      ckx(ikx) = (2.0_dp/(dx*dx))*(cos(2.0_dp*pi*real(k, dp)/real(nx, dp)) - 1.0_dp)
    end do
    do iky = 1, ny
      k = iky - 1
      if (k > ny/2) k = ny - k
      cky(iky) = (2.0_dp/(dy*dy))*(cos(2.0_dp*pi*real(k, dp)/real(ny, dp)) - 1.0_dp)
    end do

    ! Thomas 1/pivot for my modes, computed once (as tridiagonal_solver's b1)
    allocate(czav(nz), czbv(nz), czgv(nz), b1w(nml, nz))
    czav = cza(1:nz); czbv = czb(1:nz); czgv = czg(1:nz)
    b1w = 0.0_dp
    do m = 1, nml
      if (direct) then
        iky = mod(m0 + m - 2, nky) + 1
        ikx = (m0 + m - 2)/nky + 1
      else
        ikx = mod(m0 + m - 2, nkx) + 1
        iky = (m0 + m - 2)/nkx + 1
      end if
      if (m0 + m - 1 == 1) cycle             ! (0,0) mode: integrated, not solved
      cij = ckx(ikx) + cky(iky)
      b1 = 1.0_dp/(cij - cza(2))
      b1w(m, 2) = b1
      do k = 3, nz
        b1 = 1.0_dp/((cij + czg(k)) - czh(k)*b1)
        b1w(m, k) = b1
      end do
    end do
    deallocate(ckx, cky)

    if (direct) then
      rdims = (/ 1, 1, 1 /); cdims = (/ nky, nx, nz /)
    else
      rdims = (/ nx, ny, nzs /); cdims = (/ nkx, ny, nzs /)
    end if
    mdims = 0
    !$acc enter data copyin(b1w, czav, czbv, czgv)
    if (multi) then
      mdims = (/ nml, nz /)
      call setup_alltoall()
    end if

    if (direct) then
      ! logical dims (x slowest, y fastest); p element (k, j, i) at k + nz*(j-1) + nz*(ny+2hy)*(i-1): batch stride 1,
      ! element stride nz, row pitch ny+2hy (skips the y halos)
      n2 = (/ nx, ny /)
      inemb = (/ nx, ny + 2*hy /); onemb = (/ nx, nky /)
      istat = cufftPlanMany(plan_fwd, 2, n2, inemb, nz, 1, onemb, 1, nky*nx, CUFFT_D2Z, nz)
      if (istat /= CUFFT_SUCCESS) stop "fftsolver_gpu: cufftPlanMany D2Z (direct) failed"
      istat = cufftPlanMany(plan_inv, 2, n2, onemb, 1, nky*nx, inemb, nz, 1, CUFFT_Z2D, nz)
      if (istat /= CUFFT_SUCCESS) stop "fftsolver_gpu: cufftPlanMany Z2D (direct) failed"
      istat = cufftSetStream(plan_fwd, acc_get_cuda_stream(acc_async_sync))
      istat = cufftSetStream(plan_inv, acc_get_cuda_stream(acc_async_sync))
      return
    end if
    ! cuFFT plans: 2D over (y, x) in C order, batched over my levels, contiguous
    n2 = (/ ny, nx /)
    inemb = (/ ny, nx /); onemb = (/ ny, nkx /)
    istat = cufftPlanMany(plan_fwd, 2, n2, inemb, 1, nx*ny, onemb, 1, nkx*ny, CUFFT_D2Z, nzs)
    if (istat /= CUFFT_SUCCESS) stop "fftsolver_gpu: cufftPlanMany D2Z failed"
    istat = cufftPlanMany(plan_inv, 2, n2, onemb, 1, nkx*ny, inemb, 1, nx*ny, CUFFT_Z2D, nzs)
    if (istat /= CUFFT_SUCCESS) stop "fftsolver_gpu: cufftPlanMany Z2D failed"
    istat = cufftSetStream(plan_fwd, acc_get_cuda_stream(acc_async_sync))
    istat = cufftSetStream(plan_inv, acc_get_cuda_stream(acc_async_sync))
  end subroutine fftsolver_gpu_init

  !> Solves in place on the interior of p(nz, nyl+2*hy, nxl+2*hx) (MONC's p%data layout with halos hy, hx).
  !! p must be present on the device. On return the interior holds the pressure; halos are not touched.
  subroutine fftsolver_gpu_solve(p, hy, hx)
    real(fp), intent(inout) :: p(:,:,:)
    integer, intent(in) :: hy, hx
    integer :: istat

    call bind_work()
    call tick(0)
#ifdef MONC_MIXED
    if (.false.) then
#else
    if (direct) then
      !$acc host_data use_device(p, cwork)
      istat = cufftExecD2Z(plan_fwd, p(1, hy+1, hx+1), cwork)
      !$acc end host_data
      call tick(2)
      call solve_modes(cwork, nml, nz, m0)
      call tick(4)
      !$acc host_data use_device(p, cwork)
      istat = cufftExecZ2D(plan_inv, cwork, p(1, hy+1, hx+1))
      !$acc end host_data
      call tick(6)
#endif
    else if (.not. multi) then
      call block_to_slab_local(p, hy, hx)
      call tick(1)
      !$acc host_data use_device(rwork, cwork)
      istat = cufftExecD2Z(plan_fwd, rwork, cwork)
      !$acc end host_data
      call tick(2)
      call solve_modes(cwork, nml, nz, m0)
      call tick(4)
      !$acc host_data use_device(rwork, cwork)
      istat = cufftExecZ2D(plan_inv, cwork, rwork)
      !$acc end host_data
      call tick(6)
      call slab_to_block_local(p, hy, hx)
      call tick(7)
    else
      call block_to_slab_mpi(p, hy, hx)
      call tick(1)
      !$acc host_data use_device(rwork, cwork)
      istat = cufftExecD2Z(plan_fwd, rwork, cwork)
      !$acc end host_data
      call tick(2)
      call slab_to_modes_mpi()
      call tick(3)
      call solve_modes(mwork, nml, nz, m0)
      call tick(4)
      call modes_to_slab_mpi()
      call tick(5)
      !$acc host_data use_device(rwork, cwork)
      istat = cufftExecZ2D(plan_inv, cwork, rwork)
      !$acc end host_data
      call tick(6)
      call slab_to_block_mpi(p, hy, hx)
      call tick(7)
    end if
  end subroutine fftsolver_gpu_solve

  subroutine fftsolver_gpu_finalise()
    integer :: istat
    if (plan_fwd /= -1) istat = cufftDestroy(plan_fwd)
    if (plan_inv /= -1) istat = cufftDestroy(plan_inv)
    plan_fwd = -1; plan_inv = -1
    !$acc exit data delete(b1w, czav, czbv, czgv)
    deallocate(b1w, czav, czbv, czgv)
    nullify(rwork, cwork, mwork)
    if (multi) then
      deallocate(sbuf, rbuf, sc_a, sd_a, rc_a, rd_a, sc_b, sd_b, rc_b, rd_b)
      if (allocated(hsbuf)) deallocate(hsbuf, hrbuf)
    end if
    deallocate(blk_y0, blk_ny, blk_x0, blk_nx, slab_z0, slab_nz, mode_m0, mode_nm)
  end subroutine fftsolver_gpu_finalise

  !> Thomas solve per mode, as fftsolver's tridiagonal_solver (same operation order); c(nm, nz) holds modes
  !! mg = mstart .. mstart+nm-1, all levels. Mode 1 is the (0,0) mode.
  subroutine solve_modes(c, nm, nzz, mstart)
    integer, intent(in) :: nm, nzz, mstart
    complex(dp), intent(inout) :: c(nm, nzz)
    integer :: m, k
    real(dp) :: sre, sim, pre, pim, b1p, pm1r, pm1i, pm2r, pm2i, sor, soi, snr, sni, sc
    sc = scale_inv   ! inverse-FFT normalisation 1/(nx*ny), applied to the solution here

    !$acc parallel loop gang vector present(c, b1w, czav, czbv, czgv) &
    !$acc   private(k, sre, sim, pre, pim, b1p, pm1r, pm1i, pm2r, pm2i, sor, soi, snr, sni)
    do m = 1, nm
      if (mstart + m - 1 == 1) then
        ! (0,0) mode: p(1)=p(2)=0, integrate upward with the original source s(k-1)
        sor = real(c(m, 2), dp); soi = aimag(c(m, 2))
        pm2r = 0.0_dp; pm2i = 0.0_dp; pm1r = 0.0_dp; pm1i = 0.0_dp
        c(m, 1) = cmplx(0.0_dp, 0.0_dp, dp); c(m, 2) = cmplx(0.0_dp, 0.0_dp, dp)
        do k = 3, nzz
          snr = real(c(m, k), dp); sni = aimag(c(m, k))
          pre = (sor - czgv(k-1)*pm1r - czbv(k-1)*pm2r)/czav(k-1)
          pim = (soi - czgv(k-1)*pm1i - czbv(k-1)*pm2i)/czav(k-1)
          c(m, k) = cmplx(pre*sc, pim*sc, dp)
          pm2r = pm1r; pm2i = pm1i; pm1r = pre; pm1i = pim
          sor = snr; soi = sni
        end do
      else
        ! forward sweep: s1(k) = P(k) - czb(k)*s1(k-1)*b1(k-1), stored in place
        sre = real(c(m, 2), dp); sim = aimag(c(m, 2))
        do k = 3, nzz
          b1p = b1w(m, k-1)
          sre = real(c(m, k), dp) - czbv(k)*sre*b1p
          sim = aimag(c(m, k)) - czbv(k)*sim*b1p
          c(m, k) = cmplx(sre, sim, dp)
        end do
        ! back substitution: P(nz) = s1(nz)*b1(nz); P(k) = (s1(k) - cza(k)*P(k+1))*b1(k)
        pre = sre*b1w(m, nzz); pim = sim*b1w(m, nzz)
        c(m, nzz) = cmplx(pre*sc, pim*sc, dp)
        do k = nzz-1, 2, -1
          pre = (real(c(m, k), dp) - czav(k)*pre)*b1w(m, k)
          pim = (aimag(c(m, k)) - czav(k)*pim)*b1w(m, k)
          c(m, k) = cmplx(pre*sc, pim*sc, dp)
        end do
        c(m, 1) = c(m, 1)*sc          ! level 1 passes through (as in MONC)
      end if
    end do
  end subroutine solve_modes

  !> Single GPU: interior of p (z fastest) -> rwork (x fastest), tiled transpose
  subroutine block_to_slab_local(p, hy, hx)
    real(fp), intent(in) :: p(:,:,:)
    integer, intent(in) :: hy, hx
    integer :: ldk, ldj
    ldk = size(p, 1); ldj = size(p, 2)
    !$acc host_data use_device(p, rwork)
#ifdef MONC_MIXED
    call transpose_to_xfast_s(p, rwork, ldk, ldj, nx, ny, nz, ny, nx, hy, hx, 0, 0, acc_get_cuda_stream(acc_async_sync))
#else
    call transpose_to_xfast(p, rwork, ldk, ldj, nx, ny, nz, ny, nx, hy, hx, 0, 0, acc_get_cuda_stream(acc_async_sync))
#endif
    !$acc end host_data
  end subroutine block_to_slab_local

  !> Single GPU: rwork -> interior of p, tiled transpose
  subroutine slab_to_block_local(p, hy, hx)
    real(fp), intent(inout) :: p(:,:,:)
    integer, intent(in) :: hy, hx
    integer :: ldk, ldj
    ldk = size(p, 1); ldj = size(p, 2)
    !$acc host_data use_device(p, rwork)
#ifdef MONC_MIXED
    call transpose_to_zfast_s(rwork, p, nx, ny, ldk, ldj, nz, ny, nx, 0, 0, hy, hx, acc_get_cuda_stream(acc_async_sync))
#else
    call transpose_to_zfast(rwork, p, nx, ny, ldk, ldj, nz, ny, nx, 0, 0, hy, hx, acc_get_cuda_stream(acc_async_sync))
#endif
    !$acc end host_data
  end subroutine slab_to_block_local

  ! ---------------------------------------------------------------------------------------------------------------
  ! Multi-GPU redistribution
  ! A: my (y, x) block, all z  <->  z-slab, all (x, y)            [real]
  ! B: z-slab half spectrum (nkx, ny, nzs) <-> mode slab (nml, nz) [complex]
  ! ---------------------------------------------------------------------------------------------------------------

  subroutine setup_alltoall()
    integer :: r, n
    allocate(sc_a(0:nranks-1), sd_a(0:nranks-1), rc_a(0:nranks-1), rd_a(0:nranks-1))
    allocate(sc_b(0:nranks-1), sd_b(0:nranks-1), rc_b(0:nranks-1), rd_b(0:nranks-1))
    do r = 0, nranks-1
      sc_a(r) = slab_nz(r)*nyl*nxl                 ! my block, rank r's levels
      rc_a(r) = nzs*blk_ny(r)*blk_nx(r)            ! rank r's block, my levels
      sc_b(r) = 2*mode_nm(r)*nzs                   ! rank r's modes, my levels
      rc_b(r) = 2*nml*slab_nz(r)                   ! my modes, rank r's levels
    end do
    sd_a(0) = 0; rd_a(0) = 0; sd_b(0) = 0; rd_b(0) = 0
    do r = 1, nranks-1
      sd_a(r) = sd_a(r-1) + sc_a(r-1); rd_a(r) = rd_a(r-1) + rc_a(r-1)
      sd_b(r) = sd_b(r-1) + sc_b(r-1); rd_b(r) = rd_b(r-1) + rc_b(r-1)
    end do
    n = max(sum(sc_a), sum(rc_a), sum(sc_b), sum(rc_b))
    allocate(sbuf(n), rbuf(n))   ! the host copies hsbuf, hrbuf: at the first host-staged exchange
  end subroutine setup_alltoall

  !> rwork, cwork and mwork (multi-GPU) from the shared scratch area, one after the other
  subroutine bind_work()
    integer(c_int64_t) :: nr, nc, nm
    integer(c_intptr_t) :: a
    type(c_ptr) :: p
    nr = int(rdims(1), c_int64_t)*rdims(2)*rdims(3)
    nc = int(cdims(1), c_int64_t)*cdims(2)*cdims(3)
    nm = int(mdims(1), c_int64_t)*mdims(2)
    p = gpu_scratch_get(nr + 2*nc + 2*nm)
    a = transfer(p, a)
    call c_f_pointer(p, rwork, rdims)
    call c_f_pointer(transfer(a + 8*nr, p), cwork, cdims)
    if (nm > 0) call c_f_pointer(transfer(a + 8*nr + 16*nc, p), mwork, mdims)
  end subroutine bind_work

  !> alltoallv on the device buffers sbuf -> rbuf (separate buffers, not in place)
  subroutine exchange(sc, sd, rc, rd)
    integer, intent(in) :: sc(0:), sd(0:), rc(0:), rd(0:)
    integer :: ierr, ns, nr, istat
    ! The CUDA Fortran transposes are launched asynchronously on the OpenACC sync stream: finish them before MPI (or
    ! the host) reads sbuf, and before rbuf is reused.
    istat = cudaStreamSynchronize(acc_get_cuda_stream(acc_async_sync))
    if (mpi_path == 0) then
      call mpi_alltoallv(sbuf, sc, sd, MPI_DOUBLE_PRECISION, rbuf, rc, rd, MPI_DOUBLE_PRECISION, comm, ierr)
    else
      ns = sum(sc); nr = sum(rc)
      if (.not. allocated(hsbuf)) allocate(hsbuf(size(sbuf)), hrbuf(size(rbuf)))
      hsbuf(1:ns) = sbuf(1:ns)
      call mpi_alltoallv(hsbuf, sc, sd, MPI_DOUBLE_PRECISION, hrbuf, rc, rd, MPI_DOUBLE_PRECISION, comm, ierr)
      rbuf(1:nr) = hrbuf(1:nr)
    end if
  end subroutine exchange

  !> Block (z, y, x) -> z-slabs (x, y, z): pack per destination rank as (k, j, i) runs, unpack into rwork
  subroutine block_to_slab_mpi(p, hy, hx)
    real(fp), intent(in) :: p(:,:,:)
    integer, intent(in) :: hy, hx
    integer :: r, k, j, i, off, kz0, knz, ry0, rny, rx0, rnx, lnyl, lnxl, lnzs
    lnyl = nyl; lnxl = nxl; lnzs = nzs
    do r = 0, nranks-1
      off = sd_a(r); kz0 = slab_z0(r); knz = slab_nz(r)
      !$acc parallel loop collapse(3) present(p)
      do i = 1, lnxl
        do j = 1, lnyl
          do k = 1, knz
            sbuf(off + k + knz*((j-1) + lnyl*(i-1))) = p(kz0+k-1, j+hy, i+hx)
          end do
        end do
      end do
    end do
    call exchange(sc_a, sd_a, rc_a, rd_a)
    do r = 0, nranks-1
      off = rd_a(r); ry0 = blk_y0(r); rny = blk_ny(r); rx0 = blk_x0(r); rnx = blk_nx(r)
      !$acc host_data use_device(rwork)
      call transpose_to_xfast(rbuf(off+1), rwork, lnzs, rny, nx, ny, lnzs, rny, rnx, 0, 0, ry0-1, rx0-1, &
           acc_get_cuda_stream(acc_async_sync))
      !$acc end host_data
    end do
  end subroutine block_to_slab_mpi

  !> z-slabs (rwork) -> blocks, with the inverse-FFT normalisation
  subroutine slab_to_block_mpi(p, hy, hx)
    real(fp), intent(inout) :: p(:,:,:)
    integer, intent(in) :: hy, hx
    integer :: r, k, j, i, off, kz0, knz, ry0, rny, rx0, rnx, lnyl, lnxl, lnzs
    real(dp) :: s
    s = scale_inv
    lnyl = nyl; lnxl = nxl; lnzs = nzs
    ! reverse of block_to_slab_mpi: what I received there I now send back (rc_a/rd_a as send counts)
    do r = 0, nranks-1
      off = rd_a(r); ry0 = blk_y0(r); rny = blk_ny(r); rx0 = blk_x0(r); rnx = blk_nx(r)
      !$acc host_data use_device(rwork)
      call transpose_to_zfast(rwork, sbuf(off+1), nx, ny, lnzs, rny, lnzs, rny, rnx, ry0-1, rx0-1, 0, 0, &
           acc_get_cuda_stream(acc_async_sync))
      !$acc end host_data
    end do
    call exchange(rc_a, rd_a, sc_a, sd_a)
    do r = 0, nranks-1
      off = sd_a(r); kz0 = slab_z0(r); knz = slab_nz(r)
      !$acc parallel loop collapse(3) present(p)
      do i = 1, lnxl
        do j = 1, lnyl
          do k = 1, knz
            p(kz0+k-1, j+hy, i+hx) = rbuf(off + k + knz*((j-1) + lnyl*(i-1)))
          end do
        end do
      end do
    end do
  end subroutine slab_to_block_mpi

  !> cwork (nkx, ny, nzs) = modes x my levels -> mwork (nml, nz) = my modes x all levels
  subroutine slab_to_modes_mpi()
    integer :: r, k, m, off, rm0, rnm, kz0, knz, mg, ikx, iky, lnkx, lnml, lnzs
    lnkx = nkx; lnml = nml; lnzs = nzs
    do r = 0, nranks-1
      off = sd_b(r); rm0 = mode_m0(r); rnm = mode_nm(r)
      !$acc parallel loop collapse(2) present(cwork) private(mg, ikx, iky)
      do k = 1, lnzs
        do m = 1, rnm
          mg = rm0 + m - 1
          ikx = mod(mg-1, lnkx) + 1; iky = (mg-1)/lnkx + 1
          sbuf(off + 2*(m + rnm*(k-1)) - 1) = real(cwork(ikx, iky, k), dp)
          sbuf(off + 2*(m + rnm*(k-1)))     = aimag(cwork(ikx, iky, k))
        end do
      end do
    end do
    call exchange(sc_b, sd_b, rc_b, rd_b)
    do r = 0, nranks-1
      off = rd_b(r); kz0 = slab_z0(r); knz = slab_nz(r)
      !$acc parallel loop collapse(2) present(mwork)
      do k = 1, knz
        do m = 1, lnml
          mwork(m, kz0+k-1) = cmplx(rbuf(off + 2*(m + lnml*(k-1)) - 1), rbuf(off + 2*(m + lnml*(k-1))), dp)
        end do
      end do
    end do
  end subroutine slab_to_modes_mpi

  !> mwork -> cwork (reverse of slab_to_modes_mpi)
  subroutine modes_to_slab_mpi()
    integer :: r, k, m, off, rm0, rnm, kz0, knz, mg, ikx, iky, lnkx, lnml, lnzs
    lnkx = nkx; lnml = nml; lnzs = nzs
    do r = 0, nranks-1
      off = rd_b(r); kz0 = slab_z0(r); knz = slab_nz(r)
      !$acc parallel loop collapse(2) present(mwork)
      do k = 1, knz
        do m = 1, lnml
          sbuf(off + 2*(m + lnml*(k-1)) - 1) = real(mwork(m, kz0+k-1), dp)
          sbuf(off + 2*(m + lnml*(k-1)))     = aimag(mwork(m, kz0+k-1))
        end do
      end do
    end do
    call exchange(rc_b, rd_b, sc_b, sd_b)
    do r = 0, nranks-1
      off = sd_b(r); rm0 = mode_m0(r); rnm = mode_nm(r)
      !$acc parallel loop collapse(2) present(cwork) private(mg, ikx, iky)
      do k = 1, lnzs
        do m = 1, rnm
          mg = rm0 + m - 1
          ikx = mod(mg-1, lnkx) + 1; iky = (mg-1)/lnkx + 1
          cwork(ikx, iky, k) = cmplx(rbuf(off + 2*(m + rnm*(k-1)) - 1), rbuf(off + 2*(m + rnm*(k-1))), dp)
        end do
      end do
    end do
  end subroutine modes_to_slab_mpi

end module fftsolver_gpu_mod
#endif
