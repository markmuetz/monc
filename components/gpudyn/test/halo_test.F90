!> Standalone check of the device halo exchanges (gpudyn) against MONC's own host halo-swap code, on synthetic fields.
!!
!! Every point holds code(f, k, gj, gi) = f*1e9 + (gi+3)*1e6 + (gj+3)*1e3 + k (exact in double), where gi, gj are the
!! global indices of an interior point; halo points start as the sentinel -f. After each exchange every halo point
!! that should be filled must hold the code of the wrapped global point it mirrors, every other point must be
!! unchanged, and the device result must equal MONC's host result exactly. Pass/fail is device == host (and, for D and
!! E, the expected values); host vs ideal periodic is reported as information (MONC leaves some outer corners
!! unfilled when a local size equals the halo depth).
!!
!! Operations (each on freshly filled fields, host reference first, then the device version):
!!  A  halo_swapper: haloswapper component (blocking_halo_swap, depth 2, corners) vs gpu_haloswapper_timestep, for
!!     u, zu, v, zv, w, zw, th, zth, q(1:2), zq(1:2)
!!  B  smagorinsky's nonblocking vis/diff swaps (initiate_/complete_nonblocking_halo_swap, depth 2, corners) vs
!!     halo_exchange(coef, 2, corners)
!!  C  fftsolver's p swap (blocking_halo_swap, depth 1, no corners) vs halo_exchange(p, 1, no corners)
!!  D  lower_bc level-1 wrap: lowerbc register_async_wrapping_recv_requests + complete_async_wrapping vs
!!     level1_wrap_any (zth, zq), compared exactly with the host (corners include the original's stale values)
!!  E  TVD y flux wrap (y_flux_wrap): expected values only (no host routine to call): on the last y rank,
!!     fy(k, ye, xs-1:xe) = fy(k, ys-1, xs-1:xe) of y rank 0 in the same x column; nothing else changes. fy holds
!!     codes with f = 100 + owning rank, unwrapped global indices, so the source rank is checked too.
!!
!! Usage: halo_test nx ny nz niter [staged 0|1] [twodim|onedim]
!! Env HALO_TEST_SELFCHECK=1 skips the device calls (a self-check: every operation must then report mismatches).
program halo_test
  use mpi
  use datadefn_mod, only : DEFAULT_PRECISION, init_data_defn
  use grids_mod, only : X_INDEX, Y_INDEX, Z_INDEX
  use state_mod, only : model_state_type
  use logging_mod, only : initialise_logging
  use optionsdatabase_mod, only : options_add
  use monc_component_mod, only : component_descriptor_type
  use registry_mod, only : register_component
  use communication_types_mod, only : halo_communication_type, neighbour_description_type, field_data_wrapper_type
  use halo_communication_mod, only : copy_buffer_to_field, copy_field_to_buffer, copy_corner_to_buffer, &
       copy_buffer_to_corner, perform_local_data_copy_for_field, init_halo_communication, &
       initiate_nonblocking_halo_swap, complete_nonblocking_halo_swap, blocking_halo_swap, &
       get_single_field_per_halo_cell
  use decomposition_mod, only : decomposition_get_descriptor
  use haloswapper_mod, only : haloswapper_get_descriptor
  use lowerbc_mod, only : lowerbc_get_descriptor, register_async_wrapping_recv_requests, complete_async_wrapping
  use gpu_halo_mod, only : halo_exchange, gpu_haloswapper_timestep
  use gpu_tvdadvection_mod, only : y_flux_wrap
  use gpu_lowerbc_mod, only : level1_wrap_any
  use openacc
  implicit none

  integer, parameter :: dp = DEFAULT_PRECISION, NF = 12
  type(model_state_type), target :: st
  type(component_descriptor_type) :: desc, dummy
  type(halo_communication_type) :: vst, dfs, pst
  real(dp), pointer :: cur(:,:,:) => null()
  real(dp), allocatable, target :: ref(:,:,:,:), fy(:,:,:)
  integer :: nx, ny, nz, niter, staged, ierr, rank, np, it, n, nargs, nzl, nyl, nxl, ys, ye, xs, xe, y0, x0
  integer :: bad(5), badall(5), nexp, nexpall, r0_of_col, lcomm, lrank, ndev, slen
  logical :: sab
  character(len=8) :: sabs
  character(len=32) :: arg, method
  real(dp) :: t0

  call mpi_init(ierr)
  call mpi_comm_rank(MPI_COMM_WORLD, rank, ierr)
  call mpi_comm_size(MPI_COMM_WORLD, np, ierr)
  call mpi_comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, lcomm, ierr)
  call mpi_comm_rank(lcomm, lrank, ierr); call mpi_comm_free(lcomm, ierr)
  ndev = acc_get_num_devices(acc_device_nvidia)
  if (ndev > 0) then
    call acc_set_device_num(mod(lrank, ndev), acc_device_nvidia); call acc_init(acc_device_nvidia)
  end if
  write(*, '(a,i0,a,i0,a,i0)') "rank ", rank, " -> device ", mod(lrank, max(ndev,1)), " of ", ndev
  call init_data_defn()
  call initialise_logging(rank)
  call get_environment_variable("HALO_TEST_SELFCHECK", sabs, slen); sab = slen > 0 .and. sabs(1:1) == "1"
  nargs = command_argument_count()
  call get_command_argument(1, arg); read(arg, *) nx
  call get_command_argument(2, arg); read(arg, *) ny
  call get_command_argument(3, arg); read(arg, *) nz
  call get_command_argument(4, arg); read(arg, *) niter
  staged = 0; method = "twodim"
  if (nargs >= 5) then; call get_command_argument(5, arg); read(arg, *) staged; end if
  if (nargs >= 6) call get_command_argument(6, method)

  ! ---- MONC decomposition
  st%parallel%processes = np; st%parallel%my_rank = rank; st%parallel%monc_communicator = MPI_COMM_WORLD
  st%global_grid%size = (/ nz, ny, nx /); st%global_grid%active = .true.; st%global_grid%dimensions = 3
  call options_add(st%options_database, "halo_depth", 2)
  call options_add(st%options_database, "decomposition_method", trim(method))
  call options_add(st%options_database, "gpu_mpi_host_staged", staged == 1)
  call options_add(st%options_database, "cfl_dtmmin", 0.001_dp)
  call options_add(st%options_database, "cfl_cvismax", 0.4_dp)
  call options_add(st%options_database, "diffusion_enabled", .true.)
  call options_add(st%options_database, "viscosity_enabled", .true.)
  desc = decomposition_get_descriptor()
  call desc%initialisation(st)
  call st%parallel%decomposition_procedure(st)

  ys = st%local_grid%local_domain_start_index(Y_INDEX); ye = st%local_grid%local_domain_end_index(Y_INDEX)
  xs = st%local_grid%local_domain_start_index(X_INDEX); xe = st%local_grid%local_domain_end_index(X_INDEX)
  nzl = nz; nyl = st%local_grid%size(Y_INDEX) + 4; nxl = st%local_grid%size(X_INDEX) + 4
  y0 = st%local_grid%start(Y_INDEX); x0 = st%local_grid%start(X_INDEX)
  write(*, '(a,i0,a,2i3,a,2i3,a,2i4,a,2i4,a,4i3)') "rank ", rank, " dims(y,x)=", st%parallel%dim_sizes(Y_INDEX), &
       st%parallel%dim_sizes(X_INDEX), " coords=", st%parallel%my_coords(Y_INDEX), st%parallel%my_coords(X_INDEX), &
       " start(y,x)=", y0, x0, " size(y,x)=", st%local_grid%size(Y_INDEX), st%local_grid%size(X_INDEX), &
       " nbrs y-,y+,x-,x+=", st%local_grid%neighbours(Y_INDEX,1), st%local_grid%neighbours(Y_INDEX,3), &
       st%local_grid%neighbours(X_INDEX,1), st%local_grid%neighbours(X_INDEX,3)

  ! ---- fields (BOMEX set: u, v, w, th, 2 q, their z versions; vis, diff, p)
  st%number_q_fields = 2; st%n_tracers = 0; st%passive_q = .true.
  st%use_surface_boundary_conditions = .false.
  allocate(st%q(2), st%zq(2), st%sq(2), st%tracer(0), st%ztracer(0), st%stracer(0))
  call alloc(st%u%data); call alloc(st%zu%data); call alloc(st%v%data); call alloc(st%zv%data)
  call alloc(st%w%data); call alloc(st%zw%data); call alloc(st%th%data); call alloc(st%zth%data)
  do n = 1, 2
    call alloc(st%q(n)%data); call alloc(st%zq(n)%data); st%q(n)%active = .true.; st%zq(n)%active = .true.
  end do
  st%u%active = .true.; st%zu%active = .true.; st%v%active = .true.; st%zv%active = .true.
  st%w%active = .true.; st%zw%active = .true.; st%th%active = .true.; st%zth%active = .true.
  call alloc(st%vis_coefficient%data); call alloc(st%diff_coefficient%data); call alloc(st%p%data)
  st%vis_coefficient%active = .true.; st%diff_coefficient%active = .true.; st%p%active = .true.
  allocate(fy(nzl, nyl, nxl), ref(nzl, nyl, nxl, NF+3))
  allocate(st%global_grid%configuration%vertical%dzn(nz))
  st%global_grid%configuration%vertical%dzn = 10.0_dp
  st%global_grid%configuration%horizontal%dx = 100.0_dp; st%global_grid%configuration%horizontal%dy = 100.0_dp

  ! ---- host halo states (as haloswapper, smagorinsky, fftsolver, lowerbc initialise them)
  desc = haloswapper_get_descriptor(); call desc%initialisation(st)
  call init_halo_communication(st, get_single_field_per_halo_cell, vst, 2, .true.)
  call init_halo_communication(st, get_single_field_per_halo_cell, dfs, 2, .true.)
  call init_halo_communication(st, get_single_field_per_halo_cell, pst, 1, .false.)
  dummy%name = "diffusion"; dummy%version = 0.0_dp   ! dummies with no callbacks: lowerbc's init checks these are enabled
  call register_component(st%options_database, dummy)
  dummy%name = "viscosity"; call register_component(st%options_database, dummy)
  desc = lowerbc_get_descriptor(); call desc%initialisation(st)

  r0_of_col = st%local_grid%neighbours(Y_INDEX, 3)   ! on the last y rank: y rank 0 of this column
  if (st%parallel%dim_sizes(Y_INDEX) == 1) r0_of_col = rank

  badall = 0; nexpall = 0
  call mpi_barrier(MPI_COMM_WORLD, ierr); t0 = mpi_wtime()
  do it = 1, niter
    bad = 0; nexp = 0
    ! A: halo_swapper
    call fill_all(); desc = haloswapper_get_descriptor(); call desc%timestep(st); call save_all(0)
    call fill_all(); if (.not. sab) call gpu_haloswapper_timestep(st)
    call check_all(0, 2, .true., bad(1))
    ! B: vis/diff nonblocking swaps (smagorinsky initiates both, viscosity/diffusion complete)
    call fill(st%vis_coefficient%data, 13); call fill(st%diff_coefficient%data, 14)
    cur => st%diff_coefficient%data
    call initiate_nonblocking_halo_swap(st, dfs, cb_send, cb_send_corner)
    cur => st%vis_coefficient%data
    call initiate_nonblocking_halo_swap(st, vst, cb_send, cb_send_corner)
    call complete_nonblocking_halo_swap(st, vst, cb_local, cb_recv, cb_recv_corner)
    cur => st%diff_coefficient%data
    call complete_nonblocking_halo_swap(st, dfs, cb_local, cb_recv, cb_recv_corner)
    ref(:,:,:,13) = st%vis_coefficient%data; ref(:,:,:,14) = st%diff_coefficient%data
    call fill(st%vis_coefficient%data, 13); call fill(st%diff_coefficient%data, 14)
    if (.not. sab) call halo_exchange(st, st%vis_coefficient%data, 2, .true.)
    if (.not. sab) call halo_exchange(st, st%diff_coefficient%data, 2, .true.)
    call check(st%vis_coefficient%data, ref(:,:,:,13), 13, 2, .true., bad(2))
    call check(st%diff_coefficient%data, ref(:,:,:,14), 14, 2, .true., bad(2))
    ! C: p, depth 1, no corners
    call fill(st%p%data, 15); cur => st%p%data
    call blocking_halo_swap(st, pst, cb_send, cb_local1, cb_recv)
    ref(:,:,:,15) = st%p%data
    call fill(st%p%data, 15)
    if (.not. sab) call halo_exchange(st, st%p%data, 1, .false.)
    call check(st%p%data, ref(:,:,:,15), 15, 1, .false., bad(3))
    ! D: lower_bc level-1 wrap of zth, zq
    call fill(st%zth%data, 8); call fill(st%zq(1)%data, 10); call fill(st%zq(2)%data, 12)
    call register_async_wrapping_recv_requests(st)
    call complete_async_wrapping(st, st%zth, st%zq, st%ztracer)
    ref(:,:,:,8) = st%zth%data; ref(:,:,:,10) = st%zq(1)%data; ref(:,:,:,12) = st%zq(2)%data
    call fill(st%zth%data, 8); call fill(st%zq(1)%data, 10); call fill(st%zq(2)%data, 12)
    if (.not. sab) call level1_wrap_any(st, nzl, nyl, nxl, ys, ye, xs, xe, st%zth%data)
    call level1_wrap_any(st, nzl, nyl, nxl, ys, ye, xs, xe, st%zq(1)%data)
    call level1_wrap_any(st, nzl, nyl, nxl, ys, ye, xs, xe, st%zq(2)%data)
    call check_level1(st%zth%data, ref(:,:,:,8), 8, bad(4))
    call check_level1(st%zq(1)%data, ref(:,:,:,10), 10, bad(4))
    call check_level1(st%zq(2)%data, ref(:,:,:,12), 12, bad(4))
    ! E: TVD y flux wrap
    call fill_fy()
    if (.not. sab) call y_flux_wrap(st, nzl, nyl, nxl, ys, ye, xs, xe, fy)
    call check_fy(bad(5))
    call mpi_allreduce(MPI_IN_PLACE, bad, 5, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, ierr)
    call mpi_allreduce(MPI_IN_PLACE, nexp, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, ierr)
    badall = badall + bad; nexpall = nexpall + nexp
    if (rank == 0 .and. (it == 1 .or. any(bad /= 0))) write(*, '(a,i5,a,5i8)') "iter ", it, &
         " mismatches A(haloswap) B(vis/diff) C(p) D(level1) E(tvd fy):", bad
  end do
  call mpi_barrier(MPI_COMM_WORLD, ierr)
  if (rank == 0) then
    write(*, '(a,i0,"x",i0,"x",i0,a,i0,a,i0,a,a,a,i0,a,f8.2,a)') "HALO_TEST grid=", nx, ny, nz, " nprocs=", np, &
         " staged=", staged, " method=", trim(method), " niter=", niter, " wall=", mpi_wtime()-t0, " s"
    write(*, '(a,5i10)') "  total mismatches A B C D E:", badall
    write(*, '(a,i0,a)') "  (info) A-C points where MONC host = device but differs from ideal periodic: ", nexpall, &
         " (MONC's corner quirk when a local size equals the halo depth)"
    write(*, '(a)') merge("  PASS", "  FAIL", all(badall == 0))
  end if
  call mpi_finalize(ierr)

contains

  subroutine alloc(a)
    real(dp), allocatable, intent(inout) :: a(:,:,:)
    allocate(a(nzl, nyl, nxl))
  end subroutine alloc

  !> code of local point (k, j, i), with the global indices wrapped to the interior (what a halo should hold)
  real(dp) function code(f, k, j, i)
    integer, intent(in) :: f, k, j, i
    integer :: gj, gi
    gj = modulo(y0 + (j - ys) - 1, ny) + 1
    gi = modulo(x0 + (i - xs) - 1, nx) + 1
    code = real(f, dp)*1e9_dp + real(gi+3, dp)*1e6_dp + real(gj+3, dp)*1e3_dp + real(k, dp)
  end function code

  logical function interior(j, i)
    integer, intent(in) :: j, i
    interior = j >= ys .and. j <= ye .and. i >= xs .and. i <= xe
  end function interior

  !> halo points a depth/corners exchange must fill
  logical function to_fill(j, i, depth, corners)
    integer, intent(in) :: j, i, depth
    logical, intent(in) :: corners
    logical :: iny, inx
    iny = j >= ys .and. j <= ye; inx = i >= xs .and. i <= xe
    if (iny .and. inx) then
      to_fill = .false.
    else if (corners) then
      to_fill = j >= ys-depth .and. j <= ye+depth .and. i >= xs-depth .and. i <= xe+depth
    else
      to_fill = (inx .and. (j == ys-1 .or. j == ye+1 .or. (depth == 2 .and. (j == ys-2 .or. j == ye+2)))) .or. &
           (iny .and. (i == xs-1 .or. i == xe+1 .or. (depth == 2 .and. (i == xs-2 .or. i == xe+2))))
    end if
  end function to_fill

  subroutine fill(a, f)
    real(dp), intent(inout) :: a(:,:,:)
    integer, intent(in) :: f
    integer :: i, j, k
    do i = 1, nxl
      do j = 1, nyl
        do k = 1, nzl
          if (interior(j, i)) then
            a(k, j, i) = code(f, k, j, i)
          else
            a(k, j, i) = -real(f, dp)
          end if
        end do
      end do
    end do
  end subroutine fill

  subroutine fill_all()
    integer :: m
    call fill(st%u%data, 1); call fill(st%zu%data, 2); call fill(st%v%data, 3); call fill(st%zv%data, 4)
    call fill(st%w%data, 5); call fill(st%zw%data, 6); call fill(st%th%data, 7); call fill(st%zth%data, 8)
    do m = 1, 2
      call fill(st%q(m)%data, 7+2*m); call fill(st%zq(m)%data, 8+2*m)
    end do
  end subroutine fill_all

  subroutine save_all(dummy)
    integer, intent(in) :: dummy
    ref(:,:,:,1) = st%u%data; ref(:,:,:,2) = st%zu%data; ref(:,:,:,3) = st%v%data; ref(:,:,:,4) = st%zv%data
    ref(:,:,:,5) = st%w%data; ref(:,:,:,6) = st%zw%data; ref(:,:,:,7) = st%th%data; ref(:,:,:,8) = st%zth%data
    ref(:,:,:,9) = st%q(1)%data; ref(:,:,:,10) = st%zq(1)%data; ref(:,:,:,11) = st%q(2)%data
    ref(:,:,:,12) = st%zq(2)%data
  end subroutine save_all

  subroutine check_all(dummy, depth, corners, nb)
    integer, intent(in) :: dummy, depth
    logical, intent(in) :: corners
    integer, intent(inout) :: nb
    call check(st%u%data, ref(:,:,:,1), 1, depth, corners, nb); call check(st%zu%data, ref(:,:,:,2), 2, depth, corners, nb)
    call check(st%v%data, ref(:,:,:,3), 3, depth, corners, nb); call check(st%zv%data, ref(:,:,:,4), 4, depth, corners, nb)
    call check(st%w%data, ref(:,:,:,5), 5, depth, corners, nb); call check(st%zw%data, ref(:,:,:,6), 6, depth, corners, nb)
    call check(st%th%data, ref(:,:,:,7), 7, depth, corners, nb)
    call check(st%zth%data, ref(:,:,:,8), 8, depth, corners, nb)
    call check(st%q(1)%data, ref(:,:,:,9), 9, depth, corners, nb)
    call check(st%zq(1)%data, ref(:,:,:,10), 10, depth, corners, nb)
    call check(st%q(2)%data, ref(:,:,:,11), 11, depth, corners, nb)
    call check(st%zq(2)%data, ref(:,:,:,12), 12, depth, corners, nb)
  end subroutine check_all

  !> device result a vs host result r (exact) and vs the expected values
  subroutine check(a, r, f, depth, corners, nb)
    real(dp), intent(in) :: a(:,:,:), r(:,:,:)
    integer, intent(in) :: f, depth
    logical, intent(in) :: corners
    integer, intent(inout) :: nb
    integer :: i, j, k, nbad0
    real(dp) :: e
    nbad0 = nb
    do i = 1, nxl
      do j = 1, nyl
        do k = 1, nzl
          if (interior(j, i) .or. to_fill(j, i, depth, corners)) then
            e = code(f, k, j, i)
          else
            e = -real(f, dp)
          end if
          if (a(k, j, i) == r(k, j, i) .and. r(k, j, i) /= e) nexp = nexp + 1   ! MONC itself differs from ideal
          if (a(k, j, i) /= r(k, j, i) .or. (a(k, j, i) /= e .and. .not. to_fill(j, i, depth, corners))) then
            nb = nb + 1
            if (nb - nbad0 <= 3) write(*, '(a,i0,a,i0,a,3i4,a,3es24.15)') "  rank ", rank, " field ", f, &
                 " (k,j,i)=", k, j, i, " gpu, host, expected: ", a(k, j, i), r(k, j, i), e
          end if
        end do
      end do
    end do
  end subroutine check

  !> level-1 wrap: device == host everywhere; levels 2.. and the interior unchanged
  subroutine check_level1(a, r, f, nb)
    real(dp), intent(in) :: a(:,:,:), r(:,:,:)
    integer, intent(in) :: f
    integer, intent(inout) :: nb
    integer :: i, j, k, nbad0
    real(dp) :: e
    nbad0 = nb
    do i = 1, nxl
      do j = 1, nyl
        do k = 1, nzl
          e = merge(code(f, k, j, i), -real(f, dp), interior(j, i))
          if (a(k, j, i) /= r(k, j, i) .or. ((k > 1 .or. interior(j, i)) .and. a(k, j, i) /= e)) then
            nb = nb + 1
            if (nb - nbad0 <= 3) write(*, '(a,i0,a,i0,a,3i4,a,3es24.15)') "  rank ", rank, " level1 field ", f, &
                 " (k,j,i)=", k, j, i, " gpu, host, expected: ", a(k, j, i), r(k, j, i), e
          end if
        end do
      end do
    end do
  end subroutine check_level1

  real(dp) function fycode(r, k, j, i)
    integer, intent(in) :: r, k, j, i
    fycode = real(100+r, dp)*1e9_dp + real(x0 + (i - xs) + 3, dp)*1e6_dp + real(y0 + (j - ys) + 3, dp)*1e3_dp + &
         real(k, dp)
  end function fycode

  subroutine fill_fy()
    integer :: i, j, k
    do i = 1, nxl
      do j = 1, nyl
        do k = 1, nzl
          fy(k, j, i) = fycode(rank, k, j, i)
        end do
      end do
    end do
  end subroutine fill_fy

  subroutine check_fy(nb)
    integer, intent(inout) :: nb
    integer :: i, j, k, nbad0
    logical :: last
    real(dp) :: e
    nbad0 = nb
    last = st%parallel%my_coords(Y_INDEX) == st%parallel%dim_sizes(Y_INDEX) - 1
    do i = 1, nxl
      do j = 1, nyl
        do k = 1, nzl
          e = fycode(rank, k, j, i)
          if (last .and. j == ye .and. i >= xs-1 .and. i <= xe) then
            ! y rank 0's row ys-1 has global y 0 (unwrapped); same x column, so same local i
            e = real(100+r0_of_col, dp)*1e9_dp + real(x0 + (i - xs) + 3, dp)*1e6_dp + real(0 + 3, dp)*1e3_dp + real(k, dp)
          end if
          if (fy(k, j, i) /= e) then
            nb = nb + 1
            if (nb - nbad0 <= 3) write(*, '(a,i0,a,3i4,a,2es24.15)') "  rank ", rank, " fy (k,j,i)=", k, j, i, &
                 " got, expected: ", fy(k, j, i), e
          end if
        end do
      end do
    end do
  end subroutine check_fy

  ! ---- host halo-swap callbacks on the field cur (as smagorinsky's, viscosity's and fftsolver's)
  subroutine cb_send(current_state, neighbour_description, dim, source_index, pid_location, current_page, source_data)
    type(model_state_type), intent(inout) :: current_state
    integer, intent(in) :: dim, pid_location, source_index
    integer, intent(inout) :: current_page(:)
    type(neighbour_description_type), intent(inout) :: neighbour_description
    type(field_data_wrapper_type), dimension(:), intent(in), optional :: source_data
    call copy_field_to_buffer(current_state%local_grid, neighbour_description%send_halo_buffer, cur, dim, &
         source_index, current_page(pid_location))
    current_page(pid_location) = current_page(pid_location) + 1
  end subroutine cb_send

  subroutine cb_send_corner(current_state, neighbour_description, corner_loc, x_source_index, y_source_index, &
       pid_location, current_page, source_data)
    type(model_state_type), intent(inout) :: current_state
    integer, intent(in) :: corner_loc, pid_location, x_source_index, y_source_index
    integer, intent(inout) :: current_page(:)
    type(neighbour_description_type), intent(inout) :: neighbour_description
    type(field_data_wrapper_type), dimension(:), intent(in), optional :: source_data
    call copy_corner_to_buffer(current_state%local_grid, neighbour_description%send_corner_buffer, cur, corner_loc, &
         x_source_index, y_source_index, current_page(pid_location))
    current_page(pid_location) = current_page(pid_location) + 1
  end subroutine cb_send_corner

  subroutine cb_recv(current_state, neighbour_description, dim, target_index, neighbour_location, current_page, &
       source_data)
    type(model_state_type), intent(inout) :: current_state
    integer, intent(in) :: dim, target_index, neighbour_location
    integer, intent(inout) :: current_page(:)
    type(neighbour_description_type), intent(inout) :: neighbour_description
    type(field_data_wrapper_type), dimension(:), intent(in), optional :: source_data
    call copy_buffer_to_field(current_state%local_grid, neighbour_description%recv_halo_buffer, cur, dim, &
         target_index, current_page(neighbour_location))
    current_page(neighbour_location) = current_page(neighbour_location) + 1
  end subroutine cb_recv

  subroutine cb_recv_corner(current_state, neighbour_description, corner_loc, x_target_index, y_target_index, &
       neighbour_location, current_page, source_data)
    type(model_state_type), intent(inout) :: current_state
    integer, intent(in) :: corner_loc, x_target_index, y_target_index, neighbour_location
    integer, intent(inout) :: current_page(:)
    type(neighbour_description_type), intent(inout) :: neighbour_description
    type(field_data_wrapper_type), dimension(:), intent(in), optional :: source_data
    call copy_buffer_to_corner(current_state%local_grid, neighbour_description%recv_corner_buffer, cur, corner_loc, &
         x_target_index, y_target_index, current_page(neighbour_location))
    current_page(neighbour_location) = current_page(neighbour_location) + 1
  end subroutine cb_recv_corner

  subroutine cb_local(current_state, halo_depth, involve_corners, source_data)
    type(model_state_type), intent(inout) :: current_state
    integer, intent(in) :: halo_depth
    logical, intent(in) :: involve_corners
    type(field_data_wrapper_type), dimension(:), intent(in), optional :: source_data
    call perform_local_data_copy_for_field(cur, current_state%local_grid, current_state%parallel%my_rank, &
         halo_depth, involve_corners)
  end subroutine cb_local

  subroutine cb_local1(current_state, halo_depth, involve_corners, source_data)
    type(model_state_type), intent(inout) :: current_state
    integer, intent(in) :: halo_depth
    logical, intent(in) :: involve_corners
    type(field_data_wrapper_type), dimension(:), intent(in), optional :: source_data
    call perform_local_data_copy_for_field(cur, current_state%local_grid, current_state%parallel%my_rank, &
         halo_depth, involve_corners)
  end subroutine cb_local1
end program halo_test
