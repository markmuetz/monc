!> Device-buffer mpi_alltoallv test (separate send/recv buffers, uneven counts), as used by the multi-GPU
!! pressure solver. Checks the data and times device (CUDA-aware) against host-staged exchange.
!! Usage: a2a_test [n_per_rank_mb]
program a2a_test
  use mpi
  use openacc
  implicit none
  integer, parameter :: dp = kind(1.0d0)
  integer :: ierr, rank, np, r, i, n, it, lcomm, lrank, ndev, nbad, path
  integer, allocatable :: sc(:), sd(:), rc(:), rd(:)
  real(dp), allocatable :: sbuf(:), rbuf(:)
  real(dp) :: t0, t, tt(2), mb
  character(len=32) :: arg

  call mpi_init(ierr)
  call mpi_comm_rank(MPI_COMM_WORLD, rank, ierr)
  call mpi_comm_size(MPI_COMM_WORLD, np, ierr)
  call mpi_comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, lcomm, ierr)
  call mpi_comm_rank(lcomm, lrank, ierr)
  ndev = acc_get_num_devices(acc_device_nvidia)
  call acc_set_device_num(mod(lrank, ndev), acc_device_nvidia)
  write(*, '(a,i0,a,i0,a,i0)') "rank ", rank, " device ", acc_get_device_num(acc_device_nvidia), " of ", ndev

  mb = 64.0_dp
  if (command_argument_count() >= 1) then; call get_command_argument(1, arg); read(arg, *) mb; end if
  n = int(mb*1024*1024/8/np)
  allocate(sc(0:np-1), sd(0:np-1), rc(0:np-1), rd(0:np-1))
  do r = 0, np-1
    sc(r) = n + 17*r + 3*rank          ! uneven counts
    rc(r) = n + 17*rank + 3*r
  end do
  sd(0) = 0; rd(0) = 0
  do r = 1, np-1
    sd(r) = sd(r-1) + sc(r-1); rd(r) = rd(r-1) + rc(r-1)
  end do
  allocate(sbuf(sum(sc)), rbuf(sum(rc)))
  do r = 0, np-1
    do i = 1, sc(r)
      sbuf(sd(r)+i) = 1000.0_dp*rank + r + 1e-6_dp*i
    end do
  end do
  rbuf = -1
  !$acc enter data copyin(sbuf, rbuf)

  do path = 0, 1
    do it = 0, 10
      if (it == 1) then; call mpi_barrier(MPI_COMM_WORLD, ierr); t0 = mpi_wtime(); end if
      if (path == 0) then
        !$acc host_data use_device(sbuf, rbuf)
        call mpi_alltoallv(sbuf, sc, sd, MPI_DOUBLE_PRECISION, rbuf, rc, rd, MPI_DOUBLE_PRECISION, MPI_COMM_WORLD, ierr)
        !$acc end host_data
      else
        !$acc update self(sbuf)
        call mpi_alltoallv(sbuf, sc, sd, MPI_DOUBLE_PRECISION, rbuf, rc, rd, MPI_DOUBLE_PRECISION, MPI_COMM_WORLD, ierr)
        !$acc update device(rbuf)
      end if
    end do
    call mpi_barrier(MPI_COMM_WORLD, ierr)
    t = (mpi_wtime() - t0)/10
    !$acc update self(rbuf)
    nbad = 0
    do r = 0, np-1
      do i = 1, rc(r)
        if (rbuf(rd(r)+i) /= 1000.0_dp*r + rank + 1e-6_dp*i) nbad = nbad + 1
      end do
    end do
    call mpi_allreduce(MPI_IN_PLACE, nbad, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, ierr)
    tt(path+1) = t
    !$acc kernels present(rbuf)
    rbuf(:) = -1
    !$acc end kernels
    if (rank == 0) write(*, '(a,a,a,f8.2,a,f10.3,a,i0)') "A2A ", merge("device", "host  ", path == 0), &
         " MB/rank=", mb, " ms=", 1e3*t, " bad=", nbad
  end do
  !$acc exit data delete(sbuf, rbuf)
  call mpi_finalize(ierr)
end program a2a_test
