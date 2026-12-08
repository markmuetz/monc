!> In-process twin test for the GPU port.
!!
!! For one component: save the whole model state, run the CPU callback, keep its result, restore the saved state,
!! run the whole-field kernel, and compare the two results field by field. Then continue from the CPU result
!! (twin_keep=cpu, default) so every component is judged on the reference trajectory, or from the kernel result
!! (twin_keep=gpu). The saved copies are made by assign_state: an intrinsic assignment of model_state_type for
!! everything but the prognostic fields, which are copied explicitly into storage the destination keeps (so the
!! live state's fields never move, and the copies do not leak). Module state of components is not saved (kernels
!! keep their own).
!!
!! Output, one line per field that differs (rank 0 of MONC only, every twin_print_every steps):
!!   TWIN <step> <component> <field> maxabs=<max|cpu-gpu|> ref=<max|cpu|> rel=<maxabs/ref> ndiff=<points differing>
!!     nover=<points with |cpu-gpu| > twin_nover_tol*max|cpu|> (twin_nover_tol default 1e-12; appended last)
!! and a summary line "TWIN <step> <component> nfields_diff=<n> worst_rel=<r>".
module twin_mod
  use datadefn_mod, only : DEFAULT_PRECISION, STRING_LENGTH, FIELD_PRECISION
  use state_mod, only : model_state_type
  use prognostics_mod, only : prognostic_field_type
  use collections_mod, only : hashmap_type
  use optionsdatabase_mod, only : options_has_key, options_get_string, options_get_integer, options_get_real, &
       options_get_logical
  use grids_mod, only : X_INDEX, Y_INDEX
  use conversions_mod, only : conv_to_string
  implicit none

#ifndef TEST_MODE
  private
#endif

  integer, parameter :: NFIELDS=22   !< single prognostic fields of model_state_type handled by move_fields

  !> The storage of a state's prognostic fields, moved out of it (move_fields)
  type field_store_type
    type(prognostic_field_type) :: f(NFIELDS)
    type(prognostic_field_type), dimension(:), allocatable :: q, zq, sq, disq, tracer, ztracer, stracer
  end type field_store_type

  type(model_state_type), save :: saved_in, saved_cpu
  logical, save :: keep_cpu=.true.
  integer, save :: print_every=1
  real(kind=DEFAULT_PRECISION), save :: nover_tol=1.0e-12_DEFAULT_PRECISION   ! over-tolerance count
  real(kind=DEFAULT_PRECISION), save :: worst_rel
  integer, save :: nfields_diff
  character(len=STRING_LENGTH), save :: cur_name
  integer, save :: cur_step
  logical, save :: do_print
  logical, save :: where_on=.false.   ! twin_where: where 3D differences are (halo columns, k=1, top, interior)
  integer, save :: hy=0, hx=0

  public init_twin, twin_begin, twin_after_cpu, twin_after_gpu
contains

  subroutine init_twin(options_database)
    type(hashmap_type), intent(inout) :: options_database

    if (options_has_key(options_database, "twin_keep")) &
         keep_cpu=trim(options_get_string(options_database, "twin_keep")) /= "gpu"
    if (options_has_key(options_database, "twin_print_every")) &
         print_every=options_get_integer(options_database, "twin_print_every")
    if (options_has_key(options_database, "twin_nover_tol")) &
         nover_tol=options_get_real(options_database, "twin_nover_tol")
    if (options_has_key(options_database, "twin_where")) where_on=options_get_logical(options_database, "twin_where")
  end subroutine init_twin

  !> Before the CPU callback: save the input state
  subroutine twin_begin(current_state)
    type(model_state_type), intent(inout) :: current_state
    !$acc wait
    call assign_state(saved_in, current_state)
  end subroutine twin_begin

  !> After the CPU callback: keep its result and restore the input
  subroutine twin_after_cpu(current_state)
    type(model_state_type), intent(inout) :: current_state
    call assign_state(saved_cpu, current_state)
    call assign_state(current_state, saved_in)
  end subroutine twin_after_cpu

  !> dst = src. The prognostic fields are kept out of the intrinsic assignment: both states' field storage is moved
  !! into stores, the rest of the state assigned, src's field values copied into dst's own storage, and both
  !! states given their storage back. So dst's fields keep their storage (code elsewhere may hold
  !! pointers to the live state's), nothing leaks, and the copy does not depend on how the compiler deep-copies
  !! arrays of fields (GPU builds leave their fields unallocated in the destination).
  subroutine assign_state(dst, src)
    type(model_state_type), intent(inout) :: dst, src
    type(field_store_type) :: dst_store, src_store

    call move_fields(src, src_store, .true.)
    call move_fields(dst, dst_store, .true.)
    dst=src
    call copy_store(dst_store, src_store)
    call move_fields(dst, dst_store, .false.)
    call move_fields(src, src_store, .false.)
  end subroutine assign_state

  !> Moves the storage of the prognostic fields of s into store (into_store) or back from store into s
  subroutine move_fields(s, store, into_store)
    type(model_state_type), intent(inout) :: s
    type(field_store_type), intent(inout) :: store
    logical, intent(in) :: into_store

    call mv(s%u, store%f(1)); call mv(s%v, store%f(2)); call mv(s%w, store%f(3)); call mv(s%th, store%f(4))
    call mv(s%p, store%f(5)); call mv(s%zu, store%f(6)); call mv(s%zv, store%f(7)); call mv(s%zw, store%f(8))
    call mv(s%zth, store%f(9)); call mv(s%su, store%f(10)); call mv(s%sv, store%f(11)); call mv(s%sw, store%f(12))
    call mv(s%sth, store%f(13)); call mv(s%savu, store%f(14)); call mv(s%savv, store%f(15))
    call mv(s%savw, store%f(16)); call mv(s%vis_coefficient, store%f(17)); call mv(s%diff_coefficient, store%f(18))
    call mv(s%dis, store%f(19)); call mv(s%dis_th, store%f(20)); call mv(s%sth_lw, store%f(21))
    call mv(s%sth_sw, store%f(22))
    call mv_array(s%q, store%q); call mv_array(s%zq, store%zq); call mv_array(s%sq, store%sq)
    call mv_array(s%disq, store%disq); call mv_array(s%tracer, store%tracer); call mv_array(s%ztracer, store%ztracer)
    call mv_array(s%stracer, store%stracer)
  contains
    subroutine mv(field, kept)
      type(prognostic_field_type), intent(inout) :: field, kept
      if (into_store) then
        call move_field(field, kept)
      else
        call move_field(kept, field)
      end if
    end subroutine mv

    subroutine mv_array(fields, kept)
      type(prognostic_field_type), dimension(:), allocatable, intent(inout) :: fields, kept
      if (into_store) then
        if (allocated(fields)) call move_alloc(fields, kept)
      else
        if (allocated(kept)) call move_alloc(kept, fields)
      end if
    end subroutine mv_array
  end subroutine move_fields

  !> Moves the allocations and settings of field from into field to (from is left without allocations)
  subroutine move_field(from, to)
    type(prognostic_field_type), intent(inout) :: from, to
    call release_field(to)
    if (allocated(from%data)) call move_alloc(from%data, to%data)
    if (allocated(from%flux_previous_y)) call move_alloc(from%flux_previous_y, to%flux_previous_y)
    if (allocated(from%flux_y_buffer)) call move_alloc(from%flux_y_buffer, to%flux_y_buffer)
    if (allocated(from%flux_previous_x)) call move_alloc(from%flux_previous_x, to%flux_previous_x)
    to%active=from%active; to%halo_allocated=from%halo_allocated; to%grid=from%grid
    to%async_flux_handle=from%async_flux_handle
  end subroutine move_field

  !> dst's fields get src's values and settings, in dst's storage where the shapes agree
  subroutine copy_store(dst, src)
    type(field_store_type), intent(inout) :: dst
    type(field_store_type), intent(in) :: src
    integer :: i
    do i=1, NFIELDS
      call copy_field(dst%f(i), src%f(i))
    end do
    call copy_field_array(dst%q, src%q); call copy_field_array(dst%zq, src%zq); call copy_field_array(dst%sq, src%sq)
    call copy_field_array(dst%disq, src%disq); call copy_field_array(dst%tracer, src%tracer)
    call copy_field_array(dst%ztracer, src%ztracer); call copy_field_array(dst%stracer, src%stracer)
  end subroutine copy_store

  subroutine copy_field_array(dst, src)
    type(prognostic_field_type), dimension(:), allocatable, intent(inout) :: dst
    type(prognostic_field_type), dimension(:), allocatable, intent(in) :: src
    integer :: n
    if (allocated(dst) .and. allocated(src)) then
      if (size(dst) /= size(src)) call release_array(dst)
    end if
    if (.not. allocated(src)) then
      call release_array(dst)
      return
    end if
    if (.not. allocated(dst)) allocate(dst(lbound(src, 1):ubound(src, 1)))
    do n=lbound(src, 1), ubound(src, 1)
      call copy_field(dst(n), src(n))
    end do
  end subroutine copy_field_array

  subroutine copy_field(dst, src)
    type(prognostic_field_type), intent(inout) :: dst
    type(prognostic_field_type), intent(in) :: src
    call copy_3d(dst%data, src%data)
    call copy_1d(dst%flux_previous_y, src%flux_previous_y)
    call copy_1d(dst%flux_y_buffer, src%flux_y_buffer)
    call copy_2d(dst%flux_previous_x, src%flux_previous_x)
    dst%active=src%active; dst%halo_allocated=src%halo_allocated; dst%grid=src%grid
    dst%async_flux_handle=src%async_flux_handle
  end subroutine copy_field

  subroutine copy_3d(dst, src)
    real(kind=FIELD_PRECISION), dimension(:,:,:), allocatable, intent(inout) :: dst
    real(kind=FIELD_PRECISION), dimension(:,:,:), allocatable, intent(in) :: src
    if (allocated(dst) .and. allocated(src)) then
      if (any(lbound(dst) /= lbound(src)) .or. any(ubound(dst) /= ubound(src))) deallocate(dst)
    end if
    if (.not. allocated(src)) then
      if (allocated(dst)) deallocate(dst)
      return
    end if
    if (.not. allocated(dst)) allocate(dst, mold=src)
    dst=src
  end subroutine copy_3d

  subroutine copy_2d(dst, src)
    real(kind=DEFAULT_PRECISION), dimension(:,:), allocatable, intent(inout) :: dst
    real(kind=DEFAULT_PRECISION), dimension(:,:), allocatable, intent(in) :: src
    if (allocated(dst) .and. allocated(src)) then
      if (any(lbound(dst) /= lbound(src)) .or. any(ubound(dst) /= ubound(src))) deallocate(dst)
    end if
    if (.not. allocated(src)) then
      if (allocated(dst)) deallocate(dst)
      return
    end if
    if (.not. allocated(dst)) allocate(dst, mold=src)
    dst=src
  end subroutine copy_2d

  subroutine copy_1d(dst, src)
    real(kind=DEFAULT_PRECISION), dimension(:), allocatable, intent(inout) :: dst
    real(kind=DEFAULT_PRECISION), dimension(:), allocatable, intent(in) :: src
    if (allocated(dst) .and. allocated(src)) then
      if (lbound(dst, 1) /= lbound(src, 1) .or. ubound(dst, 1) /= ubound(src, 1)) deallocate(dst)
    end if
    if (.not. allocated(src)) then
      if (allocated(dst)) deallocate(dst)
      return
    end if
    if (.not. allocated(dst)) allocate(dst, mold=src)
    dst=src
  end subroutine copy_1d

  subroutine release_array(a)
    type(prognostic_field_type), dimension(:), allocatable, intent(inout) :: a
    integer :: n
    if (.not. allocated(a)) return
    do n=lbound(a, 1), ubound(a, 1)
      call release_field(a(n))
    end do
    deallocate(a)
  end subroutine release_array

  subroutine release_field(f)
    type(prognostic_field_type), intent(inout) :: f
    if (allocated(f%data)) deallocate(f%data)
    if (allocated(f%flux_previous_y)) deallocate(f%flux_previous_y)
    if (allocated(f%flux_y_buffer)) deallocate(f%flux_y_buffer)
    if (allocated(f%flux_previous_x)) deallocate(f%flux_previous_x)
  end subroutine release_field

  !> After the kernel: compare, then continue from the CPU or the kernel result
  subroutine twin_after_gpu(current_state, name)
    type(model_state_type), intent(inout) :: current_state
    character(len=*), intent(in) :: name
    integer :: n

    !$acc wait
    cur_name=name
    cur_step=current_state%timestep
    hy=current_state%local_grid%halo_size(Y_INDEX); hx=current_state%local_grid%halo_size(X_INDEX)
    do_print=current_state%parallel%my_rank == 0 .and. mod(current_state%timestep, max(print_every, 1)) == 0
    worst_rel=0.0_DEFAULT_PRECISION
    nfields_diff=0
    call cmp_field(saved_cpu%u, current_state%u, "u")
    call cmp_field(saved_cpu%v, current_state%v, "v")
    call cmp_field(saved_cpu%w, current_state%w, "w")
    call cmp_field(saved_cpu%th, current_state%th, "th")
    call cmp_field(saved_cpu%p, current_state%p, "p")
    call cmp_field(saved_cpu%zu, current_state%zu, "zu")
    call cmp_field(saved_cpu%zv, current_state%zv, "zv")
    call cmp_field(saved_cpu%zw, current_state%zw, "zw")
    call cmp_field(saved_cpu%zth, current_state%zth, "zth")
    call cmp_field(saved_cpu%su, current_state%su, "su")
    call cmp_field(saved_cpu%sv, current_state%sv, "sv")
    call cmp_field(saved_cpu%sw, current_state%sw, "sw")
    call cmp_field(saved_cpu%sth, current_state%sth, "sth")
    call cmp_field(saved_cpu%savu, current_state%savu, "savu")
    call cmp_field(saved_cpu%savv, current_state%savv, "savv")
    call cmp_field(saved_cpu%savw, current_state%savw, "savw")
    call cmp_field(saved_cpu%vis_coefficient, current_state%vis_coefficient, "vis_coefficient")
    call cmp_field(saved_cpu%diff_coefficient, current_state%diff_coefficient, "diff_coefficient")
    call cmp_field(saved_cpu%dis, current_state%dis, "dis")
    call cmp_field(saved_cpu%dis_th, current_state%dis_th, "dis_th")
    if (allocated(current_state%q)) then
      do n=1, size(current_state%q)
        call cmp_field(saved_cpu%q(n), current_state%q(n), "q"//trim(conv_to_string(n)))
        call cmp_field(saved_cpu%zq(n), current_state%zq(n), "zq"//trim(conv_to_string(n)))
        call cmp_field(saved_cpu%sq(n), current_state%sq(n), "sq"//trim(conv_to_string(n)))
      end do
    end if
    if (allocated(current_state%tracer)) then
      do n=1, size(current_state%tracer)
        call cmp_field(saved_cpu%tracer(n), current_state%tracer(n), "tracer"//trim(conv_to_string(n)))
        call cmp_field(saved_cpu%ztracer(n), current_state%ztracer(n), "ztracer"//trim(conv_to_string(n)))
        call cmp_field(saved_cpu%stracer(n), current_state%stracer(n), "stracer"//trim(conv_to_string(n)))
      end do
    end if
    associate(a => saved_cpu%global_grid%configuration%vertical, b => current_state%global_grid%configuration%vertical)
      call cmp_1d(a%olubar, b%olubar, "olubar")
      call cmp_1d(a%olzubar, b%olzubar, "olzubar")
      call cmp_1d(a%olvbar, b%olvbar, "olvbar")
      call cmp_1d(a%olzvbar, b%olzvbar, "olzvbar")
      call cmp_1d(a%olthbar, b%olthbar, "olthbar")
      call cmp_1d(a%olzthbar, b%olzthbar, "olzthbar")
      call cmp_2d(a%olqbar, b%olqbar, "olqbar")
      call cmp_2d(a%olzqbar, b%olzqbar, "olzqbar")
    end associate
    call cmp_scalar(saved_cpu%local_divmax, current_state%local_divmax, "local_divmax")
    call cmp_scalar(saved_cpu%global_divmax, current_state%global_divmax, "global_divmax")
    call cmp_scalar(saved_cpu%cvis, current_state%cvis, "cvis")
    call cmp_scalar(saved_cpu%cvel, current_state%cvel, "cvel")
    call cmp_scalar(saved_cpu%cvel_x, current_state%cvel_x, "cvel_x")
    call cmp_scalar(saved_cpu%cvel_y, current_state%cvel_y, "cvel_y")
    call cmp_scalar(saved_cpu%cvel_z, current_state%cvel_z, "cvel_z")
    call cmp_scalar(saved_cpu%local_zumin, current_state%local_zumin, "local_zumin")
    call cmp_scalar(saved_cpu%local_zumax, current_state%local_zumax, "local_zumax")
    call cmp_scalar(saved_cpu%local_zvmin, current_state%local_zvmin, "local_zvmin")
    call cmp_scalar(saved_cpu%local_zvmax, current_state%local_zvmax, "local_zvmax")
    call cmp_scalar(saved_cpu%local_cvel_z, current_state%local_cvel_z, "local_cvel_z")
    call cmp_scalar(saved_cpu%dtm_new, current_state%dtm_new, "dtm_new")
    call cmp_scalar(saved_cpu%dtm, current_state%dtm, "dtm")
    call cmp_scalar(saved_cpu%surface_temperature_flux, current_state%surface_temperature_flux, "surface_temperature_flux")
    call cmp_scalar(saved_cpu%surface_vapour_flux, current_state%surface_vapour_flux, "surface_vapour_flux")
    call cmp_scalar(saved_cpu%theta_surf, current_state%theta_surf, "theta_surf")
    call cmp_scalar(saved_cpu%fbuoy, current_state%fbuoy, "fbuoy")
    call cmp_scalar(saved_cpu%cmbc, current_state%cmbc, "cmbc")
    call cmp_scalar(saved_cpu%ugal, current_state%ugal, "ugal")
    call cmp_scalar(saved_cpu%vgal, current_state%vgal, "vgal")
    if (allocated(current_state%abswmax)) call cmp_1d(saved_cpu%abswmax, current_state%abswmax, "abswmax")
    if (do_print) print "(a,i8,1x,a,a,i4,a,es10.3)", "TWIN ", cur_step, trim(name), " nfields_diff=", nfields_diff, &
         " worst_rel=", worst_rel
    if (keep_cpu) call assign_state(current_state, saved_cpu)
  end subroutine twin_after_gpu

  subroutine report(field, maxabs, ref, ndiff, nover)
    character(len=*), intent(in) :: field
    real(kind=DEFAULT_PRECISION), intent(in) :: maxabs, ref
    integer, intent(in) :: ndiff, nover
    real(kind=DEFAULT_PRECISION) :: rel

    if (ndiff == 0) return
    nfields_diff=nfields_diff+1
    rel=maxabs/max(ref, tiny(ref))
    worst_rel=max(worst_rel, rel)
    if (do_print) print "(a,i8,1x,a,1x,a,a,es10.3,a,es10.3,a,es10.3,a,i9,a,i9)", "TWIN ", cur_step, trim(cur_name), &
         trim(field), " maxabs=", maxabs, " ref=", ref, " rel=", rel, " ndiff=", ndiff, " nover=", nover
  end subroutine report

  subroutine cmp_field(a, b, field)
    type(prognostic_field_type), intent(in) :: a, b
    character(len=*), intent(in) :: field

    if (allocated(a%data) .neqv. allocated(b%data)) then
      if (do_print) print *, "TWIN ", cur_step, trim(cur_name), " ", trim(field), " allocated on one side only"
      nfields_diff=nfields_diff+1
      return
    end if
    if (.not. allocated(a%data)) return
    call cmp_3d(a%data, b%data, field)
  end subroutine cmp_field

  subroutine cmp_3d(a, b, field)
    real(kind=FIELD_PRECISION), dimension(:,:,:), intent(in) :: b
    real(kind=FIELD_PRECISION), dimension(:,:,:), intent(in) :: a
    character(len=*), intent(in) :: field
    if (any(shape(a) /= shape(b))) then
      if (do_print) print *, "TWIN ", cur_step, trim(cur_name), " ", trim(field), " shape differs"
      nfields_diff=nfields_diff+1
      return
    end if
    call report(field, real(maxval(abs(a-b)), kind=DEFAULT_PRECISION), real(maxval(abs(a)), kind=DEFAULT_PRECISION), &
         count(a /= b), count(real(abs(a-b), kind=DEFAULT_PRECISION) > &
         nover_tol*real(maxval(abs(a)), kind=DEFAULT_PRECISION)))
    if (where_on .and. do_print .and. any(a /= b)) call where_3d(a, b, field)
  end subroutine cmp_3d

  !> twin_where=.true.: counts of differing points by region and the first few points (k, j, i; cpu, gpu)
  subroutine where_3d(a, b, field)
    real(kind=FIELD_PRECISION), dimension(:,:,:), intent(in) :: a, b
    character(len=*), intent(in) :: field
    integer :: i, j, k, nz, ny, nx, nhalo, nk1, nktop, nint, nshown
    logical :: halo
    nz=size(a, 1); ny=size(a, 2); nx=size(a, 3)
    nhalo=0; nk1=0; nktop=0; nint=0; nshown=0
    do i=1, nx
      do j=1, ny
        halo=j <= hy .or. j > ny-hy .or. i <= hx .or. i > nx-hx
        do k=1, nz
          if (a(k,j,i) /= b(k,j,i)) then
            if (halo) then
              nhalo=nhalo+1
            else if (k == 1) then
              nk1=nk1+1
            else if (k == nz) then
              nktop=nktop+1
            else
              nint=nint+1
              if (nshown < 5) then
                nshown=nshown+1
                print "(a,i8,1x,a,1x,a,a,3i5,2es14.6)", "TWINWHERE ", cur_step, trim(cur_name), trim(field), &
                     " interior k,j,i=", k, j, i, a(k,j,i), b(k,j,i)
              end if
            end if
          end if
        end do
      end do
    end do
    print "(a,i8,1x,a,1x,a,a,i9,a,i9,a,i9,a,i9)", "TWINWHERE ", cur_step, trim(cur_name), trim(field), &
         " halo_columns=", nhalo, " k1=", nk1, " ktop=", nktop, " interior=", nint
  end subroutine where_3d

  subroutine cmp_2d(a, b, field)
    real(kind=DEFAULT_PRECISION), dimension(:,:), allocatable, intent(in) :: a, b
    character(len=*), intent(in) :: field
    if (.not. (allocated(a) .and. allocated(b))) return
    call report(field, maxval(abs(a-b)), maxval(abs(a)), count(a /= b), count(abs(a-b) > nover_tol*maxval(abs(a))))
  end subroutine cmp_2d

  subroutine cmp_1d(a, b, field)
    real(kind=DEFAULT_PRECISION), dimension(:), allocatable, intent(in) :: a, b
    character(len=*), intent(in) :: field
    if (.not. (allocated(a) .and. allocated(b))) return
    call report(field, maxval(abs(a-b)), maxval(abs(a)), count(a /= b), count(abs(a-b) > nover_tol*maxval(abs(a))))
  end subroutine cmp_1d

  subroutine cmp_scalar(a, b, field)
    real(kind=DEFAULT_PRECISION), intent(in) :: a, b
    character(len=*), intent(in) :: field
    integer :: nd
    nd=0
    if (a /= b) nd=1
    call report(field, abs(a-b), abs(a), nd, merge(1, 0, abs(a-b) > nover_tol*abs(a)))
  end subroutine cmp_scalar
end module twin_mod
