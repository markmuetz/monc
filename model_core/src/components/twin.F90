!> In-process twin test for the GPU port.
!!
!! For one component: save the whole model state, run the CPU callback, keep its result, restore the saved state,
!! run the whole-field kernel, and compare the two results field by field. Then continue from the CPU result
!! (twin_keep=cpu, default) so every component is judged on the reference trajectory, or from the kernel result
!! (twin_keep=gpu). The saved copies are intrinsic deep copies of model_state_type, so all allocatable arrays in
!! the state are restored; module state of components is not (kernels keep their own).
!!
!! Output, one line per field that differs (rank 0 of MONC only, every twin_print_every steps):
!!   TWIN <step> <component> <field> maxabs=<max|cpu-gpu|> ref=<max|cpu|> rel=<maxabs/ref> ndiff=<points differing>
!! and a summary line "TWIN <step> <component> nfields_diff=<n> worst_rel=<r>".
module twin_mod
  use datadefn_mod, only : DEFAULT_PRECISION, STRING_LENGTH, FIELD_PRECISION
  use state_mod, only : model_state_type
  use prognostics_mod, only : prognostic_field_type
  use collections_mod, only : hashmap_type
  use optionsdatabase_mod, only : options_has_key, options_get_string, options_get_integer
  use conversions_mod, only : conv_to_string
  implicit none

#ifndef TEST_MODE
  private
#endif

  type(model_state_type), save :: saved_in, saved_cpu
  logical, save :: keep_cpu=.true.
  integer, save :: print_every=1
  real(kind=DEFAULT_PRECISION), save :: worst_rel
  integer, save :: nfields_diff
  character(len=STRING_LENGTH), save :: cur_name
  integer, save :: cur_step
  logical, save :: do_print

  public init_twin, twin_begin, twin_after_cpu, twin_after_gpu
contains

  subroutine init_twin(options_database)
    type(hashmap_type), intent(inout) :: options_database

    if (options_has_key(options_database, "twin_keep")) &
         keep_cpu=trim(options_get_string(options_database, "twin_keep")) /= "gpu"
    if (options_has_key(options_database, "twin_print_every")) &
         print_every=options_get_integer(options_database, "twin_print_every")
  end subroutine init_twin

  !> Before the CPU callback: save the input state
  subroutine twin_begin(current_state)
    type(model_state_type), intent(inout) :: current_state
    !$acc wait
    saved_in=current_state
  end subroutine twin_begin

  !> After the CPU callback: keep its result and restore the input
  subroutine twin_after_cpu(current_state)
    type(model_state_type), intent(inout) :: current_state
    saved_cpu=current_state
    current_state=saved_in
  end subroutine twin_after_cpu

  !> After the kernel: compare, then continue from the CPU or the kernel result
  subroutine twin_after_gpu(current_state, name)
    type(model_state_type), intent(inout) :: current_state
    character(len=*), intent(in) :: name
    integer :: n

    !$acc wait
    cur_name=name
    cur_step=current_state%timestep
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
    if (keep_cpu) current_state=saved_cpu
  end subroutine twin_after_gpu

  subroutine report(field, maxabs, ref, ndiff)
    character(len=*), intent(in) :: field
    real(kind=DEFAULT_PRECISION), intent(in) :: maxabs, ref
    integer, intent(in) :: ndiff
    real(kind=DEFAULT_PRECISION) :: rel

    if (ndiff == 0) return
    nfields_diff=nfields_diff+1
    rel=maxabs/max(ref, tiny(ref))
    worst_rel=max(worst_rel, rel)
    if (do_print) print "(a,i8,1x,a,1x,a,a,es10.3,a,es10.3,a,es10.3,a,i9)", "TWIN ", cur_step, trim(cur_name), &
         trim(field), " maxabs=", maxabs, " ref=", ref, " rel=", rel, " ndiff=", ndiff
  end subroutine report

  subroutine cmp_field(a, b, field)
    type(prognostic_field_type), intent(in) :: a, b
    character(len=*), intent(in) :: field

    if (.not. (allocated(a%data) .and. allocated(b%data))) return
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
         count(a /= b))
  end subroutine cmp_3d

  subroutine cmp_2d(a, b, field)
    real(kind=DEFAULT_PRECISION), dimension(:,:), allocatable, intent(in) :: a, b
    character(len=*), intent(in) :: field
    if (.not. (allocated(a) .and. allocated(b))) return
    call report(field, maxval(abs(a-b)), maxval(abs(a)), count(a /= b))
  end subroutine cmp_2d

  subroutine cmp_1d(a, b, field)
    real(kind=DEFAULT_PRECISION), dimension(:), allocatable, intent(in) :: a, b
    character(len=*), intent(in) :: field
    if (.not. (allocated(a) .and. allocated(b))) return
    call report(field, maxval(abs(a-b)), maxval(abs(a)), count(a /= b))
  end subroutine cmp_1d

  subroutine cmp_scalar(a, b, field)
    real(kind=DEFAULT_PRECISION), intent(in) :: a, b
    character(len=*), intent(in) :: field
    integer :: nd
    nd=0
    if (a /= b) nd=1
    call report(field, abs(a-b), abs(a), nd)
  end subroutine cmp_scalar
end module twin_mod
