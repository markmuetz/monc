!> Minimal stand-in for the UM vectlib routines used by CASIM (casim_moments_mod). MONC does not provide the UM
!! vectlib; these elementwise versions were written for the GPU port. They are reached only by CASIM's
!! single-moment Wilson-Ballard path (l_kfsm, option 11111), which the MONC test cases do not use.
module vectlib_mod
  use, intrinsic :: iso_c_binding, only : c_double
  implicit none
  private
  public powr_v, oneover_v, exp_v
contains
  !> z = x**p elementwise
  subroutine powr_v(n, x, p, z)
    !$acc routine seq
    integer, intent(in) :: n
    real(c_double), intent(in) :: x(n), p
    real(c_double), intent(out) :: z(n)
    z(1:n) = x(1:n)**p
  end subroutine powr_v
  !> z = 1/x elementwise
  subroutine oneover_v(n, x, z)
    !$acc routine seq
    integer, intent(in) :: n
    real(c_double), intent(in) :: x(n)
    real(c_double), intent(out) :: z(n)
    z(1:n) = 1.0_c_double/x(1:n)
  end subroutine oneover_v
  !> z = exp(x) elementwise
  subroutine exp_v(n, x, z)
    !$acc routine seq
    integer, intent(in) :: n
    real(c_double), intent(in) :: x(n)
    real(c_double), intent(out) :: z(n)
    z(1:n) = exp(x(1:n))
  end subroutine exp_v
end module vectlib_mod
