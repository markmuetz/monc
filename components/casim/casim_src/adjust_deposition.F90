module adjust_deposition
  ! As in Harrington et al. 1995 move some of the depositional
  ! growth on ice into the snow category

  use variable_precision, only: wp
  use mphys_parameters, only: DImax, snow_params, ice_params
  use distributions, only: dist_lambda
  use process_routines, only: process_rate, i_idep, i_sdep, i_saut

  implicit none

  character(len=*), parameter, private :: ModuleName='ADJUST_DEPOSITION'

  private

  public adjust_dep
contains

  subroutine adjust_dep(ixy_inner, nz, l_Tcold, procs)
    ! only grow ice which is not autoconverted to
    ! snow, c.f. Harrington et al (1995)
    ! This assumes that mu_ice==0, so the fraction becomes
    ! P(mu+2, lambda*DImax) (see Abramowitz & Stegun 6.5.13)

    USE yomhook, ONLY: lhook, dr_hook
    USE parkind1, ONLY: jprb, jpim

    !$acc routine seq
    implicit none

    ! Subroutine arguments

    integer, intent(in) :: ixy_inner  ! GPU port: column slot of the distribution workspaces
    integer, intent(in) :: nz
    logical, intent(in) :: l_Tcold(:)
    real(wp), intent(inout), target :: procs(:,:,:)

    ! local variables

    !type(process_rate), pointer :: ice_dep, snow_dep, ice_aut
    real(wp) :: lam, frac, dmass

    integer :: k

    character(len=*), parameter :: RoutineName='ADJUST_DEP'

    INTEGER(KIND=jpim), PARAMETER :: zhook_in  = 0
    INTEGER(KIND=jpim), PARAMETER :: zhook_out = 1
    REAL(KIND=jprb)               :: zhook_handle

    !--------------------------------------------------------------------------
    ! End of header, no more declarations beyond here
    !--------------------------------------------------------------------------
    IF (lhook) CALL dr_hook(ModuleName//':'//RoutineName,zhook_in,zhook_handle)

    do k = 1, nz
       if (l_Tcold(k)) then
          if (procs(k, ice_params%i_1m, i_saut%id) > 0) then
             lam=dist_lambda(k,ice_params%id, ixy_inner)
             frac=1.0-exp(-lam*DImax)*(1.0+lam*DImax)
             dmass=frac*procs(k, ice_params%i_1m, i_idep%id)

             procs(k, ice_params%i_1m, i_idep%id)= &
                  procs(k, ice_params%i_1m, i_idep%id)-dmass
             procs(k, snow_params%i_1m,i_sdep%id)= &
                  procs(k, snow_params%i_1m,i_sdep%id)+dmass
          end if
       end if
    enddo

    IF (lhook) CALL dr_hook(ModuleName//':'//RoutineName,zhook_out,zhook_handle)

  end subroutine adjust_dep
end module adjust_deposition
