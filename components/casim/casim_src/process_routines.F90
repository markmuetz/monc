module process_routines
  use variable_precision, only: wp
  use type_process, only: process_name, process_rate
  use mphys_parameters, only: hydro_params, ZERO_REAL_WP

  implicit none

  character(len=*), parameter, private :: ModuleName='PROCESS_ROUTINES'

  ! NB These ids are now overwritten in mphys_switches to only allocate those
  ! that are needed given namelist switches
  type(process_name) :: i_cond  = process_name(0, 1, 'pcond', on=.false.)
  !$acc declare create(i_cond)  ! GPU port
  type(process_name) :: i_praut = process_name(0, 2, 'praut', on=.false.)
  !$acc declare create(i_praut)  ! GPU port
  type(process_name) :: i_pracw = process_name(0, 3, 'pracw', on=.false.)
  !$acc declare create(i_pracw)  ! GPU port
  type(process_name) :: i_pracr = process_name(0, 4, 'pracr', on=.false.)
  !$acc declare create(i_pracr)  ! GPU port
  type(process_name) :: i_prevp = process_name(0, 5, 'prevp', on=.false.)
  !$acc declare create(i_prevp)  ! GPU port
  type(process_name) :: i_psedl = process_name(0, 6, 'psedl', on=.false.)
  !$acc declare create(i_psedl)  ! GPU port
  type(process_name) :: i_psedr = process_name(0, 7, 'psedr', on=.false.)
  !$acc declare create(i_psedr)  ! GPU port
  type(process_name) :: i_tidy  = process_name(0, 8, 'ptidy', on=.false.)
  type(process_name) :: i_tidy2 = process_name(0, 9, 'ptidy2', on=.false.)
  !$acc declare create(i_tidy2)  ! GPU port
  type(process_name) :: i_inuc  = process_name(0, 10, 'pinuc', on=.false.)
  !$acc declare create(i_inuc)  ! GPU port
  type(process_name) :: i_idep  = process_name(0, 11, 'pidep', on=.false.)
  !$acc declare create(i_idep)  ! GPU port
  type(process_name) :: i_iacw  = process_name(0, 12, 'piacw', on=.false.)
  !$acc declare create(i_iacw)  ! GPU port
  type(process_name) :: i_saut  = process_name(0, 13, 'psaut', on=.false.)
  !$acc declare create(i_saut)  ! GPU port
  type(process_name) :: i_sdep  = process_name(0, 14, 'psdep', on=.false.)
  !$acc declare create(i_sdep)  ! GPU port
  type(process_name) :: i_sacw  = process_name(0, 15, 'psacw', on=.false.)
  !$acc declare create(i_sacw)  ! GPU port
  type(process_name) :: i_gdep  = process_name(0, 16, 'pgdep', on=.false.)
  !$acc declare create(i_gdep)  ! GPU port
  type(process_name) :: i_pseds = process_name(0, 17, 'pseds', on=.false.)
  !$acc declare create(i_pseds)  ! GPU port
  type(process_name) :: i_psedi = process_name(0, 18, 'psedi', on=.false.)
  !$acc declare create(i_psedi)  ! GPU port
  type(process_name) :: i_psedg = process_name(0, 19, 'psedg', on=.false.)
  !$acc declare create(i_psedg)  ! GPU port
  type(process_name) :: i_saci  = process_name(0, 20, 'psaci', on=.false.)
  !$acc declare create(i_saci)  ! GPU port
  type(process_name) :: i_raci  = process_name(0, 21, 'praci', on=.false.)
  !$acc declare create(i_raci)  ! GPU port
  type(process_name) :: i_sacr  = process_name(0, 22, 'psacr', on=.false.)
  !$acc declare create(i_sacr)  ! GPU port
  type(process_name) :: i_gacr  = process_name(0, 23, 'pgacr', on=.false.)
  !$acc declare create(i_gacr)  ! GPU port
  type(process_name) :: i_gacw  = process_name(0, 24, 'pgacw', on=.false.)
  !$acc declare create(i_gacw)  ! GPU port
  type(process_name) :: i_gaci  = process_name(0, 25, 'pgaci', on=.false.)
  !$acc declare create(i_gaci)  ! GPU port
  type(process_name) :: i_gacs  = process_name(0, 26, 'pgacs', on=.false.)
  !$acc declare create(i_gacs)  ! GPU port
  type(process_name) :: i_iagg  = process_name(0, 27, 'piagg', on=.false.)
  !$acc declare create(i_iagg)  ! GPU port
  type(process_name) :: i_sagg  = process_name(0, 28, 'psagg', on=.false.)
  !$acc declare create(i_sagg)  ! GPU port
  type(process_name) :: i_gagg  = process_name(0, 29, 'pgagg', on=.false.)
  !$acc declare create(i_gagg)  ! GPU port
  type(process_name) :: i_sbrk  = process_name(0, 30, 'psbrk', on=.false.)
  !$acc declare create(i_sbrk)  ! GPU port
  type(process_name) :: i_gshd  = process_name(0, 31, 'pgshd', on=.false.)
  !$acc declare create(i_gshd)  ! GPU port
  type(process_name) :: i_ihal  = process_name(0, 32, 'pihal', on=.false.)
  !$acc declare create(i_ihal)  ! GPU port
  type(process_name) :: i_smlt  = process_name(0, 33, 'psmlt', on=.false.)
  !$acc declare create(i_smlt)  ! GPU port
  type(process_name) :: i_gmlt  = process_name(0, 34, 'pgmlt', on=.false.)
  !$acc declare create(i_gmlt)  ! GPU port
  type(process_name) :: i_homr  = process_name(0, 35, 'phomr', on=.false.)
  !$acc declare create(i_homr)  ! GPU port
  type(process_name) :: i_homc  = process_name(0, 36, 'phomc', on=.false.)
  !$acc declare create(i_homc)  ! GPU port
  type(process_name) :: i_ssub  = process_name(0, 37, 'pssub', on=.false.)
  !$acc declare create(i_ssub)  ! GPU port
  type(process_name) :: i_gsub  = process_name(0, 38, 'pgsub', on=.false.)
  !$acc declare create(i_gsub)  ! GPU port
  type(process_name) :: i_isub  = process_name(0, 39, 'pisub', on=.false.)
  !$acc declare create(i_isub)  ! GPU port
  type(process_name) :: i_imlt  = process_name(0, 40, 'pimlt', on=.false.)
  !$acc declare create(i_imlt)  ! GPU port
  type(process_name) :: i_iics  = process_name(0, 41, 'piics', on=.false.)
  !$acc declare create(i_iics)  ! GPU port
  type(process_name) :: i_idps  = process_name(0, 42, 'pidps', on=.false.)
  !$acc declare create(i_idps)  ! GPU port
  ! aerosol processes
  type(process_name)  :: i_aact  = process_name(0, 101, 'aact', on=.false.)
  !$acc declare create(i_aact)  ! GPU port
  type(process_name)  :: i_aaut  = process_name(0, 102, 'aaut', on=.false.)
  !$acc declare create(i_aaut)  ! GPU port
  type(process_name)  :: i_aacw  = process_name(0, 103, 'aacw', on=.false.)
  !$acc declare create(i_aacw)  ! GPU port
  type(process_name)  :: i_aevp  = process_name(0, 104, 'aevp', on=.false.)
  type(process_name)  :: i_asedr = process_name(0, 105, 'asedr', on=.false.)
  !$acc declare create(i_asedr)  ! GPU port
  type(process_name)  :: i_arevp = process_name(0, 106, 'arevp', on=.false.)
  !$acc declare create(i_arevp)  ! GPU port
  type(process_name)  :: i_asedl = process_name(0, 107, 'asedl', on=.false.)
  !$acc declare create(i_asedl)  ! GPU port
  !... additional tidying processes (Need to sort out location for these)
  type(process_name)  :: i_atidy = process_name(0, 108, 'atidy', on=.false.)
  type(process_name)  :: i_atidy2 = process_name(0, 109, 'atidy2', on=.false.)
  !$acc declare create(i_atidy2)  ! GPU port
  !... ice related processes
  type(process_name)  :: i_dnuc  = process_name(0, 110, 'dnuc', on=.false.)
  !$acc declare create(i_dnuc)  ! GPU port
  type(process_name)  :: i_dsub  = process_name(0, 111, 'dsub', on=.false.)
  !$acc declare create(i_dsub)  ! GPU port
  type(process_name)  :: i_dsedi = process_name(0, 112, 'dsedi', on=.false.)
  !$acc declare create(i_dsedi)  ! GPU port
  type(process_name)  :: i_dseds = process_name(0, 113, 'dseds', on=.false.)
  !$acc declare create(i_dseds)  ! GPU port
  type(process_name)  :: i_dsedg = process_name(0, 114, 'dsedg', on=.false.)
  !$acc declare create(i_dsedg)  ! GPU port
  type(process_name)  :: i_dssub  = process_name(0, 115, 'dssub', on=.false.)
  !$acc declare create(i_dssub)  ! GPU port
  type(process_name)  :: i_dgsub  = process_name(0, 116, 'dgsub', on=.false.)
  !$acc declare create(i_dgsub)  ! GPU port
  type(process_name)  :: i_dhomc  = process_name(0, 117, 'dhomc', on=.false.)
  !$acc declare create(i_dhomc)  ! GPU port
  type(process_name)  :: i_dhomr  = process_name(0, 118, 'dhomr', on=.false.)
  !$acc declare create(i_dhomr)  ! GPU port
  type(process_name)  :: i_dimlt  = process_name(0, 119, 'dimlt', on=.false.)
  !$acc declare create(i_dimlt)  ! GPU port
  type(process_name)  :: i_dsmlt  = process_name(0, 120, 'dsmlt', on=.false.)
  !$acc declare create(i_dsmlt)  ! GPU port
  type(process_name)  :: i_dgmlt  = process_name(0, 121, 'dgmlt', on=.false.)
  !$acc declare create(i_dgmlt)  ! GPU port
  type(process_name)  :: i_diacw  = process_name(0, 122, 'diacw', on=.false.)
  !$acc declare create(i_diacw)  ! GPU port
  type(process_name)  :: i_dsacw  = process_name(0, 123, 'dsacw', on=.false.)
  !$acc declare create(i_dsacw)  ! GPU port
  type(process_name)  :: i_dgacw  = process_name(0, 124, 'dgacw', on=.false.)
  !$acc declare create(i_dgacw)  ! GPU port
  type(process_name)  :: i_dsacr  = process_name(0, 125, 'dsacr', on=.false.)
  !$acc declare create(i_dsacr)  ! GPU port
  type(process_name)  :: i_dgacr  = process_name(0, 126, 'dgacr', on=.false.)
  !$acc declare create(i_dgacr)  ! GPU port
  type(process_name)  :: i_draci  = process_name(0, 127, 'draci', on=.false.)
  !$acc declare create(i_draci)  ! GPU port

contains
  ! GPU port sync begin (generated by gen_declares.py)
  subroutine casim_sync_process_routines()
    ! GPU port: copy this module's variables read in device code to the device
    !$acc update device(i_aact)
    !$acc update device(i_aacw)
    !$acc update device(i_aaut)
    !$acc update device(i_arevp)
    !$acc update device(i_asedl)
    !$acc update device(i_asedr)
    !$acc update device(i_atidy2)
    !$acc update device(i_cond)
    !$acc update device(i_dgacr)
    !$acc update device(i_dgacw)
    !$acc update device(i_dgmlt)
    !$acc update device(i_dgsub)
    !$acc update device(i_dhomc)
    !$acc update device(i_dhomr)
    !$acc update device(i_diacw)
    !$acc update device(i_dimlt)
    !$acc update device(i_dnuc)
    !$acc update device(i_draci)
    !$acc update device(i_dsacr)
    !$acc update device(i_dsacw)
    !$acc update device(i_dsedg)
    !$acc update device(i_dsedi)
    !$acc update device(i_dseds)
    !$acc update device(i_dsmlt)
    !$acc update device(i_dssub)
    !$acc update device(i_dsub)
    !$acc update device(i_gaci)
    !$acc update device(i_gacr)
    !$acc update device(i_gacs)
    !$acc update device(i_gacw)
    !$acc update device(i_gagg)
    !$acc update device(i_gdep)
    !$acc update device(i_gmlt)
    !$acc update device(i_gshd)
    !$acc update device(i_gsub)
    !$acc update device(i_homc)
    !$acc update device(i_homr)
    !$acc update device(i_iacw)
    !$acc update device(i_iagg)
    !$acc update device(i_idep)
    !$acc update device(i_idps)
    !$acc update device(i_ihal)
    !$acc update device(i_iics)
    !$acc update device(i_imlt)
    !$acc update device(i_inuc)
    !$acc update device(i_isub)
    !$acc update device(i_pracr)
    !$acc update device(i_pracw)
    !$acc update device(i_praut)
    !$acc update device(i_prevp)
    !$acc update device(i_psedg)
    !$acc update device(i_psedi)
    !$acc update device(i_psedl)
    !$acc update device(i_psedr)
    !$acc update device(i_pseds)
    !$acc update device(i_raci)
    !$acc update device(i_saci)
    !$acc update device(i_sacr)
    !$acc update device(i_sacw)
    !$acc update device(i_sagg)
    !$acc update device(i_saut)
    !$acc update device(i_sbrk)
    !$acc update device(i_sdep)
    !$acc update device(i_smlt)
    !$acc update device(i_ssub)
    !$acc update device(i_tidy2)
  end subroutine casim_sync_process_routines
  ! GPU port sync end

  ! Allocate space to store the microphysical process rates
  subroutine allocate_procs(nxy_inner, procs, nz, nprocs, ntotalq)

    USE yomhook, ONLY: lhook, dr_hook
    USE parkind1, ONLY: jprb, jpim

    implicit none

    character(len=*), parameter :: RoutineName='ALLOCATE_PROCS'

    integer, intent(in) :: nxy_inner
    real(wp), intent(inout) :: procs(:,:,:,:)
    integer, intent(in) :: nz      ! number of height levels
    integer, intent(in) :: nprocs  ! number of physical processes
    integer, intent(in) :: ntotalq ! number of q or aerosol fields

    integer :: iproc, iq, ixy

    INTEGER(KIND=jpim), PARAMETER :: zhook_in  = 0
    INTEGER(KIND=jpim), PARAMETER :: zhook_out = 1
    REAL(KIND=jprb)               :: zhook_handle

    !--------------------------------------------------------------------------
    ! End of header, no more declarations beyond here
    !--------------------------------------------------------------------------
    IF (lhook) CALL dr_hook(ModuleName//':'//RoutineName,zhook_in,zhook_handle)

    ! GPU port: procs is a plain array procs(nz, ntotalq, nprocs, nxy_inner), allocated by the caller
    ! (was one allocatable column_data(nz) per (iq, iproc, ixy) element of a type(process_rate) array)
    do ixy=1, nxy_inner
       call zero_procs(procs(:,:,:,ixy))
    end do

    !  call zero_procs(procs)

     IF (lhook) CALL dr_hook(ModuleName//':'//RoutineName,zhook_out,zhook_handle)

   end subroutine allocate_procs

  subroutine zero_procs(procs, iprocs)

    USE yomhook, ONLY: lhook, dr_hook
    USE parkind1, ONLY: jprb, jpim

    !$acc routine seq
    implicit none

    character(len=*), parameter :: RoutineName='ZERO_PROCS'

    real(wp), intent(inout) :: procs(:,:,:)
    type(process_name), intent(in), optional :: iprocs(:)

    integer :: iproc, nproc, iq, i
    integer :: lb1, lb2, ub1, ub2

    INTEGER(KIND=jpim), PARAMETER :: zhook_in  = 0
    INTEGER(KIND=jpim), PARAMETER :: zhook_out = 1
    REAL(KIND=jprb)               :: zhook_handle

    !--------------------------------------------------------------------------
    ! End of header, no more declarations beyond here
    !--------------------------------------------------------------------------
    IF (lhook) CALL dr_hook(ModuleName//':'//RoutineName,zhook_in,zhook_handle)

    ! GPU port: procs(k, iq, iproc): species are dimension 2, processes dimension 3
    lb1=lbound(procs,2)
    ub1=ubound(procs,2)

    if(present(iprocs)) then
       nproc = size(iprocs)
       do i = 1, nproc
          iproc = iprocs(i)%id
          do iq=lb1,ub1
             procs(:, iq,iproc)=0.0
          enddo
       enddo
    else
       lb2=lbound(procs,3)
       ub2=ubound(procs,3)
       do iproc=lb2, ub2
          do iq=lb1,ub1
             procs(:, iq,iproc)=0.0
          end do
       end do
    endif
    IF (lhook) CALL dr_hook(ModuleName//':'//RoutineName,zhook_out,zhook_handle)

  end subroutine zero_procs


  subroutine deallocate_procs(nxy_inner, procs)

    USE yomhook, ONLY: lhook, dr_hook
    USE parkind1, ONLY: jprb, jpim

    implicit none

    character(len=*), parameter :: RoutineName='DEALLOCATE_PROCS'

    integer, intent(in) :: nxy_inner
    real(wp), intent(inout) :: procs(:,:,:,:)

    integer :: iproc, iq, ixy

    INTEGER(KIND=jpim), PARAMETER :: zhook_in  = 0
    INTEGER(KIND=jpim), PARAMETER :: zhook_out = 1
    REAL(KIND=jprb)               :: zhook_handle

    !--------------------------------------------------------------------------
    ! End of header, no more declarations beyond here
    !--------------------------------------------------------------------------
    IF (lhook) CALL dr_hook(ModuleName//':'//RoutineName,zhook_in,zhook_handle)

    ! GPU port: procs is a plain array, deallocated by the caller; nothing to free per element

    IF (lhook) CALL dr_hook(ModuleName//':'//RoutineName,zhook_out,zhook_handle)

  end subroutine deallocate_procs
end module process_routines
