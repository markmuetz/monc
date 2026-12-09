!> Minimal stand-in for the UM print manager, needed only so that CASIM's hail_diag_fast_mod compiles in MONC
!! (it imports umPrint and umMessage but does not call them). Written for the GPU port.
module umPrintMgr
  implicit none
  private
  character(len=1024), public :: umMessage = ""
  public umPrint
contains
  subroutine umPrint(line, src)
    character(len=*), intent(in) :: line
    character(len=*), intent(in), optional :: src
    write(*, "(a)") trim(line)
  end subroutine umPrint
end module umPrintMgr
