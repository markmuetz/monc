!> Test-only stand-in for model_core's registry_mod: fftsolver.F90 needs only is_component_enabled.
!! (registry.F90 does not compile with nvfortran 25.7: procedure-pointer type mismatches; that is for the
!! dynamics port to fix.)
module registry_mod
  use optionsdatabase_mod, only : options_has_key, options_get_logical
  use collections_mod, only : hashmap_type
  implicit none
  public is_component_enabled
contains
  logical function is_component_enabled(options_database, component_name)
    type(hashmap_type), intent(inout) :: options_database
    character(len=*), intent(in) :: component_name
    is_component_enabled = .true.
  end function is_component_enabled
end module registry_mod
