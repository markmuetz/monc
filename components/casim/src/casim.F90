!> Implimentation of CASIM microphysics
module casim_mod
  use datadefn_mod, only : DEFAULT_PRECISION, FIELD_PRECISION
  use monc_component_mod, only : component_descriptor_type, &
       COMPONENT_ARRAY_FIELD_TYPE, COMPONENT_DOUBLE_DATA_TYPE, &
       component_field_value_type, component_field_information_type
  use state_mod, only : FORWARD_STEPPING, model_state_type
  use grids_mod, only : Z_INDEX, Y_INDEX, X_INDEX
  use science_constants_mod
  use q_indices_mod, only: get_q_index, standard_q_names
  use optionsdatabase_mod, only : options_get_real, options_get_logical, options_get_integer
  use logging_mod, only : LOG_WARN, LOG_INFO, LOG_ERROR, log_master_log
  use registry_mod, only : is_component_enabled
  ! GPU port: whole-field kernel (warm rain), registered as "casim" with gpu_dispatch_mod
  use gpu_dispatch_mod, only : kernel_entry_type, register_whole_kernel
  use optionsdatabase_mod, only : options_has_key, options_get_string, options_get_array_size
  use micro_main, only : col_dg, gl_dg, casim_column_setup, casim_column_steps, microphysics_column, col_surf_cloud, &
       col_surf_rain, col_surf_snow, col_surf_graup, cw_q => qfields, cw_dq => dqfields, cw_cf => cffields, cw_tend => tend
  use passive_fields, only : set_passive_column, passive_fields_to_device, pf_w => w
  use mphys_parameters, only : nxy_alloc
  use mphys_switches, only : cs_i_qv => i_qv, cs_i_ql => i_ql, cs_i_qr => i_qr, cs_i_nl => i_nl, cs_i_nr => i_nr, &
       cs_i_qi => i_qi, cs_i_qs => i_qs, cs_i_qg => i_qg, cs_i_ni => i_ni, cs_i_ns => i_ns, cs_i_ng => i_ng, &
       cs_i_th => i_th, i_cfl, i_cfr, i_cfi, i_cfs, i_cfg, cs_l_process => l_process, l_gamma_online, &
       l_subseds_maxv, l_prf_cfrac, ntotala
  use special, only : init_gammalookup
  use casim_device_sync, only : casim_to_device
  use mphys_die, only : mphys_report_flagged
  use casim_parent_mod, only : casim_parent, parent_um
  use mphys_tidy, only : MAX_NTOTALA_GPU
  use casim_warm_pt, only : casim_warm_pt_init, casim_warm_pt_step, casim_warm_pt_counts, CASIM_PT_NCNT, pt_ndg   ! point kernels

  ! casim modules...
  use variable_precision, ONLY: wp
  use initialize, only: mphys_init
  use mphys_parameters, only: cloud_params
  use mphys_switches, only: set_mphys_switches,  &
     l_warm,                                     &
     nq_l, nq_r, nq_i, nq_s, nq_g,               &
     l_2mc, l_2mr, l_2mi, l_2ms, l_2mg,          &
     l_3mr, l_3ms, l_3mg,                        &
     soluble_modes, active_cloud, active_rain,   &
     insoluble_modes, active_ice, active_number, &
     isol, iinsol, option, aerosol_option,        &
     iopt_act, option, aerosol_option        &
     ! All process rates are read in using read_configuration
     ! routine in this component
     , l_aaut, l_aacc, l_aevp, l_ased, l_warm            &
     , l_inuc, iopt_rcrit, iopt_inuc, l_iaut, l_iacw                &
     , l_rain, l_boussinesq, diag_mu_option   &
     , l_sed_3mdiff, l_cons, l_abelshipway, l_sed_icecloud_as_1m         &
     , l_active_inarg2000, process_level, l_separate_rain, l_idep    &
     , max_step_length, max_sed_length, l_sg, l_g, l_passive        &
     , l_passive3m, l_limit_psd, l_override_checks &
     , max_mu, fix_mu, l_raci_g, l_onlycollect, l_inhom_revp &
     , l_tidy_conserve_E , l_tidy_conserve_q &
     , l_pcond & ! Condensation
     , l_praut & ! Autoconversion cloud -> rain
     , l_pracw & ! Accretion  cloud -> rain
     , l_pracr & ! aggregation of rain drops
     , l_prevp & ! evaporation of rain
     , l_psedl & ! sedimentation of cloud
     , l_psedr & ! sedimentation of rain
     , l_ptidy & ! tidying term 1
     , l_ptidy2 & ! tidying term 2
     , l_pinuc & ! ice nucleation
     , l_pidep & ! ice deposition
     , l_piacw & ! ice accreting water
     , l_psaut & ! ice autoconversion ice -> snow
     , l_psdep & ! vapour deposition onto snow
     , l_psacw & ! snow accreting water
     , l_pgdep & ! vapour deposition onto graupel
     , l_pseds & ! snow sedimentation
     , l_psedi & ! ice sedimentation
     , l_psedg & ! graupel sedimentation
     , l_psaci & ! snow accreting ice
     , l_praci & ! rain accreting ice
     , l_psacr & ! snow accreting rain
     , l_pgacr & ! graupel accreting rain
     , l_pgacw & ! graupel accreting cloud water
     , l_pgaci & ! graupel accreting ice
     , l_pgacs & ! graupel accreting snow
     , l_piagg & ! aggregation of ice particles
     , l_psagg & ! aggregation of snow particles
     , l_pgagg & ! aggregation of graupel particles
     , l_psbrk & ! break up of snow flakes
     , l_pgshd & ! shedding of liquid from graupel
     , l_pihal & ! hallet mossop
     , l_psmlt & ! snow melting
     , l_pgmlt & ! graupel melting
     , l_phomr & ! homogeneous freezing of rain
     , l_phomc & ! homogeneous freezing of cloud droplets
     , l_pssub & ! sublimation of snow
     , l_pgsub & ! sublimation of graupel
     , l_pisub & ! sublimation of ice
     , l_pimlt & ! ice melting
     ! New switches for sedimentation (these are sort-of temporary)
     , l_gamma_online & ! when true use standard vn0.3.3 sed, when false use precalced gamma
     , l_subseds_maxv & ! Use a CFL criteria based on max terminal velocity
                    ! and sed_1M_2M
     , l_sed_eulexp & ! switch for eulexp sed based on UM. Default is false
                      ! so standard casim sed used
     , cfl_vt_max & ! cfl limit for sedimentation (default = 1.0)
     , l_kfsm & ! single moment based on wilson-ballard
     , l_adjust_D0

  use mphys_constants, only: fixed_cloud_number  ! number/m**3, overrides mphys_constants value


  use micro_main, only: shipway_microphysics
  use generic_diagnostic_variables, ONLY: casdiags, allocate_diagnostic_space, &
       deallocate_diagnostic_space
  use casim_monc_dgs_space, only: casim_monc_dgs, allocate_casim_monc_dgs_space, &
       populate_casim_monc_dg

  implicit none

#ifndef TEST_MODE
  private
#endif

  REAL(wp), allocatable :: theta(:,:,:), pressure(:,:,:),  &
     dz(:,:,:), qv(:,:,:),qc(:,:,:) &
     , nc(:,:,:), qr(:,:,:), nr(:,:,:), m3r(:,:,:),rho(:,:,:) &
     , exner(:,:,:), w(:,:,:), tke(:,:,:)                               &
     , qi(:,:,:), ni(:,:,:), qs(:,:,:), ns(:,:,:), m3s(:,:,:) &
     , qg(:,:,:), ng(:,:,:), m3g(:,:,:)
     !$acc declare create(dz, exner, pressure, rho, w)  ! GPU port
  ! declare a fraction for each hydrometeor category. All fractions are
  ! initialised set to 1 if cloud is present, since MONC does not include
  ! subgrid cloud fraction scheme (yet!)
  REAL(wp), allocatable ::  cfliq(:,:,:), cfice(:,:,:) &
       , cfsnow(:,:,:), cfrain(:,:,:), cfgr(:,:,:)
       !$acc declare create(cfliq)  ! GPU port

  REAL(wp), allocatable :: AccumSolMass(:,:,:), AccumSolNumber(:,:,:) ! Accumulation mode aerosol
  REAL(wp), allocatable :: ActiveSolLiquid(:,:,:)                      ! Activated aerosol
  REAL(wp), allocatable :: AitkenSolMass(:,:,:), AitkenSolNumber(:,:,:) ! Aitken mode aerosol
  REAL(wp), allocatable :: CoarseSolMass(:,:,:), CoarseSolNumber(:,:,:) ! Course mode aerosol
  REAL(wp), allocatable :: ActiveSolRain(:,:,:)                      ! Activeated aerosol in rain
  REAL(wp), allocatable :: CoarseDustMass(:,:,:), CoarseDustNumber(:,:,:) ! Coarse Dust
  REAL(wp), allocatable :: ActiveInsolIce(:,:,:)                      ! Activeated dust
  REAL(wp), allocatable :: ActiveSolIce(:,:,:)                      ! Activeated aerosol in ice
  REAL(wp), allocatable :: ActiveInsolLiquid(:,:,:)                      ! Activeated dust in cloud
  REAL(wp), allocatable :: AccumInsolMass(:,:,:)                      ! Accum mode dust mass
  REAL(wp), allocatable :: AccumInsolNumber(:,:,:)                      ! Accum mode dust number
  REAL(wp), allocatable :: ActiveSolNumber(:,:,:)                      ! Activated soluble number (if we need a tracer)
  REAL(wp), allocatable :: ActiveInsolNumber(:,:,:)                      ! Activated insoluble number (if we need a tracer)
  !!AH - these are dummy arrays to accommodate the hygroscopicity from
  !!     UKCA-MODE. At present these are only required so that the shipway_microphysics
  !!     argument list matches between the UM and MONC interface. These may become non-dummy
  !!     arguments in the future
  REAL(wp), allocatable :: AitkenSolBk(:,:,:)
  REAL(wp), allocatable :: AccumSolBk(:,:,:)
  REAL(wp), allocatable :: CoarseSolBk(:,:,:)

  ! Tendency from other physics/advection/forcing
  ! NB This is tendency (/s) not an increment over the timestep
  REAL(wp), allocatable :: dqv(:,:,:), dth(:,:,:), dqc(:,:,:), dnc(:,:,:)              &
     , dqr(:,:,:), dnr(:,:,:), dm3r(:,:,:)                                  &
     , dqi(:,:,:), dni(:,:,:), dqs(:,:,:), dns(:,:,:), dm3s(:,:,:)      &
     , dqg(:,:,:), dng(:,:,:), dm3g(:,:,:)

  REAL(wp), allocatable :: dAccumSolMass(:,:,:), dAccumSolNumber(:,:,:) ! Accumulation mode aerosol
  REAL(wp), allocatable :: dActiveSolLiquid(:,:,:)                       ! Activated aerosol
  REAL(wp), allocatable :: dAitkenSolMass(:,:,:), dAitkenSolNumber(:,:,:) ! Aitken mode aerosol
  REAL(wp), allocatable :: dCoarseSolMass(:,:,:), dCoarseSolNumber(:,:,:) ! Course mode aerosol
  REAL(wp), allocatable :: dActiveSolRain(:,:,:)                       ! Activeated aerosol in rain
  REAL(wp), allocatable :: dCoarseDustMass(:,:,:), dCoarseDustNumber(:,:,:) ! Dust
  REAL(wp), allocatable :: dActiveInsolIce(:,:,:)                       ! Activeated dust
  REAL(wp), allocatable :: dActiveSolIce(:,:,:)                       ! Activeated aerosol in ice
  REAL(wp), allocatable :: dActiveInsolLiquid(:,:,:)                       ! Activeated dust in cloud
  REAL(wp), allocatable :: dAccumInsolMass(:,:,:)                      ! Accum mode dust mass
  REAL(wp), allocatable :: dAccumInsolNumber(:,:,:)                      ! Accum mode dust number
  REAL(wp), allocatable :: dActiveSolNumber(:,:,:)                      ! Activated soluble number (if we need a tracer)
  REAL(wp), allocatable :: dActiveInsolNumber(:,:,:)                      ! Activated insoluble number (if we need a tracer)

  REAL(wp), allocatable :: surface_precip(:,:)
  REAL(wp), allocatable :: surface_cloudsed(:,:)
  REAL(wp), allocatable :: surface_rainsed(:,:)

  ! GPU port: casim is in gpu_components or twin_components (column workspaces sized for the kernel)
  logical, save :: casim_gpu_on=.false.
  ! Passive profiles (exner, pressure, dz, rho, w) at the CASIM levels, i.e. from MONC level kls like q and theta
  ! (option casim_fix_passive_levels, default .true.). Upstream passes them from level 1, so CASIM level kc gets the
  ! profiles of MONC level kc+kls-2; the lowest CASIM level then gets dz(1)=0 and rain reaching it gives Inf
  ! .false. reproduces upstream.
  logical, save :: casim_fix_levels = .true.
  integer, parameter :: CASIM_GPU_CHUNK_DEFAULT=16384
  ! CASIM GPU path: point kernels (casim_warm_pt) instead of the column kernel (option casim_point_kernels,
  ! default .false. = the column kernel, unchanged). casim_point_mask_mode: 0 per-point mask, 1 all points.
  ! casim_point_ws_nan: NaN-fill the workspace before each call. casim_point_count: active points per step (log).
  logical, save :: casim_pt=.false., pt_ws_nan=.false., pt_count=.false.
  ! casim_point_dg_all_steps=.true. computes the process diagnostics on every step; the default
  ! .false. computes them only on diagnostic sample steps
  logical, save :: pt_dg_all=.false.
  integer, save :: pt_mask_mode=0, pk_nq=0   ! pk_nq: q slots of the pack arrays (casim_warm_pt_init)
  real(wp), allocatable :: pk_q(:,:,:), pk_dq(:,:,:), pk_tend(:,:,:), pk_surf(:,:), pk_dg(:,:,:), pk_w(:,:)
  real(wp), allocatable :: pk_rho(:,:), pk_p(:,:), pk_ex(:,:), pk_dz(:,:)
  !$acc declare create(pk_q, pk_dq, pk_tend, pk_surf, pk_dg, pk_rho, pk_p, pk_ex, pk_dz, pk_w)

  INTEGER ::   ils,ile, jls,jle, kls,kle, &
     its,ite, jts,jte, kts,kte

  INTEGER :: iqv=0, iql=0, iqr=0,  iqi=0, iqs=0,  iqg=0
  INTEGER ::        inl=0, inr=0,  ini=0, ins=0,  ing=0
  INTEGER ::               i3mr=0,        i3ms=0, i3mg=0
  INTEGER ::                &
     i_AccumSolMass=0,      &
     i_AccumSolNumber=0,    &
     i_ActiveSolLiquid=0,   &
     i_AitkenSolMass=0,     &
     i_AitkenSolNumber=0,   &
     i_CoarseSolMass=0,     &
     i_CoarseSolNumber=0,   &
     i_ActiveSolRain=0,     &
     i_CoarseDustMass=0,    &
     i_CoarseDustNumber=0,  &
     i_ActiveInsolIce=0,    &
     i_ActiveSolIce=0,      &
     i_ActiveInsolLiquid=0, &
     i_AccumInsolMass=0,    &
     i_AccumInsolNumber=0,  &
     i_ActiveSolNumber=0,   &
     i_ActiveInsolNumber=0

  real(kind=DEFAULT_PRECISION), dimension(:), allocatable ::     &
       phomc_tot, pinuc_tot, pidep_tot, psdep_tot, piacw_tot, psacw_tot, psacr_tot, pisub_tot,   &
       pssub_tot, pimlt_tot, psmlt_tot, psaut_tot, psaci_tot, praut_tot, pracw_tot, prevp_tot,   &
       pgacw_tot, pgacs_tot, pgmlt_tot, pgsub_tot, psedi_tot, pseds_tot, psedr_tot, psedg_tot,   &
       psedl_tot, pcond_tot

  public casim_get_descriptor
contains

  !> Provides the descriptor back to the caller and is used in component registration
  !! @returns The termination check component descriptor
  type(component_descriptor_type) function casim_get_descriptor()
    casim_get_descriptor%name="casim"
    casim_get_descriptor%version=0.1
    casim_get_descriptor%initialisation=>initialisation_callback
    casim_get_descriptor%timestep=>timestep_callback

    ! Set up fields to be published for diagnostics. These are made available to
    ! IO server in the field_value_retrieval_callback at the end of this module
    !
    casim_get_descriptor%field_value_retrieval=>field_value_retrieval_callback
    casim_get_descriptor%field_information_retrieval=>field_information_retrieval_callback

    allocate(casim_get_descriptor%published_fields(29))

    casim_get_descriptor%published_fields(1)="surface_precip"
    casim_get_descriptor%published_fields(2)="homogeneous_freezing_rate"
    casim_get_descriptor%published_fields(3)="ice_nucleations_rate"
    casim_get_descriptor%published_fields(4)="ice_deposition_rate"
    casim_get_descriptor%published_fields(5)="snow_deposition_rate"
    casim_get_descriptor%published_fields(6)="ice_acc_cloud_rate"
    casim_get_descriptor%published_fields(7)="snow_acc_cloud_rate"
    casim_get_descriptor%published_fields(8)="snow_acc_rain_rate"
    casim_get_descriptor%published_fields(9)="ice_sublime_rate"
    casim_get_descriptor%published_fields(10)="snow_sublime_rate"
    casim_get_descriptor%published_fields(11)="ice_melt_rate"
    casim_get_descriptor%published_fields(12)="snow_melt_rate"
    casim_get_descriptor%published_fields(13)="snow_autoconversion_rate"
    casim_get_descriptor%published_fields(14)="snow_acc_ice_rate"
    casim_get_descriptor%published_fields(15)="rain_autoconversion_rate"
    casim_get_descriptor%published_fields(16)="rain_acc_cloud_rate"
    casim_get_descriptor%published_fields(17)="rain_evap_rate"
    casim_get_descriptor%published_fields(18)="graup_acc_cloud_rate"
    casim_get_descriptor%published_fields(19)="graup_acc_snow_rate"
    casim_get_descriptor%published_fields(20)="graup_melt_rate"
    casim_get_descriptor%published_fields(21)="graup_sublime_rate"
    casim_get_descriptor%published_fields(22)="ice_sed_rate"
    casim_get_descriptor%published_fields(23)="snow_sed_rate"
    casim_get_descriptor%published_fields(24)="rain_sed_rate"
    casim_get_descriptor%published_fields(25)="graup_sed_rate"
    casim_get_descriptor%published_fields(26)="cloud_sed_rate"
    casim_get_descriptor%published_fields(27)="condensation_rate"
    casim_get_descriptor%published_fields(28)="surface_cloudsed"
    casim_get_descriptor%published_fields(29)="surface_rainsed"

  end function casim_get_descriptor

  !> The initialisation callback sets up the microphysics
  !! @param current_state The current model state
  subroutine initialisation_callback(current_state)
    type(model_state_type), target, intent(inout) :: current_state

    integer :: y_size_local, x_size_local

    if (is_component_enabled(current_state%options_database, "simplecloud")) then
      call log_master_log(LOG_ERROR, "Casim and Simplecloud are enabled, this does not work yet. Please disable one")
   end if

   !allocate(psedl_tot(current_state%local_grid%size(Z_INDEX)), &
   !      pcond_tot(current_state%local_grid%size(Z_INDEX)))

    y_size_local = current_state%local_grid%size(Y_INDEX)
    x_size_local = current_state%local_grid%size(X_INDEX)

    call read_configuration(current_state)

    ils=1
    ile=1
    jls=1
    jle=1
    kls=2
    kle=current_state%local_grid%size(Z_INDEX)
    its=1
    ite=1
    jts=1
    jte=1
    kts=1
    kte=current_state%local_grid%size(Z_INDEX)

    !> Set up and allocate the local arrays

    allocate(pressure(kte,1,1))
    allocate(dz(kte,1,1))
    allocate(rho(kte,1,1))
    allocate(exner(kte,1,1))
    allocate(w(kte,1,1))
    allocate(tke(kte,1,1))

    allocate(theta(kte,1,1))
    allocate(qv(kte,1,1))
    allocate(qc(kte,1,1))
    allocate(nc(kte,1,1))
    allocate(qr(kte,1,1))
    allocate(nr(kte,1,1))
    allocate(m3r(kte,1,1))
    allocate(qi(kte,1,1))
    allocate(ni(kte,1,1))
    allocate(qs(kte,1,1))
    allocate(ns(kte,1,1))
    allocate(m3s(kte,1,1))
    allocate(qg(kte,1,1))
    allocate(ng(kte,1,1))
    allocate(m3g(kte,1,1))
    allocate(cfliq(kte,1,1))
    allocate(cfice(kte,1,1))
    allocate(cfsnow(kte,1,1))
    allocate(cfrain(kte,1,1))
    allocate(cfgr(kte,1,1))

    allocate(AccumSolMass(kte,1,1))
    allocate(AccumSolNumber(kte,1,1))
    allocate(ActiveSolLiquid(kte,1,1))
    allocate(AitkenSolMass(kte,1,1))
    allocate(AitkenSolNumber(kte,1,1))
    allocate(CoarseSolMass(kte,1,1))
    allocate(CoarseSolNumber(kte,1,1))
    allocate(ActiveSolRain(kte,1,1))
    allocate(CoarseDustMass(kte,1,1))
    allocate(CoarseDustNumber(kte,1,1))
    allocate(ActiveInsolIce(kte,1,1))
    allocate(ActiveSolIce(kte,1,1))
    allocate(ActiveInsolLiquid(kte,1,1))
    allocate(AccumInsolMass(kte,1,1))
    allocate(AccumInsolNumber(kte,1,1))
    allocate(ActiveSolNumber(kte,1,1))
    allocate(ActiveInsolNumber(kte,1,1))
    ! allocate the hygoscopicity arrays
    allocate(AitkenSolBk(kte,1,1))
    allocate(AccumSolBk(kte,1,1))
    allocate(CoarseSolBk(kte,1,1))

    allocate(dth(kte,1,1))
    allocate(dqv(kte,1,1))
    allocate(dqc(kte,1,1))
    allocate(dnc(kte,1,1))
    allocate(dqr(kte,1,1))
    allocate(dnr(kte,1,1))
    allocate(dm3r(kte,1,1))
    allocate(dqi(kte,1,1))
    allocate(dni(kte,1,1))
    allocate(dqs(kte,1,1))
    allocate(dns(kte,1,1))
    allocate(dm3s(kte,1,1))
    allocate(dqg(kte,1,1))
    allocate(dng(kte,1,1))
    allocate(dm3g(kte,1,1))

    allocate(dAccumSolMass(kte,1,1))
    allocate(dAccumSolNumber(kte,1,1))
    allocate(dActiveSolLiquid(kte,1,1))
    allocate(dAitkenSolMass(kte,1,1))
    allocate(dAitkenSolNumber(kte,1,1))
    allocate(dCoarseSolMass(kte,1,1))
    allocate(dCoarseSolNumber(kte,1,1))
    allocate(dActiveSolRain(kte,1,1))
    allocate(dCoarseDustMass(kte,1,1))
    allocate(dCoarseDustNumber(kte,1,1))
    allocate(dActiveInsolIce(kte,1,1))
    allocate(dActiveSolIce(kte,1,1))
    allocate(dActiveInsolLiquid(kte,1,1))
    allocate(dAccumInsolMass(kte,1,1))
    allocate(dAccumInsolNumber(kte,1,1))
    allocate(dActiveSolNumber(kte,1,1))
    allocate(dActiveInsolNumber(kte,1,1))

    call set_mphys_switches(option,aerosol_option)
    call casim_gpu_prepare(current_state)   ! GPU port: nxy_alloc before the CASIM workspaces are allocated
    call init_gammalookup()   ! GPU port: GPU builds do not build the gamma table on first use; mphys_init needs it
    call mphys_init(its, ite, jts, jte, kts, kte, ils, ile, jls, jle, kls, kle, l_tendency=.true.)

    ! Need to allocate the appropriate indices, e.g. iqv, iql...
    ! This needs to be compatible with the rest of the model
    ! This essentially reproduces the switching in the main microphysics
    ! code already done above (set_mphys_switches), so could be combined
    ! once the MONC method has been finalized.
    ! Note the numbers assigned here may be different from those assigned
    ! in the microphysics since we share the q array with other components.

    if (.not. allocated(current_state%cq))then
       allocate(current_state%cq(current_state%number_q_fields))
       current_state%cq=0.0_DEFAULT_PRECISION
    end if

    ! Mass
    iqv = get_q_index(standard_q_names%VAPOUR, 'casim')
    if (nq_l>0)then
       iql = get_q_index(standard_q_names%CLOUD_LIQUID_MASS, 'casim')
       current_state%cq(iql) = -1.0
    end if
    if (nq_r>0)then
       iqr = get_q_index(standard_q_names%RAIN_MASS, 'casim')
       current_state%rain_water_mixing_ratio_index=iqr
      current_state%cq(iqr) = -1.0
    end if
    if (.not. l_warm)then
      if (nq_i>0)then
         iqi = get_q_index(standard_q_names%ICE_MASS, 'casim')
         current_state%ice_water_mixing_ratio_index=iqi
        current_state%cq(iqi) = -1.0
      end if
      if (nq_s>0)then
         iqs = get_q_index(standard_q_names%SNOW_MASS, 'casim')
         current_state%snow_water_mixing_ratio_index=iqs
        current_state%cq(iqs) = -1.0
      end if
      if (nq_g>0)then
         iqg = get_q_index(standard_q_names%GRAUPEL_MASS, 'casim')
         current_state%graupel_water_mixing_ratio_index=iqg
        current_state%cq(iqg) = -1.0
      end if
    end if

    ! Number
    if (l_2mc) then
       inl = get_q_index(standard_q_names%CLOUD_LIQUID_NUMBER, 'casim')
       current_state%liquid_water_nc_index=inl
    endif
    if (l_2mr) then
       inr = get_q_index(standard_q_names%RAIN_NUMBER, 'casim')
       current_state%rain_water_nc_index = inr
    endif
    if (.not. l_warm)then
      if (l_2mi) then
         ini = get_q_index(standard_q_names%ICE_NUMBER, 'casim')
         current_state%ice_water_nc_index=ini
      endif
      if (l_2ms) then
         ins = get_q_index(standard_q_names%SNOW_NUMBER, 'casim')
         current_state%snow_water_nc_index=ins
      endif
      if (l_2mg) then
         ing = get_q_index(standard_q_names%GRAUPEL_NUMBER, 'casim')
         current_state%graupel_water_nc_index = ing
      endif
    end if

    ! Third moments
    if (l_3mr)i3mr = get_q_index(standard_q_names%RAIN_THIRD_MOMENT, 'casim')
    if (.not. l_warm)then
      if (l_3ms)i3ms = get_q_index(standard_q_names%SNOW_THIRD_MOMENT, 'casim')
      if (l_3mg)i3mg = get_q_index(standard_q_names%GRAUPEL_THIRD_MOMENT, 'casim')
    end if

    ! Aerosol
    if (soluble_modes(1) > 1)   i_AitkenSolMass     = &
       get_q_index(standard_q_names%AITKEN_SOL_MASS,     'casim')
    if (soluble_modes(1) > 0)   i_AitkenSolNumber   = &
       get_q_index(standard_q_names%AITKEN_SOL_NUMBER,   'casim')
    if (soluble_modes(2) > 1)   i_AccumSolMass      = &
       get_q_index(standard_q_names%ACCUM_SOL_MASS,      'casim')
    if (soluble_modes(2) > 0)   i_AccumSolNumber    = &
       get_q_index(standard_q_names%ACCUM_SOL_NUMBER,    'casim')
    if (soluble_modes(3) > 1)   i_CoarseSolMass     = &
       get_q_index(standard_q_names%COARSE_SOL_MASS,     'casim')
    if (soluble_modes(3) > 0)   i_CoarseSolNumber   = &
       get_q_index(standard_q_names%COARSE_SOL_NUMBER,   'casim')
    if (active_cloud(isol))     i_ActiveSolLiquid   = &
       get_q_index(standard_q_names%ACTIVE_SOL_LIQUID,   'casim')
    if (active_rain(isol))      i_ActiveSolRain     = &
       get_q_index(standard_q_names%ACTIVE_SOL_RAIN,     'casim')
    if (insoluble_modes(2) > 1) i_CoarseDustMass    = &
       get_q_index(standard_q_names%COARSE_DUST_MASS,    'casim')
    if (insoluble_modes(2) > 0) i_CoarseDustnumber  = &
       get_q_index(standard_q_names%COARSE_DUST_NUMBER,  'casim')
    if (active_ice(iinsol))     i_ActiveInsolIce    = &
       get_q_index(standard_q_names%ACTIVE_INSOL_ICE,    'casim')
    if (active_ice(isol))       i_ActiveSolIce      = &
       get_q_index(standard_q_names%ACTIVE_SOL_ICE,      'casim')
    if (active_cloud(iinsol))   i_ActiveInsolLiquid = &
       get_q_index(standard_q_names%ACTIVE_INSOL_LIQUID, 'casim')
    if (insoluble_modes(1) > 1) i_AccumInsolMass    = &
       get_q_index(standard_q_names%ACCUM_INSOL_MASS,    'casim')
    if (insoluble_modes(1) > 0) i_AccumInsolNumber  = &
       get_q_index(standard_q_names%ACCUM_INSOL_NUMBER,  'casim')
    if (active_number(isol))    i_ActiveSolNumber   = &
       get_q_index(standard_q_names%ACTIVE_SOL_NUMBER,   'casim')
    if (active_number(iinsol))  i_ActiveInsolNumber = &
         get_q_index(standard_q_names%ACTIVE_INSOL_NUMBER, 'casim')

    ! set logicals for the microphysics diagnostics: process rates
    casdiags % l_dth = .TRUE.
    casdiags % l_dqv = .TRUE.
    if ( nq_l>0 ) casdiags % l_dqc = .TRUE.
    if ( nq_r>0 ) casdiags % l_dqr = .TRUE.
    if ( l_pcond ) casdiags % l_pcond = .TRUE.
    if ( l_psedl ) then
       casdiags % l_psedl = .TRUE.
       casdiags % l_surface_rain = .TRUE.
       casdiags % l_surface_cloud = .TRUE.
       casdiags % l_precip = .TRUE.
    endif
    if ( l_praut ) casdiags % l_praut = .TRUE.
    if ( l_pracw ) casdiags % l_pracw = .TRUE.
    if ( l_prevp ) casdiags % l_prevp = .TRUE.
    if ( l_psedr ) then
       casdiags % l_psedr = .TRUE.
       casdiags % l_surface_rain = .TRUE.
       casdiags % l_precip = .TRUE.
    endif
    if (.not. l_warm) then
       if ( nq_i>0 ) casdiags % l_dqi = .TRUE.
       if ( nq_s>0 ) casdiags % l_dqs = .TRUE.
       if ( nq_g>0 ) casdiags % l_dqg = .TRUE.
       if ( l_phomc ) casdiags % l_phomc = .TRUE.
       if ( l_pinuc ) casdiags % l_pinuc = .TRUE.
       if ( l_pidep ) casdiags % l_pidep = .TRUE.
       if ( l_piacw ) casdiags % l_piacw = .TRUE.
       if ( l_pisub ) casdiags % l_pisub = .TRUE.
       if ( l_pimlt ) casdiags % l_pimlt = .TRUE.
       if ( l_psedi ) then
          casdiags % l_psedi = .TRUE.
          casdiags % l_surface_snow = .TRUE.
          casdiags % l_precip = .TRUE.
       endif
       if ( l_psmlt ) casdiags % l_psmlt = .TRUE.
       if ( l_psaut ) casdiags % l_psaut = .TRUE.
       if ( l_psaci ) casdiags % l_psaci = .TRUE.
       if ( l_psacw ) casdiags % l_psacw = .TRUE.
       if ( l_psacr ) casdiags % l_psacr = .TRUE.
       if ( l_pssub ) casdiags % l_pssub = .TRUE.
       if ( l_psdep ) casdiags % l_psdep = .TRUE.
       if ( l_pseds ) then
          casdiags % l_pseds = .TRUE.
          casdiags % l_surface_snow = .TRUE.
          casdiags % l_precip = .TRUE.
       endif
       if ( l_pgacw ) casdiags % l_pgacw = .TRUE.
       if ( l_pgacs ) casdiags % l_pgacs = .TRUE.
       if ( l_pgmlt ) casdiags % l_pgmlt = .TRUE.
       if ( l_pgsub ) casdiags % l_pgsub = .TRUE.
       if ( l_psedg ) then
          casdiags % l_psedg = .TRUE.
          casdiags % l_surface_graup = .TRUE.
          casdiags % l_precip = .TRUE.
       endif
    endif

    ! allocate diagnostic space in casdiags depending on the logicals defined above
    CALL allocate_diagnostic_space(its, ite, jts, jte, kts, kte)
    ! this is no longer needed since can use cas_monc_dgs structure but keep for now
    allocate(surface_precip(y_size_local, x_size_local))
    allocate(surface_cloudsed(y_size_local, x_size_local))
    allocate(surface_rainsed(y_size_local, x_size_local))
    surface_cloudsed=0.0_wp; surface_rainsed=0.0_wp   ! GPU port: never set when surface snow is diagnosed
    ! allocate diagnostic space for MONC fields to export to IO server
    call allocate_casim_monc_dgs_space(current_state, casdiags)
    call casim_gpu_setup(current_state)   ! GPU port

  end subroutine initialisation_callback

  ! ------------------------------------------------------------------------------------------------- GPU port
  !> Whether a dispatch option list (gpu_components, twin_components) names casim or all
  logical function casim_in_list(current_state, key)
    type(model_state_type), target, intent(inout) :: current_state
    character(len=*), intent(in) :: key
    integer :: i, n
    character(len=200) :: word

    casim_in_list=.false.
    if (options_has_key(current_state%options_database, key//"a_size")) then
      n=options_get_array_size(current_state%options_database, key)
      do i=1, n
        word=options_get_string(current_state%options_database, key, i)
        if (trim(word) == "casim" .or. trim(word) == "all") casim_in_list=.true.
      end do
    else if (options_has_key(current_state%options_database, key)) then
      word=options_get_string(current_state%options_database, key)
      if (trim(word) == "casim" .or. trim(word) == "all") casim_in_list=.true.
    end if
  end function casim_in_list

  !> Before mphys_init: when casim may run as the whole-field kernel, the CASIM column workspaces get one slot per
  !! column of a chunk (casim_gpu_chunk columns, default CASIM_GPU_CHUNK_DEFAULT, at most the local columns)
  subroutine casim_gpu_prepare(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: ncol, chunk

    if (options_has_key(current_state%options_database, "casim_fix_passive_levels")) &
         casim_fix_levels=options_get_logical(current_state%options_database, "casim_fix_passive_levels")
    if (.not. casim_fix_levels) call log_master_log(LOG_WARN, &
         "casim_fix_passive_levels=.false.: CASIM passive profiles one level low, as upstream MONC")
    casim_gpu_on=casim_in_list(current_state, "gpu_components") .or. casim_in_list(current_state, "twin_components")
    ! the point kernels exist only on the GPU CASIM path; an ignored casim_point_kernels=.true. would let
    ! runs pass without running them (restarts that lost gpu_components), so it is an error
    if (.not. casim_gpu_on .and. options_has_key(current_state%options_database, "casim_point_kernels")) then
      if (options_get_logical(current_state%options_database, "casim_point_kernels")) call log_master_log(LOG_ERROR, &
           "casim_point_kernels=.true. needs casim in gpu_components or twin_components (the GPU CASIM path)")
    end if
    if (.not. casim_gpu_on) return
    ncol=(current_state%local_grid%local_domain_end_index(Y_INDEX)- &
         current_state%local_grid%local_domain_start_index(Y_INDEX)+1)* &
         (current_state%local_grid%local_domain_end_index(X_INDEX)- &
         current_state%local_grid%local_domain_start_index(X_INDEX)+1)
    chunk=CASIM_GPU_CHUNK_DEFAULT
    if (options_has_key(current_state%options_database, "casim_gpu_chunk")) &
         chunk=options_get_integer(current_state%options_database, "casim_gpu_chunk")
    nxy_alloc=max(1, min(ncol, chunk))
  end subroutine casim_gpu_prepare

  !> After mphys_init: checks that the configuration is one the kernel covers, host setup of the column path,
  !! and registration of the kernel
  subroutine casim_gpu_setup(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    type(kernel_entry_type) :: e
    character(len=100) :: msg

    call init_gammalookup()   ! GPU builds: the device code cannot build the table on first use
#ifdef _OPENACC
    ! GPU builds compile only the fixed-number activation option (iopt_act=0), on every path
    if (iopt_act /= 0) call log_master_log(LOG_ERROR, &
         "casim_gpu: GPU builds support iopt_act=0 (fixed cloud number) only (aerosol activation is not ported)")
#endif
    if (.not. casim_gpu_on) return
    if (nq_l /= 2 .or. nq_r /= 2) call log_master_log(LOG_ERROR, &
         "casim_gpu: only double-moment cloud and rain is ported (option 22000 or 22222)")
    if (.not. l_warm) then
      if (nq_i /= 2 .or. nq_s /= 2 .or. nq_g /= 2) call log_master_log(LOG_ERROR, &
           "casim_gpu: only double-moment ice, snow and graupel is ported (option 22222)")
    end if
    if (aerosol_option /= 0 .or. cs_l_process) call log_master_log(LOG_ERROR, &
         "casim_gpu: aerosol processing is not ported (aerosol_option=0 only)")
    if (l_gamma_online .or. l_subseds_maxv) call log_master_log(LOG_ERROR, &
         "casim_gpu: l_gamma_online and l_subseds_maxv are not ported")
    if (casim_parent == parent_um .and. l_prf_cfrac) call log_master_log(LOG_ERROR, &
         "casim_gpu: the UM cloud fraction path is not ported")
    if (ntotala > MAX_NTOTALA_GPU) call log_master_log(LOG_ERROR, "casim_gpu: ntotala > MAX_NTOTALA_GPU")
    call casim_column_setup()
    call casim_to_device()   ! module variables read by device code
    call casim_point_setup(current_state)   ! no-op unless casim_point_kernels
    if (gl_dg .and. .not. l_warm) then   ! ice diagnostics: casim_ice_dg_kernel fills all of these
      if (casdiags%l_phomc .and. .not. allocated(casim_monc_dgs%phomc)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%phomc not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_pinuc .and. .not. allocated(casim_monc_dgs%pinuc)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%pinuc not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_pidep .and. .not. allocated(casim_monc_dgs%pidep)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%pidep not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_piacw .and. .not. allocated(casim_monc_dgs%piacw)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%piacw not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_pisub .and. .not. allocated(casim_monc_dgs%pisub)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%pisub not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_pimlt .and. .not. allocated(casim_monc_dgs%pimlt)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%pimlt not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_psedi .and. .not. allocated(casim_monc_dgs%psedi)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%psedi not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_psmlt .and. .not. allocated(casim_monc_dgs%psmlt)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%psmlt not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_psaut .and. .not. allocated(casim_monc_dgs%psaut)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%psaut not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_psaci .and. .not. allocated(casim_monc_dgs%psaci)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%psaci not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_psacw .and. .not. allocated(casim_monc_dgs%psacw)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%psacw not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_psacr .and. .not. allocated(casim_monc_dgs%psacr)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%psacr not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_pssub .and. .not. allocated(casim_monc_dgs%pssub)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%pssub not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_psdep .and. .not. allocated(casim_monc_dgs%psdep)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%psdep not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_pseds .and. .not. allocated(casim_monc_dgs%pseds)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%pseds not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_pgacw .and. .not. allocated(casim_monc_dgs%pgacw)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%pgacw not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_pgacs .and. .not. allocated(casim_monc_dgs%pgacs)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%pgacs not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_pgmlt .and. .not. allocated(casim_monc_dgs%pgmlt)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%pgmlt not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_pgsub .and. .not. allocated(casim_monc_dgs%pgsub)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%pgsub not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_psedg .and. .not. allocated(casim_monc_dgs%psedg)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%psedg not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_dqi .and. .not. allocated(casim_monc_dgs%dqi)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%dqi not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_dqs .and. .not. allocated(casim_monc_dgs%dqs)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%dqs not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_dqg .and. .not. allocated(casim_monc_dgs%dqg)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%dqg not allocated (the GPU path fills the ice diagnostics)")
      if (casdiags%l_surface_snow .and. .not. allocated(casim_monc_dgs%SurfaceSnowR)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%SurfaceSnowR not allocated")
      if (casdiags%l_surface_graup .and. .not. allocated(casim_monc_dgs%SurfaceGraupR)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%SurfaceGraupR not allocated")
    end if
    if (gl_dg) then
      if (.not. allocated(casim_monc_dgs%precip)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%precip not allocated (the GPU path fills the warm diagnostics)")
      if (.not. allocated(casim_monc_dgs%SurfaceRainR)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%SurfaceRainR not allocated (the GPU path fills the warm diagnostics)")
      if (.not. allocated(casim_monc_dgs%SurfaceCloudR)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%SurfaceCloudR not allocated (the GPU path fills the warm diagnostics)")
      if (.not. allocated(casim_monc_dgs%pcond)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%pcond not allocated (the GPU path fills the warm diagnostics)")
      if (.not. allocated(casim_monc_dgs%psedl)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%psedl not allocated (the GPU path fills the warm diagnostics)")
      if (.not. allocated(casim_monc_dgs%praut)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%praut not allocated (the GPU path fills the warm diagnostics)")
      if (.not. allocated(casim_monc_dgs%pracw)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%pracw not allocated (the GPU path fills the warm diagnostics)")
      if (.not. allocated(casim_monc_dgs%prevp)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%prevp not allocated (the GPU path fills the warm diagnostics)")
      if (.not. allocated(casim_monc_dgs%psedr)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%psedr not allocated (the GPU path fills the warm diagnostics)")
      if (.not. allocated(casim_monc_dgs%dth_total)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%dth_total not allocated (the GPU path fills the warm diagnostics)")
      if (.not. allocated(casim_monc_dgs%dth_cond_evap)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%dth_cond_evap not allocated (the GPU path fills the warm diagnostics)")
      if (.not. allocated(casim_monc_dgs%dqv_total)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%dqv_total not allocated (the GPU path fills the warm diagnostics)")
      if (.not. allocated(casim_monc_dgs%dqv_cond_evap)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%dqv_cond_evap not allocated (the GPU path fills the warm diagnostics)")
      if (.not. allocated(casim_monc_dgs%dqc)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%dqc not allocated (the GPU path fills the warm diagnostics)")
      if (.not. allocated(casim_monc_dgs%dqr)) call log_master_log(LOG_ERROR, &
           "casim_gpu: casim_monc_dgs%dqr not allocated (the GPU path fills the warm diagnostics)")
    end if
    e%name="casim"; e%ptr => gpu_casim_timestep; call register_whole_kernel(e)
    write(msg, '(A,I0,A)') "casim_gpu: column workspaces of ", nxy_alloc, " columns"
    call log_master_log(LOG_INFO, trim(msg))
  end subroutine casim_gpu_setup

  !> Point kernels: options and refusals; workspaces of the MONC pack/unpack
  subroutine casim_point_setup(current_state)
    use mphys_switches, only : l_kfsm, l_cfrac_casim_diag_scheme, l_sed_icecloud_as_1m
    use casim_stph, only : l_rp2_casim
    use casim_parent_mod, only : parent_kid
    type(model_state_type), target, intent(inout) :: current_state
    integer :: ierr, nzc
    character(len=200) :: msg
    if (options_has_key(current_state%options_database, "casim_point_kernels")) &
         casim_pt=options_get_logical(current_state%options_database, "casim_point_kernels")
    if (.not. casim_pt) return
    if (options_has_key(current_state%options_database, "casim_point_mask_mode")) &
         pt_mask_mode=options_get_integer(current_state%options_database, "casim_point_mask_mode")
    if (options_has_key(current_state%options_database, "casim_point_ws_nan")) &
         pt_ws_nan=options_get_logical(current_state%options_database, "casim_point_ws_nan")
    if (options_has_key(current_state%options_database, "casim_point_count")) &
         pt_count=options_get_logical(current_state%options_database, "casim_point_count")
    if (options_has_key(current_state%options_database, "casim_point_dg_all_steps")) &
         pt_dg_all=options_get_logical(current_state%options_database, "casim_point_dg_all_steps")
    if (.not. (option == 22000 .and. l_warm) .and. .not. (option == 22222 .and. .not. l_warm) .or. &
         aerosol_option /= 0 .or. cs_l_process .or. iopt_act /= 0) call log_master_log(LOG_ERROR, &
         "casim_point_kernels: option 22000 or 22222 with aerosol_option=0, iopt_act=0 only")
    if (l_gamma_online .or. l_subseds_maxv .or. l_kfsm .or. l_rp2_casim .or. l_passive .or. &
         l_cfrac_casim_diag_scheme .or. l_sed_icecloud_as_1m) call log_master_log(LOG_ERROR, &
         "casim_point_kernels: l_gamma_online, l_subseds_maxv, l_kfsm, l_rp2_casim, l_passive, the diagnostic cloud scheme "// &
         "and l_sed_icecloud_as_1m are not supported")
    ! MONC never sets casim_parent (parent_unset): the reference takes the non-UM, non-KiD branches, as here
    if (casim_parent == parent_um .or. casim_parent == parent_kid) call log_master_log(LOG_ERROR, &
         "casim_point_kernels: UM and KiD parents are not supported")
    if (pt_mask_mode /= 0 .and. pt_mask_mode /= 1) call log_master_log(LOG_ERROR, "casim_point_mask_mode: 0 or 1")
    call casim_warm_pt_init(pk_nq, ierr, msg)
    if (ierr /= 0) call log_master_log(LOG_ERROR, trim(msg))
    nzc=kle-kls+1
    allocate(pk_w(nzc, nxy_alloc))
    pk_w=0.0_wp
    !$acc update device(pk_w)
    allocate(pk_q(nzc, nxy_alloc, pk_nq), pk_dq(nzc, nxy_alloc, pk_nq), pk_tend(nzc, nxy_alloc, pk_nq), pk_surf(nxy_alloc, 4), &
         pk_dg(nzc, nxy_alloc, pt_ndg), pk_rho(nzc, 1), pk_p(nzc, 1), pk_ex(nzc, 1), pk_dz(nzc, 1))
    pk_dg=0.0_wp
    !$acc update device(pk_dg)
    write(msg, '(A,I0,A,L1,A,L1,A,L1)') "casim_point_kernels on: mask_mode=", pt_mask_mode, " ws_nan=", pt_ws_nan, &
         " count=", pt_count, " dg_all_steps=", pt_dg_all
    call log_master_log(LOG_WARN, trim(msg))
  end subroutine casim_point_setup

  !> Whole-field CASIM (warm rain): every interior column of the local domain, in chunks of nxy_alloc columns, one
  !! thread per column; the same result as timestep_callback on every column (surface_precip, surface_cloudsed,
  !! surface_rainsed included), and the warm casim_monc diagnostics when casdiags%l_process_rates (columns that need
  !! no microphysics get zero process rates; the CPU path leaves the previous column's there).
  subroutine gpu_casim_timestep(current_state)
    type(model_state_type), target, intent(inout) :: current_state
    integer :: nzl, ny, nx, ys, ye, xs, xe, nyi, ncol, c0, nc
    real(wp) :: dtwp
    logical :: sfc_warm, dgs

    if (current_state%timestep < 2 .and. (.not. current_state%reconfig_run)) return
    if (current_state%field_stepping == FORWARD_STEPPING) then
      call log_master_log(LOG_ERROR, 'Currently, CASIM assumes CENTERED_STEPPING')
      dtwp = current_state%dtm
    else
      dtwp = 2.0*current_state%dtm
    end if
    sfc_warm = l_warm .or. .not. casdiags % l_surface_snow   ! surface precipitation as timestep_callback
    ! Point path only: the process diagnostics (casim_monc_dgs) are computed only on diagnostic sample steps. Their
    ! readers (casim_profile_dgs, a sample-only component, and the IO server's condensation_rate) run only on those steps; the
    ! prognostic fields and surface_precip/cloudsed/rainsed do not depend on dg_on
    dgs = gl_dg .and. (current_state%diagnostic_sample_timestep .or. pt_dg_all)
#ifdef CASIM_GPU_FAULT_DG_LEVEL
    dgs = .false.   ! deliberate fault: no diagnostics on sample steps either
#endif
#ifdef CASIM_GPU_FAULT_DG_INVERT
    dgs = gl_dg .and. .not. current_state%diagnostic_sample_timestep   ! deliberate fault: only on non-sample steps
#endif
#ifdef CASIM_GPU_DGPOISON
    if (casim_pt .and. gl_dg .and. .not. dgs) call casim_dgpoison()   ! debug: NaN into every dg array on non-sample steps
#endif
    call passive_fields_to_device(dtwp)
    nzl=size(current_state%zth%data, 1); ny=size(current_state%zth%data, 2); nx=size(current_state%zth%data, 3)
    ys=current_state%local_grid%local_domain_start_index(Y_INDEX); ye=current_state%local_grid%local_domain_end_index(Y_INDEX)
    xs=current_state%local_grid%local_domain_start_index(X_INDEX); xe=current_state%local_grid%local_domain_end_index(X_INDEX)
    nyi=ye-ys+1; ncol=nyi*(xe-xs+1)
    associate(vc => current_state%global_grid%configuration%vertical)
      do c0=1, ncol, nxy_alloc
        nc=min(nxy_alloc, ncol-c0+1)
        if (casim_pt) then   ! point kernels
          call casim_point_chunk(nzl, ny, nx, ys, xs, nyi, c0, nc, kls, kle, merge(kls-1, 0, casim_fix_levels), &
               dtwp, .not. l_warm, sfc_warm, current_state%timestep, &
               vc%thref, vc%rprefrcp, vc%prefn, vc%dz, vc%rhon, current_state%zth%data, current_state%sth%data, &
               current_state%zw%data, &
               current_state%zq(iqv)%data, current_state%zq(iql)%data, current_state%zq(iqr)%data, &
               current_state%zq(inl)%data, current_state%zq(inr)%data, &
               current_state%zq(merge(iqi, iqv, iqi > 0))%data, current_state%zq(merge(iqs, &
                 iqv, iqs > 0))%data, current_state%zq(merge(iqg, iqv, iqg > 0))%data, current_state%zq(merge(ini, iqv, &
                 ini > 0))%data, current_state%zq(merge(ins, iqv, ins > 0))%data, current_state%zq(merge(ing, iqv, &
                 ing > 0))%data, &
               current_state%sq(iqv)%data, current_state%sq(iql)%data, current_state%sq(iqr)%data, &
               current_state%sq(inl)%data, current_state%sq(inr)%data, &
               current_state%sq(merge(iqi, iqv, iqi > 0))%data, current_state%sq(merge(iqs, &
                 iqv, iqs > 0))%data, current_state%sq(merge(iqg, iqv, iqg > 0))%data, current_state%sq(merge(ini, iqv, &
                 ini > 0))%data, current_state%sq(merge(ins, iqv, ins > 0))%data, current_state%sq(merge(ing, iqv, &
                 ing > 0))%data, &
               surface_precip, surface_cloudsed, surface_rainsed, &
               dgs, casim_monc_dgs%precip, casim_monc_dgs%SurfaceRainR, casim_monc_dgs%SurfaceCloudR, &
               casim_monc_dgs%praut, casim_monc_dgs%pracw, casim_monc_dgs%prevp, casim_monc_dgs%pcond, &
               casim_monc_dgs%psedl, casim_monc_dgs%psedr, casim_monc_dgs%dth_cond_evap, &
               casim_monc_dgs%dqv_cond_evap, casim_monc_dgs%dth_total, casim_monc_dgs%dqv_total, &
               casim_monc_dgs%dqc, casim_monc_dgs%dqr)
          if (dgs .and. .not. l_warm) call casim_ice_dg_kernel(ny, nx, ys, xs, nyi, c0, nc, kls, kle, .true., &
               casdiags%l_surface_snow, casdiags%l_surface_graup, casdiags%l_precip, [casdiags%l_phomc, casdiags%l_pinuc, casdiags%l_pidep, casdiags%l_piacw, casdiags%l_pisub, casdiags%l_pimlt, &
               casdiags%l_psedi, casdiags%l_psmlt, casdiags%l_psaut, casdiags%l_psaci, casdiags%l_psacw, casdiags%l_psacr, casdiags%l_pssub, &
               casdiags%l_psdep, casdiags%l_pseds, casdiags%l_pgacw, casdiags%l_pgacs, casdiags%l_pgmlt, casdiags%l_pgsub, casdiags%l_psedg, casdiags%l_dqi, casdiags%l_dqs, casdiags%l_dqg], &
               casim_monc_dgs%precip, &
               casim_monc_dgs%SurfaceSnowR, casim_monc_dgs%SurfaceGraupR, &
               casim_monc_dgs%phomc, casim_monc_dgs%pinuc, casim_monc_dgs%pidep, casim_monc_dgs%piacw, &
               casim_monc_dgs%pisub, casim_monc_dgs%pimlt, casim_monc_dgs%psedi, casim_monc_dgs%psmlt, &
               casim_monc_dgs%psaut, casim_monc_dgs%psaci, casim_monc_dgs%psacw, casim_monc_dgs%psacr, &
               casim_monc_dgs%pssub, casim_monc_dgs%psdep, casim_monc_dgs%pseds, casim_monc_dgs%pgacw, &
               casim_monc_dgs%pgacs, casim_monc_dgs%pgmlt, casim_monc_dgs%pgsub, casim_monc_dgs%psedg, &
               casim_monc_dgs%dqi, casim_monc_dgs%dqs, casim_monc_dgs%dqg)
          cycle
        end if
        call casim_column_kernel(nzl, ny, nx, ys, xs, nyi, c0, nc, kls, kle, merge(kls-1, 0, casim_fix_levels), dtwp, &
             .not. l_warm, sfc_warm, &
             vc%thref, vc%rprefrcp, vc%prefn, vc%dz, vc%rhon, current_state%zth%data, current_state%sth%data, &
             current_state%zw%data, &
             current_state%zq(iqv)%data, current_state%zq(iql)%data, current_state%zq(iqr)%data, current_state%zq(inl)%data, &
                 current_state%zq(inr)%data, current_state%zq(merge(iqi, iqv, iqi > 0))%data, current_state%zq(merge(iqs, &
                 iqv, iqs > 0))%data, current_state%zq(merge(iqg, iqv, iqg > 0))%data, current_state%zq(merge(ini, iqv, &
                 ini > 0))%data, current_state%zq(merge(ins, iqv, ins > 0))%data, current_state%zq(merge(ing, iqv, &
                 ing > 0))%data, &
             current_state%sq(iqv)%data, current_state%sq(iql)%data, current_state%sq(iqr)%data, current_state%sq(inl)%data, &
                 current_state%sq(inr)%data, current_state%sq(merge(iqi, iqv, iqi > 0))%data, current_state%sq(merge(iqs, &
                 iqv, iqs > 0))%data, current_state%sq(merge(iqg, iqv, iqg > 0))%data, current_state%sq(merge(ini, iqv, &
                 ini > 0))%data, current_state%sq(merge(ins, iqv, ins > 0))%data, current_state%sq(merge(ing, iqv, &
                 ing > 0))%data, &
             surface_precip, surface_cloudsed, surface_rainsed, &
             gl_dg, casim_monc_dgs%precip, casim_monc_dgs%SurfaceRainR, casim_monc_dgs%SurfaceCloudR, &
             casim_monc_dgs%praut, casim_monc_dgs%pracw, casim_monc_dgs%prevp, casim_monc_dgs%pcond, &
             casim_monc_dgs%psedl, casim_monc_dgs%psedr, casim_monc_dgs%dth_cond_evap, &
             casim_monc_dgs%dqv_cond_evap, casim_monc_dgs%dth_total, casim_monc_dgs%dqv_total, &
             casim_monc_dgs%dqc, casim_monc_dgs%dqr)
        if (gl_dg .and. .not. l_warm) call casim_ice_dg_kernel(ny, nx, ys, xs, nyi, c0, nc, kls, kle, .false., &
             casdiags%l_surface_snow, casdiags%l_surface_graup, casdiags%l_precip, [casdiags%l_phomc, casdiags%l_pinuc, casdiags%l_pidep, casdiags%l_piacw, casdiags%l_pisub, casdiags%l_pimlt, &
             casdiags%l_psedi, casdiags%l_psmlt, casdiags%l_psaut, casdiags%l_psaci, casdiags%l_psacw, casdiags%l_psacr, casdiags%l_pssub, &
             casdiags%l_psdep, casdiags%l_pseds, casdiags%l_pgacw, casdiags%l_pgacs, casdiags%l_pgmlt, casdiags%l_pgsub, casdiags%l_psedg, casdiags%l_dqi, casdiags%l_dqs, casdiags%l_dqg], &
             casim_monc_dgs%precip, &
             casim_monc_dgs%SurfaceSnowR, casim_monc_dgs%SurfaceGraupR, &
             casim_monc_dgs%phomc, casim_monc_dgs%pinuc, casim_monc_dgs%pidep, casim_monc_dgs%piacw, &
             casim_monc_dgs%pisub, casim_monc_dgs%pimlt, casim_monc_dgs%psedi, casim_monc_dgs%psmlt, &
             casim_monc_dgs%psaut, casim_monc_dgs%psaci, casim_monc_dgs%psacw, casim_monc_dgs%psacr, &
             casim_monc_dgs%pssub, casim_monc_dgs%psdep, casim_monc_dgs%pseds, casim_monc_dgs%pgacw, &
             casim_monc_dgs%pgacs, casim_monc_dgs%pgmlt, casim_monc_dgs%pgsub, casim_monc_dgs%psedg, &
             casim_monc_dgs%dqi, casim_monc_dgs%dqs, casim_monc_dgs%dqg)
      end do
    end associate
#ifdef CASIM_GPU_DGCK
    if (gl_dg .and. .not. l_warm) call casim_dgck(current_state%timestep)
#endif
    call mphys_report_flagged()
  end subroutine gpu_casim_timestep

  !> Columns c0 .. c0+nc-1 (y fastest, as the column sweep) in workspace slots 1 .. nc (warm, or ice when ice):
  !! pack as timestep_callback and
  !! shipway_microphysics do, run the column, add the tendencies. As there (mphys_init with ks_in=kls=2): CASIM level
  !! kc holds the q fields and theta of MONC level kc+kls-1 and the passive fields (rho, pressure, exner, dz, w) of
  !! MONC level kc+koff (koff=kls-1 with casim_fix_passive_levels, else 0 as upstream); and below kls the
  !! "tendency" handed back is the input source term, so sth and sq there are doubled.
  subroutine casim_column_kernel(nz, ny, nx, ys, xs, nyi, c0, nc, kls, kle, koff, dt, ice, sfc_warm, &
       thref, exner_in, p_in, dz_in, rho_in, zth, sth, zw, &
       zqv, zql, zqr, znl, znr, zqi, zqs, zqg, zni, zns, zng, &
       sqv, sql, sqr, snl, snr, sqi, sqs, sqg, sni, sns, sng, &
       surf_precip, surf_cloud, surf_rain, dg_on, dg_precip, dg_srain, dg_scloud, dg_praut, dg_pracw, dg_prevp, &
       dg_pcond, dg_psedl, dg_psedr, dg_dthce, dg_dqvce, dg_dth, dg_dqv, dg_dqc, dg_dqr)
    integer, intent(in) :: nz, ny, nx, ys, xs, nyi, c0, nc, kls, kle, koff
    real(wp), intent(in) :: dt
    logical, intent(in) :: ice, sfc_warm, dg_on
    real(kind=DEFAULT_PRECISION), intent(in) :: thref(nz), exner_in(nz), p_in(nz), dz_in(nz), rho_in(nz)
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: zth, zw, zqv, zql, zqr, znl, znr, zqi, zqs, zqg, zni, &
        zns, zng
    real(kind=FIELD_PRECISION), intent(inout), dimension(nz, ny, nx) :: sth, sqv, sql, sqr, snl, snr, sqi, sqs, sqg, sni, sns, sng
    real(wp), intent(inout) :: surf_precip(:,:), surf_cloud(:,:), surf_rain(:,:)
    real, intent(inout) :: dg_precip(:,:), dg_srain(:,:), dg_scloud(:,:)
    real, intent(inout), dimension(:,:,:) :: dg_praut, dg_pracw, dg_prevp, dg_pcond, dg_psedl, dg_psedr, &
         dg_dthce, dg_dqvce, dg_dth, dg_dqv, dg_dqc, dg_dqr
    integer :: cc, c, i, j, k, kc, nzc, jl, il2, ith, cfl, cfr, cfi, cfs, cfg
    integer :: xqv, xql, xqr, xnl, xnr, xqi, xqs, xqg, xni, xns, xng

    ith=cs_i_th; xqv=cs_i_qv; xql=cs_i_ql; xqr=cs_i_qr; xnl=cs_i_nl; xnr=cs_i_nr
    xqi=cs_i_qi; xqs=cs_i_qs; xqg=cs_i_qg; xni=cs_i_ni; xns=cs_i_ns; xng=cs_i_ng
    cfl=i_cfl; cfr=i_cfr; cfi=i_cfi; cfs=i_cfs; cfg=i_cfg
    nzc=kle-kls+1
    !$acc parallel loop gang vector vector_length(64) default(present)
    do cc=1, nc
      c=c0+cc-1
      j=ys+mod(c-1, nyi); i=xs+(c-1)/nyi
      do kc=1, nzc
        k=kc+kls-1
        cw_q(kc, ith, cc)=zth(k,j,i)+thref(k)
        cw_dq(kc, ith, cc)=sth(k,j,i)
        cw_q(kc, xqv, cc)=zqv(k,j,i)
        cw_dq(kc, xqv, cc)=sqv(k,j,i)
        cw_q(kc, xql, cc)=zql(k,j,i)
        cw_dq(kc, xql, cc)=sql(k,j,i)
        cw_q(kc, xqr, cc)=zqr(k,j,i)
        cw_dq(kc, xqr, cc)=sqr(k,j,i)
        cw_q(kc, xnl, cc)=znl(k,j,i)
        cw_dq(kc, xnl, cc)=snl(k,j,i)
        cw_q(kc, xnr, cc)=znr(k,j,i)
        cw_dq(kc, xnr, cc)=snr(k,j,i)
        if (ice) then
          cw_q(kc, xqi, cc)=zqi(k,j,i)
          cw_dq(kc, xqi, cc)=sqi(k,j,i)
          cw_q(kc, xqs, cc)=zqs(k,j,i)
          cw_dq(kc, xqs, cc)=sqs(k,j,i)
          cw_q(kc, xqg, cc)=zqg(k,j,i)
          cw_dq(kc, xqg, cc)=sqg(k,j,i)
          cw_q(kc, xni, cc)=zni(k,j,i)
          cw_dq(kc, xni, cc)=sni(k,j,i)
          cw_q(kc, xns, cc)=zns(k,j,i)
          cw_dq(kc, xns, cc)=sns(k,j,i)
          cw_q(kc, xng, cc)=zng(k,j,i)
          cw_dq(kc, xng, cc)=sng(k,j,i)
        end if
        cw_cf(kc, cfl, cc)=1.0_wp
        cw_cf(kc, cfr, cc)=1.0_wp
        cw_cf(kc, cfi, cc)=1.0_wp
        cw_cf(kc, cfs, cc)=1.0_wp
        cw_cf(kc, cfg, cc)=1.0_wp
        pf_w(kc, cc)=zw(kc+koff,j,i)
      end do
      call set_passive_column(cc, koff, rho_in, p_in, exner_in, dz_in, cw_q(:,:,cc))
      call microphysics_column(cc, dt)
      do kc=1, nzc
        k=kc+kls-1
        sth(k,j,i)=sth(k,j,i)+cw_tend(kc, ith, cc)
        sqv(k,j,i)=sqv(k,j,i)+cw_tend(kc, xqv, cc)
        sql(k,j,i)=sql(k,j,i)+cw_tend(kc, xql, cc)
        sqr(k,j,i)=sqr(k,j,i)+cw_tend(kc, xqr, cc)
        snl(k,j,i)=snl(k,j,i)+cw_tend(kc, xnl, cc)
        snr(k,j,i)=snr(k,j,i)+cw_tend(kc, xnr, cc)
        if (ice) then
          sqi(k,j,i)=sqi(k,j,i)+cw_tend(kc, xqi, cc)
          sqs(k,j,i)=sqs(k,j,i)+cw_tend(kc, xqs, cc)
          sqg(k,j,i)=sqg(k,j,i)+cw_tend(kc, xqg, cc)
          sni(k,j,i)=sni(k,j,i)+cw_tend(kc, xni, cc)
          sns(k,j,i)=sns(k,j,i)+cw_tend(kc, xns, cc)
          sng(k,j,i)=sng(k,j,i)+cw_tend(kc, xng, cc)
        end if
      end do
      do k=1, kls-1   ! below kls the CPU path adds the input source term again
        sth(k,j,i)=sth(k,j,i)+real(sth(k,j,i), wp)
        sqv(k,j,i)=sqv(k,j,i)+real(sqv(k,j,i), wp)
        sql(k,j,i)=sql(k,j,i)+real(sql(k,j,i), wp)
        sqr(k,j,i)=sqr(k,j,i)+real(sqr(k,j,i), wp)
        snl(k,j,i)=snl(k,j,i)+real(snl(k,j,i), wp)
        snr(k,j,i)=snr(k,j,i)+real(snr(k,j,i), wp)
        if (ice) then
          sqi(k,j,i)=sqi(k,j,i)+real(sqi(k,j,i), wp)
          sqs(k,j,i)=sqs(k,j,i)+real(sqs(k,j,i), wp)
          sqg(k,j,i)=sqg(k,j,i)+real(sqg(k,j,i), wp)
          sni(k,j,i)=sni(k,j,i)+real(sni(k,j,i), wp)
          sns(k,j,i)=sns(k,j,i)+real(sns(k,j,i), wp)
          sng(k,j,i)=sng(k,j,i)+real(sng(k,j,i), wp)
        end if
      end do
      ! GPU port: through default REAL, as timestep_callback (casdiags%Surface*R are default REAL)
      if (sfc_warm) then
        surf_precip(j-ys+1, i-xs+1)=real(col_surf_rain(cc))
        surf_cloud(j-ys+1, i-xs+1)=real(col_surf_cloud(cc))
        surf_rain(j-ys+1, i-xs+1)=real(col_surf_rain(cc))-real(col_surf_cloud(cc))
      else
        surf_precip(j-ys+1, i-xs+1)=real(col_surf_rain(cc))+real(col_surf_snow(cc))
      end if
      if (dg_on) then   ! as populate_casim_monc_dg (MONC level k = CASIM level kc)
        jl=j-ys+1; il2=i-xs+1
        dg_precip(jl, il2)=real(col_surf_rain(cc))
        dg_srain(jl, il2)=real(col_surf_rain(cc))
        dg_scloud(jl, il2)=real(col_surf_cloud(cc))
        do kc=1, nzc
          k=kc+kls-1
          dg_praut(k, jl, il2)=col_dg(kc, 1, cc)
          dg_pracw(k, jl, il2)=col_dg(kc, 2, cc)
          dg_prevp(k, jl, il2)=col_dg(kc, 3, cc)
          dg_pcond(k, jl, il2)=col_dg(kc, 4, cc)
          dg_psedl(k, jl, il2)=col_dg(kc, 5, cc)
          dg_psedr(k, jl, il2)=col_dg(kc, 6, cc)
          dg_dthce(k, jl, il2)=col_dg(kc, 7, cc)
          dg_dqvce(k, jl, il2)=col_dg(kc, 8, cc)
          dg_dth(k, jl, il2)=cw_tend(kc, ith, cc)
          dg_dqv(k, jl, il2)=cw_tend(kc, xqv, cc)
          dg_dqc(k, jl, il2)=cw_tend(kc, xql, cc)
          dg_dqr(k, jl, il2)=cw_tend(kc, xqr, cc)
        end do
      end if
    end do
  end subroutine casim_column_kernel

  !> Point kernels: pack MONC fields of columns c0 .. c0+nc-1 into CASIM slots (as casim_column_kernel), the point
  !! kernels, unpack (tendencies, below-kls doubling, surface rates, warm diagnostics) as casim_column_kernel does
  subroutine casim_point_chunk(nz, ny, nx, ys, xs, nyi, c0, nc, kls, kle, koff, dt, ice, sfc_warm, tstep, &
       thref, exner_in, p_in, dz_in, rho_in, zth, sth, zw, zqv, zql, zqr, znl, znr, zqi, zqs, zqg, zni, zns, zng, &
       sqv, sql, sqr, snl, snr, sqi, sqs, sqg, sni, sns, sng, &
       surf_precip, surf_cloud, surf_rain, dg_on, dg_precip, dg_srain, dg_scloud, dg_praut, dg_pracw, dg_prevp, &
       dg_pcond, dg_psedl, dg_psedr, dg_dthce, dg_dqvce, dg_dth, dg_dqv, dg_dqc, dg_dqr)
    integer, intent(in) :: nz, ny, nx, ys, xs, nyi, c0, nc, kls, kle, koff, tstep
    real(wp), intent(in) :: dt
    logical, intent(in) :: ice, sfc_warm, dg_on
    real(kind=DEFAULT_PRECISION), intent(in) :: thref(nz), exner_in(nz), p_in(nz), dz_in(nz), rho_in(nz)
    real(kind=FIELD_PRECISION), intent(in), dimension(nz, ny, nx) :: zth, zw, zqv, zql, zqr, znl, znr, zqi, zqs, zqg, zni, &
        zns, zng
    real(kind=FIELD_PRECISION), intent(inout), dimension(nz, ny, nx) :: sth, sqv, sql, sqr, snl, snr, sqi, sqs, sqg, sni, &
        sns, sng
    real(wp), intent(inout) :: surf_precip(:,:), surf_cloud(:,:), surf_rain(:,:)
    real, intent(inout) :: dg_precip(:,:), dg_srain(:,:), dg_scloud(:,:)
    real, intent(inout), dimension(:,:,:) :: dg_praut, dg_pracw, dg_prevp, dg_pcond, dg_psedl, dg_psedr, &
         dg_dthce, dg_dqvce, dg_dth, dg_dqv, dg_dqc, dg_dqr
    integer :: cc, c, i, j, k, kc, nzc, jl, il2, ith, xqv, xql, xqr, xnl, xnr, nact, cnt(CASIM_PT_NCNT), nsub, nsed
    integer :: xqi, xqs, xqg, xni, xns, xng
    real(wp) :: stl, sdl
    character(len=800) :: msg
    ith=cs_i_th; xqv=cs_i_qv; xql=cs_i_ql; xqr=cs_i_qr; xnl=cs_i_nl; xnr=cs_i_nr
    xqi=cs_i_qi; xqs=cs_i_qs; xqg=cs_i_qg; xni=cs_i_ni; xns=cs_i_ns; xng=cs_i_ng
    nzc=kle-kls+1
    !$acc parallel loop default(present)
    do kc=1, nzc   ! passive profiles at CASIM levels (set_passive_column: level kc from index kc+koff)
      pk_rho(kc,1)=rho_in(kc+koff); pk_p(kc,1)=p_in(kc+koff); pk_ex(kc,1)=exner_in(kc+koff); pk_dz(kc,1)=dz_in(kc+koff)
    end do
    !$acc parallel loop collapse(2) default(present)
    do cc=1, nc
      do kc=1, nzc
        c=c0+cc-1
        j=ys+mod(c-1, nyi); i=xs+(c-1)/nyi
        k=kc+kls-1
        pk_q(kc, cc, ith)=zth(k,j,i)+thref(k)
        pk_dq(kc, cc, ith)=sth(k,j,i)
        pk_q(kc, cc, xqv)=zqv(k,j,i)
        pk_dq(kc, cc, xqv)=sqv(k,j,i)
        pk_q(kc, cc, xql)=zql(k,j,i)
        pk_dq(kc, cc, xql)=sql(k,j,i)
        pk_q(kc, cc, xqr)=zqr(k,j,i)
        pk_dq(kc, cc, xqr)=sqr(k,j,i)
        pk_q(kc, cc, xnl)=znl(k,j,i)
        pk_dq(kc, cc, xnl)=snl(k,j,i)
        pk_q(kc, cc, xnr)=znr(k,j,i)
        pk_dq(kc, cc, xnr)=snr(k,j,i)
        if (ice) then
          pk_q(kc, cc, xqi)=zqi(k,j,i)
          pk_dq(kc, cc, xqi)=sqi(k,j,i)
          pk_q(kc, cc, xqs)=zqs(k,j,i)
          pk_dq(kc, cc, xqs)=sqs(k,j,i)
          pk_q(kc, cc, xqg)=zqg(k,j,i)
          pk_dq(kc, cc, xqg)=sqg(k,j,i)
          pk_q(kc, cc, xni)=zni(k,j,i)
          pk_dq(kc, cc, xni)=sni(k,j,i)
          pk_q(kc, cc, xns)=zns(k,j,i)
          pk_dq(kc, cc, xns)=sns(k,j,i)
          pk_q(kc, cc, xng)=zng(k,j,i)
          pk_dq(kc, cc, xng)=sng(k,j,i)
          pk_w(kc, cc)=zw(kc+koff,j,i)   ! as casim_column_kernel (pf_w)
        end if
      end do
    end do
    call casim_warm_pt_step(nzc, nc, nxy_alloc, 1, pk_nq, dt, pk_rho, pk_p, pk_ex, pk_dz, pk_q, pk_dq, pk_w, pk_tend, &
         pk_surf, dg_on, pk_dg, pt_mask_mode, pt_ws_nan, pt_count, nact)
    if (pt_count) then
      call casim_column_steps(dt, nsub, stl, nsed, sdl)
      write(msg, '(A,I0,A,I0,A,I0,A,I0,A,I0)') "CASIMPT_ACT step ", tstep, " nsubsteps ", nsub, " nsubseds ", nsed, &
           " active ", nact, " points ", nc*nzc*nsub
      write(*, '(A)') trim(msg)   ! every rank (log_log INFO is filtered by the default level)
    end if
#ifdef CASIM_GPU_COUNT
    call casim_warm_pt_counts(cnt)
    write(msg, '(A,I0,*(1X,I0))') "CASIMPT_CNT step ", tstep, cnt
    write(*, '(A)') trim(msg)
#endif
    !$acc parallel loop default(present)
    do cc=1, nc
      c=c0+cc-1
      j=ys+mod(c-1, nyi); i=xs+(c-1)/nyi
      do kc=1, nzc
        k=kc+kls-1
        sth(k,j,i)=sth(k,j,i)+pk_tend(kc, cc, ith)
        sqv(k,j,i)=sqv(k,j,i)+pk_tend(kc, cc, xqv)
        sql(k,j,i)=sql(k,j,i)+pk_tend(kc, cc, xql)
        sqr(k,j,i)=sqr(k,j,i)+pk_tend(kc, cc, xqr)
        snl(k,j,i)=snl(k,j,i)+pk_tend(kc, cc, xnl)
        snr(k,j,i)=snr(k,j,i)+pk_tend(kc, cc, xnr)
        if (ice) then
          sqi(k,j,i)=sqi(k,j,i)+pk_tend(kc, cc, xqi)
          sqs(k,j,i)=sqs(k,j,i)+pk_tend(kc, cc, xqs)
          sqg(k,j,i)=sqg(k,j,i)+pk_tend(kc, cc, xqg)
          sni(k,j,i)=sni(k,j,i)+pk_tend(kc, cc, xni)
          sns(k,j,i)=sns(k,j,i)+pk_tend(kc, cc, xns)
          sng(k,j,i)=sng(k,j,i)+pk_tend(kc, cc, xng)
        end if
      end do
      do k=1, kls-1   ! below kls the CPU path adds the input source term again
        sth(k,j,i)=sth(k,j,i)+real(sth(k,j,i), wp)
        sqv(k,j,i)=sqv(k,j,i)+real(sqv(k,j,i), wp)
        sql(k,j,i)=sql(k,j,i)+real(sql(k,j,i), wp)
        sqr(k,j,i)=sqr(k,j,i)+real(sqr(k,j,i), wp)
        snl(k,j,i)=snl(k,j,i)+real(snl(k,j,i), wp)
        snr(k,j,i)=snr(k,j,i)+real(snr(k,j,i), wp)
        if (ice) then
          sqi(k,j,i)=sqi(k,j,i)+real(sqi(k,j,i), wp)
          sqs(k,j,i)=sqs(k,j,i)+real(sqs(k,j,i), wp)
          sqg(k,j,i)=sqg(k,j,i)+real(sqg(k,j,i), wp)
          sni(k,j,i)=sni(k,j,i)+real(sni(k,j,i), wp)
          sns(k,j,i)=sns(k,j,i)+real(sns(k,j,i), wp)
          sng(k,j,i)=sng(k,j,i)+real(sng(k,j,i), wp)
        end if
      end do
      if (sfc_warm) then
        surf_precip(j-ys+1, i-xs+1)=real(pk_surf(cc,2))
        surf_cloud(j-ys+1, i-xs+1)=real(pk_surf(cc,1))
        surf_rain(j-ys+1, i-xs+1)=real(pk_surf(cc,2))-real(pk_surf(cc,1))
      else
        surf_precip(j-ys+1, i-xs+1)=real(pk_surf(cc,2))+real(pk_surf(cc,3))
      end if
      if (dg_on) then
        jl=j-ys+1; il2=i-xs+1
        dg_precip(jl, il2)=real(pk_surf(cc,2))
        dg_srain(jl, il2)=real(pk_surf(cc,2))
        dg_scloud(jl, il2)=real(pk_surf(cc,1))
        do kc=1, nzc
          k=kc+kls-1
          dg_praut(k, jl, il2)=pk_dg(kc, cc, 1)
          dg_pracw(k, jl, il2)=pk_dg(kc, cc, 2)
          dg_prevp(k, jl, il2)=pk_dg(kc, cc, 3)
          dg_pcond(k, jl, il2)=pk_dg(kc, cc, 4)
          dg_psedl(k, jl, il2)=pk_dg(kc, cc, 5)
          dg_psedr(k, jl, il2)=pk_dg(kc, cc, 6)
          dg_dthce(k, jl, il2)=pk_dg(kc, cc, 7)
          dg_dqvce(k, jl, il2)=pk_dg(kc, cc, 8)
          dg_dth(k, jl, il2)=pk_tend(kc, cc, ith)
          dg_dqv(k, jl, il2)=pk_tend(kc, cc, xqv)
          dg_dqc(k, jl, il2)=pk_tend(kc, cc, xql)
          dg_dqr(k, jl, il2)=pk_tend(kc, cc, xqr)
        end do
      end if
    end do
  end subroutine casim_point_chunk

#ifdef CASIM_GPU_DGPOISON
  !> CASIM_GPU_DGPOISON (debug builds only): NaN into pk_dg and every allocated casim_monc_dgs array, on the
  !! device (acc kernels; under mem:managed this is the one copy) and so also on the host. 3-D fields: levels kls..kle only. A non-sample-step reader, or a sample
  !! step that does not rewrite an element it outputs, then shows NaN in an output.
  subroutine casim_dgpoison()
    use, intrinsic :: ieee_arithmetic, only : ieee_value, ieee_quiet_nan
    real :: qn
    real(wp) :: qnw
    qn=ieee_value(qn, ieee_quiet_nan); qnw=ieee_value(qnw, ieee_quiet_nan)
    if (allocated(pk_dg)) then
      !$acc kernels default(present)
      pk_dg(:,:,:)=qnw
      !$acc end kernels
    end if
    call casim_dgp2(casim_monc_dgs%precip, qn); call casim_dgp2(casim_monc_dgs%SurfaceCloudR, qn)
    call casim_dgp2(casim_monc_dgs%SurfaceRainR, qn); call casim_dgp2(casim_monc_dgs%SurfaceSnowR, qn)
    call casim_dgp2(casim_monc_dgs%SurfaceGraupR, qn)
    call casim_dgp3(casim_monc_dgs%phomc, qn); call casim_dgp3(casim_monc_dgs%pinuc, qn); call casim_dgp3(casim_monc_dgs%pidep, qn)
    call casim_dgp3(casim_monc_dgs%psdep, qn); call casim_dgp3(casim_monc_dgs%piacw, qn); call casim_dgp3(casim_monc_dgs%psacw, qn)
    call casim_dgp3(casim_monc_dgs%psacr, qn); call casim_dgp3(casim_monc_dgs%pisub, qn); call casim_dgp3(casim_monc_dgs%pssub, qn)
    call casim_dgp3(casim_monc_dgs%pimlt, qn); call casim_dgp3(casim_monc_dgs%psmlt, qn); call casim_dgp3(casim_monc_dgs%psaut, qn)
    call casim_dgp3(casim_monc_dgs%psaci, qn); call casim_dgp3(casim_monc_dgs%praut, qn); call casim_dgp3(casim_monc_dgs%pracw, qn)
    call casim_dgp3(casim_monc_dgs%prevp, qn); call casim_dgp3(casim_monc_dgs%pgacw, qn); call casim_dgp3(casim_monc_dgs%pgacs, qn)
    call casim_dgp3(casim_monc_dgs%pgmlt, qn); call casim_dgp3(casim_monc_dgs%pgsub, qn); call casim_dgp3(casim_monc_dgs%psedi, qn)
    call casim_dgp3(casim_monc_dgs%pseds, qn); call casim_dgp3(casim_monc_dgs%psedr, qn); call casim_dgp3(casim_monc_dgs%psedg, qn)
    call casim_dgp3(casim_monc_dgs%psedl, qn); call casim_dgp3(casim_monc_dgs%pcond, qn)
    call casim_dgp3(casim_monc_dgs%dth_total, qn); call casim_dgp3(casim_monc_dgs%dth_cond_evap, qn)
    call casim_dgp3(casim_monc_dgs%dqv_total, qn); call casim_dgp3(casim_monc_dgs%dqv_cond_evap, qn)
    call casim_dgp3(casim_monc_dgs%dqc, qn); call casim_dgp3(casim_monc_dgs%dqr, qn); call casim_dgp3(casim_monc_dgs%dqi, qn)
    call casim_dgp3(casim_monc_dgs%dqs, qn); call casim_dgp3(casim_monc_dgs%dqg, qn)
  end subroutine casim_dgpoison

  subroutine casim_dgp3(a, qn)
    real, allocatable, intent(inout) :: a(:,:,:)
    real, intent(in) :: qn
    if (.not. allocated(a)) return
    ! only the levels the kernels write (kls..kle); level 1 (and the top when casim_fix_levels) is never written by any kernel,
    ! stays 0 from allocation, and is in the profile totals' output
    !$acc kernels
    a(kls:kle,:,:)=qn
    !$acc end kernels
  end subroutine casim_dgp3

  subroutine casim_dgp2(a, qn)
    real, allocatable, intent(inout) :: a(:,:)
    real, intent(in) :: qn
    if (.not. allocated(a)) return
    !$acc kernels
    a(:,:)=qn
    !$acc end kernels
  end subroutine casim_dgp2
#endif

#ifdef CASIM_GPU_DGCK
  !> CASIM_GPU_DGCK (debug builds only): after every step, per ice diagnostic field (the 23 level fields of
  !! casim_ice_dg_kernel and precip, SurfaceSnowR, SurfaceGraupR), the count of non-zero elements, a position-weighted
  !! sum (value * (k + 1000 j + 1000000 i), double; unique weights only while k < 1000 and j < 1000) and an exact integer
  !! hash over the bit patterns (h = ieor(ishftc(h, 7), bits * p), p = 1 + linear position), both serial in a fixed order
  !! on the host: the sum sees a systematic misplacement, the hash any changed bit at any position. Compare lines only
  !! between builds with the same flags. First call: the 23 lon flags.
  subroutine casim_dgck(ts)
    integer, intent(in) :: ts
    logical, save :: first=.true.
    if (first) then
      first=.false.
      print '(A,23(1X,L1))', 'CASIMPT_DGLON phomc..psedg,dqi,dqs,dqg:', &
           casdiags%l_phomc, casdiags%l_pinuc, casdiags%l_pidep, casdiags%l_piacw, casdiags%l_pisub, casdiags%l_pimlt, &
           casdiags%l_psedi, casdiags%l_psmlt, casdiags%l_psaut, casdiags%l_psaci, casdiags%l_psacw, casdiags%l_psacr, &
           casdiags%l_pssub, casdiags%l_psdep, casdiags%l_pseds, casdiags%l_pgacw, casdiags%l_pgacs, casdiags%l_pgmlt, &
           casdiags%l_pgsub, casdiags%l_psedg, casdiags%l_dqi, casdiags%l_dqs, casdiags%l_dqg
    end if
    if (allocated(casim_monc_dgs%phomc)) then; call casim_dgck3('phomc', casim_monc_dgs%phomc, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' phomc unallocated'; end if
    if (allocated(casim_monc_dgs%pinuc)) then; call casim_dgck3('pinuc', casim_monc_dgs%pinuc, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' pinuc unallocated'; end if
    if (allocated(casim_monc_dgs%pidep)) then; call casim_dgck3('pidep', casim_monc_dgs%pidep, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' pidep unallocated'; end if
    if (allocated(casim_monc_dgs%piacw)) then; call casim_dgck3('piacw', casim_monc_dgs%piacw, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' piacw unallocated'; end if
    if (allocated(casim_monc_dgs%pisub)) then; call casim_dgck3('pisub', casim_monc_dgs%pisub, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' pisub unallocated'; end if
    if (allocated(casim_monc_dgs%pimlt)) then; call casim_dgck3('pimlt', casim_monc_dgs%pimlt, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' pimlt unallocated'; end if
    if (allocated(casim_monc_dgs%psedi)) then; call casim_dgck3('psedi', casim_monc_dgs%psedi, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' psedi unallocated'; end if
    if (allocated(casim_monc_dgs%psmlt)) then; call casim_dgck3('psmlt', casim_monc_dgs%psmlt, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' psmlt unallocated'; end if
    if (allocated(casim_monc_dgs%psaut)) then; call casim_dgck3('psaut', casim_monc_dgs%psaut, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' psaut unallocated'; end if
    if (allocated(casim_monc_dgs%psaci)) then; call casim_dgck3('psaci', casim_monc_dgs%psaci, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' psaci unallocated'; end if
    if (allocated(casim_monc_dgs%psacw)) then; call casim_dgck3('psacw', casim_monc_dgs%psacw, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' psacw unallocated'; end if
    if (allocated(casim_monc_dgs%psacr)) then; call casim_dgck3('psacr', casim_monc_dgs%psacr, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' psacr unallocated'; end if
    if (allocated(casim_monc_dgs%pssub)) then; call casim_dgck3('pssub', casim_monc_dgs%pssub, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' pssub unallocated'; end if
    if (allocated(casim_monc_dgs%psdep)) then; call casim_dgck3('psdep', casim_monc_dgs%psdep, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' psdep unallocated'; end if
    if (allocated(casim_monc_dgs%pseds)) then; call casim_dgck3('pseds', casim_monc_dgs%pseds, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' pseds unallocated'; end if
    if (allocated(casim_monc_dgs%pgacw)) then; call casim_dgck3('pgacw', casim_monc_dgs%pgacw, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' pgacw unallocated'; end if
    if (allocated(casim_monc_dgs%pgacs)) then; call casim_dgck3('pgacs', casim_monc_dgs%pgacs, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' pgacs unallocated'; end if
    if (allocated(casim_monc_dgs%pgmlt)) then; call casim_dgck3('pgmlt', casim_monc_dgs%pgmlt, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' pgmlt unallocated'; end if
    if (allocated(casim_monc_dgs%pgsub)) then; call casim_dgck3('pgsub', casim_monc_dgs%pgsub, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' pgsub unallocated'; end if
    if (allocated(casim_monc_dgs%psedg)) then; call casim_dgck3('psedg', casim_monc_dgs%psedg, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' psedg unallocated'; end if
    if (allocated(casim_monc_dgs%dqi)) then; call casim_dgck3('dqi', casim_monc_dgs%dqi, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' dqi unallocated'; end if
    if (allocated(casim_monc_dgs%dqs)) then; call casim_dgck3('dqs', casim_monc_dgs%dqs, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' dqs unallocated'; end if
    if (allocated(casim_monc_dgs%dqg)) then; call casim_dgck3('dqg', casim_monc_dgs%dqg, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' dqg unallocated'; end if
    if (allocated(casim_monc_dgs%precip)) then; call casim_dgck2('precip', casim_monc_dgs%precip, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' precip unallocated'; end if
    if (allocated(casim_monc_dgs%SurfaceSnowR)) then; call casim_dgck2('SurfaceSnowR', casim_monc_dgs%SurfaceSnowR, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' SurfaceSnowR unallocated'; end if
    if (allocated(casim_monc_dgs%SurfaceGraupR)) then; call casim_dgck2('SurfaceGraupR', casim_monc_dgs%SurfaceGraupR, ts); else; print '(A,I0,A)', 'CASIMPT_DGCK ', ts, ' SurfaceGraupR unallocated'; end if
  end subroutine casim_dgck

  subroutine casim_dgck3(nm, a, ts)
    character(len=*), intent(in) :: nm
    real, intent(inout) :: a(:,:,:)
    integer, intent(in) :: ts
    real(kind=8) :: sw
    integer(kind=8) :: h, p
    integer :: i, j, k, n
    !$acc update self(a) if_present
    sw=0.0d0; n=0; h=0_8; p=0_8
    do i=1, size(a, 3)
      do j=1, size(a, 2)
        do k=1, size(a, 1)
          if (a(k, j, i) /= 0.0) n=n+1
          sw=sw+real(a(k, j, i), 8)*real(k+1000*j+1000000*i, 8)
          p=p+1_8; h=ieor(ishftc(h, 7), dgck_bits(a(k, j, i))*p)
        end do
      end do
    end do
    print '(A,I0,1X,A,1X,I0,1X,ES26.17E3,1X,I0)', 'CASIMPT_DGCK ', ts, nm, n, sw, h
  end subroutine casim_dgck3

  subroutine casim_dgck2(nm, a, ts)
    character(len=*), intent(in) :: nm
    real, intent(inout) :: a(:,:)
    integer, intent(in) :: ts
    real(kind=8) :: sw
    integer(kind=8) :: h, p
    integer :: i, j, n
    !$acc update self(a) if_present
    sw=0.0d0; n=0; h=0_8; p=0_8
    do i=1, size(a, 2)
      do j=1, size(a, 1)
        if (a(j, i) /= 0.0) n=n+1
        sw=sw+real(a(j, i), 8)*real(j+1000*i, 8)
        p=p+1_8; h=ieor(ishftc(h, 7), dgck_bits(a(j, i))*p)
      end do
    end do
    print '(A,I0,1X,A,1X,I0,1X,ES26.17E3,1X,I0)', 'CASIMPT_DGCK ', ts, nm, n, sw, h
  end subroutine casim_dgck2

  !> The bit pattern of a default real as a non-negative integer below 2**32 (a 64-bit real is folded: low xor high
  !! word), so bits * position (position < 2**31) stays below 2**63: no integer overflow in the hash.
  integer(kind=8) function dgck_bits(x)
    real, intent(in) :: x
    integer(kind=8), parameter :: m32=4294967295_8
    if (storage_size(x) == 32) then
      dgck_bits=iand(int(transfer(x, 0_4), 8), m32)
    else
      dgck_bits=iand(ieor(transfer(x, 0_8), ishft(transfer(x, 0_8), -32)), m32)
    end if
  end function dgck_bits
#endif

  !> After casim_column_kernel, for the same chunk: the ice diagnostics of its columns (col_dg slots 9-28, the ice
  !! tendencies, surface snow and graupel) into casim_monc_dgs, as populate_casim_monc_dg does for ice
  subroutine casim_ice_dg_kernel(ny, nx, ys, xs, nyi, c0, nc, kls, kle, pt, l_snow, l_graup, l_precip, lon, dg_precip, &
       dg_ssnow, dg_sgraup, &
       dg_phomc, dg_pinuc, dg_pidep, dg_piacw, dg_pisub, dg_pimlt, dg_psedi, dg_psmlt, dg_psaut, dg_psaci, dg_psacw, dg_psacr, dg_pssub, dg_psdep, dg_pseds, dg_pgacw, dg_pgacs, dg_pgmlt, dg_pgsub, dg_psedg, &
       dg_dqi, dg_dqs, dg_dqg)
    integer, intent(in) :: ny, nx, ys, xs, nyi, c0, nc, kls, kle
    logical, intent(in) :: pt   ! .true.: the point path's pk_dg, pk_tend, pk_surf; else the column's
    logical, intent(in) :: l_snow, l_graup, l_precip, lon(23)   ! lon: casdiags%l_<x> of the 20 rates, dqi, dqs, dqg
    real, intent(inout) :: dg_precip(:,:), dg_ssnow(:,:), dg_sgraup(:,:)
    real, intent(inout), dimension(:,:,:) :: dg_phomc, dg_pinuc, dg_pidep, dg_piacw, dg_pisub, dg_pimlt, dg_psedi, dg_psmlt, dg_psaut, dg_psaci, dg_psacw, dg_psacr, dg_pssub, dg_psdep, dg_pseds, dg_pgacw, dg_pgacs, dg_pgmlt, dg_pgsub, dg_psedg, &
         dg_dqi, dg_dqs, dg_dqg
    integer :: cc, c, i, j, k, kc, nzc, jl, il2, xqi, xqs, xqg

    xqi=cs_i_qi; xqs=cs_i_qs; xqg=cs_i_qg
    nzc=kle-kls+1
    if (pt) then
#ifndef CASIM_GPU_NO_DGPT
    ! CASIM_GPU_DGPT (-DCASIM_GPU_NO_DGPT restores the one-thread-per-column kernel below): the surface values
    ! in one kernel over columns (statements and nesting verbatim), then the 23 level copies in one kernel over (column, level)
    ! with the level innermost. Copies only (and the one unchanged precip add): values bitwise those of the old kernel.
    !$acc parallel loop gang vector default(present)
    do cc=1, nc
      c=c0+cc-1
      j=ys+mod(c-1, nyi); i=xs+(c-1)/nyi
      jl=j-ys+1; il2=i-xs+1
      if (l_snow) then
        dg_ssnow(jl, il2)=pk_surf(cc,3)
        if (l_precip) dg_precip(jl, il2)=real(pk_surf(cc,2))+real(pk_surf(cc,3))   ! single add, as the CPU path
      end if
      if (l_graup) dg_sgraup(jl, il2)=pk_surf(cc,4)
    end do
    !$acc parallel loop gang vector collapse(2) default(present) copyin(lon) private(c, j, i, jl, il2, k)
    do cc=1, nc
      do kc=1, nzc
        c=c0+cc-1
        j=ys+mod(c-1, nyi); i=xs+(c-1)/nyi
        jl=j-ys+1; il2=i-xs+1
        k=kc+kls-1
        if (lon(1)) dg_phomc(k, jl, il2)=pk_dg(kc, cc, 9)
        if (lon(2)) dg_pinuc(k, jl, il2)=pk_dg(kc, cc, 10)
#ifdef CASIM_GPU_FAULT_DG_LEVEL
        if (lon(3)) dg_pidep(k, jl, il2)=pk_dg(min(kc+1, nzc), cc, 11)   ! deliberate fault: level shifted by one
#else
        if (lon(3)) dg_pidep(k, jl, il2)=pk_dg(kc, cc, 11)
#endif
          if (lon(4)) dg_piacw(k, jl, il2)=pk_dg(kc, cc, 12)
          if (lon(5)) dg_pisub(k, jl, il2)=pk_dg(kc, cc, 13)
          if (lon(6)) dg_pimlt(k, jl, il2)=pk_dg(kc, cc, 14)
          if (lon(7)) dg_psedi(k, jl, il2)=pk_dg(kc, cc, 15)
          if (lon(8)) dg_psmlt(k, jl, il2)=pk_dg(kc, cc, 16)
          if (lon(9)) dg_psaut(k, jl, il2)=pk_dg(kc, cc, 17)
          if (lon(10)) dg_psaci(k, jl, il2)=pk_dg(kc, cc, 18)
          if (lon(11)) dg_psacw(k, jl, il2)=pk_dg(kc, cc, 19)
          if (lon(12)) dg_psacr(k, jl, il2)=pk_dg(kc, cc, 20)
          if (lon(13)) dg_pssub(k, jl, il2)=pk_dg(kc, cc, 21)
          if (lon(14)) dg_psdep(k, jl, il2)=pk_dg(kc, cc, 22)
          if (lon(15)) dg_pseds(k, jl, il2)=pk_dg(kc, cc, 23)
          if (lon(16)) dg_pgacw(k, jl, il2)=pk_dg(kc, cc, 24)
          if (lon(17)) dg_pgacs(k, jl, il2)=pk_dg(kc, cc, 25)
          if (lon(18)) dg_pgmlt(k, jl, il2)=pk_dg(kc, cc, 26)
          if (lon(19)) dg_pgsub(k, jl, il2)=pk_dg(kc, cc, 27)
          if (lon(20)) dg_psedg(k, jl, il2)=pk_dg(kc, cc, 28)
          if (lon(21)) dg_dqi(k, jl, il2)=pk_tend(kc, cc, xqi)
          if (lon(22)) dg_dqs(k, jl, il2)=pk_tend(kc, cc, xqs)
          if (lon(23)) dg_dqg(k, jl, il2)=pk_tend(kc, cc, xqg)
      end do
    end do
#else
    !$acc parallel loop gang vector vector_length(64) default(present) copyin(lon)
    do cc=1, nc
      c=c0+cc-1
      j=ys+mod(c-1, nyi); i=xs+(c-1)/nyi
      jl=j-ys+1; il2=i-xs+1
      if (l_snow) then
        dg_ssnow(jl, il2)=pk_surf(cc,3)
        if (l_precip) dg_precip(jl, il2)=real(pk_surf(cc,2))+real(pk_surf(cc,3))   ! single add, as the CPU path
      end if
      if (l_graup) dg_sgraup(jl, il2)=pk_surf(cc,4)
      do kc=1, nzc
        k=kc+kls-1
        if (lon(1)) dg_phomc(k, jl, il2)=pk_dg(kc, cc, 9)
        if (lon(2)) dg_pinuc(k, jl, il2)=pk_dg(kc, cc, 10)
        if (lon(3)) dg_pidep(k, jl, il2)=pk_dg(kc, cc, 11)
        if (lon(4)) dg_piacw(k, jl, il2)=pk_dg(kc, cc, 12)
        if (lon(5)) dg_pisub(k, jl, il2)=pk_dg(kc, cc, 13)
        if (lon(6)) dg_pimlt(k, jl, il2)=pk_dg(kc, cc, 14)
        if (lon(7)) dg_psedi(k, jl, il2)=pk_dg(kc, cc, 15)
        if (lon(8)) dg_psmlt(k, jl, il2)=pk_dg(kc, cc, 16)
        if (lon(9)) dg_psaut(k, jl, il2)=pk_dg(kc, cc, 17)
        if (lon(10)) dg_psaci(k, jl, il2)=pk_dg(kc, cc, 18)
        if (lon(11)) dg_psacw(k, jl, il2)=pk_dg(kc, cc, 19)
        if (lon(12)) dg_psacr(k, jl, il2)=pk_dg(kc, cc, 20)
        if (lon(13)) dg_pssub(k, jl, il2)=pk_dg(kc, cc, 21)
        if (lon(14)) dg_psdep(k, jl, il2)=pk_dg(kc, cc, 22)
        if (lon(15)) dg_pseds(k, jl, il2)=pk_dg(kc, cc, 23)
        if (lon(16)) dg_pgacw(k, jl, il2)=pk_dg(kc, cc, 24)
        if (lon(17)) dg_pgacs(k, jl, il2)=pk_dg(kc, cc, 25)
        if (lon(18)) dg_pgmlt(k, jl, il2)=pk_dg(kc, cc, 26)
        if (lon(19)) dg_pgsub(k, jl, il2)=pk_dg(kc, cc, 27)
        if (lon(20)) dg_psedg(k, jl, il2)=pk_dg(kc, cc, 28)
        if (lon(21)) dg_dqi(k, jl, il2)=pk_tend(kc, cc, xqi)
        if (lon(22)) dg_dqs(k, jl, il2)=pk_tend(kc, cc, xqs)
        if (lon(23)) dg_dqg(k, jl, il2)=pk_tend(kc, cc, xqg)
      end do
    end do
#endif
      return
    end if
    !$acc parallel loop gang vector vector_length(64) default(present) copyin(lon)
    do cc=1, nc
      c=c0+cc-1
      j=ys+mod(c-1, nyi); i=xs+(c-1)/nyi
      jl=j-ys+1; il2=i-xs+1
      if (l_snow) then
        dg_ssnow(jl, il2)=col_surf_snow(cc)
        if (l_precip) dg_precip(jl, il2)=real(col_surf_rain(cc))+real(col_surf_snow(cc))   ! single add, as the CPU path
      end if
      if (l_graup) dg_sgraup(jl, il2)=col_surf_graup(cc)
      do kc=1, nzc
        k=kc+kls-1
        if (lon(1)) dg_phomc(k, jl, il2)=col_dg(kc, 9, cc)
        if (lon(2)) dg_pinuc(k, jl, il2)=col_dg(kc, 10, cc)
        if (lon(3)) dg_pidep(k, jl, il2)=col_dg(kc, 11, cc)
        if (lon(4)) dg_piacw(k, jl, il2)=col_dg(kc, 12, cc)
        if (lon(5)) dg_pisub(k, jl, il2)=col_dg(kc, 13, cc)
        if (lon(6)) dg_pimlt(k, jl, il2)=col_dg(kc, 14, cc)
        if (lon(7)) dg_psedi(k, jl, il2)=col_dg(kc, 15, cc)
        if (lon(8)) dg_psmlt(k, jl, il2)=col_dg(kc, 16, cc)
        if (lon(9)) dg_psaut(k, jl, il2)=col_dg(kc, 17, cc)
        if (lon(10)) dg_psaci(k, jl, il2)=col_dg(kc, 18, cc)
        if (lon(11)) dg_psacw(k, jl, il2)=col_dg(kc, 19, cc)
        if (lon(12)) dg_psacr(k, jl, il2)=col_dg(kc, 20, cc)
        if (lon(13)) dg_pssub(k, jl, il2)=col_dg(kc, 21, cc)
        if (lon(14)) dg_psdep(k, jl, il2)=col_dg(kc, 22, cc)
        if (lon(15)) dg_pseds(k, jl, il2)=col_dg(kc, 23, cc)
        if (lon(16)) dg_pgacw(k, jl, il2)=col_dg(kc, 24, cc)
        if (lon(17)) dg_pgacs(k, jl, il2)=col_dg(kc, 25, cc)
        if (lon(18)) dg_pgmlt(k, jl, il2)=col_dg(kc, 26, cc)
        if (lon(19)) dg_pgsub(k, jl, il2)=col_dg(kc, 27, cc)
        if (lon(20)) dg_psedg(k, jl, il2)=col_dg(kc, 28, cc)
        if (lon(21)) dg_dqi(k, jl, il2)=cw_tend(kc, xqi, cc)
        if (lon(22)) dg_dqs(k, jl, il2)=cw_tend(kc, xqs, cc)
        if (lon(23)) dg_dqg(k, jl, il2)=cw_tend(kc, xqg, cc)
      end do
    end do
  end subroutine casim_ice_dg_kernel

  !> Called for each column per timestep this will calculate the microphysical tendencies
  !! @param current_state The current model state
  subroutine timestep_callback(current_state)
    type(model_state_type), target, intent(inout) :: current_state

    REAL(wp) :: dtwp
    INTEGER :: icol, jcol, iqx, target_x_index, target_y_index

    icol=current_state%column_local_x
    jcol=current_state%column_local_y
    target_y_index=jcol-current_state%local_grid%halo_size(Y_INDEX)
    target_x_index=icol-current_state%local_grid%halo_size(X_INDEX)

    !if (current_state%first_timestep_column) then
    !   psedl_tot(:)= 0.0_DEFAULT_PRECISION
    !   pcond_tot(:)= 0.0_DEFAULT_PRECISION
    !endif


    ! No need to do casim calculations in the halos or on the first timestep
    ! unless this is a reconfiguration run
    if (current_state%halo_column .or. &
            (current_state%timestep < 2 .and. (.not. current_state%reconfig_run)) ) return

    if (current_state%field_stepping == FORWARD_STEPPING)then
      call log_master_log(LOG_ERROR, 'Currently, CASIM assumes CENTERED_STEPPING')
      dtwp = current_state%dtm
    else
      dtwp = 2.0*current_state%dtm
    end if

    ! Initialize aerosol fields to zero...
    AitkenSolMass = 0.0
    dAitkenSolMass = 0.0
    AitkenSolNumber = 0.0
    dAitkenSolNumber = 0.0
    AccumSolMass = 0.0
    dAccumSolMass = 0.0
    AccumSolNumber = 0.0
    dAccumSolNumber = 0.0
    CoarseSolMass = 0.0
    dCoarseSolMass = 0.0
    CoarseSolNumber = 0.0
    dCoarseSolNumber = 0.0
    ActiveSolLiquid = 0.0
    dActiveSolLiquid = 0.0
    CoarseDustMass = 0.0
    dCoarseDustMass = 0.0
    CoarseDustNumber = 0.0
    dCoarseDustNumber = 0.0
    ActiveInsolIce = 0.0
    dActiveInsolIce = 0.0
    ActiveSolIce = 0.0
    dActiveSolIce = 0.0
    ActiveInsolLiquid = 0.0
    dActiveInsolLiquid = 0.0
    AccumInsolMass = 0.0
    dAccumInsolMass = 0.0
    AccumInsolNumber = 0.0
    dAccumInsolNumber = 0.0
    ActiveSolNumber = 0.0
    dActiveSolNumber = 0.0
    ActiveInsolNumber = 0.0
    dActiveInsolNumber = 0.0
    AitkenSolBk = 0.0
    AccumSolBk = 0.0
    CoarseSolBk = 0.0

    theta(:,1,1) = current_state%zth%data(:, jcol, icol) + current_state%global_grid%configuration%vertical%thref(:)
    dth(:,1,1) = current_state%sth%data(:, jcol, icol)
    if (casim_fix_levels) then
      ! CASIM level kc is MONC level kc+kls-1 (q and theta are passed from kls) and set_passive_fields reads these
      ! profiles from index 1, so pass them from kls; the unused tail repeats the top value
      exner(1:kte-kls+1,1,1) = current_state%global_grid%configuration%vertical%rprefrcp(kls:kte)
      pressure(1:kte-kls+1,1,1) = current_state%global_grid%configuration%vertical%prefn(kls:kte)
      dz(1:kte-kls+1,1,1) = current_state%global_grid%configuration%vertical%dz(kls:kte)
      rho(1:kte-kls+1,1,1) = current_state%global_grid%configuration%vertical%rhon(kls:kte)
      w(1:kte-kls+1,1,1) = current_state%zw%data(kls:kte, jcol, icol)
      exner(kte-kls+2:kte,1,1) = exner(kte-kls+1,1,1); pressure(kte-kls+2:kte,1,1) = pressure(kte-kls+1,1,1)
      dz(kte-kls+2:kte,1,1) = dz(kte-kls+1,1,1); rho(kte-kls+2:kte,1,1) = rho(kte-kls+1,1,1)
      w(kte-kls+2:kte,1,1) = w(kte-kls+1,1,1)
    else
      exner(:,1,1) = current_state%global_grid%configuration%vertical%rprefrcp(:)
      pressure(:,1,1) = current_state%global_grid%configuration%vertical%prefn(:)
      dz(:,1,1) = current_state%global_grid%configuration%vertical%dz(:)
      rho(:,1,1) = current_state%global_grid%configuration%vertical%rhon(:)
      w(:,1,1) = current_state%zw%data(:, jcol, icol)
    end if
    tke(:,1,1) = 0.1 ! Test value

    iqx = iqv
    qv(:,1,1) = current_state%zq(iqx)%data(:,jcol,icol)
    dqv(:,1,1) = current_state%sq(iqx)%data(:,jcol,icol)

    cfliq(:,1,1) = 1.0_wp
    cfice(:,1,1) = 1.0_wp
    cfsnow(:,1,1) = 1.0_wp
    cfrain(:,1,1) = 1.0_wp
    cfgr(:,1,1) = 1.0_wp

    ! Warm microphysical fields
    IF (nq_l > 0)then
      iqx = iql
      qc(:,1,1) = current_state%zq(iqx)%data(:,jcol,icol)
      dqc(:,1,1) = current_state%sq(iqx)%data(:,jcol,icol)
      cfliq(:,1,1) = 1.0
    end IF
    IF (nq_r > 0)then
      iqx = iqr
      qr(:,1,1) = current_state%zq(iqx)%data(:,jcol,icol)
      dqr(:,1,1) = current_state%sq(iqx)%data(:,jcol,icol)
      cfrain(:,1,1) = 1.0
    end IF
    IF (nq_l > 1)then
      iqx = inl
      nc(:,1,1) = current_state%zq(iqx)%data(:,jcol,icol)
      dnc(:,1,1) = current_state%sq(iqx)%data(:,jcol,icol)
    end IF
    IF (nq_r > 1)then
      iqx = inr
      nr(:,1,1) = current_state%zq(iqx)%data(:,jcol,icol)
      dnr(:,1,1) = current_state%sq(iqx)%data(:,jcol,icol)
    end IF
    IF (nq_r > 2)then
      iqx = i3mr
      m3r(:,1,1) = current_state%zq(iqx)%data(:,jcol,icol)
      dm3r(:,1,1) = current_state%sq(iqx)%data(:,jcol,icol)
    end IF

    ! Ice microphysical fields
    IF (nq_i > 0)then
      iqx = iqi
      qi(:,1,1) = current_state%zq(iqx)%data(:,jcol,icol)
      dqi(:,1,1) = current_state%sq(iqx)%data(:,jcol,icol)
      cfice(:,1,1) = 1.0
    end IF
    IF (nq_s > 0)then
      iqx = iqs
      qs(:,1,1) = current_state%zq(iqx)%data(:,jcol,icol)
      dqs(:,1,1) = current_state%sq(iqx)%data(:,jcol,icol)
      cfsnow(:,1,1) = 1.0
    end IF
    IF (nq_g > 0)then
      iqx = iqg
      qg(:,1,1) = current_state%zq(iqx)%data(:,jcol,icol)
      dqg(:,1,1) = current_state%sq(iqx)%data(:,jcol,icol)
      cfgr(:,1,1) = 1.0
    end IF
    IF (nq_i > 1)then
      iqx = ini
      ni(:,1,1) = current_state%zq(iqx)%data(:,jcol,icol)
      dni(:,1,1) = current_state%sq(iqx)%data(:,jcol,icol)
    end IF
    IF (nq_s > 1)then
      iqx = ins
      ns(:,1,1) = current_state%zq(iqx)%data(:,jcol,icol)
      dns(:,1,1) = current_state%sq(iqx)%data(:,jcol,icol)
    end IF
    IF (nq_g > 1)then
      iqx = ing
      ng(:,1,1) = current_state%zq(iqx)%data(:,jcol,icol)
      dng(:,1,1) = current_state%sq(iqx)%data(:,jcol,icol)
    end IF
    IF (nq_s > 2)then
      iqx = i3ms
      m3s(:,1,1) = current_state%zq(iqx)%data(:,jcol,icol)
      dm3s(:,1,1) = current_state%sq(iqx)%data(:,jcol,icol)
    end IF
    IF (nq_g > 2)then
      iqx = i3mg
      m3g(:,1,1) = current_state%zq(iqx)%data(:,jcol,icol)
      dm3g(:,1,1) = current_state%sq(iqx)%data(:,jcol,icol)
    end IF

    ! Aerosol fields

    if (i_AitkenSolMass>0)     AitkenSolMass(:,1,1)      = current_state%zq(i_AitkenSolMass)%data(:,jcol,icol)
    if (i_AitkenSolMass>0)    dAitkenSolMass(:,1,1)     = current_state%sq(i_AitkenSolMass)%data(:,jcol,icol)
    if (i_AitkenSolNumber>0)   AitkenSolNumber(:,1,1)    = current_state%zq(i_AitkenSolNumber)%data(:,jcol,icol)
    if (i_AitkenSolNumber>0)  dAitkenSolNumber(:,1,1)   = current_state%sq(i_AitkenSolNumber)%data(:,jcol,icol)
    if (i_AccumSolMass>0)      AccumSolMass(:,1,1)       = current_state%zq(i_AccumSolMass)%data(:,jcol,icol)
    if (i_AccumSolMass>0)     dAccumSolMass(:,1,1)      = current_state%sq(i_AccumSolMass)%data(:,jcol,icol)
    if (i_AccumSolNumber>0)    AccumSolNumber(:,1,1)     = current_state%zq(i_AccumSolNumber)%data(:,jcol,icol)
    if (i_AccumSolNumber>0)   dAccumSolNumber(:,1,1)    = current_state%sq(i_AccumSolNumber)%data(:,jcol,icol)
    if (i_CoarseSolMass>0)     CoarseSolMass(:,1,1)      = current_state%zq(i_CoarseSolMass)%data(:,jcol,icol)
    if (i_CoarseSolMass>0)    dCoarseSolMass(:,1,1)     = current_state%sq(i_CoarseSolMass)%data(:,jcol,icol)
    if (i_CoarseSolNumber>0)   CoarseSolNumber(:,1,1)    = current_state%zq(i_CoarseSolNumber)%data(:,jcol,icol)
    if (i_CoarseSolNumber>0)  dCoarseSolNumber(:,1,1)   = current_state%sq(i_CoarseSolNumber)%data(:,jcol,icol)
    if (i_ActiveSolLiquid>0)   ActiveSolLiquid(:,1,1)    = current_state%zq(i_ActiveSolLiquid)%data(:,jcol,icol)
    if (i_ActiveSolLiquid>0)  dActiveSolLiquid(:,1,1)   = current_state%sq(i_ActiveSolLiquid)%data(:,jcol,icol)
    if (i_CoarseDustMass>0)    CoarseDustMass(:,1,1)     = current_state%zq(i_CoarseDustMass)%data(:,jcol,icol)
    if (i_CoarseDustMass>0)   dCoarseDustMass(:,1,1)    = current_state%sq(i_CoarseDustMass)%data(:,jcol,icol)
    if (i_CoarseDustNumber>0)  CoarseDustNumber(:,1,1)   = current_state%zq(i_CoarseDustNumber)%data(:,jcol,icol)
    if (i_CoarseDustNumber>0) dCoarseDustNumber(:,1,1)  = current_state%sq(i_CoarseDustNumber)%data(:,jcol,icol)
    if (i_ActiveInsolIce>0)    ActiveInsolIce(:,1,1)     = current_state%zq(i_ActiveInsolIce)%data(:,jcol,icol)
    if (i_ActiveInsolIce>0)   dActiveInsolIce(:,1,1)    = current_state%sq(i_ActiveInsolIce)%data(:,jcol,icol)
    if (i_ActiveSolIce>0)      ActiveSolIce(:,1,1)       = current_state%zq(i_ActiveSolIce)%data(:,jcol,icol)
    if (i_ActiveSolIce>0)     dActiveSolIce(:,1,1)      = current_state%sq(i_ActiveSolIce)%data(:,jcol,icol)
    if (i_ActiveInsolLiquid>0) ActiveInsolLiquid(:,1,1)  = current_state%zq(i_ActiveInsolLiquid)%data(:,jcol,icol)
    if (i_ActiveInsolLiquid>0)dActiveInsolLiquid(:,1,1) = current_state%sq(i_ActiveInsolLiquid)%data(:,jcol,icol)
    if (i_AccumInsolMass>0)    AccumInsolMass(:,1,1)     = current_state%zq(i_AccumInsolMass)%data(:,jcol,icol)
    if (i_AccumInsolMass>0)   dAccumInsolMass(:,1,1)    = current_state%sq(i_AccumInsolMass)%data(:,jcol,icol)
    if (i_AccumInsolNumber>0)  AccumInsolNumber(:,1,1)   = current_state%zq(i_AccumInsolNumber)%data(:,jcol,icol)
    if (i_AccumInsolNumber>0) dAccumInsolNumber(:,1,1)  = current_state%sq(i_AccumInsolNumber)%data(:,jcol,icol)
    if (i_ActiveSolNumber>0)   ActiveSolNumber(:,1,1)    = current_state%zq(i_ActiveSolNumber)%data(:,jcol,icol)
    if (i_ActiveSolNumber>0)  dActiveSolNumber(:,1,1)   = current_state%sq(i_ActiveSolNumber)%data(:,jcol,icol)
    if (i_ActiveInsolNumber>0) ActiveInsolNumber(:,1,1)  = current_state%zq(i_ActiveInsolNumber)%data(:,jcol,icol)
    if (i_ActiveInsolNumber>0)dActiveInsolNumber(:,1,1) = current_state%sq(i_ActiveInsolNumber)%data(:,jcol,icol)

    CALL shipway_microphysics(                     &
                                ! in
       its, ite,                                   &
       jts, jte,                                   &
       kts, kte,                                   &
       dtwp,                                       &
       qv, qc, qr,                                 &
       nc, nr, m3r,                                &
       qi, qs, qg,                                 &
       ni, ns, ng,                                 &
       m3s, m3g,                                   &
       theta,                                      &
       AitkenSolMass, AitkenSolNumber,             &
       AccumSolMass, AccumSolNumber,               &
       CoarseSolMass, CoarseSolNumber,             &
       ActiveSolLiquid,                            &
       ActiveSolRain,                              &
       CoarseDustMass, CoarseDustNumber,           &
       ActiveInsolIce,                             &
       ActiveSolIce,                               &
       ActiveInsolLiquid,                          &
       AccumInsolMass,                             &
       AccumInsolNumber,                           &
       ActiveSolNumber,                            &
       ActiveInsolNumber,                          &
       AitkenSolBk,                                &
       AccumSolBk,                                 &
       CoarseSolBk,                                &
       exner,                                      &
       pressure, rho,                              &
       w, tke,                                     &
       dz, cfliq, cfice, cfsnow, cfrain, cfgr,     &
                                ! in/out
       dqv, dqc, dqr, dnc, dnr, dm3r,              &
       dqi, dqs, dqg, dni, dns, dng, dm3s, dm3g,   &
       dth,                                        &
       dAitkenSolMass, dAitkenSolNumber,           &
       dAccumSolMass, dAccumSolNumber,             &
       dCoarseSolMass, dCoarseSolNumber,           &
       dActiveSolLiquid,                           &
       dActiveSolRain,                             &
       dCoarseDustMass, dCoarseDustNumber,         &
       dActiveInsolIce,                            &
       dActiveSolIce,                              &
       dActiveInsolLiquid,                         &
       dAccumInsolMass,                            &
       dAccumInsolNumber,                          &
       dActiveSolNumber,                           &
       dActiveInsolNumber,                         &
       ils, ile,                                   &
       jls, jle                                    &
       )

    ! write back the tendencies
    current_state%sth%data(:,jcol,icol) = current_state%sth%data(:,jcol,icol) + dth(:,1,1)

    iqx = iqv
    current_state%sq(iqx)%data(:,jcol,icol) = current_state%sq(iqx)%data(:,jcol,icol) + dqv(:,1,1)

    ! Warm microphysical fields
    IF (nq_l > 0)then
      iqx = iql
      current_state%sq(iqx)%data(:,jcol,icol) = current_state%sq(iqx)%data(:,jcol,icol) + dqc(:,1,1)
    end IF

    IF (nq_r > 0)then
      iqx = iqr
      current_state%sq(iqx)%data(:,jcol,icol) = current_state%sq(iqx)%data(:,jcol,icol) + dqr(:,1,1)
    end IF
    IF (nq_l > 1)then
      iqx = inl
      current_state%sq(iqx)%data(:,jcol,icol) = current_state%sq(iqx)%data(:,jcol,icol) + dnc(:,1,1)
    end IF
    IF (nq_r > 1)then
      iqx = inr
      current_state%sq(iqx)%data(:,jcol,icol) = current_state%sq(iqx)%data(:,jcol,icol) + dnr(:,1,1)
    end IF
    IF (nq_r > 2)then
      iqx = i3mr
      current_state%sq(iqx)%data(:,jcol,icol) = current_state%sq(iqx)%data(:,jcol,icol) + dm3r(:,1,1)
    end IF

    ! Ice microphysical fields
    IF (nq_i > 0)then
      iqx = iqi
      current_state%sq(iqx)%data(:,jcol,icol) = current_state%sq(iqx)%data(:,jcol,icol) + dqi(:,1,1)
    end IF
    IF (nq_s > 0)then
      iqx = iqs
      current_state%sq(iqx)%data(:,jcol,icol) = current_state%sq(iqx)%data(:,jcol,icol) + dqs(:,1,1)
    end IF
    IF (nq_g > 0)then
      iqx = iqg
      current_state%sq(iqx)%data(:,jcol,icol) = current_state%sq(iqx)%data(:,jcol,icol) + dqg(:,1,1)
    end IF
    IF (nq_i > 1)then
      iqx = ini
      current_state%sq(iqx)%data(:,jcol,icol) = current_state%sq(iqx)%data(:,jcol,icol) + dni(:,1,1)
    end IF
    IF (nq_s > 1)then
      iqx = ins
      current_state%sq(iqx)%data(:,jcol,icol) = current_state%sq(iqx)%data(:,jcol,icol) + dns(:,1,1)
    end IF
    IF (nq_g > 1)then
      iqx = ing
      current_state%sq(iqx)%data(:,jcol,icol) = current_state%sq(iqx)%data(:,jcol,icol) + dng(:,1,1)
    end IF
    IF (nq_s > 2)then
      iqx = i3ms
      current_state%sq(iqx)%data(:,jcol,icol) = current_state%sq(iqx)%data(:,jcol,icol) + dm3s(:,1,1)
    end IF
    IF (nq_g > 2)then
      iqx = i3mg
      current_state%sq(iqx)%data(:,jcol,icol) = current_state%sq(iqx)%data(:,jcol,icol) + dm3g(:,1,1)
    end IF

    ! Aerosol fields

    if (i_AitkenSolMass>0)     current_state%sq(i_AitkenSolMass)%data(:,jcol,icol) &
       = current_state%sq(i_AitkenSolMass)%data(:,jcol,icol) + dAitkenSolMass(:,1,1)
    if (i_AitkenSolNumber>0)   current_state%sq(i_AitkenSolNumber)%data(:,jcol,icol) &
       =  current_state%sq(i_AitkenSolNumber)%data(:,jcol,icol) + dAitkenSolNumber(:,1,1)
    if (i_AccumSolMass>0)      current_state%sq(i_AccumSolMass)%data(:,jcol,icol) &
       =  current_state%sq(i_AccumSolMass)%data(:,jcol,icol) + dAccumSolMass(:,1,1)
    if (i_AccumSolNumber>0)    current_state%sq(i_AccumSolNumber)%data(:,jcol,icol) &
       =  current_state%sq(i_AccumSolNumber)%data(:,jcol,icol) + dAccumSolNumber(:,1,1)
    if (i_CoarseSolMass>0)     current_state%sq(i_CoarseSolMass)%data(:,jcol,icol) &
       =  current_state%sq(i_CoarseSolMass)%data(:,jcol,icol) + dCoarseSolMass(:,1,1)
    if (i_CoarseSolNumber>0)   current_state%sq(i_CoarseSolNumber)%data(:,jcol,icol) &
       =  current_state%sq(i_CoarseSolNumber)%data(:,jcol,icol) + dCoarseSolNumber(:,1,1)
    if (i_ActiveSolLiquid>0)   current_state%sq(i_ActiveSolLiquid)%data(:,jcol,icol) &
       =  current_state%sq(i_ActiveSolLiquid)%data(:,jcol,icol) + dActiveSolLiquid(:,1,1)
    if (i_CoarseDustMass>0)    current_state%sq(i_CoarseDustMass)%data(:,jcol,icol) &
       =  current_state%sq(i_CoarseDustMass)%data(:,jcol,icol) + dCoarseDustMass(:,1,1)
    if (i_CoarseDustNumber>0)  current_state%sq(i_CoarseDustNumber)%data(:,jcol,icol) &
       =  current_state%sq(i_CoarseDustNumber)%data(:,jcol,icol) + dCoarseDustNumber(:,1,1)
    if (i_ActiveInsolIce>0)    current_state%sq(i_ActiveInsolIce)%data(:,jcol,icol) &
       =  current_state%sq(i_ActiveInsolIce)%data(:,jcol,icol) + dActiveInsolIce(:,1,1)
    if (i_ActiveSolIce>0)      current_state%sq(i_ActiveSolIce)%data(:,jcol,icol) &
       =  current_state%sq(i_ActiveSolIce)%data(:,jcol,icol) + dActiveSolIce(:,1,1)
    if (i_ActiveInsolLiquid>0) current_state%sq(i_ActiveInsolLiquid)%data(:,jcol,icol) &
       =  current_state%sq(i_ActiveInsolLiquid)%data(:,jcol,icol) + dActiveInsolLiquid(:,1,1)
    if (i_AccumInsolMass>0)    current_state%sq(i_AccumInsolMass)%data(:,jcol,icol) &
       =  current_state%sq(i_AccumInsolMass)%data(:,jcol,icol) + dAccumInsolMass(:,1,1)
    if (i_AccumInsolNumber>0)  current_state%sq(i_AccumInsolNumber)%data(:,jcol,icol) &
       =  current_state%sq(i_AccumInsolNumber)%data(:,jcol,icol) + dAccumInsolNumber(:,1,1)
    if (i_ActiveSolNumber>0)   current_state%sq(i_ActiveSolNumber)%data(:,jcol,icol) &
       =  current_state%sq(i_ActiveSolNumber)%data(:,jcol,icol) + dActiveSolNumber(:,1,1)
    if (i_ActiveInsolNumber>0) current_state%sq(i_ActiveInsolNumber)%data(:,jcol,icol) &
       =  current_state%sq(i_ActiveInsolNumber)%data(:,jcol,icol) + dActiveInsolNumber(:,1,1)

    ! for total surface precipitation, sum the surface rain rate (cloud + rain which is precip_r)
    ! and surface
    ! snow rate (precip_s), which is the sum of ice, snow and graupel (See micromain.F90 in casim for
    ! calculation).
    if (l_warm .or. .not. casdiags % l_surface_snow ) then
       surface_precip(target_y_index,target_x_index) = &
            casdiags % SurfaceRainR(1,1)
       surface_cloudsed(target_y_index,target_x_index) = &
            casdiags % SurfaceCloudR(1,1)
       surface_rainsed(target_y_index,target_x_index) = &
            casdiags % SurfaceRainR(1,1) - casdiags % SurfaceCloudR(1,1)

    else
       surface_precip(target_y_index,target_x_index) = &
            casdiags % SurfaceRainR(1,1) + casdiags % SurfaceSnowR(1,1)
    endif
    call populate_casim_monc_dg(current_state, casdiags)
#ifdef _OPENACC
    call mphys_report_flagged()   ! GPU port: errors flagged in device-capable code
#endif


  end subroutine timestep_callback


  !! Reads the casim configuration
  !! @param current_state The current model state
  subroutine read_configuration(current_state)


    Use mphys_parameters, only: p1, p2, p3, sp1, sp2, sp3

    type(model_state_type), target, intent(inout) :: current_state

    integer :: ierr

    option          = options_get_integer(current_state%options_database, 'option')
    diag_mu_option  = options_get_integer(current_state%options_database, 'diag_mu_option')
    iopt_act        = options_get_integer(current_state%options_database, 'iopt_act')
    iopt_inuc       = options_get_integer(current_state%options_database, 'iopt_inuc')
    process_level   = options_get_integer(current_state%options_database, 'process_level')
    aerosol_option  = options_get_integer(current_state%options_database, 'aerosol_option')
    max_step_length = options_get_real(current_state%options_database, 'max_step_length')
    max_sed_length  = options_get_real(current_state%options_database, 'max_sed_length')
    p1              = options_get_real(current_state%options_database, 'p1')
    p2              = options_get_real(current_state%options_database, 'p2')
    p3              = options_get_real(current_state%options_database, 'p3')
    sp1             = options_get_real(current_state%options_database, 'sp1')
    sp2             = options_get_real(current_state%options_database, 'sp2')
    sp3             = options_get_real(current_state%options_database, 'sp3')
    max_mu          = options_get_real(current_state%options_database, 'max_mu')
    cloud_params%fix_mu = options_get_real(current_state%options_database, 'fix_mu')

    l_aaut          = options_get_logical(current_state%options_database, 'l_aaut')
    l_aacc          = options_get_logical(current_state%options_database, 'l_aacc')
    l_aevp          = options_get_logical(current_state%options_database, 'l_aevp')
    l_ased          = options_get_logical(current_state%options_database, 'l_ased')
    l_warm          = options_get_logical(current_state%options_database, 'l_warm')
    l_inuc          = options_get_logical(current_state%options_database, 'l_inuc')
    l_iaut          = options_get_logical(current_state%options_database, 'l_iaut')
    l_idep          = options_get_logical(current_state%options_database, 'l_idep')
    l_iacw          = options_get_logical(current_state%options_database, 'l_iacw')
    l_active_inarg2000 = options_get_logical(current_state%options_database, 'l_active_inarg2000')
    l_separate_rain = options_get_logical(current_state%options_database, 'l_separate_rain')
    l_sg            = options_get_logical(current_state%options_database, 'l_sg')
    l_g             = options_get_logical(current_state%options_database, 'l_g')
    l_passive       = options_get_logical(current_state%options_database, 'l_passive')
    l_passive3m     = options_get_logical(current_state%options_database, 'l_passive3m')
    l_limit_psd     = options_get_logical(current_state%options_database, 'l_limit_psd')
    l_override_checks = options_get_logical(current_state%options_database, 'l_override_checks')
    l_raci_g        = options_get_logical(current_state%options_database, 'l_raci_g')
    l_onlycollect   = options_get_logical(current_state%options_database, 'l_onlycollect')
    l_abelshipway   = options_get_logical(current_state%options_database, 'l_abelshipway')
    l_cons          = options_get_logical(current_state%options_database, 'l_cons')
    l_rain          = options_get_logical(current_state%options_database, 'l_rain')
    l_sed_3mdiff    = options_get_logical(current_state%options_database, 'l_sed_3mdiff')
    l_sed_icecloud_as_1m = options_get_logical(current_state%options_database, 'l_sed_icecloud_as_1m')
    l_tidy_conserve_E = options_get_logical(current_state%options_database, 'l_tidy_conserve_E')
    l_tidy_conserve_q = options_get_logical(current_state%options_database, 'l_tidy_conserve_q')

    l_inhom_revp    = options_get_logical(current_state%options_database, 'l_inhom_revp')
    l_pcond         = options_get_logical(current_state%options_database, 'l_pcond')
    l_praut         = options_get_logical(current_state%options_database, 'l_praut')
    l_pracw         = options_get_logical(current_state%options_database, 'l_pracw')
    l_pracr         = options_get_logical(current_state%options_database, 'l_pracr')
    l_prevp         = options_get_logical(current_state%options_database, 'l_prevp')
    l_psedl         = options_get_logical(current_state%options_database, 'l_psedl')
    l_psedr         = options_get_logical(current_state%options_database, 'l_psedr')
    l_ptidy         = options_get_logical(current_state%options_database, 'l_ptidy')
    l_ptidy2        = options_get_logical(current_state%options_database, 'l_ptidy2')
    l_pinuc         = options_get_logical(current_state%options_database, 'l_pinuc')
    l_pidep         = options_get_logical(current_state%options_database, 'l_pidep')
    l_piacw         = options_get_logical(current_state%options_database, 'l_piacw')
    l_psaut         = options_get_logical(current_state%options_database, 'l_psaut')
    l_psdep         = options_get_logical(current_state%options_database, 'l_psdep')
    l_psacw         = options_get_logical(current_state%options_database, 'l_psacw')
    l_pgdep         = options_get_logical(current_state%options_database, 'l_pgdep')
    l_pseds         = options_get_logical(current_state%options_database, 'l_pseds')
    l_psedi         = options_get_logical(current_state%options_database, 'l_psedi')
    l_psedg         = options_get_logical(current_state%options_database, 'l_psedg')
    l_psaci         = options_get_logical(current_state%options_database, 'l_psaci')
    l_praci         = options_get_logical(current_state%options_database, 'l_praci')
    l_psacr         = options_get_logical(current_state%options_database, 'l_psacr')
    l_pgacr         = options_get_logical(current_state%options_database, 'l_pgacr')
    l_pgacw         = options_get_logical(current_state%options_database, 'l_pgacw')
    l_pgaci         = options_get_logical(current_state%options_database, 'l_pgaci')
    l_pgacs         = options_get_logical(current_state%options_database, 'l_pgacs')
    l_piagg         = options_get_logical(current_state%options_database, 'l_piagg')
    l_psagg         = options_get_logical(current_state%options_database, 'l_psagg')
    l_pgagg         = options_get_logical(current_state%options_database, 'l_pgagg')
    l_psbrk         = options_get_logical(current_state%options_database, 'l_psbrk')
    l_pgshd         = options_get_logical(current_state%options_database, 'l_pgshd')
    l_pihal         = options_get_logical(current_state%options_database, 'l_pihal')
    l_psmlt         = options_get_logical(current_state%options_database, 'l_psmlt')
    l_pgmlt         = options_get_logical(current_state%options_database, 'l_pgmlt')
    l_phomr         = options_get_logical(current_state%options_database, 'l_phomr')
    l_phomc         = options_get_logical(current_state%options_database, 'l_phomc')
    l_pssub         = options_get_logical(current_state%options_database, 'l_pssub')
    l_pgsub         = options_get_logical(current_state%options_database, 'l_pgsub')
    l_pisub         = options_get_logical(current_state%options_database, 'l_pisub')
    l_pimlt         = options_get_logical(current_state%options_database, 'l_pimlt')
    l_gamma_online  = options_get_logical(current_state%options_database, 'l_gamma_online')
    l_subseds_maxv  = options_get_logical(current_state%options_database, 'l_subseds_maxv')
    l_sed_eulexp  = options_get_logical(current_state%options_database, 'l_sed_eulexp')
    cfl_vt_max      = options_get_real(current_state%options_database, 'cfl_vt_max')
    l_kfsm          = options_get_logical(current_state%options_database, 'l_kfsm')
    l_adjust_D0     = options_get_logical(current_state%options_database, 'l_adjust_D0')
    fixed_cloud_number = options_get_real(current_state%options_database, 'fixed_cloud_number')

  end subroutine read_configuration

  subroutine field_information_retrieval_callback(current_state, name, field_information)
    type(model_state_type), target, intent(inout) :: current_state
    character(len=*), intent(in) :: name
    type(component_field_information_type), intent(out) :: field_information

    field_information%field_type=COMPONENT_ARRAY_FIELD_TYPE
    field_information%data_type=COMPONENT_DOUBLE_DATA_TYPE
    if (name .eq. "surface_precip" .or. name .eq. "surface_cloudsed" .or. &
       name .eq. "surface_rainsed") then
       field_information%number_dimensions=2
       field_information%dimension_sizes(1)=current_state%local_grid%size(Y_INDEX)
       field_information%dimension_sizes(2)=current_state%local_grid%size(X_INDEX)
    !else if (name .eq. "pcond_total" .or. name .eq. "psedl_total") then
    !   field_information%number_dimensions=1
    !   field_information%dimension_sizes(1)=current_state%local_grid%size(Z_INDEX)
    else
       field_information%number_dimensions=3
       field_information%dimension_sizes(1)=current_state%local_grid%size(Z_INDEX)
       field_information%dimension_sizes(2)=current_state%local_grid%size(Y_INDEX)
       field_information%dimension_sizes(3)=current_state%local_grid%size(X_INDEX)
    endif

    field_information%enabled=.true.

  end subroutine field_information_retrieval_callback

  !> Field value retrieval callback, this returns the value of a specific published field
  !! @param current_state Current model state
  !! @param name The name of the field to retrieve the value for
  !! @param field_value Populated with the value of the field
  subroutine field_value_retrieval_callback(current_state, name, field_value)
    type(model_state_type), target, intent(inout) :: current_state
    character(len=*), intent(in) :: name
    type(component_field_value_type), intent(out) :: field_value

    integer :: i

    if (name .eq. "surface_precip") then
       allocate(field_value%real_2d_array(current_state%local_grid%size(Y_INDEX), &
            current_state%local_grid%size(X_INDEX)))
       field_value%real_2d_array(:,:)= surface_precip(:,:)
    else if (name .eq. "surface_cloudsed") then
       allocate(field_value%real_2d_array(current_state%local_grid%size(Y_INDEX), &
            current_state%local_grid%size(X_INDEX)))
       field_value%real_2d_array(:,:)= surface_cloudsed(:,:)
    else if (name .eq. "surface_rainsed") then
       allocate(field_value%real_2d_array(current_state%local_grid%size(Y_INDEX), &
            current_state%local_grid%size(X_INDEX)))
       field_value%real_2d_array(:,:)= surface_rainsed(:,:)
    else if (name .eq. "condensation_rate") then
       allocate(field_value%real_3d_array(current_state%local_grid%size(Z_INDEX),  &
            current_state%local_grid%size(Y_INDEX),                                &
            current_state%local_grid%size(X_INDEX)))
       field_value%real_3d_array(:,:,:) = casim_monc_dgs % pcond(:,:,:)
!!$    else if (name .eq. "pcond_total") then
!!$       allocate(field_value%real_1d_array(current_state%local_grid%size(Z_INDEX)))
!!$       field_value%real_1d_array(:)=pcond_tot(:)
    end if

  end subroutine field_value_retrieval_callback

end module casim_mod
