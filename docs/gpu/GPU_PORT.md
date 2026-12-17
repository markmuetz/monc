# MONC GPU port: overview

This branch ports the Met Office's MONC large-eddy model to NVIDIA GPUs with OpenACC and some CUDA Fortran,
built with nvfortran (NVIDIA HPC SDK). The CPU code paths stay in place: every GPU kernel replaces a component's
timestep callback only when the run asks for it, and a gfortran build of the same tree remains a CPU reference.

See also `VERIFICATION.md` (what has been checked and how) and `JASMIN.md` (building and running, CPU and GPU).

## History of this branch

The history starts at upstream MONC (MetOffice/monc, commit 21d9a53) and contains, in order:

1. a gfortran build script (`misc/build_cpu_gnu.py`);
2. six fixes from EPCC's MONC work (github.com/EPCCed/monc), cherry-picked with their original authors, dates and
   messages (IO server and forthread races, a crash without the IO server, a GCC 13/14 workaround, procedure-pointer
   changes for nvfortran);
3. a one-line fix to `registry.F90` that restores the gfortran build after the procedure-pointer change;
4. sixteen commits of the port itself, and their documents;
5. on branch `gpu-casim-current` only: five later commits to the CASIM point kernels, and the CASIM documents.

This history is a condensed, scrubbed regrouping of the development history. The intermediate commits are
build-checked only: every commit builds with gfortran (except the EPCC procedure-pointer commit, which the next
commit fixes), every port commit also builds with nvfortran for the host and for the GPU, and `MONC_CASIM=1` GPU builds
are made from P10 on (P9 vendors CASIM unmodified and is not expected to build with it). The GPU builds of P11 and P12
with `MONC_CASIM=1` compile but do not pass the schedule gate, which applies from P13. Results were verified for the
first commits, along the host chain from P5, and for the final one (VERIFICATION.md). Side work
was placed at the end of the history, so the author dates are not in order.

## What runs on the GPU

**Dynamics as whole-field kernels.** Each ported component has an OpenACC kernel that works on the whole local
field at once, instead of MONC's column-by-column callback. The kernels are registered by the `gpu_dyn` component;
the option `gpu_components` chooses which of them run. Ported components: clearsourceterms, buoyancy, coriolis,
damping, pstep, stepfields, forcing (time-independent tendency forcing, local subsidence), simplecloud,
set_consistent_lowbc, lower_bc (convective surface fluxes and prescribed surface values), diverr, psrce,
mean_profiles, smagorinsky, viscosity, diffusion, pw_advection (flow fields), th_advection, tvd_advection (theta, q
and the flow fields; 3-D face fluxes, one thread per point), swap_smooth, halo_swapper, lwrad_exponential, tracers,
ideal_squall, fftsolver and casim. The same kernels also compile and run on the host (without `-acc`), where they
reproduce the column callbacks bit for bit (checked with the twin harness, below).

**Tendency and flux diagnostics.** On diagnostic sample steps the kernels fill the tendency and budget profiles
that the CPU callbacks publish (`gpu_tendency.F90`), and optionally the TVD advective flux terms
(`gpu_tvd_flux_diagnostics`). Horizontal sums are parallel by default, or summed in MONC's column order for results
bit-identical to the CPU in builds without FMA (`gpu_exact_means`).

**Pressure solver.** With `-DMONC_GPU_FFT` the FFT pressure solve runs on the device with cuFFT
(`components/fftsolver/src/fftsolver_gpu.F90`): the normalisation is folded into the solve, a strided in-place
cuFFT layout avoids copies, and shared-memory tiled transposes in CUDA Fortran change the layout
(`fftsolver_gpu_transpose.F90`). On several GPUs the data are redistributed from MONC's 2-D decomposition to slabs
with `MPI_Alltoallv`. The CPU fftsolver callback calls the GPU solver in these builds.

**Halos and multi-GPU runs.** Halo exchanges run on the device (`gpu_halo.F90`): local periodic copies, or packed
boundary rows sent with CUDA-aware MPI from plain device buffers (or through the host with `gpu_mpi_host_staged`).
Each MONC rank uses one GPU, chosen as its node-local rank modulo the number of devices (`gpu_device.F90`).

**Diagnostics and output without the IO server.** The GPU runs do not use MONC's IO server. Instead:
- the `snapshot` component writes the prognostic fields to netCDF, one file per rank and output time;
- the `diag_writer` component samples the published 1-D and 2-D diagnostics every `diag_writer_interval` steps,
  reduces them over all ranks and writes one netCDF file (time averaging and the IO server's arithmetic are left to
  post-processing);
- with `diag_async`, the diagnostics components run on a host copy of the fields in a second thread while the
  timestep loop continues on the GPU (`model_core/src/components/diagasync.F90`).

**Checkpoint restarts.** The checkpointer can write rank by rank (`checkpoint_sequential_write`) for netCDF builds
without parallel I/O, so runs restart from checkpoints without the IO server. A continuation run whose checkpoint
was not read aborts.

**CASIM microphysics.** CASIM is vendored and built with `MONC_CASIM=1`. Two GPU paths exist:
- the column path (default): CASIM's column routine runs as a whole-field kernel over chunks of columns, with device
  copies of the CASIM module variables (`casim_device_sync.F90`, generated), and with the warm and ice process
  diagnostics;
- point kernels (`casim_point_kernels=.true.`): one thread per (level, column), for option 22000 (warm) and 22222
  (ice); the ice kernels run over a compacted list of active points. Start with `casim/README.md` (hand-over) and
  `casim/DEAD_ENDS.md` (what did not work).

Both paths support double-moment cloud and rain (and ice, snow and graupel for 22222) with fixed cloud number
(`iopt_act=0`) and no aerosol processing (`aerosol_option=0`); other settings stop with an error.

**Trajectories and tracers.** The tracers component has a kernel, and the snapshot component resets the trajectory
tracers after the 3-D output, as the iobridge does when the IO server is on.

**Mixed precision.** With `-DMONC_MIXED` the 3-D fields are stored in single precision and arithmetic on them is
promoted to double. The pressure solve stays double; the TVD scalar fluxes are single unless `-DMONC_TVD_DOUBLE`.

**Other additions.** An "interchange" group type runs each member component over all columns before the next one,
which lets column and whole-field members share a group. The twin harness (`twin_components`) runs a component's
CPU callback and its kernel from the same state and reports the differences per field. `component_timing` reports
wall time per component. The CFL monitor (`cfl_monitor`, upstream option) prints one more line per check.

## How the code is organised

| Location | Contents |
|---|---|
| `components/gpudyn/src/` | the `gpu_dyn` component and the kernels (`gpu_*.F90`, `*.inc`); `snapshot.F90`, `diagwriter.F90` |
| `components/gpudyn/gen/` | scripts that generate some kernel bodies from the original Fortran (pw_advection, smagorinsky, viscosity/diffusion) |
| `components/gpudyn/test/` | standalone device halo-exchange test against MONC's host halo code |
| `components/fftsolver/src/fftsolver_gpu*.F90` | GPU FFT solver and transposes |
| `components/fftsolver/test_gpu/` | driver that compares the GPU solver with the CPU FFTW solver |
| `components/casim/casim_src/` | vendored CASIM, with GPU changes marked "GPU port"; the point kernels (`casim_warm_pt*.F90`, `*.inc`) and device sync are new files |
| `components/casim/src/` | MONC side of the coupling: the GPU column and point paths in `casim.F90` |
| `model_core/src/components/` | `gpudispatch.F90` (per-component dispatch), `twin.F90`, `diagasync.F90`; `registry.F90` and `timestepper.F90` changed |
| `model_core/src/utils/gpu_scratch.F90` | shared device scratch for the TVD fluxes and FFT work arrays |
| `model_core/src/datadefn.F90` | `FIELD_PRECISION` and `TVD_PRECISION` kinds for the mixed build |
| other components | small changes: host data placement, the TVD diagnostic allocation, checkpoint writing, options |
| `misc/gen_makefile_nv.py` | writes a dependency-ordered Makefile for nvfortran (host or GPU) |
| `misc/build_cpu_gnu.py` | dependency-ordered gfortran build (CPU, no CASIM) |
| `testcases/` | new cases: `radiative_convective_equilibrium/RCE295_pcool.mcf`, `RCE_S0W0F.mcf` (with `thesis_rce/`), `shallow_convection/eqshcu_25m.mcf`, `eqshcu_small.mcf` |
| `global_config` | defaults of the new components and options (below) |

## Building

Both build scripts scan `use` and `module` statements and compile in dependency order (the repository makefile
does not build from scratch). Neither builds SOCRATES, PETSc or XIOS; stubs stand in.

- **gfortran (CPU):** `misc/build_cpu_gnu.py SRC BUILD [-j N] [--fflags ...]`. CASIM is always the stub.
- **nvfortran:** `misc/gen_makefile_nv.py SRC BUILD`, then `make -C BUILD` with flags in `FFLAGS_EXTRA` and
  `LDFLAGS_EXTRA`. Without extra flags this is a host build. A GPU build adds OpenACC and CUDA, for example
  `FFLAGS_EXTRA="-acc=gpu -cuda -gpu=cc80,mem:managed -DMONC_GPU_FFT -DMONC_CUDA_MEMCPY"` and
  `LDFLAGS_EXTRA="-cudalib=cufft -cuda"`. A change of flags needs `make clean`.
- **CASIM:** set `MONC_CASIM=1` in the environment when running `gen_makefile_nv.py`. It then compiles the vendored
  CASIM (`components/casim/casim_src`) with `-DDEF_MODEL=MODEL_MONC -DMODEL_MONC=4` instead of the stub.

A source file can ask for extra compiler flags with a line `!nvflags: <flags>` (e.g. `diagasync.F90` is compiled
with `-noacc`). `JASMIN.md` gives the full build and run steps.

### Build options (cpp macros)

| Macro | Effect |
|---|---|
| `MONC_GPU_FFT` | GPU FFT pressure solver (cuFFT); needs `-acc -cuda` and cuFFT. Without it the solver files are empty and `fftsolver` cannot run on the GPU |
| `MONC_CUDA_MEMCPY` | `diag_async` stages fields through page-locked host buffers with CUDA copies and memory advice; for GPU builds (link with `-cuda`) |
| `MONC_MIXED` | mixed precision: single-precision 3-D fields, double arithmetic; the iterative solver is not available (stub that stops) |
| `MONC_TVD_DOUBLE` | in a mixed build, keep the GPU TVD fluxes in double |

CASIM point-kernel variants. The defaults are the tested layout; these exist for timing and debugging:

| Macro | Effect |
|---|---|
| `CASIM_GPU_FUSED` | one fused rate kernel instead of the staged default |
| `CASIM_GPU_NO_COMPACT` | ice kernels use masked loops over all points instead of the compacted active list |
| `CASIM_GPU_NO_DGPT` | ice diagnostics with one thread per column instead of the (column, level) kernel |
| `CASIM_GPU_KI3RT` | run-time slot bound in the KI3 loops (slower); `CASIM_GPU_NO_KI3RT` forces the compile-time bound even when it is set |
| `CASIM_GPU_SEDSKIP` | skip sedimentation work at empty, inactive points (same results, no measured gain on the ice case) |
| `CASIM_GPU_NO_PRMASK` | zero every ice rate slot instead of keeping a written mask |
| `CASIM_GPU_NO_K4FUSE` | final tidy and final tendency as two kernels |
| `CASIM_GPU_COUNT` | per-step branch counters, printed as `CASIMPT_CNT` lines |
| `CASIM_GPU_DEBUG` | debug prints in the point kernels |
| `CASIM_GPU_DGCK` | per-step checksum and exact hash of each CASIM diagnostic field |

`CASIM_PT_NQ` is internal: `casim_warm_pt.F90` defines it to compile a warm (6 slots) and an ice (12 slots) copy of
the point routines. It is not set on the command line.

### Test and fault switches

These are for tests only and never belong in a production build.

| Switch | Kind | Effect |
|---|---|---|
| `CASIM_GPU_TEST_TIDYALL` | cpp | sets CASIM's `l_tidy_negonly=.false.`, so small values are tidied too and the tidy resets are exercised |
| `CASIM_GPU_FAULT_*` | cpp | each puts one deliberate small error into the CASIM point path (`RAUT`, `ACTIVE_SAT`, `RAIN_FLUX`, `DG_LEVEL`, `GACW`, `IDEP`, `SAT_RATIO`, `SNOW_FLUX`, `HOMR`, `ICE_LATENT`, `ACTIVE_ICE`, `ICE_SIG`, `LIST_DROP`); a check must catch each one |
| `GPU_FAULT_HALO_KIND` | cpp | the device halo exchange sends a double field through single precision |
| `HALO_TEST_SELFCHECK=1` | environment, halo test | skips the device calls, so every operation of the halo test must report mismatches |
| `theta_relax_upper_gpu_scale` | run-time | scales the theta relaxation time scale on the GPU path only (default `1.`), to check that a twin sees the difference |

## Run-time switches

New `global_config` entries (defaults as in the file):

| Key | Default | Meaning |
|---|---|---|
| `gpu_dyn_enabled` | `.false.` | enable `gpu_dyn`, which registers the kernels (put it last in the initialisation order, as in `global_config`) |
| `snapshot_enabled` | `.false.` | direct netCDF snapshots of the prognostics |
| `diag_writer_enabled` | `.false.` | direct netCDF output of the published 1-D/2-D diagnostics |
| `l_rand_on_restart` | `.false.` | also add the random noise on a continuation run (ensembles from one checkpoint) |
| `l_theta_relax_upper` | `.false.` | relax the mean theta to its initial profile at and above `theta_relax_upper_z` (with constant theta forcing) |
| `theta_relax_upper_z` | `12500.` | height [m] |
| `theta_relax_upper_timescale` | `86400.` | time scale [s] |
| `theta_relax_upper_gpu_scale` | `1.` | fault checks only (above) |

`snapshot` and `diag_writer` are also added to the last group, and a `<group>_group_type` may now be `interchange`.

Options read only if present (default = value in the code when the key is absent):

| Key | Default | Meaning |
|---|---|---|
| `gpu_components` | empty | components (or `all`) that run as kernels |
| `twin_components` | empty | components (or `all`) run both ways and compared |
| `twin_keep` | `cpu` | which result continues after a twin (`cpu` or `gpu`) |
| `twin_start_step`, `twin_every` | `0`, `1` | twin from this step, every n steps (kernel only in between if also in `gpu_components`) |
| `twin_print_every` | `1` | report every n steps |
| `twin_nover_tol` | `1e-12` | relative tolerance for the count of points over it |
| `twin_where` | `.false.` | report where 3-D differences are (halo columns, bottom, top, interior) |
| `sample_only_components` | diagnostics components | skipped on non-sample steps when `only_compute_on_sample_timestep=.true.`; `none` for an empty list |
| `component_timing` | `.false.` | wall time per component, printed at the end |
| `gpu_exact_means` | `.false.` | horizontal sums in MONC's column order (bit-identical, slower) |
| `gpu_mpi_host_staged` | `.false.` | halo MPI through host buffers instead of device memory |
| `gpu_tvd_flux_diagnostics` | `.false.` | fill and write the TVD advective flux diagnostics on the GPU path (costs 4+nq 3-D double arrays) |
| `gpu_tvd_ultflx` | `.false.` | EPCC's column-per-thread TVD flux routine instead of the per-point default (slower) |
| `gpu_tvd_zero_fluxes` | `.false.` | zero the TVD flux work arrays every step |
| `gpu_tvd_limstats_interval` | `0` (off) | every n steps, per-level counts of the TVD limiter cases and the flux change |
| `gpu_tvd_limstats_file` | `tvd_limstats.txt` | output file of the above |
| `fftsolver_cpu_reference` | `.false.` | in `MONC_GPU_FFT` builds, the CPU fftsolver callback uses FFTW instead of the GPU solver (for twins) |
| `snapshot_dir` | `snap` | snapshot directory (must exist) |
| `snapshot_interval` | `0.` | snapshot cadence [s]; 0 = no time-based snapshots |
| `snapshot_switch_time`, `snapshot_interval2` | `1.0e30`, `0.` | after this time use the second cadence |
| `snapshot_steps` | none | also write after these timesteps |
| `snapshot_full` | `.false.` | also write the z-fields (for bit comparisons) |
| `diag_writer_interval` | `150` | sample every n timesteps (needs `time_basis=.false.`) |
| `diag_writer_file` | `diag/diag` | output file base name |
| `diag_writer_all` | `.false.` | also write budget fields that the GPU path does not fill |
| `diag_async` | `.false.` | diagnostics in a second thread on a host copy |
| `diag_async_stage_on_gpu` | `.false.` | earlier two-stage copy through GPU staging buffers |
| `checkpoint_sequential_write` | `.false.` | write checkpoints rank by rank |
| `casim_fix_passive_levels` | `.true.` | pass CASIM's passive profiles at the CASIM levels (CPU and GPU); `.false.` reproduces upstream, which passes them one level low |
| `casim_gpu_chunk` | `16384` | columns per chunk of the CASIM column kernel |
| `casim_point_kernels` | `.false.` | CASIM point kernels (needs casim in `gpu_components` or `twin_components`) |
| `casim_point_mask_mode` | `0` | point path: 0 per-point mask, 1 all points |
| `casim_point_ws_nan` | `.false.` | point path: NaN-fill the workspace before each call |
| `casim_point_dg_all_steps` | `.false.` | point path: compute the process diagnostics on every step even with `only_compute_on_sample_timestep=.true.` |
| `casim_point_count` | `.false.` | point path: log one `CASIMPT_ACT` line per step and rank: step, process substeps, sedimentation substeps, active points, points |

Environment variables: `MONC_SEED_OFFSET` shifts the random-noise seeds (ensemble members); `MONC_MEMPROBE_STEPS`
lists steps at which a preloaded memory probe is called; `MONC_CASIM=1` is read by the Makefile generator only.

## Status and known limits

The evidence for every result claimed here, and the list of what has been run where, is in `VERIFICATION.md`.

Known limits:
- GPU builds need the NVIDIA HPC SDK (nvfortran, CUDA-aware MPI, cuFFT). The gfortran build has no CASIM (stub).
- The GPU path runs without the IO server, with `time_basis=.false.`; diagnostics come from `diag_writer` and
  `snapshot`, and time averages from post-processing.
- Not ported: the iterative solver (use the FFT solver), immersed boundaries, the pressure filter with the GPU FFT
  solver, time-dependent or non-tendency forcing, SOCRATES radiation, and CASIM aerosol processing and activation.
- Components without a kernel run as their CPU callbacks on the host, on managed memory.
- Coverage of the CASIM point path with several ranks, and other gaps in what has been run on GPUs: see
  `VERIFICATION.md`.

## Attribution

- MONC: Met Office (github.com/MetOffice/monc), BSD-3-Clause.
- EPCC's OpenACC MONC (github.com/EPCCed/monc): `components/gpudyn/src/gpu_ultimateflux.F90` is taken from branch
  `accelerated_async_advection`, commit 60ee540, `components/tvdadvectionacc/src/ultimatefluxacc.F90` (authors as
  listed in the file header; BSD-3-Clause as MONC), with only the module name changed. The per-point TVD flux
  kernel `gpu_tvdflux.F90` follows its arithmetic. The six EPCC fixes in the history keep their original authors.
- CASIM: vendored from MetOffice/casim at 09b2c15 (BSD-3-Clause, `LICENCE` in `components/casim/casim_src`); the
  vendoring commit is byte-identical to upstream, and later GPU changes are marked "GPU port" in the sources.
