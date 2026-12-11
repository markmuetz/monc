# Verification of the MONC GPU port

This document says how the correctness of the port was established, what each check covers, and what is not
covered. Every claim names the build, the case, the number of MPI ranks and the number of steps of the runs it rests
on. Results whose scope is not in a run record are not listed. Record and script names cited below (for example
`stage4/runs/...`, `batch/f1_gpu.job`, `tracer_objnvec.sh`, `cg_faultdiff.sh`, the development logs) refer to the run
records and scripts of the verification work, which are kept outside this repository.

Terms used throughout:

- **BITWISE_EQUAL / IDENTICAL**: every compared numeric value is equal bit for bit (NaN equal to NaN where stated).
  It is never a tolerance.
- **Dump**: the checkpoint file MONC writes at the end of a run. A dump comparison checks every numeric variable in
  the file bit for bit; the variable count quoted is the number of variables in the file.
- **Pair**: two runs of the same case compared bit for bit (dump, snapshot files and every diagnostics variable).
  "A vs B" compares two builds or two code paths; "A vs A" runs the same build twice (determinism).
- **Twin**: the in-process twin harness (`model_core/src/components/twin.F90`, option `twin_components`). At each
  step it copies the model state, runs the original CPU callbacks of a component, runs the port's kernel for that
  component on the same input, and compares every field. It prints `maxabs`, `rel`, `ndiff` (points that differ) and
  `nover` (points where the difference exceeds `twin_nover_tol` times the field maximum; default 1e-12).
- **nofma build**: nvfortran with `-Mnofma -Kieee`; on the GPU also `-gpu=nofma,math_uniform`. These builds are used
  for every bitwise check. **FMA build**: the production GPU flags (fused multiply-add allowed).
- **Host build**: the port's kernels compiled for the CPU (OpenACC ignored), nofma flags. It runs the same kernel
  source as the GPU build.
- `<BUILD_DIR>`, `<RUN_DIR>`: placeholders for local directories.

## Contents

1. CPU results against upstream MONC
2. Earlier host results and how they carry over to the final tree
3. GPU checks
4. FMA, fast maths and mixed precision (not bitwise)
5. Final-commit GPU batch
6. What is not covered
7. Known limits

Curated commits are referred to by label below:

| label | commit | commit subject (short) |
|---|---|---|
| 00 | 1a3a43f | Add a dependency-ordered gfortran build script (misc/build_cpu_gnu.py) |
| E1-E6 | 8dbf40a, 321ee1e, 0a0f314, 4581570, c78682b (E2-E6), df90514 (E1, the procedure-pointer change) | six fixes by EPCC, unchanged (authors and dates kept by git) |
| 02 | af3866d | Restore the gfortran build: registry.F90 imports the component callback interfaces |
| P1 | 0d86991 | Build MONC with nvfortran: Makefile generator and interface order |
| P2-P4 | 0c549f4, 51a9263, bd6e4ac | GPU port framework, whole-field kernels, twin harness |
| P5 | 12ce230 | GPU FFT solver, multi-GPU runs, restarts without the IO server, more test cases, mixed precision |
| P6-P8 | 73a4bd5, 900bbf0, 4b7da0b | GPU selection, buffers by data kind, memory |
| P9 | dffa0e9 | Vendor CASIM (unmodified) |
| P10-P14 | ef54ab8, 7f104ef, d1af5f5, 3f4ae35, dc9e6fd | CASIM on the GPU: column path, warm and ice point kernels |
| P15 | 54bf122 | Trajectories on the GPU path; diag_async copies only the tracer levels it needs |
| P16 (final) | fd1650a | eqShCu test cases, twin_where, TVD limiter statistics |

The final commit's tree is 204ea21f60588ee8a3d9e9d45d49120c11310610. These documents are added on top of P16.

---

## 1. CPU results against upstream MONC

Three separate statements follow. They have different compilers, different scopes and different evidence. None of
them says more than its own width.

### 1a. gfortran: the final commit is BITWISE_EQUAL to upstream MONC 21d9a53 on the runs listed

**Reference build.** Upstream MONC 21d9a53 does not build from a clean tree with its own makefile in this
environment. The reference is commit **00** = 21d9a53 plus only the build script `misc/build_cpu_gnu.py`. No model
source is changed in 00.

**Builds.** Each build is made from a fresh `git archive` of the commit:

- Compiler: GNU Fortran (conda-forge gcc 16.2.0-7) 16.2.0, through `mpif90`, for every Fortran object. The three C
  files of `io/src/forthread` (`ft_attr.o`, `ft_data.o`, `ft_wrapper.o`) are compiled by the system `gcc -O2`
  (GCC 11.5.0). Checked from the `.comment` section of every object: 153 objects in the 00 and 02 builds, 178 in
  the final build, 3 of them (the forthread C files) not from GCC 16.2.0 in each.
- Flags: `misc/build_cpu_gnu.py SRC BUILD -j 8 --fflags="-O3 -march=znver3"`.
- GPU paths off: plain CPU MONC; no GPU, twin or CASIM options set. gfortran builds have no CASIM (stub).

**Run set-up** (all runs). The case files are upstream 21d9a53's. The run script overrides these keys:
`nn_timesteps=100`, IO server off (`enable_io_server=.false.`), `iobridge_enabled`, `scalar_diagnostics_enabled`,
`profile_diagnostics_enabled`, `subgrid_profile_diagnostics_enabled` and `flux_budget_enabled` all `.false.`,
checkpointer on with one dump at the end (`checkpoint_frequency=0`), no walltime limit. A run that sets other values
says so below. Run A uses the reference build with upstream's `global_config`. Run B uses the build under test with
that commit's own `global_config` (the final tree's has 474 keys, upstream's 466; the port only adds keys). The
`mpirun` options are `--bind-to none --mca pml ob1 --mca btl self,vader`, with `OMPI_MCA_coll_hcoll_enable=0`.

**Comparisons.** Dumps are compared with every numeric variable bit for bit (string variables skipped). Diagnostic
files, where written, are compared variable by variable bit for bit (NaN equal to NaN). In the diagnostic files the
`options_database` variable (the run's configuration as key/value text) is printed but not counted. It differs on purpose,
because the port's `global_config` has more keys. It is configuration text, not a model field.

| # | A | B | case | ranks | steps | other settings | result |
|---|---|---|---|---|---|---|---|
| 1 | 00 | 02 | `shallow_convection/bomex.mcf` | 1 | 100 | as above (both runs with upstream's `global_config`) | dump BITWISE_EQUAL, 44 variables, 0 differ; timestep 100, time 39.99999999999992 s in both |
| 2 | 00 | final | `shallow_convection/bomex.mcf` | 1 | 100 | as above | dump BITWISE_EQUAL, 44 variables, 0 differ; timestep 100, time 39.99999999999992 s in both |
| 3 | 00 | final | `shallow_convection/bomex.mcf` | 3 processes: 2 MONC + 1 IO server | 100 | IO server on (`enable_io_server=.true.`, `moncs_per_io_server=8`, `io/io_cfg_files/data_write_1file.xml`), iobridge, scalar, profile and subgrid profile diagnostics and flux budget on, `sampling_frequency=5`, `diag_write_freq=20.0` | dump (`bomex_dump_100.nc`) BITWISE_EQUAL, 60 variables, 0 differ; diagnostic files `bomex_20.nc` and `bomex_40.nc`: 180 field variables, 0 differ, BITWISE_EQUAL (`options_database` differs on purpose, not counted) |
| 4 | 00 | final | `ARCHER2_example/ScFull_128.mcf` with `x_size=32`, `y_size=32` | 1 | 100 | as above; this case runs `lwrad_exponential` and `cfltest` | dump BITWISE_EQUAL, 44 variables, 0 differ |
| 5 | 00 | final | `shallow_convection/bomex.mcf` with `fftsolver_enabled=.false.`, `iterativesolver_enabled=.true.` | 1 | 100 | as above | dump BITWISE_EQUAL, 44 variables, 0 differ |
| 6 | 00 | final | `shallow_convection/paracon/bomex_tracer.mcf` (tracers, trajectories with `traj_interval=mm2`, 3 radioactive tracers), its own 256x256 grid and, separately, 64x64 | 1 | 100 | as above plus `time_basis=.false.`, `force_output_on_interval=.false.` | **DIFFER**: `tracer` and `ztracer` differ (max abs 1.2e-15, about 7 M of 40 M points at 256x256); the other 44 variables BITWISE_EQUAL; timestep 100 and time equal. Same at 64x64, and with `-ffp-contract=off` |

Run 6: a first attempt with the case's own `time_basis=.true.` stopped at start-up in A (upstream) and B alike, with
MONC's own error: time_basis and force_output_on_interval need the cfltest and iobridge components and the IO server,
which the run set-up turns off. The rerun sets both to `.false.`. Bisection over the curated commits (64x64, the same
settings, each commit's own `global_config`): 02, P4, P7, P13, P14 are BITWISE_EQUAL to 00; P15 and P16 differ. P15
rewrites the trajectory reset routine (`reinitialise_trajectories` in `components/tracers/src/tracers.F90`) as one
loop per point. Under gfortran -O3 that loop's object code calls the vectorised glibc `cos`/`sin` (`_ZGVbN2v_cos`,
`_ZGVdN4v_cos`, ...), where the routine before P15 calls scalar `sincos`; the vector and scalar functions can differ
in the last bit. This cause is **confirmed**: the final commit's gfortran build with only `tracers.o` recompiled at
`-O3 -march=znver3 -fno-tree-vectorize` (no vectorised `cos`/`sin` left in that object; every other object
unchanged; no source change) is BITWISE_EQUAL to 00 on bomex_tracer at 64x64 (1 rank, 100 steps, the settings
above): 46 dump variables, 0 differ. (A first attempt, both whole builds at `-fno-tree-vectorize`, gave no
comparison: the 00 build crashed in `handle_sampling`, the fault that EPCC commit E6 fixes.) On the
nvfortran host builds the same reset routine gives results identical to MONC's original routine (section 2.2,
trajectory resets). Records: `stage4/runs/gnu2_bxtracer2.txt`, `gnu2_bxtr64*.txt`, `tracer_bisect.sh`,
`tracer_objnvec.sh` and `runs/gnu2_bxtr64trnv.txt` (the confirming run).

Run 3's log line: "MONC running with 2 processes, 1 IO server(s)".

Runs 4 and 5 write no diagnostic files (diagnostics off); the script's diagnostics line for them ("files 0 ...
DIFFER") only means there was nothing to compare. Their claim is the dump.

**Statement (a).** With gfortran 16.2.0 at `-O3 -march=znver3`, with the GPU paths off, the final curated commit
gives dumps bitwise equal to upstream MONC 21d9a53 (built as commit 00) for BOMEX at 1 rank (100 steps, IO server
off), BOMEX with 2 MONC processes and 1 IO server and all diagnostics on (100 steps, dump and both diagnostic
files), ScFull at 32x32 (1 rank, 100 steps) and BOMEX with the iterative solver (1 rank, 100 steps). Commit 02
(the gfortran fix) is bitwise equal to 00 for BOMEX at 1 rank, 100 steps. **With tracers and trajectories on
(bomex_tracer, 1 rank, 100 steps), the final commit is not bitwise equal to upstream under gfortran -O3**: `tracer`
and `ztracer` differ by up to 1.2e-15, the other 44 dump variables are equal (run 6). The cause is gfortran's
vectorisation of `cos`/`sin` in the rewritten trajectory reset loop (confirmed as above). This is not a claim about other
cases, rank counts, run lengths, compilers or flags.

### 1b. nvfortran host builds (nofma): results unchanged along the curated history from P5 to the final commit

**Why the chain starts at P5.** In the nvhpc container used for this work, MONC can write files only with
`checkpoint_sequential_write=.true.`. This option is added in P5 (`components/checkpointer/src/checkpointer.F90`).
Before P5 the checkpointer needs parallel netCDF, which the container's netCDF lacks, and the IO server path aborts.
So P1-P4 cannot write any output in this container, and P5 is the first curated commit whose results can be
compared.

**Builds.** nvfortran host builds, `FFLAGS_EXTRA="-Mnofma -Kieee"`, built without `MONC_CASIM` unless stated, each
from a `git archive` of the curated commit's tree (the build records the git tree hash). GPU paths off (default
options).

**Runs.** `shallow_convection/bomex.mcf` from 21d9a53 with the same overrides as in 1a (100 steps, IO server and
diagnostics off, one dump at the end) plus `checkpoint_sequential_write=.true.`. Each run uses its own commit's
`global_config`. Dumps compared as in 1a.

| A | B | ranks | steps | result |
|---|---|---|---|---|
| P5 | P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16 (each a separate pair) | 1 | 100 | 11 of 11 pairs BITWISE_EQUAL; 44 variables, 0 differ; timestep 100, time 39.99999999999992 s |
| P5 | P6 ... P16 (each a separate pair) | 2 | 100 | 11 of 11 pairs BITWISE_EQUAL; 44 variables, 0 differ |
| final, without `MONC_CASIM` | final, built with `MONC_CASIM=1` | 1 | 100 | BITWISE_EQUAL; 44 variables, 0 differ (CASIM off at run time: BOMEX has no CASIM) |

**Statement (b).** With nvfortran host nofma builds and the GPU paths off, BOMEX dumps after 100 steps at 1 and 2
ranks are bitwise unchanged from P5 to the final commit. Building with `MONC_CASIM=1` does not change a run that does
not use CASIM (1 rank, 100 steps).

nvfortran against upstream MONC 21d9a53 was not compared directly: upstream does not build with nvfortran without
the first two port changes (EPCC's procedure-pointer change and an interface reorder), and in the nvhpc container it
has no file output (its checkpointer needs parallel netCDF, which the container's netCDF lacks, and the IO-server
path aborts). A build of 21d9a53 plus those two changes and the Makefile generator does compile, but it cannot write
a file to compare. So no run ties nvfortran CPU results to upstream; statement (a) is the tie to upstream.

### 1c. Earlier host twin and pair results

These were run before curation, on the source trees named with each result. They are evidence for the final tree
through the link described in section 2.1. They are cited with their own scope.

The port's original method was intended to be record and replay of components from files. That was replaced, before
any porting, by the in-process twin harness, because a file hook cannot capture module-private state or a
half-finished column sweep. So the earlier evidence is twins and pairs, not record and replay.

Results on the development tree before curation (dynamics port), from the development logs:

| check | build | case | ranks | steps | result |
|---|---|---|---|---|---|
| loop interchange (component-outer groups) against MONC's column groups | nvfortran host | BOMEX 64x64 | 1 | 100 | snapshots bit-identical |
| host twin, 7 then 21 kernels, 12 steps after each kernel added | host nofma | BOMEX | 1 | 12 per addition | one mismatch found and fixed (a MONC diagnostic quirk in diverr); then 0 differences |
| host twin | host nofma | BOMEX, steps 2700-3000, with clouds | 4 (rank 0's subdomain only, see section 6) | 300 | exact |
| TVD per-point rewrite, host twin and GPU twin | host nofma; GPU nofma | BOMEX | 1 | 12 (host) | host twin exact; GPU twin unchanged from before the rewrite: TVD exact, ULP-level only in `lower_bc`, `simplecloud`, `smagorinsky` (device vs host transcendentals) |
| later host twins after multi-GPU work | host nofma | BOMEX | 2 and 4 (rank 0's subdomain only) | 12 | 20 components, all exact |

---

## 2. Earlier host results and how they carry over to the final tree

### 2.1 Link from the pre-curation trees to the final tree

The curated history was made from an **integration tree**: the development tree at the end of the CASIM work, plus
three later additions (trajectories on the GPU path, the eqShCu cases with `twin_where`, TVD limiter statistics),
plus the gfortran fix. A scripted rename then changed internal identifiers (switch names, log tags, comments) to
the names used in this tree. The final curated tree is the renamed integration tree, byte for byte.

The rename was shown not to change behaviour:

- nvfortran GPU builds of the integration tree before and after the gfortran fix, each from a clean `git archive` at
  source paths of the same length: 246 of 246 objects with identical host text and identical device code (SASS; 157
  objects hold device code). Record: `stage4/runs/objcmp_i8b9_i477.txt`.
- nvfortran objects of the integration tree before and after the rename (the final tree 204ea21f), built at source
  paths of the same length (nvfortran embeds path lengths): 246 objects, 244 with identical host text. The other two
  (`casim_warm_pt.o`, `casim.o`) differ only in string-length immediates, from renamed log tags and reworded
  messages. Same result for the host build and the GPU build; in the GPU build the device code is identical in all
  157 objects that hold it. Records: `stage4/runs/objcmp_cpu_uaA_tsA.txt`, `objcmp_acc_uaA_tsA.txt`.
- gfortran objects before and after the rename: 178 of 178 identical.
- Each renamed compile-time switch: preprocessing the old tree with `-D<old name>` and the new tree with
  `-D<new name>` gives the same output after the rename map is applied, and different output from a build without
  the switch: 27 of 27 switches.
- The schedule gate (section 3.7) on a GPU build of the final tree gives the same loop counts as on the integration
  tree; its negative controls fail as they should.

The GPU results in section 3 ran on the development tree at earlier points. The tree of curated commit P14 is the
renamed development tree at the end of the CASIM work. P15 and P16 add the three additions. Section 2.2 shows on
host builds that the integration tree leaves default-off results unchanged. The GPU batch on the final commit
(section 5) passed all its gates: the final tree gives IDENTICAL GPU results to the integration tree and to the
development tree at the end of the CASIM work on the runs listed there.

### 2.2 Host checks of the integration tree

All runs: nvfortran host nofma builds with `MONC_CASIM=1`, integration tree (before the gfortran fix and the
rename; object code identical to the final tree as in 2.1). "Kernels on the host" means the port's GPU code path
compiled for the CPU.

**Default-off pairs: integration tree vs development tree.** Every snapshot and every diagnostics variable compared
bit for bit.

| run | case | path | ranks | steps | result |
|---|---|---|---|---|---|
| bxg | bomex | kernels on the host, diagnostics every 20 steps | 1 | 60 | IDENTICAL; 1 snapshot; 133 diagnostics variables, 0 differ |
| bxr | bomex | CPU callbacks (original MONC path), diagnostics | 1 | 60 | snapshot identical; 1 of 197 diagnostics variables differs (`u_advection`); a known limit, see section 7 |
| bc | bomex_casim | kernels on the host, `casim_point_kernels=.true.`, diagnostics every 10 steps | 1 | 30 | IDENTICAL; 1 snapshot; 155 variables, 0 differ |
| bt | bomex_tracer | kernels on the host, `diag_async=.true.` | 1 | 60 | IDENTICAL; 1 snapshot; 133 variables, 0 differ |
| bx2 | bomex | kernels on the host | 2 | 40 | IDENTICAL; 2 snapshots; 133 variables, 0 differ |

**Trajectory resets.** New reset routine (integration tree) against a build with MONC's original routine, both
nofma host. Settings: `time_basis=.false.`, `cfltest_enabled=.false.`, `dtm=0.5`, 100 steps, full snapshots every
5 s, `traj_interval=mm2`, `mm2=10.0`. Cases `bomex_tracer` and `arm_traj`, each on the CPU callbacks and on the
kernels on the host: 4 of 4 pairs IDENTICAL over 10 snapshots (tracers included); 6 resets on each side.

**eqShCu twin (prescribed surface values).** `eqshcu_small`, kernels on the host against the CPU callbacks, every
component twinned at every step, including `lower_bc` and `set_consistent_lowbc`, 1 rank: 5 steps, 105 twin lines,
0 not exact; 20 steps, 420 twin lines, 0 not exact.

**TVD limiter statistics.** bomex, kernels on the host, 30 steps, `gpu_tvd_limstats_interval=5` against off:
IDENTICAL at 1 rank and at 2 ranks (snapshots). The statistics do not change the model state. The 1-rank and
2-rank statistics files differ (184 lines) because the model state itself differs at round-off between rank counts
(MONC is not bitwise invariant to the rank count); this is not a check.

---

## 3. GPU checks

All GPU runs below were on one NVIDIA A100-SXM4-40GB per rank, nvfortran 25.7, unless stated. They ran on the
development tree before curation. Section 2.1 gives the link to the final tree; section 5 repeats a subset of these
checks on the final commit itself.

### 3.1 Pairs, A vs B, on nofma builds

The pair script runs two all-GPU runs and compares every snapshot file, the final dump if written, and every
variable of every diagnostics file, bit for bit. It can also require that named diagnostics are non-zero in both
runs (so that a pair of all-zero fields cannot pass). Four 1-D diagnostics (`u_advection`, `v_advection`,
`w_advection`, `th_advection`) are skipped by default (section 7).

Dynamics (whole-field kernels, multi-GPU):

| check | build | case | GPUs/ranks | steps | result |
|---|---|---|---|---|---|
| standalone halo test on the device | GPU | 26 halo cases | 1, 2, 4 physical GPUs | - | 26 of 26 bit-exact against MONC's host halo swap |
| default build after the kind changes for mixed precision vs the previous build | GPU nofma | BOMEX | 1 | 500 | all snapshot fields, z-fields included, bit-identical |
| multi-GPU: 2 and 4 GPUs vs 1 GPU | GPU double | BOMEX | 2, 4 | 300 | identical for 2 steps, then round-off growth at the rate seen between 1 and 2 ranks of CPU MONC (cross-rank summation order) |
| multi-GPU, mixed-precision build vs 1 GPU | GPU mixed | BOMEX | 2, 4 | 300 | bit-identical through 300 steps |
| MPI on device memory and device staging buffers vs the earlier build | GPU nofma double and GPU mixed | BOMEX 64x64 | 1, 2, 4 | 300 | bit-identical at all 6 snapshots; host-staged MPI on 2 GPUs = CUDA-aware MPI bit for bit |
| halo/MPI buffers sized by data kind vs the build before | GPU mixed | BOMEX 64x64 | 1, 2, 4; and 8 | 300 | bit-identical at all 6 snapshots (1, 2, 4 GPUs, also host-staged on 2); bit-identical on 8 GPUs |
| integration of the solver, output and mixed-precision work | GPU nofma | BOMEX | 1 | 300 | bit-identical to the earlier 1-rank run at steps 1, 2, 5, 20, 100, 300 |
| same integration, mixed-precision build | GPU mixed | BOMEX | 1 | 6 h | bit-identical to the run before the merge: 108 snapshots, 648 3-D fields, 0 differ |
| `diag_async` vs synchronous output | GPU nofma | BOMEX 64x64 (3000 steps, 20 samples); an RCE case and bomex_tracer | 1 | 3000 (BOMEX) | identical: 114 variables (BOMEX), 136 (RCE), 133 (bomex_tracer), 0 differ |

CASIM, point kernels against the column kernel (`casim_point_kernels=.true.` vs `.false.`), nofma GPU builds:

| content | cases | GPUs | steps | result |
|---|---|---|---|---|
| warm point kernels (content of P12) | RCE_casim_noice 1x1 substeps; bomex_casim; RCE_casim_noice with 5 process x 2 sedimentation substeps | 1 | 300 | IDENTICAL; the substep pair: dump 0 of 44 and diagnostics 0 of 170 differ, five non-zero diagnostics required |
| ice point kernels (content between P12 and P13) | 9 settings: RCE295_pcool crop (default 1x2 substeps; forced 13-14x2; dt change across the run), RCE_casim 1x1 and 5x2, a synthetic chunk built to reach rare branches (1x2, 13x2, and a test build that forces the snow and graupel tidy), mask mode 0 vs 1 | 1 | 300 | 20 pairs IDENTICAL (dump 0 of 44, diagnostics 0 of 222); non-zero lists per pair (507 non-zero lines, none zero) |
| ice point kernels after the loop-schedule fix | as above, plus warm cases | 1 | 300 | 29 of 30 pairs IDENTICAL; the one DIFFER is the FMA point-vs-column pair (section 4) |
| compile-time slot count | 16 nofma pairs (new vs previous point path on 8 cases; A vs A on 4; column vs point on 2; mask 0 vs 1 on 2) | 1 | 100-300 | 16 of 16 IDENTICAL |
| compacted active-point list | 25 nofma pairs | 1 | 100-300 | 24 IDENTICAL; the 25th (3 steps, one-column chunks from a clear-sky state) had snapshot and dump bitwise equal (44 variables) but its non-zero check had no diagnostics to read; rerun later with diagnostics every step: IDENTICAL |
| end state of the CASIM work (content of P14) | 18 nofma pairs (the CASIM batch judged on 10 Dec 2026): new vs previous on 8 cases (incl. forced substeps and the dt change), the one-column clear-sky case, A vs A, ice diagnostics kernel new vs old on 5 cases with diagnostics every step, column vs point | 1 | 3-300 | 18 of 18 IDENTICAL; dump 44 variables 0 differ, one snapshot, one diagnostics file (167-224 variables) 0 differ; 51 of 51 extra checks PASS |

"300-step" CASIM pairs compare the final dump, one snapshot (MONC writes only the first listed snapshot after a
restart from a dump) and the diagnostics files.

`regress_casim` with the point kernels off: the default (column) path unchanged up to step 100.

### 3.2 A vs A determinism

- Dynamics, GPU builds: covered by the pairs above (1 GPU).
- CASIM, nofma: A vs A IDENTICAL for both paths on RCE295_pcool (default, forced substeps, dt change), RCE_casim
  (1x1 and 5x2) and the synthetic chunk; point path on RCE_casim_noice (1x1, 5x2) and bomex_casim; 1 GPU, 300 steps.
- CASIM, FMA builds: A vs A IDENTICAL on the RCE295_pcool crop and bomex_casim (100 steps), at every state where it
  was run. The `-Mfprelaxed` build is also deterministic (A vs A IDENTICAL, RCE295_pcool crop).

### 3.3 Twins: point kernels and column kernel against host CASIM, with tolerance counts

Host CASIM is the reference. The twin runs the GPU CASIM kernel and host CASIM on the same input every step, on
host dynamics. `nover` uses `twin_nover_tol` = 1e-12.

| content | case | GPUs | steps | worst rel | nover |
|---|---|---|---|---|---|
| warm point (mask modes 0 and 1, fused kernel) | RCE_casim_noice 32x32 from a spun-up dump, 1x1 substeps | 1 | 100 | 1.56e-12 | <= 4 |
| warm point (mask 0 and 1, NaN-filled workspace) | bomex_casim 64x64 from a dump at 3600 s | 1 | 100 | 3.18e-13 | 0 |
| ice, column kernel (point lines identical) | RCE_casim 1x1, 32x32 from a spun-up dump | 1 | 300 | 4.3e-13 | 0 |
| ice | RCE295_pcool crop, 1x2 | 1 | 100 | 1.5e-12 | sth nover <= 3 in 65 steps |
| ice | synthetic chunk; with forced tidy | 1 | 10 | 4e-15; 1.8e-14 | 0 |
| ice, compile-time slot count and later | RCE295_pcool crop, 1x2 | 1 | 100 | 3.3e-14 to 1.5e-12 per step | column twin nover > 0 on 27 lines, within the rule |

Point twin = column twin: in every twin comparison, the CASIM twin lines of the point path equal those of the
column path digit for digit (9 of 9 comparisons for the ice kernels; 1242 lines in each later twin).

**Twins with process substeps are not a gate.** With forced process substeps the GPU-vs-host twin differs at O(1)
in cloud number (worst 0.990-0.998), for the column path too. This was reproduced on the host: changing the last
bit of the saturation functions (1 ULP at about 1 value in 16) gives the same kind, frequency and size of
differences. CASIM's activation switches on the round-off sign of a mass change after saturation adjustment, so
cloud number is discontinuous in round-off on any host or compiler. A device test over 137 639 (T, p) values found
the device saturation functions differ from the host in the last bits (nofma: 5.6% and 6.3% of values; at most 5
ULP for liquid; ice at most 38 ULP at 314 K, outside the ice range). Acceptance with substeps is therefore (i) host
point-vs-column twin exact and (ii) GPU point vs GPU column bitwise with A-vs-A controls.

### 3.4 Deliberate-fault builds that must be caught

Each fault is a compile-time switch, off by default, that changes one thing in the GPU code. A check passes only if
it catches the fault.

| switch | fault | where shown | result |
|---|---|---|---|
| `CASIM_GPU_FAULT_RAUT` | autoconversion rate x(1+1e-6) | GPU twin, RCE_casim_noice | caught: 1.04e-6 every step, nover up to 952 |
| `CASIM_GPU_FAULT_ACTIVE_SAT` | activity test without the near-saturation condition | GPU twin, bomex_casim, 100 steps from 3600 s | caught: rel 1.0 in 51 of 100 steps, nover up to 8 |
| `CASIM_GPU_FAULT_RAIN_FLUX` | rain number flux x(1+1e-6) | GPU twin, RCE_casim_noice | caught: 1.37e-6 every step, nover up to 2903 |
| `CASIM_GPU_FAULT_GACW` | gacw collection efficiency x(1+1e-6) | GPU twin, RCE295_pcool crop, 20 steps | caught: 2.1-3.1e-8 every step, nover up to 113 (column twin at the same steps 3e-14 to 1.5e-12); repeated after the slot-count change: 2.07e-8 to 3.13e-8 at each of 20 steps (rule >= 1e-9; column <= 1.46e-12, rule <= 1e-11) |
| `CASIM_GPU_FAULT_SAT_RATIO` | ensure_saturated ratio x(1+1e-6) | GPU twin, synthetic chunk, 10 steps | caught in the 5 of 10 steps where that code path is reached (1.7-5.0e-8, nover up to 291; column twin <= 1.2e-15) |
| `CASIM_GPU_FAULT_LIST_DROP` | compacted list: entry na/2 dropped | GPU twin, RCE295_pcool crop, 20 steps | caught: 1.99e-6 to 4.5e-3 at each of 20 steps; column twin 3.3e-14 to 1.46e-12; the fault-marker line at step 1 equals the host's |
| `CASIM_GPU_FAULT_DG_LEVEL` | a diagnostic taken one level up | GPU diagnostic checksum (3.6) | caught: differs in that field only, at 20 of 20 steps |
| `CASIM_GPU_FAULT_IDEP`, `_SNOW_FLUX`, `_HOMR`, `_ICE_LATENT`, `_ACTIVE_ICE` | see the switch comments | host twins only (RCE295_pcool crop 20 steps; synthetic chunk 10 steps) | caught from step 1 in both cases |
| `CASIM_GPU_FAULT_ICE_SIG` | sedimentation-only condition dropped | host twins | not caught on the RCE295_pcool crop (code path not reached); caught on the synthetic chunk from step 2 |
| `CASIM_GPU_FAULT_SAT_RATIO` (host) | as above | host twins | not caught on the RCE295_pcool crop (no hits); caught on the synthetic chunk from step 3 |
| `GPU_FAULT_HALO_KIND` | a double field sent through the halo/MPI staging as single (psrce values rounded to single) | mixed build, multi-GPU snapshot comparison | caught on 2 and 4 GPUs (300 steps, snapshots) and on 8 GPUs, on the development tree before curation, under its earlier name; that fault build differs from the normal one only in device code (gpu_halo.o: host text identical, device SASS 106 lines differ); not rerun on the curated tree |
| halo test, `HALO_TEST_SELFCHECK=1` | standalone halo test skips the device calls | host build, 24 cases | the 24 normal cases pass; the self-check fails, as it should (this tests the test, not the GPU path) |

Fault builds used in the final-commit batch are first checked to differ from the normal build in object code, host
text and device SASS (`cg_faultdiff.sh`; for `CASIM_GPU_FAULT_LIST_DROP` on the final tree: host text 37269 lines,
SASS 195 lines). A check of host text alone is not enough: the `GPU_FAULT_HALO_KIND` build differs only in SASS.

### 3.5 Restart BITWISE_EQUAL

A run restarted from a dump is compared with an uninterrupted run at the same final step.

| build | case | ranks | steps | result |
|---|---|---|---|---|
| host (CPU) | BOMEX 16x16 | 1 and 2 | 20 + 20 vs 40 | equal; the 2-rank dump holds full fields |
| GPU | BOMEX 64x64 | 1 | 20 + 20 vs 40 | equal |
| GPU | BOMEX 64x64 | 1 | 2 h + 2 h vs 4 h (18000 + 18000 steps) | equal, 44 checkpoint variables and all snapshot fields, z-fields included |
| GPU, warm point kernels on | RCE_casim_noice, 28800 -> 29100 vs 29000 -> 29100 | 1 | 300 / 100 | BITWISE_EQUAL, non-zero checks OK |
| GPU, ice point kernels on, three states of the CASIM work | RCE295_pcool crop restarted at step 280810, across the change of sedimentation substeps (2 -> 1 at 280825) | 1 | to step 281100 | BITWISE_EQUAL, 0 of 44 differ |

Multi-rank restart on the GPU: one record, mixed build, BOMEX 256x256x120, 4 GPUs, 100 + 100 steps with `diag_async`:
final dumps 44 variables, 0 differ; snapshots identical. Not repeated with a double build or with CASIM.

### 3.6 Checksums and hashes of diagnostic fields

Build switch `CASIM_GPU_DGCK` prints, per step and per CASIM diagnostic field, a count, a sum and an exact hash of
the bit patterns (log tag `CASIMPT_DGCK`). Two runs of builds with the same flags must give the same lines. The
hash was added because a sum alone is weak: a misplaced level moved only the 8th digit of the sum.

- New point-parallel ice diagnostics kernels vs the old one-thread-per-column kernel: identical on the RCE295_pcool
  crop (default and forced substeps), on a subset with three processes off, and on the one-column clear-sky case
  (520 lines over 20 steps per case; 78 lines over 3 steps); a non-zero field at every step. GPU, 1 GPU.
- Column vs point: identical.
- `CASIM_GPU_FAULT_DG_LEVEL`: differs in the faulted field only, at 20 of 20 steps.
- Limit: `piacw`, `pimlt` and two surface fields are zero in these cases and `pgacs` is off; those copies are tested
  only as zero stays zero.

### 3.7 Schedule gate on compiler output

A build-time gate for GPU builds with CASIM (nofma and FMA). From nvfortran's `-Minfo=accel` and `-gpu=ptxinfo`
output it fails the build if:

- a CASIM point loop is scheduled `gang` without `vector`, or an inner loop gets `vector`, or CUDA shared memory is
  used;
- a point kernel spills, uses shared memory, or has barriers (except kernels with an explicit reduction);
- the number of `gang, vector(128) collapse(2)` loops in a step routine differs from the directives in its
  preprocessed source;
- the ice diagnostics level kernel is not exactly one `gang, vector(128) collapse(2)` loop with no barriers and no
  spills.

The gate exists because a schedule regression slowed every point kernel 10-25x without changing any result. On a
GPU build of the final tree it gives the same counts as on the integration tree. Negative controls, run on that
build's compiler output with its build record edited to claim a switch it was not built with: claiming
`CASIM_GPU_FAULT_LIST_DROP` (which expects one more serial loop) fails the gate ("serial 1, want 2"); claiming
`CASIM_GPU_NO_DGPT` (which expects no collapse(2) loop in the diagnostics kernel) fails it ("1 collapse loop, want 0").
Earlier negative tests on stripped `vector` clauses and on spills also failed, as they should.

### 3.8 NaN poison

Option `casim_point_ws_nan=.true.` fills the point-path workspace with NaN before use, so a read of a slot that was
never written shows up.

- Host: twins exact with the NaN workspace on bomex_casim and the synthetic chunk.
- GPU: warm twin on bomex_casim with the NaN workspace (worst rel 3.18e-13, nover 0); GPU pair on the RCE295_pcool
  crop with forced substeps, NaN fill in run B only: IDENTICAL; twin with NaN fill = column twin, digit for digit.

### 3.9 Mask modes

Option `casim_point_mask_mode`: 0 (default) applies a per-point mask, so inactive points are skipped; 1 computes
all points. Mask 0 vs 1 pairs, nofma
GPU: IDENTICAL on RCE_casim_noice 1x1, on RCE_casim (ice), on the forced-substep RCE295_pcool crop and on
RCE_casim_noice with forced substeps (5x2).

### 3.10 Substep and branch coverage

`casim_point_count=.true.` prints one `CASIMPT_ACT` line per step and rank: the step, the process substeps, the
sedimentation substeps, the active points and the points of the point path. Each substep pair was checked to reach the settings it claims (for example 5x2, 13x2, and the
change from 2 to 1 sedimentation substeps at step 280825). Build switch `CASIM_GPU_COUNT` counts the hits of each
rare branch. The synthetic chunk was built because some branches have no hits in the standard cases.

---

## 4. FMA, fast maths and mixed precision (not bitwise)

These builds are not checked bitwise against nofma builds or against the CPU. What is checked:

- **FMA builds** (production flags): A vs A IDENTICAL (determinism) is a gate. FMA point vs FMA column is recorded,
  not a gate: after one step, `th`, vapour, `u`, `v`, `w` and `p` are bitwise; the ten hydrometeor fields differ at
  177-515 of 101 376 points each, by 1-15 ULP (median 1), worst relative 2.1e-15 apart from near-zero residues, no
  bias. Ice sedimentation is the source of most snow and graupel differences; the kernel behind the rest is not
  identified. From step 2 on the dynamics carry the difference, so only step 1 is a clean comparison. The FMA point
  path rests on nofma point = column bitwise.
- **`-gpu=fastmath`** alone (nvfortran 25.7): the device code of 155 of 156 objects is byte-identical to the FMA
  build. It does not change the point kernels or the dynamics. Its gain was not measured.
- **`-Mfprelaxed`** (with `-gpu=fastmath`): changes 39 of 156 objects, including dynamics kernels and host code.
  Against the FMA build: 19 of 44 variables differ after one step (largest |B-A| / field max 1.9e-11); after 100
  steps domain means differ by 1e-10 (`th`, `qv`) to 2.4e-6 (cloud mass), and the adaptive dt has diverged. These
  numbers are not an accuracy statement. Acceptance of such a build needs ensemble statistics against CPU runs, not
  yet done. It is non-default.
- **Mixed precision** (`MONC_MIXED`): not bitwise against double. Checked against a CPU ensemble (BOMEX 6 h,
  scalars inside the ensemble; drift of qt and theta_l inside the CPU spread) and with its own regression
  test (tolerance about 1e-3), in the development tree.
- **Physical consistency of GPU runs** (not bitwise): 6 h BOMEX on 4 GPUs inside a 17-member CPU ensemble;
  further test cases within a tolerance of 3e-10 and ensemble statistics. These are not part of the bitwise
  evidence.

---

## 5. Final-commit GPU batch

**Run on 11 Dec 2026, all gates passed** (1 NVIDIA A100-SXM4-40GB, 1 rank, nofma builds; spool task 20_00757_3380,
batch file `batch/f1_gpu.job`; item n of the batch is logged in `f1_gpu.job.20_00757_3380.<n>.log`, cited as [n]
below; all 24 items exit 0). The batch is the check of the final curated commit (tree 204ea21f) on the GPU. Its gates
were fixed before it was queued. Builds, all nofma GPU: F = the final commit with `MONC_CASIM=1`; FL = F plus
`CASIM_GPU_FAULT_LIST_DROP` (one entry of the compacted ice list dropped per substep); I = the integration tree (with
the gfortran fix); S = the development tree at the end of the CASIM work, built from its own clean archive. Every build
passes the schedule gate (3.7). Every run shows in its log that it ran what it asked for (GPU on, point path on or off,
CASIM case); for the all-component eqShCu twin this check covers only that the run did not abort (see the table).

Runs restarted from a dump (the RCE295_pcool crop from step 280800, bomex_casim from step 3600) write only the first
listed snapshot step after the restart (280801, 3601). Their 300-step comparisons therefore rest on the final dump
(44 variables) and the diagnostics file (every sample), not on snapshots later in the run.

| check | builds | case | steps | gate | result |
|---|---|---|---|---|---|
| pairs A vs B | F vs I | RCE295_pcool crop, point path | 300 | IDENTICAL; 24 named CASIM diagnostics non-zero in both | IDENTICAL: dump 44 variables, 0 differ; diagnostics 222 variables (12 samples), 0 differ; snapshot at 280801; 24 of 24 non-zero [1] |
| | F vs I | RCE295_pcool crop, column path | 300 | IDENTICAL | IDENTICAL: dump 44, diagnostics 222, 0 differ [3] |
| | F vs I | bomex_casim 64x64, point path, from step 3600 | 300 | IDENTICAL; 3 named diagnostics non-zero | IDENTICAL: dump 44, diagnostics 167, 0 differ; 3 of 3 non-zero [4] |
| | F vs I | BOMEX 64x64, all-GPU dynamics, no CASIM | 300 | IDENTICAL | IDENTICAL: 2 snapshots (150, 300), diagnostics 133 variables, 0 differ; no non-zero list [5] |
| pairs A vs B | F vs S | RCE295_pcool crop, point path | 300 | IDENTICAL; 24 diagnostics non-zero | IDENTICAL: dump 44, diagnostics 222, 0 differ; 24 of 24 non-zero [7] |
| | F vs S | BOMEX 64x64 dynamics | 300 | IDENTICAL | IDENTICAL: 2 snapshots, diagnostics 133, 0 differ [8] |
| A vs A | F vs F | RCE295_pcool crop, point path | 100 | IDENTICAL | IDENTICAL: dump 44, diagnostics 222, 0 differ [6] |
| twin, point vs column | F | RCE295_pcool crop, `twin_components=casim` | 100 | CASIM twin lines of the point and column twins identical digit for digit | PASS: 1242 twin lines identical [11]; both twins differ from host CASIM at every step (worst rel 1.5e-12), so the comparison is not of zeros [9, 10]; the point kernel ran (its name in the log) [12] |
| fault caught | FL, against F's point twin | RCE295_pcool crop | 20 | at each of exactly 20 steps FL's worst CASIM twin rel >= 1e-9 and F's <= 1e-11; fault-marker lines present | PASS: FL 2.0e-6 to 4.5e-3, F at most 1.5e-12 at the same steps [15]; 20 fault-marker lines in FL [14], none in F |
| restart | F, point path, all-GPU | RCE295_pcool crop restarted at 280810, across the substep change (2 -> 1 at 280825), to 281100 | 300 | RESTART_TEST BITWISE_EQUAL; both substep settings reached | BITWISE_EQUAL on the final dump (44 variables, step 281100); no snapshot and no diagnostics compared; 26 named diagnostics non-zero; both substep settings seen in both runs [16, 17, 18] |
| tracers with `diag_async` | F vs F (`diag_async` on vs off); F vs I (on) | bomex_tracer 64x64, diagnostics every 20 steps | 60 | IDENTICAL | IDENTICAL: snapshot at 60 and diagnostics 133 variables, 0 differ, in both pairs [19, 20]; no non-zero list |
| TVD limiter statistics | F on vs off | BOMEX 64x64 | 30 | IDENTICAL fields; statistics file complete | IDENTICAL snapshot at 30 (this pair writes no diagnostics) [21]; statistics file: 6 samples of 672 lines, 1108599 limited and 5348813 unlimited points [22] |
| eqShCu twin | F, all components, GPU result kept | eqshcu_small 64x64 | 20 | every twin worst rel <= 1e-14, except the FFT solver and `simplecloud` after step 6 (reported only) | PASS: 440 twin summaries (22 components, 20 steps), 61 not exact; worst gated value 8.0e-16 (`lower_bc`); `simplecloud` 2.6e-16 (at step 1; the exception was not needed); FFT solver 3.1e-13, reported only [23, 24] |

The gfortran fix is not run on the GPU here: its GPU objects are identical before and after (2.1).

**Scope of each gate, in plain words:**

- The restart gate compares the final dump only: no snapshot is written after the restart and the diagnostics of the
  two runs are not compared.
- The tracer gate compares fields and the written diagnostics, with no check that any diagnostic is non-zero. It
  does not verify `diag_async`'s 2-D device copy of the tracer levels: that copy feeds only the tracer surface flux, a
  3-D diagnostic that the diagnostics writer without the IO server does not write. The copy runs; its result is not
  checked.
- The limiter-statistics pair compares the snapshot only (no diagnostics file).
- The eqShCu twin holds the FFT solver to no threshold: its worst value, 3.1e-13, comes from halo points known to
  differ between the GPU and FFTW solvers and is reported only. For this run the log check covers only that it did
  not abort; the evidence that the GPU path ran is the 61 non-exact twin lines and the 25 whole-field kernels the log
  shows as registered.
- The twins of gates 2 and 3 run the dynamics on the CPU; only CASIM (the twinned component) runs on the GPU. They test
  the CASIM GPU path, not the GPU dynamics (the pairs do that).
- The BOMEX dynamics pairs have no non-zero list (most of their 133 diagnostics are non-zero, but this is not gated).

The batch does not cover: FMA builds; the mixed-precision build; more than one GPU; the trajectory reset on a GPU
(the bomex_tracer runs are shorter than the reset interval).

---

## 6. What is not covered

- **gfortran runs (1a)** do not execute: the filter component; the prescribed-surface-values code of `lowerbc`;
  TVD advection of the flow fields (the BOMEX runs advect the flow fields with `pw`); CASIM (a stub under gfortran). Tracers
  ran (run 6 of 1a), but they are not bitwise equal to upstream. Profile and subgrid profile diagnostics run only in the IO-server run (3 in
  1a).
- **gfortran at 2 ranks without the IO server**: not tested (see section 7).
- **nvfortran CPU against upstream**: not compared directly (1b).
- **Intermediate commits**: build-checked with exceptions. With gfortran every commit builds except E1, the EPCC
  procedure-pointer commit (02 fixes it). Every port commit builds with nvfortran for the host and for the GPU. With
  `MONC_CASIM=1`, GPU builds are made from P10 on: P9 only vendors CASIM and is not expected to build with it, and the
  GPU builds of P11 and P12 compile but do not pass the schedule gate (3.7), which applies from P13. `MONC_MIXED` is
  built on the final commit. Intermediate commits are build-checked
  only. Runs exist for 00, 02, P5-P16 (host, 1b) and the final commit (1a; on the GPU, section 5).
- **Multi-rank twins**: twin lines are printed by rank 0 and cover rank 0's subdomain only (no reduction over
  ranks; `twin.F90`). Every multi-rank twin cited here (host twins at 2 and 4 ranks, CASIM host twins at 4 ranks)
  was judged on rank 0's subdomain only. This is a gap in the evidence, not a known failure.
- **CASIM on the GPU at more than one rank**: no multi-rank GPU pair of the point path; chunks smaller than the
  declared extent are untested on the GPU.
- **Multi-rank restart on the GPU**: one record only (3.5: mixed build, 4 GPUs, 100 + 100 steps); none with a double
  build or with CASIM. Multi-rank diagnostics on the GPU: no bitwise record.
- **CASIM processes**: nine ice rates without a diagnostic (raci, gacr, gaci, sagg, sbrk, ihal, gshd, homr, gdep)
  are checked through the state only; `pos5` was never exercised; `piacw` and `pgacs` are structurally zero in the
  cases used, so they are tested only as zero; the snow tidy is exercised only under a test switch.
- **FMA and relaxed-maths builds**: no bitwise check against nofma (section 4).
- **Large production configurations**: most bitwise checks use small domains (64x64 or smaller) and up to 300 steps.
  The largest and longest are a few records in 3.1 and 3.5 (3000-step and 6 h BOMEX pairs, an 18000 + 18000-step
  restart, a 4-GPU BOMEX 256x256x120 restart of 100 + 100 steps). Production-size domains and run lengths are not
  checked bitwise.
- **Common-mode faults**: errors in code that both sides of a twin or pair share (MONC itself, post-processing) are
  not visible to twins or pairs.

## 7. Known limits

- **gfortran, 2 ranks without the IO server**: the runs hang after step 100 while writing the checkpoint, for
  upstream (commit 00), commit 02 and the final commit alike. This is a limit of this environment's netCDF/MPI. No
  claim is made at 2 ranks without the IO server. The 3-process run with the IO server (1a, run 3) is the multi-rank
  gfortran evidence.
- **gfortran with CASIM**: never supported. Under gfortran CASIM is a stub.
- **Host pair bxr (2.2) differs in 1 of 197 diagnostic variables**: `u_advection`, shape (3, 76), 6 elements differ.
  Both runs hold NaN at the same positions and denormal values elsewhere: 6.92650991e-310 in one run, 6.93561014e-310
  in the other. Cause: `tvdadvection.F90` publishes `u/v/w/th_advection` arrays that are allocated and written in
  one column only and left uninitialised elsewhere, so they hold whatever was in memory. This is upstream MONC
  behaviour, not a difference between the trees; the snapshot of the same pair is identical. The GPU pair script
  skips these four variables by default. It is a known limit: the pair is not "all identical".
- **CASIM default differs from upstream**: `casim_fix_passive_levels` is on by default. Upstream MONC passes the
  passive profiles to CASIM one level low, which gives dz = 0 and Inf at the lowest CASIM level once rain reaches it.
  `casim_fix_passive_levels=.false.` restores upstream behaviour. All bitwise comparisons with upstream in 1a are
  without CASIM.
- **GPU twin with process substeps**: not at round-off by construction (3.3); not a gate.
- **Twin harness in mixed builds**: the GPU twin aborted in mixed-precision builds during development (an nvfortran
  intrinsic assignment of the model state left arrays of fields unallocated); a fix is recorded. No twin run in a
  mixed build of the final tree exists.
- **`GPU_FAULT_HALO_KIND`**: run and caught before curation (mixed build; 2 and 4 GPUs, 300 steps, snapshots; and 8 GPUs),
  under an earlier name of the switch; not rerun on the curated tree. The fault acts only in device code (host text of
  gpu_halo.o identical, device SASS differs). The same runs showed the kind-sized halo buffers bit-identical to the
  previous mixed build on 1, 2 and 4 GPUs (300 steps, all 6 snapshots) and on 8 GPUs.
- **Warm sedimentation off on the GPU CASIM path** (`l_psedl` or `l_psedr` `.false.`): recorded as aborting at
  set-up (column and point alike) through an allocation check in `casim.F90`; CPU-only runs are fine. Not used in any
  check here, and not rechecked on the final tree.
- **gfortran with tracers and trajectories**: not bitwise equal to upstream at -O3 (1a, run 6): `tracer` and
  `ztracer` differ by up to 1.2e-15. Cause confirmed at the level of the object (tracers.o rebuilt without vectorisation; the vectorised `cos`/`sin`
  calls are the direct inference): gfortran vectorises `cos`/`sin` in the new trajectory reset loop
  (glibc vector maths); with that one object built without vectorisation the run is bitwise equal to upstream.
- **Not run on a GPU for the final tree**: the trajectory reset loops; the result of `diag_async`'s 2-D copy of the
  tracer levels (no written diagnostic reads it); multi-rank GPU runs; the mixed-precision build; FMA builds (section 5).
