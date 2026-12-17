# CASIM on GPUs: hand-over

Written by Claude (Anthropic) on 17 December 2026, for people and agents who pick up this code. It describes the
point-kernel version of CASIM on branch `gpu-casim-current`. Read it with:

- [DEAD_ENDS.md](DEAD_ENDS.md): what was tried and did not work, with numbers, and how to add to the list;
- [records/](records/): the working design notes, phase hand-overs and result reports, close to as they were written;
- [../GPU_PORT.md](../GPU_PORT.md), [../JASMIN.md](../JASMIN.md), [../VERIFICATION.md](../VERIFICATION.md): the MONC
  port as a whole, how to build and run it, and how it is checked.

The code was written by Claude agents, directed by a scientist who is not a GPU programmer. It has been tested heavily
but **it has not been reviewed line by line by a CASIM developer**. Treat it as a reference implementation.

## What it is

CASIM (MetOffice/casim at 09b2c15) processes one column at a time. The first GPU version kept that: one GPU thread per
column, about 245 ms per step for CASIM on a 100x100x99 ice case. The point kernels use one thread per grid point, in
a sequence of smaller kernels, and take about 10 ms on the same case.

- **Switch it on** with `casim_point_kernels=.true.` and `casim` in `gpu_components`. The default is the column version.
- **Supported:** `option=22000` (warm) and `22222` (ice), double-moment, with `aerosol_option=0` and `iopt_act=0`.
- **Not supported:** aerosol processing, activation, the diagnostic cloud fraction scheme, `l_harrington`,
  `l_gamma_online`, `l_kfsm`, `l_passive` and some others. Unsupported settings stop the run with an error.
- **The equations are meant to be unchanged.** The formulas were copied from the CASIM routines, in the same order.
- **The interface is host-neutral by design:** plain arrays in, tendencies and surface rates out, errors as flags. It
  has only been called from MONC. An LFRic or UM wrapper has not been tried, and would need a cloud-fraction argument.

## Where things are

All in `components/casim/casim_src/` unless stated. "warm" in the names is historical: the files cover ice too.

| File | Contents |
|---|---|
| `casim_warm_pt.F90` | module, set-up, workspace, ice process routines (`pt_i_*`) |
| `casim_warm_pt_step.inc` | the sequence of kernels for one CASIM step; compiled twice, for 6 (warm) and 12 (ice) fields |
| `casim_warm_pt_rt.inc` | routines shared by warm and ice: rain processes, sedimentation flux, limiters, tidying |
| `casim_warm_pt_k4b.inc` | the final-tendency code, shared by two kernels |
| `components/casim/src/casim.F90` | the MONC wrapper: packs fields into plain arrays, calls the step, unpacks |

### The kernels, in order (ice)

The labels appear in comments only. The profiler names kernels by routine and line number.

| Label | What it does |
|---|---|
| K0 | copies the state in, tidies small and negative values, first size-distribution parameters |
| K1 | finds the active points; resets per-substep diagnostics |
| L1-L3 | builds the list of active points |
| KI0 | clears the rates; warm-rain rates |
| KI1 (three kernels) | collection: ice and snow with cloud, snow with ice; rain with ice, snow with rain; graupel, aggregation, breakup |
| KI2 | wet growth, Hallett-Mossop, nucleation, autoconversion to snow, homogeneous freezing, deposition, melting |
| KI3 | limits rates so nothing goes negative, sums them, updates the fields |
| KIb | condensation and evaporation of cloud |
| KIc, K3a | size-distribution parameters and sedimentation fluxes |
| K3b | applies the fluxes |
| K4a, K4b | final tidying; final tendencies and surface rates (one fused kernel when sub-stepping or tidying is on) |

The warm configuration replaces the KI kernels with K2e (rain evaporation), K2a (other rates, limits, sums), K2b
(condensation) and K2c (sedimentation fluxes).

### Finding a CASIM process

| CASIM routine | Point version |
|---|---|
| `raut`, `racw`, `racr`, `revp`, `condevp` | `pt_raut`, `pt_racw`, `pt_racr`, `pt_revp`, `pt_condevp` |
| `iacc` (all collection pairs) | `pt_i_iacc` |
| `saut`, `ice_aggregation`, `ice_breakup` | `pt_i_saut`, `pt_i_sagg`, `pt_i_sbrk` |
| `inuc`, `idep`, `melting` | `pt_i_inuc`, `pt_i_idep`, `pt_i_melt` |
| `wetgrowth`, `hallet_mossop` | `pt_i_wetgrowth`, `pt_i_hm` |
| `ihom_rain`, `ihom_droplets` | `pt_i_homr`, `pt_i_homc` |
| `ensure_saturated`, `ensure_positive` | `pt_i_ensat`, `pt_i_enpos` (ice), `pt_ensure_positive` (warm) |
| `sedr` | `pt_sedflux`, `pt_sedapply`, `pt_i_sed1` |
| `qtidy`, `tidy_qin`, `sum_procs`, `update_q` | `pt_qtidy`/`pt_i_qtidy`, `pt_tidy_qin`/`pt_i_tidy_qin`, `pt_i_sum`, `pt_update_q`/`pt_i_update_q` |
| the `procs` array | numbered rate slots `ws_pr`, with a bit mask `ws_pm` of which were written |

## Performance (one A100-40GB; production flags, with FMA)

Whole MONC step, RCE case, 99 levels, before the last two commits:

| Case | 1 A100 | 96 CPU cores (half of a shared EPYC 9654 node) | Ratio |
|---|---|---|---|
| 500x500, 1 km | 363 ms | 857-867 ms | about 2.4 |
| 300x300, 1 km | 136 ms | 320 ms | about 2.3 |

- **CASIM alone** is only about 1.3-1.4 times faster than those 96 cores (indicative), and takes about 62% of the GPU step.
- The last two commits bring 300x300 to about 127 ms. Most of that needs `only_compute_on_sample_timestep=.true.`,
  which is not the default.
- Two GPUs on 300x300 ran 1.72 times faster than one. Nothing larger has been run with CASIM.

## What has been checked

- **Point against column version, on the GPU:** byte-identical in builds without FMA. With FMA they differ at
  round-off from the first step.
- **GPU against CPU:** round-off at most points. When sub-steps are forced, a few points differ by a few percent or
  more. A last-bit change of the saturation functions on the CPU gives differences of the same kind and size.
- **Restarts** are exact, and deliberate faults are caught, apart from the exceptions listed in the records.
- **This branch:** the last five commits were tested in the development repository under other switch names. They were
  carried over here by renaming switches and rewording comments. The result was
  built with nvfortran 25.7 (GPU, FMA) next to the original: the GPU machine code is identical in all 157 object files
  that have any, and the CPU code differs only in the lengths of renamed messages. This branch itself has not been run.
- `VERIFICATION.md` describes the branch as it was before those five commits.

## Open issues

1. **Upper-level temperature.** GPU runs are about 0.013 K warmer than CPU runs at 8-12.5 km. This comes from one
   six-member ensemble of each, with different seeds, and the GPU members used the column version. It may be chance. A paired-seed ensemble would test it.
2. **Cost of diagnostics.** One diagnostic sample step takes about 6 s at 300x300, so frequent sampling is expensive.
3. **Two copies of the physics.** Every change to CASIM's science has to be made in the column code and in the point
   code. Sharing one routine per process, called from both loops, would fix that. It has not been tried.
4. **Untested or barely tested:** some rare ice processes, more than two GPUs, and warm sedimentation switched off
   (which stops with an error on the GPU path).
5. **Readability.** Kernel names are opaque, and many `CASIM_GPU_*` switches keep rejected variants and fault tests.
   One subroutine per kernel with a descriptive name would also make profiles readable.
6. **nvfortran 25.7 defects.** Some arguments arrive wrong inside kernels. The odd-looking loop-private copies
   (`stl`, `sdl`, `keep1`, `dgl`, `nzl`, `dgo`, `mml`) are workarounds. Do not tidy them away without testing.

## If you change the code

- **Compare bit for bit** against the version before, in a build without FMA, on cases that reach the code you changed.
- **Check that the test can fail:** build with a deliberate fault (`-DCASIM_GPU_FAULT_*`) and see it caught.
- **Check the compiler's loop schedule** (`-Minfo=accel`). Every point loop must be `gang, vector(128) collapse(2)`.
  Losing that once made every kernel 10-25 times slower with no warning.
- **Time old and new in the same job**, alternating, and compare medians. First calls distort means.
- **Write down the expected gain first**, and drop the change if it does not deliver. See DEAD_ENDS.md.

## About the records

The records were written for the agents doing the work, so they are dense. Machine paths and names have been replaced,
and switch names changed to those in this branch. Commit hashes in them refer to the development repository, which is
private. The last five commits here correspond to `a82aedf`, `b7a9dd3`, `cd73736`, `b7ecb6f` and `10c22d9`. Files they cite
that are not here (logs, reviews, test scripts) are not published. The records describe what was known at the time:
where they disagree with this page, use this page.
