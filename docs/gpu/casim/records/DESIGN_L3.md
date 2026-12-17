# DESIGN_L3: R2, CASIM process diagnostics only on diagnostic sample steps (point path)

Phase L3 of step 23 (rank 1 in DESIGN_L1 e766fcbf). Base: cd73736 (J1), worktree $SRC, branch
gpu-casim-s23, clean. Design only; no code until the advisor's design review is OK.

## 1. Change

In gpu_casim_timestep (casim.F90 l.799-893), point-path branch only (casim_pt):

    dgs = gl_dg .and. (current_state%diagnostic_sample_timestep .or. pt_dg_all)

- dgs replaces gl_dg as the dg_on actual of casim_point_chunk (l.821) and as the guard of casim_ice_dg_kernel (l.843).
- New run-time option casim_point_dg_all_steps (pt_dg_all, default .false.), read with the other casim_point_* options (l.760-767).
  It restores today's behaviour in the same build and is the A side of the in-build pairs.
- Not changed: the column path (casim_column_kernel, l.869-889), the CPU CASIM, gl_dg itself, the allocation checks (l.662-730),
  casim_dgck (debug only).

Expected gain (DESIGN_L1 s.3, rank 1): 11-20 ms/step at 500x500 on non-sample steps (the dg stores in K1-K4b, the unpack dg loop,
ice_dgl 7.3 ms).

## 2. Consumer audit (host reading of cd73736; REVIEW_L1 E7)

| item | finding |
|---|---|
| Where the flag is set | timestepper.F90 l.80: handle_sampling runs first in every timestep, before any group, so casim always sees this step's value. |
| Dependence | diagnostic_sample_timestep is .false. only if only_compute_on_sample_timestep=.true. (l.369-372). Otherwise every step is a sample step and R2 changes nothing. RCE295_pcool sets it (case.mcf l.370); the global default is .false. |
| time_basis | l.377-391: the flag is set at each sampling(i)%next_step. Several intervals: set if any interval fires (l.392-403). Either way dg is computed on every step the IO server samples. |
| Readers of casim_monc_dgs | Only two outside casim.F90's kernels (grep of all components and model_core): casim_profile_dgs (timestep_callback, l.140-299) and casim.F90 field_value_retrieval_callback (condensation_rate = pcond, l.1966-1970). No other component, no checkpointer, snapshot, twin.F90 or conditional diagnostics reads it. |
| casim_profile_dgs | In DEFAULT_SAMPLE_ONLY (gpudispatch.F90 l.37-39). timestep_dispatched (timestepper.F90 l.204-205) skips it on non-sample steps when only_compute_on_sample_timestep is set. It has no sample test of its own, but it does not run on those steps. The point path needs the ic preset, so every group is dispatched. diag_async does not take it: it is not in SUPPORTED and runs in place (l.207-209). Its totals are reset at first_timestep_column every step. |
| condensation_rate | Fetched by the IO server through field_value_retrieval on sample steps only. Unused by the RCE case's xml; covered by the poison gate anyway. |
| Same precedent | buoyancy, coriolis, damping, diffusion, flux_budget, forcing and the conditional diagnostics already compute their diagnostics only when diagnostic_sample_timestep. |
| Prognostics | REVIEW_L1 (advisor read the code): dgo/dg_on guards only dg loads, resets and stores. surf_* (surface_precip etc., used by MONC) is written outside dg_on. dg is reset in K1 of the same step. |
| First step, restart | casim returns at timestep < 2. handle_sampling runs every step, including the first after a restart, so a sample step right after a restart computes dg. Checked by the restart gate (G5). |
| Stale values | On a non-sample step dg keeps the last sample step's values. Nothing reads them (rows above). The poison gate (G3) proves it at run time. |

**Audit verdict: clean**, subject to G3 and G5 below. Not a default-behaviour change: the point path is opt-in, and with
only_compute_on_sample_timestep=.false. nothing changes (G4).

## 3. Gates (all fixed before any run)

Builds:
- new GPU FMA production build s23x-casfast-l3;
- GPU nofma build s23x-casnf-l3;
- host build s23x-cascpu-l3 (CPU point path, ic);
- debug build s23x-cascpu-l3p with -DCASIM_GPU_DGPOISON, host only.

Reference builds:
- GPU: cd73736's s23x-casfast-j1 and its nofma twin (existing builds; checked by name before use);
- host: s23x-cascpu-j1.

The gates:
- **G0. Objects.** With casim_point_dg_all_steps=.true., new vs cd73736: bitwise on everything (GPU nofma). This is the "default unchanged
  when off" half.
- **G1. Prognostics, in-build pair (GPU nofma, then FMA).** dg_all .true. vs .false. with only_compute_on_sample_timestep=.true.
  and a diagnostics sampling interval of 5 steps, 20 steps:
  - snapshots at every step bitwise (bcmp_same);
  - the diagnostic files written at sample steps bitwise (nc byte compare of the diagnostic variables);
  - the CASIMPT_ACT counts identical.

  A-vs-A control: dg_all .false. twice.

  Cases:
  - pc and pcdt with casim_gpu_chunk=3000 (several chunks, a short last one; REVIEW_L1 E4);
  - rce;
  - one warm case (bx).
- **G2. Against the reference (GPU nofma).** New (dg_all .false.) vs cd73736 on the standard gate set (pc, pcf, rce, rcef, sy3f, pcdt,
  bx, rn52, clc1) plus the chunk-3000 pc and pcdt pairs. Two kinds of runs:
  - with diagnostics every step: no change expected, bitwise everything;
  - with a sampling interval of 5: bitwise snapshots and diagnostic files.
- **G3. Poison (host, debug build).** Under -DCASIM_GPU_DGPOISON, on every non-sample step before casim, every allocated casim_monc_dgs array
  and pk_dg are set to NaN. The run must:
  - match the unpoisoned host build bitwise (snapshots and diagnostic files at sample steps);
  - have no NaN in any output.

  This proves at run time that no non-sample reader exists and that a sample step fully rewrites every dg element it outputs.
- **G4. Flag off (host and GPU nofma).** only_compute_on_sample_timestep=.false.: new vs cd73736 bitwise, including diagnostics.
- **G5. Restart (host).** A run that restarts from a checkpoint written on a non-sample step, with the first step after the restart a
  sample step. The diagnostics must match an unbroken run bitwise.
- **G6. Sabotage, expected DIFFER (host and GPU).** A build with -DCASIM_GPU_FAULT_DG_LEVEL forces dgs=.false. on sample steps too.
  - Gates G1 and G3 must FAIL on the diagnostic files (inverted verdict: exit 0 when caught).
  - A second sabotage passes dgs=.true. only on non-sample steps; it must be caught by G1's diagnostic-file compare.
- **Guards** (as in every phase):
  - point path ran (CASIMPT_NQ);
  - GPU on (gpu_dyn);
  - no NaN;
  - every log grep dry-run first on a real log of the same build;
  - each pair has an A-vs-A control.
- **G7. Timing (GPU, 300x300 1 GPU, interleaved).** new vs cd73736: 2 runs each, 100 steps, no sample step in the window. Pre-stated keep rule:
  - the median CASIM ms/step improves by >= 3% (bitwise gates passed);
  - otherwise report, and still keep it if the diagnostics-off path is simpler. It is not simpler here, so "not kept" if < 3%.

## 4. Budget

- Host:
  - builds;
  - G3, G5 and G6 on host, plus G1 and G4 on host first.
- GPU (1-GPU tasks, short queue): G0, G1, G2, G4, G6-GPU and G7. The gate set is ~11 nofma pairs at 100x100 and 20 steps (~1 min each)
  plus timing.
- Estimate 0.4-0.6 GPU-h, within 1.5.

## 5. What would stop L3

- Any reader found at run time (G3 fails): escalate to main; no commit.
- Diagnostic files differ at sample steps (G1 or G2): fix, or drop R2.
- Gain < 3% of CASIM: not kept (log, report).

## 6. Gate revisions after REVIEW_L3 (D1-D5 and notes; these override s.3 where they differ)

- **D1. condensation_rate and time_basis.** One host run with an IO server (poison build, sampling interval 5), with condensation_rate in
  the xml. Its diagnostic file must match the unpoisoned host build bitwise, with no NaN. Plus one host run with time_basis=.true.
  (poison build, same rule). If an IO-server host run cannot be set up within the phase, both are stated as "excluded by reading
  only" (s.2) in the report and the commit message, and are not claimed as run-time tested.
- **D2. Device-side poison (GPU, G1 variant).** Under -DCASIM_GPU_DGPOISON, a device kernel writes NaN into pk_dg and every allocated
  casim_monc_dgs array (their device copies) on each non-sample step, before casim's chunks. It is the same macro as the host
  poison, so the GPU nofma poison build is cheap. Rule: diagnostic files and DGCK lines at sample steps identical to the unpoisoned
  GPU build, and no NaN in any output (pc and pcdt, chunk 3000, interval 5).
- **D3. Bit hash.** G1 builds use -DCASIM_GPU_DGCK. The CASIMPT_DGCK lines at the sample steps must be identical between dg_all .true. and
  .false. (pc and pcdt, chunk 3000), with at least one non-zero field at every sample step. CASIMPT_DGCK covers the 23 ice level
  fields. The 12 warm fields (pcond, praut, ... dqr) are covered only through the casim_profile_dgs totals in the diagnostic file
  (horizontal sums); the report says so.
- **D4. Poison scope, listed before the run.** Elements that no kernel writes, which are zero today and NaN under poison:
  - levels outside kls..kle (k = 1 and the top level when casim_fix_levels);
  - fields whose casdiags%l_* flag is off but which are allocated.

  These may be NaN in memory but must not reach any output. The rule is "no NaN in any output", not "no NaN in dg". G3 and D2 must
  also have:
  - a non-zero dg output at every sample step;
  - at least two sample steps in the run;
  - a dt change (pcdt).
- **D5. Timing instrument and prediction (G7).**
  - Instrument: nsys median-based kernel sums (run_knsys.sh style), new and cd73736 interleaved in one 1-GPU task at 300x300, 100
    steps with no sample step. Beside them, the non-profiled whole-step block medians (k_sum.py) of an interleaved A/B/A/B pair.
  - Per-kernel prediction, written before the run: ice_dgl to 0 (not launched); K1, unpack, K3b, KI3 and K4b down; all other kernels
    within 5%.
  - The cost of a sample step is also reported: one run with sampling interval 10, the sample-step blocks against the non-sample
    ones.
- **Notes.**
  - G0 is renamed "G0 run comparison, dg_all on vs cd73736".
  - G0 and G2's every-step runs overlap, so both are kept only on pc.
  - G5 gets a second case: a restart onto a non-sample step, with a sample step 3 steps later.
