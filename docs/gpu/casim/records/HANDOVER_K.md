# HANDOVER_K: whole-model GPU vs CPU timing at 500x500x99 (1 km, relabelled 500 m) and 300x300x99

Written 11 Dec 2026 by team K (worker K). Phase K is complete. Nothing is queued or running.
Results are in REPORT_D.md section 12. Advisor reviews: REVIEW_K1-K3 (design) and REVIEW_K4 (verdict). LOG.md lines are marked
"[worker K]".

## State
- Branch gpu-casim-s23 @ cd73736 (J1). Unchanged in this phase: no code changes, no commits, no pushes.
- New CPU build: s23x-cpufma-k = cd73736 with cperf-cpufma's make args (NVOPT="-O2 -g", FMA, original CPU CASIM), built by
  k_build_cpufma.sh.
- Tiled dumps are in $SCRATCH/monc/runs/casim23/k/tiled:
  - pc500_1km (sha1 e90280e2), pc500_500m (relabelled; 5b551ad4), pc300_1km (796358d8), pc200_1km (481fe339);
  - each with a k_tilecheck3_*.log, all PASS.
- Runs:
  - GPU: runs/casim23/gpu/k5k_*, k5h_*, k3k_*, k2k_*, with per-run *.gpumem files.
  - CPU: runs/casim23/gpu/kc_* (18 dirs, each holding a start.nc copy, about 75 GB in total).
  - Host checks: k_mem_*, k_hpre_*, k_hcfl_*.
  - Never delete these; the start.nc copies may be removed only by the user.

## Headline (REPORT_D s.12, block medians over steps 280811-280900)
**Whole step, GPU vs CPU**

| case | 1 A100 (ms/step) | 96 CPU ranks, half of a shared EPYC 9654 node (ms/step) | GPU faster by |
|---|---|---|---|
| 500x500x99, 1 km | 362.7-363.1 | 857.1-867.1 | 2.36-2.39x |
| 500x500x99, 500 m | 364.2-364.5 | 858.3-871.0 | 2.35-2.39x |
| 300x300x99, 1 km | 136.4 | 319.5 | 2.34x |

- 32 CPU ranks at 500x500, 1 km: 2323 ms/step, 6.4x slower than the GPU.

**CASIM share of the step**
- GPU, from the nsys runs: 61-64%, 228-240 ms/step, 9.3-9.8 ns per point. That is the same per-point cost as at 100x100.
- CPU: about 36% (314 ms/step).
- So CASIM is the GPU's bottleneck at this size. Indicative only: GPU CASIM is about 1.3-1.4x faster than half a node, and the rest
  of the model about 3.7-4x faster.

**Wall time per simulated day (extrapolations)**
- 1 A100, 1 km: 5.5 h.
- 1 A100, 500 m: 4.8-12.9 h, for an assumed dt of 0.68-1.83 s (an assumption, not a bound). At the relabelled state's dt it is
  4.5 h, which is optimistic.
- 8 GPUs, 500 m: 0.8-3.4 h. This assumes per-GPU compute of 52.6-65.0 ms/step (from the fit, which is below its range, up to the
  measured 200x200 value) plus 10-30 ms/step of communication taken from the BOMEX hero 4-GPU runs. No multi-GPU CASIM run exists.

**Correctness and comparability**
- A-vs-A end dumps are byte-identical at all four sizes.
- GPU memory peaked at 18.5 of 40 GB. There is no sign of paging: memory is not oversubscribed, the blocks are flat, and the
  device-to-host volume equals the end dump. The timing of the unified-memory traffic was not read.
- The 96-rank CPU transport is fixed: submit with --propagate=NONE and no UCX_TLS. The anchors pass at the start and end of the job
  (46.3-47.4 against 45.7 ms/step at 100x100), and the mean_profiles and fftsolver shares are back to about 5% and 4%.
- GPU use: 0.58 GPU-h of runs, about 0.9 GPU-h including idle (budget 2).

## Open points and flags
- **No full-node CPU figure** exists (QOS high allows at most 96 CPUs), so there is no per-node ratio by halving. s.7.4's 100x100
  ratio was against the CPU's slower ref layout (REVIEW_K4 E3).
- **Group-layout flag closed (REVIEW_K2 F4; REPORT_D s.12.8).** On the CPU, ic is faster than ref at 100x100 (11%) and at 500x500
  (8-9%: CPU job 15012930, interleaved same-node pairs, ref/ic 1.093 and 1.079). The rule keeps the s.12 ic figures, so the GPU/CPU
  ratios are against the CPU's faster layout. Job 15012930's anchor failed (57.75 ms/step on a busy node), so only its ratio is used.
- **500 m is a relabelled 1 km state, for timing only.**
  - Its dt sits at the 2.0 s cap because its viscous number is about half of 1 km's.
  - The step-6 Courant ratios (1.75 / 1.99 / 1.11) are a start-up shock. The likely cause, not shown, is that the relabelled field
    is no longer non-divergent.
  - The per-day figure needs a real 500 m dt: a short spin-up at 500 m, or a 500 m run, would give it.
- **The CASIM point kernels do not get cheaper per point at scale** (9.3-9.8 ns per point at 500^2 against 10 at 100^2), and CASIM
  is about 62% of the GPU step. The step-23 cost items are therefore the main lever for the GPU's lead. Candidates are in
  HANDOVER_J's next steps: the unpack split, and profiling KI3.
- **The 8-GPU figure** is unmeasured.
  - A 2- or 4-GPU run of the point path is the first multi-GPU CASIM evidence still missing. It needs g2/g4 tasks and a pairs check,
    because no multi-rank GPU point-path run has been made.
  - The devbuf code (3ced645) is in gpu-casim-s23.
- **Tool quirks:**
  - k_optdiff.py's allowed list lacks checkpoint_internal_write, so its FAIL lines are explained in s.12.1.
  - k_sum.py's CTIME caveat text ("every step from the start") is wrong for cperf-cpufma runs, whose window is 280811-280900.
  - The first 500x500 run's wall time (837 s) is a cold read of the 6.1 GB dump.
- The unpack split (the previous next step) was waiting for this result and can go ahead. It is the user's call, via the lead.

## Tools added by team K (models/monc_casim23)
- **Tiling:**
  - k_tile_dump.py (tiles a dump; --dx relabels the grid spacing);
  - k_tilecheck.py (per-tile byte check, explicit variable list, grid scalars, options diff, NaN check).
- **GPU sub-tasks (run_par job lines):**
  - run_ktime.sh (run_tcase plus nvidia-smi memory gate, STOP file, and k_sum);
  - run_knsys.sh (run_nsys behind the STOP check, 20 min limit);
  - run_kkern.sh (j1_kern plus K_SHARE with the chunk range);
  - run_kact.sh (CASIMPT_ACT: active fraction and substeps).
- **Host checks:**
  - run_kratio.sh (first-CFLMON Courant ratio);
  - k_optdiff.py (GPU vs CPU effective options);
  - k_sum.py (numeric guard and timing window, GPU and CPU).
- **Build:** k_build_cpufma.sh.
- **Job files:** jobs/k_gpu_{500_1km,500_500m,300_200}.job; jobs/k_cputime.sbatch plus k_cputime_set.txt, with output
  k_cputime_14995530.{out,set,tsv}.
