# HANDOVER_J: sedimentation skip made opt-in; J1 (written mask of the ice rate slots) committed, gated and kept

Written 11 Dec 2026 by team I2 (worker I2). Phase I closed and phase J's first change (J1) is done: GPU exact, -0.53 to -0.57
ms/step on pc. Nothing is queued or running.
Next team: read this, then PLAN.md, DESIGN_D.md s.14, REPORT_D.md s.10-11, REVIEW_I7-I13.md, and LOG.md from "[worker I2]" on.

## State
- Branch gpu-casim-s23 @ **cd73736** (worktree $SRC, clean). Not pushed.
- Commits of this team:
  - a82aedf: i1, the sedimentation skip (DESIGN_D s.13).
  - b7a9dd3: i1 made opt-in with -DCASIM_GPU_SEDSKIP. i2_tim showed no CASIM gain on pc (REPORT_D s.10), so the default is the h3
    kernels. -DCASIM_GPU_NO_SEDSKIP is still accepted. The sabotages CASIM_GPU_FAULT_SEDSKIP_FLUX / SED2 #error without -DCASIM_GPU_SEDSKIP.
  - cd73736: J1 (DESIGN_D s.14.3).
    - KI0 clears ws_pm(nz,nc,2) (one bit per rate slot) instead of storing +0 in the 112 slots of ws_pr.
    - Writes: PRWS(iq, id, x) calls pt_prw, which stores the value and sets the bit.
    - Reads: pt_prr calls pt_prv, which returns ws_pr if the bit is set, else +0.0_wp. The 3 ensure rescale loops go through
      pt_prv/pt_prw. The NaN poison sets all bits.
    - -DCASIM_GPU_NO_PRMASK gives b7a9dd3's code (objects equal: 0/115 GPU kernels and functions, 0/245 host objects).
    - CASIM_GPU_COUNT (CASIM_PT_NCNT 62 with the mask, 56 without): 57-60 are mask activity at KI3 entry (set bits, points, warp-union bits,
      groups), counted by a count-only list kernel before KI3; 61 = SAB_PRM_SET fired, 62 = SAB_PRM_CLR stale points. The
      CASIMPT_CNT print format in casim.F90 is now '*(1X,I0)'.
    - Sabotages -DCASIM_GPU_FAULT_PRM_CLR / -DCASIM_GPU_FAULT_PRM_SET #error with -DCASIM_GPU_NO_PRMASK.
- Builds (monc/build, all rc=0; GPU builds SCHEDCHECK OK):
  - References at b7a9dd3 (clean checkout): s23x-casacc-j0ref, s23x-casfast-j0ref.
  - At cd73736:
    - GPU: s23x-casacc-j1, -casfast-j1, -casacc-j1cnt, -casacc-j1sabset
    - host: s23x-cascpu-j1, -j1cnt, -j1off, -j1nc, -j1dbg, -j1offdbg, s23x-mc-j1
  - These equal the dev builds (*-j1d*) per object (d0logs/j1_postcommit_objcmp.sum).
  - The timing-only builds s23x-casfast-tprobe-z2/-zk (b7a9dd3 + i2_tprobe.diff, reverted) must NEVER be used for correctness.

## Results (REPORT_D s.10-11)
- i1 (sedimentation skip): exact on the GPU, but the CASIM total was not below h3 on pc, so it is opt-in (s.10).
- Zeroing-cost probe (task 20_00802_4043, DESIGN_D s.14.4b): a second zeroing pass in KI0 costs 0.45 ms/step, so GO for J1.
- J1 host gate: d0logs/j1h2_hostgate.sum, J1_HOSTGATE PASS (REVIEW_I11). The first attempt, prefix j1h, crashed on the CASIMPT_CNT format
  and is void; its run dirs are kept.
- J1 GPU (tasks 20_00808 tim, 21_00809 pairs, 21_00810 twin, 22_00811 fma):
  - All pairs are byte-identical; the twin is exact; SAB_PRM_SET is CAUGHT; the restart is BITWISE_EQUAL; the FMA pair is IDENTICAL.
  - Timing (pc m0, FMA, median-based): CASIM total 10.304 -> 9.774 / 10.336 -> 9.766 ms/step (-5.1% / -5.5%). KI0 -0.59,
    KI3 -0.08, KI1a-c +0.045, KI2 +0.037.
  - Verdict: J1 is the default. Claim (REVIEW_I13): summed CASIM kernel time on pc m0 is down 5.1-5.5% (median-based, two
    interleaved pairs, one task, FMA), with bitwise-identical output on the nine cases. There is no wall, model-level, warm-case,
    multi-rank or cross-task claim.
- Activity: the mean set bits at KI3 entry are 20-32 of 112. The warp-union fraction f is 0.34-0.44 (pc-like) and 0.58 (sy).
- The advisor's review of the J1 GPU results is REVIEW_I13.md: OK, J1 kept.

## Tools added by team I2 (all in models/monc_casim23)
- Host gates:
  - i2_hostgate.sh (with the i2_post2.sh fixes)
  - j1_hostgate.sh: new-rule EXPECT_DIFFER ... CAUGHT; P= prefix; do NOT source env.sh in a gate script, because its CS variable
    clobbers an associative case table.
- Comparison:
  - bcmp.py and run_bcmp.sh (byte comparison)
  - i2_objcmp.sh (per-object stripped SASS plus host disassembly)
  - i1_offcmp.py (line-shift tolerant, per kernel)
- Counters: run_jcnt.sh (jcnt act|sab for the J1 counters).
- Job generators: i2_mkjob.py, j1_mkjob.py.
- Kern tables: i3_kern.py (probe layout tp) and j1_kern.py (layout j1). Use j1_kern.py for any build at cd73736.
- Probe: i2_tprobe_apply.py and i2_tprobe.diff, to apply, build and revert; never commit.
- e1_schedcheck.sh: +1 list loop for -DS23_TPROBE_ZK, and for -DCASIM_GPU_COUNT without NO_PRMASK/NO_COMPACT (J1 count builds).
  Rebuilding an OLD pre-J1 count build with this script would now expect 9 list loops: use the backup .bak_wI2 for that.

## Open points and risks
- KI0 saved 0.59 ms, more than the probe's 0.45. Hypothesis, untested: the first zeroing pass costs more than a repeat over lines
  just written. The zk probe does not support it directly.
- KI3 saved only 0.08 although the slot loads are conditional and f is about 0.4. This is the same lesson as i1: work removed per
  lane inside a warp saves little. Profile KI3 before changing it.
- KI1a-c and KI2 rose 3-7% from the mask read-modify-writes. A register-held mask per kernel would need its own review
  (DESIGN_D s.14.3, "where the mask lives").
- pack in pair a was +7.8%: the code is unchanged and the ref run was low; reported as noise.
- Untested so far:
  - No multi-rank GPU run of the point path has been made yet.
  - There is no long-run wall comparison, so no model-level speed-up may be quoted.
  - SAB_PRM_CLR was run on the host only.
  - Each pair writes one snapshot although three steps are listed.
- Commits a82aedf, b7a9dd3 and cd73736.
- First-call cost: the share of mean minus median moves to whichever kernel first touches ws_pr. Mean times are not the measure.

## Next steps (from DESIGN_D s.14.1 re-ranking; decide with the advisor)
1. The unpack split (DESIGN_D s.10 step, ~0.3-0.4 ms bound, uncoalesced hypothesis), now the next-largest bounded item. It is
   doc-first, and it needs the bitwise argument for the kls-1 source term first (HANDOVER_H).
2. Profile KI3 (where its 0.94 ms goes) before any KI3 change.
3. Optionally, skipping +0 stores (DESIGN_D s.14.7) needs a sign-of-zero argument per reader. Not started.
