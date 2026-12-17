# DESIGN_L4: R1, sedimentation kernels K3a and K3b over compacted lists (point path)

Phase L4 of step 23 (rank 2 in DESIGN_L1 e766fcbf; REVIEW_L1 E1 and E6). Design only. Code follows only after the advisor's
design review.

Base and branch:
- Code goes in a new worktree casim-s23-l4 on branch gpu-casim-s23-l4. It starts from cd73736 plus L3's diff (l3_r2.diff), so
  L3's commit stays clean.
- When L3 is committed, L4 is rebased onto that commit. The reference for L4's gates is then L3's commit, plus one pair back to
  cd73736 (REVIEW_L1 E4).

## 1. What changes

Today (I1, DESIGN_D s.13):
- K3a and K3b run over all points (collapse(2), c x k).
- Each point first tests pt_sedskip and cycles if the point is an empty inactive point with no flux:
  - K3a (nsed > 1 only) tests pt_sedskip(k,c,k,k);
  - K3b tests k > 1 and pt_sedskip(k,c,k,k+1).
- That skip is already proven bitwise (DESIGN_D s.13, I1 gates). Skipped lanes still occupy their warps, and in this case and
  window 63.6% (K3a) and 62.8% (K3b) of points are skipped (host count, pc32).

R1 keeps the same predicate and the same kernel bodies, but launches the bodies only over a list of the points that are not
skipped:
- **SL (sed list build).** It uses the same deterministic scheme as the KI list (DESIGN_D s.11):
  - per-column count of the points that are not skipped (L1);
  - block scan (L2a), serial block-sum scan (L2b), block offsets (L2c);
  - entry write in ascending (c,k) order (L3).

  It has its own arrays ws_slist(nz*nc), ws_slcnt, ws_sloff, ws_slblk and ws_sltot, allocated for warm and ice alike. The KI list
  (ws_list) is not reused, so the KI list's invariants are untouched.
- **Predicates.**
  - K3a list: `.not. pt_sedskip(k,c,k,k)`.
  - K3b list: `k == 1 .or. .not. pt_sedskip(k,c,k,min(k+1,nz))`.

  These are exactly today's tests, taken from the kernels into the list build.
- **Kernels.** K3a and K3b run the unchanged body for list entries jl = 1..n at (k,c) = entry jl, as collapse(2) over blocks of
  128 entries, the same form as the KI kernels. The skip branch disappears from the bodies.
- **Opt-out macro.** -DS23_NO_SEDLIST restores today's all-point loops with the skip branch. The objects of a NO_SEDLIST build
  must equal L3's objects (object compare, gate O1).

## 2. Exactness: why each list is exactly today's set of points that run (REVIEW_L1 E6)

- **E6a: when each list is built.** Each list is built after the last writer of what its predicate reads, and immediately before
  its kernel. At nsubseds = 2 that means three builds per substep, none reused:
  - **K3a list at nsed = 2**, built after K3b of nsed = 1.
    - It reads ws_act (set by K1, unchanged since), own-point ws_q (last written by K3b of nsed 1) and own-point ws_fo(k) (last
      written by K2c at active points or K1 at inactive ones; K3b never writes ws_fo: the flags of pt_sedapply are intent(in),
      casim_warm_pt_rt.inc l.761).
    - K3a writes only its own point, so building the list before it is the same as evaluating the predicate inside it.
  - **K3b list at nsed = 1**, built after K2c.
    - It reads ws_fo(k) and ws_fo(k+1), set by K2c's fluxes (active points) or K1's zeroing (inactive points).
  - **K3b list at nsed = 2**, built after K3a of nsed = 2.
    - It reads ws_fo(k) and ws_fo(k+1) written by K3a, and own-point ws_q.
    - K3b writes only its own point's ws_q, ws_t and dg, plus ws_pw at k = 1 (only that point touches it). It never writes
      ws_fo, ws_f or another point's ws_q, so evaluating the predicate before the kernel gives the same answer as inside it.
- **E6b: each point appears at most once.** The list holds one entry per point that is not skipped, in ascending order (as the KI
  list, DESIGN_D s.11.3), and the bodies are unchanged. A skipped point did nothing before and has no entry now.
- **E6c: level 1 is always in the K3b list.** The `k == 1` term of the predicate guarantees it; that point carries the column
  precipitation (ws_pw, ws_pc).
- **Order of the bodies.** Within a kernel, bodies at different points do not interact (each point writes only its own point), so
  launch order and thread mapping do not affect the results.
- **n = 0.** When a list is empty, no kernel is launched. ws_pw and ws_pc at level 1 are still handled because level 1 is always
  in the K3b list, so a K3b list always has nc >= 1 entries.

## 3. Cost and length check

- **Host sync.** The KI kernels need the list length on the host for their loop bounds; they get it with `!$acc update host`,
  which is one sync per list. For the sed lists that would be 3 syncs per substep per chunk: 48 per step at 500x500 (16 chunks),
  about 0.5-1 ms/step.
  - Option A (default): the same as KI, sync and use the exact length. It is simple, the cost is counted in the gain range, and it
    gives a host length check against the count kernel's total (mphys_flag_error as for the KI list, error code 93).
  - Option B (only if A's syncs measure > 2 ms/step): launch a device-side upper bound and guard with `if (jl > ws_sltot) cycle`.
    Not proposed now.
- **Gain** (REVIEW_L1 E1): K3a 26.3 -> 9.6-16.8 and K3b 28.7 -> 10.7-18.7. The three builds cost about 6.6-10 ms, plus about
  1 ms of syncs. Net **about 10-28 ms/step** at 500x500, about 4-10 ms/step at 300x300 on 1 GPU, where G7 measures.
- **Per-kernel prediction for G7, stated before the run:**
  - K3a and K3b down by 35-65%;
  - five new SL kernels per build (L1, L2a, L2b, L2c, L3), 15 launches per substep per chunk;
  - every other kernel within 5% of L3.

## 4. Gates (fixed before any run)

These are the common gates from DESIGN_L1 s.3, with the REVIEW_L1 E4 and L3 additions.

Builds:
- s23x-cascpu-l4 (host);
- s23x-casacc-l4 (nofma);
- s23x-casfast-l4 (FMA);
- -l4cnt (+CASIM_GPU_COUNT);
- -l4dbg (+CASIM_GPU_DEBUG);
- -l4off (-DS23_NO_SEDLIST);
- -l4sab (sabotage, see G6).

References: the L3 builds (cascpu-l3, casacc-l3, casfast-l3), and cd73736's j1 builds for one pair each.

- **O1. Object compare.** -l4off objects equal L3's objects. This is a host build compare, as i2_objcmp.sh.
- **G1. Host, l4 vs l3 IDENTICAL** (bytes: dump, snapshots, diag files with sampling interval 1).
  - Cases: pcf, pcd, rcef (4 ranks), rce (4 ranks), bx, rn52, sy, pcdt (300 steps, the dt change), clc1, plus pc and pcdt with
    casim_gpu_chunk=300 (several chunks).
  - A-vs-A: l4 run twice on pcf and pcdt.
- **G2. List equals predicate** (host, -l4dbg, pcf, sy and pcdt). A host assert after each build checks that the list is strictly
  ascending, in range, every entry fails the skip predicate, and its length equals a serial recount of points that are not
  skipped. Any "CASIMPT_DBG slist" line fails the gate.
- **G3. Counters** (count builds, l4cnt vs l3's count build): CNT(52) and CNT(53) of L3 (skipped points) must equal
  sum(points) - sum(list lengths) of L4 at every step. Two new counters record the list lengths; CNT(52)/CNT(53) stay as computed
  from the predicate in the count kernel.
- **G4. Multicore** (s23x-mc-l4 vs cascpu-l4, pcf): identical. This is the race check: the new loops are threaded on the host.
- **G5. GPU nofma** (casacc-l4 vs casacc-l3).
  - Identical on pc, pcf, rce, rcef, sy3f, pcdt, bx, rn52 and clc1 (J1's gate set), plus pc and pcdt with chunk 300.
  - One pair against cd73736 (casacc-j1, pc).
  - A-vs-A on pc.
  - chk act and CASIMPT_NQ guards as in J1.
- **G6. Sabotage, expected DIFFER (exit 0 when caught).**
  - -DS23_SAB_SLIST drops the k+1 flux term from the K3b list predicate (the list analogue of CASIM_GPU_FAULT_SEDSKIP_FLUX). Its pair with l4 on
    pcf must DIFFER in the dump, on the host and on the GPU.
  - A second sabotage, -DS23_SAB_SLIST1, leaves level 1 out of the K3b list; it must DIFFER as well (surface precipitation).
- **G7. Timing** (same instrument as L3's D5).
  - nsys median kernel sums at 300x300 on 1 GPU, 30 steps, L3 and L4 interleaved R, N, R, N, plus ktime whole-step block medians
    R, N, R, N over 100 steps.
  - Keep rule: L4's median CASIM kernel sum <= 0.95 x L3's in both nsys pairs, and the whole-step medians not worse. Otherwise
    "not kept", with the result reported.
- **Guards** (every run): the point path ran, the GPU was on, no NaN; every log grep is dry-run on a real log of the same build
  first; every pair has an A-vs-A control.

## 5. Budget

- Host:
  - builds;
  - O1, G1-G4 and the host G6;
  - G2's debug runs at 32x32.
- GPU, 1-GPU short tasks: G5 (about 14 nofma pairs at 32x32), the GPU G6 and G7. Estimate 0.5-0.8 GPU-h, within 1.5.

## 6. What would stop L4

- **G2 or G3 fail** (the list is not the predicate set): fix it, or drop R1.
- **G1 or G5 fail with G2 passing:** a body depends on launch order. This would contradict s.2's own-point-writes argument, so it
  is escalated to the advisor before anything else.
- **G7 below its keep rule:** not kept. Option B (no host sync) is tried only if the syncs are shown to be the cost.

## 7. Revisions after REVIEW_L4 (F1-F6; these override s.1-s.5 where they differ)

- **Substeps.** With nsubsteps > 1, all three builds repeat after each substep's K1. ws_act is reset there, so no list survives a
  K1.
- **F1. The skip is opt-in at cd73736.** -DCASIM_GPU_SEDSKIP turns it on (step.inc l.765 and l.802, rt.inc l.48). The default build,
  and so L3's default objects, run every point without the skip. L4 therefore makes DESIGN_D s.13.3's skip predicate the default
  path, now realised as lists. G1 and G5 compare list bodies against every-point bodies, which is the stronger comparison.
  Macro table (enforced with #error in casim_warm_pt_rt.inc):

  | macros | path |
  |---|---|
  | (none) | L4 default: K3a and K3b over sed lists (predicate pt_sedskip) |
  | -DS23_NO_SEDLIST | L3's code: every point, no skip. O1 compares THIS build's objects with L3's default objects. |
  | -DS23_NO_SEDLIST -DCASIM_GPU_SEDSKIP | I1's in-kernel skip (as at cd73736 with -DCASIM_GPU_SEDSKIP) |
  | -DS23_NO_SEDLIST -DCASIM_GPU_SEDSKIP -DCASIM_GPU_FAULT_SEDSKIP_FLUX / _SED2 | I1's sabotages, unchanged |
  | -DS23_SAB_SLIST | lists on; the K3b predicate drops the k+1 flux term |
  | -DS23_SAB_SLIST1 | lists on; level 1 left out of the K3b list |
  | -DCASIM_GPU_SEDSKIP without -DS23_NO_SEDLIST | #error (no meaning with lists) |
  | SAB_SED or SED2 without (NO_SEDLIST and SEDSKIP) | #error (as today's rule plus NO_SEDLIST) |
  | SAB_SLIST or SLIST1 with NO_SEDLIST | #error |

  The G3 reference is L3's count build with -DCASIM_GPU_SEDSKIP (s23x-cascpu-l3skcnt, and its GPU twin s23x-casacc-l3skcnt): it is
  CNT(52)/CNT(53) of that build that must equal points minus list lengths.
- **F2. G2 on the device too.** After every list build in the CASIM_GPU_COUNT builds, one reduction kernel counts violating entries:
  - out of range;
  - not strictly ascending against the previous entry;
  - entry whose point the predicate would skip;
  - level-1 entry missing from a K3b list (a per-column check).

  A second reduction recounts the points that are not skipped, which must equal ws_sltot. Both go into new counters, CNT(63)
  (violations, must be 0) and CNT(64) (recount minus length, must be 0). Cases: pcf, and pcdt with chunk 300, on the host and on
  the GPU (casacc-l4cnt).
- **F3. The checks can fail.** The SAB_SLIST and SAB_SLIST1 builds also run with the count build's flags (-l4sabcnt, -l4sab1cnt).
  Pre-stated expectations:
  - SAB_SLIST drops the k+1 term, so its K3b list misses points the full predicate keeps. The recount with the full predicate
    then exceeds the list length: CNT(64) /= 0. CNT(63) may stay 0, because every entry it does hold is a kept point.
  - SAB_SLIST1 leaves level 1 out, so the level-1 check gives CNT(63) > 0 and CNT(64) /= 0.
  - the G3 identity is broken (expected DIFFER, reported).
  - Each sabotage reports its activity: the number of points where the dropped term decides (CNT(65), > 0), and non-zero surface
    precipitation for SLIST1 (diag surface_precip non-zero in the l4 run).
- **F4. Coverage.**
  - Grids: the G1/G5 cases on the 32x32 dumps (pc, pcf, pcd, pcdt, sy, clc1 as J1); rce and rcef on their own grid (sp_rce2);
    bx at 64x64; rn52 on its own grid.
  - Added: pc and pcdt at 100x100 (a 100x100 tile of K's tiled dump: 10000 columns, chunk 3000, giving 4 chunks with a short
    last one).
  - Added: one GPU nofma pair L4 vs L3 at 300x300 from K's pc300_1km dump, 15 steps, default chunk (6 chunks, short last chunk,
    lists up to 1.6M entries).
  - Empty lists met (n = 0 for a K3a list) are counted in CNT(66) and reported.
- **F5. G7 keep rule, extended.**
  - The kernel-sum rule as in s.4.
  - The non-profiled whole-step median must also fall by at least half of the kernel-sum saving, in both pairs. The difference
    between the two is reported as host cost (syncs, launches).
  - If that host cost is above 2 ms/step at 300x300, option B (no host sync) is built and timed before any "not kept".
  - The timing runs' end dumps L3 vs L4 are compared (FMA, report only).
  - The list fractions of the timing case are printed from one count run at 300x300. The 63.6% and 62.8% above are pc32 figures.
- **F6. Trees.**
  - Before any L4 gate, LOG records the sha1 of l3_r2.diff and the C23_INFO of the L3 reference builds.
  - After the rebase onto L3's commit:
    - O1 is repeated;
    - every earlier L4 gate is repeated, unless `git diff` between the pre-rebase L4 tree and the rebased tree is empty.
