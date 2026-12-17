# DESIGN_L6: R4a, fuse K4a and K4b (team L, worker L, 12 Dec 2026)

Base: the committed L3 tree, b7ecb6f. L4 (R1) is not kept. L5 (R7, SP opt-in) is not in the base: its verdict is pending, and
the interaction is covered in s.7. Rank and first estimate: DESIGN_L1 s.4, rank 4 (2-9 ms/step at 500x500).
Code read for this note: `git show b7ecb6f:components/casim/casim_src/casim_warm_pt_step.inc` (K4a l.902-932, K4b l.934-985),
casim_warm_pt_rt.inc (pt_qtidy l.829-900, pt_query l.141-186, pt_sedskip l.50-66) and casim_warm_pt.F90 (workspaces l.85-92,
ws_alloc l.352-362).

## 1. What K4a and K4b do now (b7ecb6f)

- **K4a** runs only when `nsubsteps > 1 .or. sw_tidy2`, as one parallel loop over (c, k).
  - It reads `ws_q`, `ws_qm`, `ws_t` (36 doubles per point).
  - If `nsubsteps > 1`, it calls `pt_query` for cloud and rain (and ice, snow, graupel when NQ = 12). `pt_query` has `q`
    intent(inout), and its `dd` outputs are private and then discarded.
  - If `sw_tidy2`, it calls `pt_qtidy(stl, m_exner, q, qm, te)`. Here `qm` is intent(in); `q` and `te` are inout. The last
    operation on `te` is `te = te + tt`, then `pt_update_q(qm, q, te)`, which changes `q` only.
  - It writes `ws_q` and `ws_t` (24 doubles).
- **K4b** always runs, also over (c, k).
  - It reads `ws_qm`, `ws_t`, `q_in`, `dq` (48 doubles).
  - It computes `tend = (te + qm - q_in - dq*dt)/dt` and writes `tend` (12).
  - At k = 1 it scales and sums `ws_pc(c,:)` and writes `surf(c,:)`.
  - When `dg_on`, it does `pt_dg_cond` on `dg(k,c,4/7/8)`.
- **No neighbour reads in either kernel.** Everything is per point, except K4b's k = 1 branch, which uses only column c's own
  `ws_pc`. The last writes to `ws_pc` are in the sedimentation loop before K4a.
- **`ws_q` and `ws_t` are dead after K4b.**
  - The only other reader of `ws_q` is `pt_sedskip`, called in K3, which comes before K4.
  - The workspaces are module-private, and no module procedure reads them after the step.
  - The next call's K0 rewrites both.
- `qm` is not changed by K4a, so K4b's reload of `ws_qm` gets the same values.

## 2. Change

1. In the branch `if (nsubsteps > 1 .or. sw_tidy2)`, one fused kernel, "K4", per point:
   - Load q, qm, te, q_in(k,c,:) and dq(k,c,:).
   - Do K4a's body unchanged: the queries if nsubsteps > 1, then qtidy if sw_tidy2.
   - Then do K4b's body unchanged, using the `te` and `qm` already in registers.
   - Do not store `ws_q` or `ws_t`.
2. In the `else` branch: today's K4b, unchanged (the text is duplicated). This keeps the no-tidy2, single-substep path exactly as
   it is now.
3. Opt-out switch: `-DCASIM_GPU_NO_K4FUSE` restores the two kernels, for twins and the A-vs-B timing.
4. Nothing else changes: no new kernels, passes, syncs or workspaces. There is one launch less per chunk when the branch is taken.

**Bitwise argument.** Per point, the same operations run in the same order on the same values.
- `te` moves between the two bodies in registers instead of through a double store and load. That round trip is exact, so
  nothing changes.
- `qm` is the same value as before.

**FMA risk (casfast builds).** The compiler sees the two bodies together, so it could contract an operation across the old
kernel boundary.
- At the junction: the last operation on `te` in qtidy is an add (`te = te + tt`). K4b's first operation is `te + qm`.
  Neither is a multiply, so no contraction can join them.
- K4b's `dq*dt` lies within K4b, as now.
- So I expect identical output on FMA builds as well, but this is an expectation. The device pairs on the casfast builds decide.
- If a casfast pair differs, the first action is to compare the K4 SASS with the old K4a/K4b SASS for a changed FMA. Then report
  to the advisor before any fix.

## 3. Expected gain, from the MEASURED K4a and K4b (L4 lesson: no estimate from another kernel)

Measured in L5 stage 3, task 21_00825_0551: casfast-l5n6 DP, whose DP device path gives output identical to L3 (stage 2 S2b,
IDENTICAL). nsys median-based, 300x300 pc on one A100-SXM4-40GB, 90,000 columns x 98 levels = 8.82e6 points per step.

| kernel | ms/step (Ra, Rb) | doubles per point | GB/step | achieved |
|---|---|---|---|---|
| K4a | 4.404, 4.398 | 36 read + 24 write = 60 | 4.23 | 0.96 TB/s |
| K4b | 4.754, 4.803 | 48 read + 12 write = 60 | 4.23 | 0.89 TB/s |
| sum | 9.16-9.20 | 120 | 8.47 | |
| fused K4 | | 60 read + 12 write = 72 | 5.08 | |

- **Estimate:** the fused kernel at the measured 0.89-0.96 TB/s takes 5.3-5.7 ms, a saving of **3.5-3.9 ms/step**. That is
  4.2-4.6% of the CASIM kernel sum (83.9) and 2.7-3.0% of the whole step (127.8 ms, ktime).
- **Low end (not measured, stated as a risk):** registers. The fused kernel will need about max(K4a 152, K4b 117) plus the
  extra live values (q_in, dq). Occupancy is register-limited near K4a's, and K4a at 152 registers already reached 0.96 TB/s.
  If the fused kernel spills or loses occupancy, it could drop to ~0.6 TB/s: 8.5 ms, saving ~0.7. Range **0.7-3.9 ms/step**.
  The ptxinfo step checks this before any GPU time: 0 spills required, registers reported.
- **Launches:** 6 fewer per step (one per chunk), about 0.03 ms. Negligible, and not counted.
- **Not counted:** the `dg_on` steps (dg stores are the same in both).
- **At 500x500:** DESIGN_L1's 2-9 ms used a different basis. Scaling the measured saving by points (2.78x) gives about 2-11 ms
  per step, but only the 300x300 measurement will be claimed.

## 4. Gates (pre-stated)

**Host (cascpu, free).** Byte-identical, L3 (cascpu-l3) vs L6 (cascpu-l6), via `bcmp same` on dumps, snapshots and diag files
every step. Cases:
- pc32 100 steps; pcdt 300 steps (dt change); pcf (forced substeps, `max_step_length=0.3`, so nsubsteps > 1 and K4a's queries
  run); rce; bx (warm path, NQ = 6); p100 (chunk 3000).
- pc with `l_ptidy2=.false.`, and pcf with `l_ptidy2=.false.`. These cover the `else` path and queries without tidy.
- Path check: a twin build with `-DCASIM_GPU_NO_K4FUSE` must be identical too. A count of fused-kernel entries (CASIM_GPU_COUNT counter)
  must be > 0 on pc and pcf, and 0 on the tidy2-off, single-substep case.
- Sabotage control, which must DIFFER (exit 0 when caught): `-DCASIM_GPU_FAULT_K4` drops the qtidy result in the fused kernel
  (`te` reloaded from `ws_t`).
- Every guard compares numerically, fails on NaN, and fails if the code path did not run.

**ptxinfo (free).** casacc-l6 and casfast-l6. The fused kernel must have 0 spills. Report registers and stack next to K4a/K4b.

**Device, stage 2 (1 GPU).** Byte-identical pairs, L3 vs L6:
- casacc (nofma): pc, pcf, tidy2-off.
- casfast (FMA): pc, pcdt, pcf, rce, bx, pc chunk 300, tidy2-off.
- To save GPU time, the L3 A-sides are reused where the case and arguments are exactly those of L5 stage 2 (l5_s2a_pc_A,
  l5_s2a_pcdt_A, l5_s2b_{pc,pcdt,rce,bx,pcc300}_A: same builds casacc-l3 and casfast-l3). The job checks the arguments (case.mcf
  diff empty) before comparing. New L3 runs only for pcf and tidy2-off.
- A-vs-A control: casfast-l6 twice on pc.
- Every report-only line is dry-run on a real log first (L5 lesson). An expected-DIFFER line is written as expected-DIFFER.

**Device, stage 3 timing (1 GPU).** 300x300 pc, as L5 stage 3: casfast-l3 vs casfast-l6.
- ktime R, N, R, N; then nsys R, N, R, N; then kkern.
- **Keep rule:** whole-step ktime median of L6 below L3's in both pairs by at least 1.0 ms/step (ktime block spread ~0.2-0.4
  ms), AND the fused K4 below K4a+K4b in both nsys pairs.
- Otherwise: "correct, not kept", as L4.
- Report the per-kernel table: every kernel, not only K4, because L4's loss came from elsewhere in the step.

**Budget.** Stage 2: about 11 new runs at ~70 s, plus start-up, about 0.25 GPU-h. Stage 3: about 0.1 GPU-h. Total about
0.35-0.4 GPU-h on 1-GPU workers. Basis: L5 stage 2's measured 59-78 s per 300-step pc32 run; L5 stage 3 took 7 min.

## 5. Order

1. Worktree `monc/casim-s23-l6`, detached at b7ecb6f.
2. Patch script `l6_apply.py`: text-exact, refuses on mismatch, atomic rename.
3. Host builds: cascpu-l6, -l6nofuse, -l6cnt, -l6sab.
4. ptxinfo builds: casacc-l6, casfast-l6.
5. Host gate `l6_hostgate.sh`.
6. Freeze the diff (sha1).
7. Stage 2, then stage 3 jobs to main.
8. Verdict, then commit (no push).

## 6. Risks

- **Register growth.** This is the s.3 low end. The fallback is to leave `q` out of the fused kernel's live range by loading
  `q_in`/`dq` after qtidy (the loads are per point). It does not change values. It is tried only if ptxinfo shows spills, and it
  is reported.
- **FMA contraction** across the junction: see s.2. The device casfast pairs decide.
- **Diagnostic steps** (`dg_on`): K4b's dg code moves unchanged. pcf (diag every step) and pc's diag files cover it.

## 7. Interaction with L5 (SP opt-in)

- L6 is written on b7ecb6f.
- **If L5 commits first:** L6 is rebased, and the fused kernel then also builds under `-DS23_SP` (K4b's state is `sk`, and qm is
  `S23SK`). The host checks C1/C3 of L5 are repeated for the rebased L6, and stage 2 is rerun on the rebased code.
- **If L6 commits first:** L5's rebase picks up the fused kernel instead.
- No SP timing claim for L6 is made here: SP K4a is 2.44 ms and K4b 4.87 ms, with different bytes per point.

## 8. For the design review

1. The bitwise argument and the FMA risk (s.2).
2. Keeping a separate unfused K4b for the `else` branch, rather than one kernel with a uniform branch.
3. The gain basis (s.3) and the keep rule (s.4).
4. Reusing the L5 stage 2 L3 A-sides.
5. The sabotage control.

## 9. REVIEW_L6 edits M1-M6 and main's keep-rule decision (12 Dec 2026, before any code or timing run)

- **Keep rule (main, 12 Dec 2026).** A whole-step gain below 1.0 ms/step in EITHER timing pair is NOT kept. The fusion adds a
  code path and an off switch, so it is not a simplification. The other conditions also apply (M4):
  - The fused K4 must be below K4a+K4b in both nsys pairs.
  - No other kernel may be slower by more than 0.5 ms/step in both pairs; if one is, it goes to the advisor before "kept".
- **M1.** K4b's body is one text, `casim_warm_pt_k4b.inc`, included by both the fused kernel and the unfused K4b.
- **M2.** "pcf tidy2-off" cannot differ: with tidy2 off, the fused kernel changes only q, which is dead today. That case only shows
  the path runs. A second sabotage, `-DCASIM_GPU_FAULT_K4_QUERY` (queries skipped in the fused kernel), must DIFFER on pcf with tidy2 on. If it
  does not, the report says that the last-substep queries have no effect on output there, and does not call them verified.
- **M3.** The stage 2 job checks and prints, for the reused L3 A-sides:
  - the casacc-l3 / casfast-l3 executable sha1, unchanged since the A-sides were made;
  - an empty case.mcf diff, with the same chunk and device arguments;
  - one fresh casfast-l3 pc run, IDENTICAL to l5_s2b_pc_A.
- **M5.** Device path evidence:
  - ptxinfo and nsys kernel names;
  - kkern's L6 layout fails if it finds K4a in an L6 run, or no fused K4.
- **M6.** Only the 300x300 measurement is claimed, with the same non-sample timing blocks as L3 and L5.

## 10. Correction to s.3 (12 Dec 2026, before any L6 timing)

- **What was wrong.** In the kkern tables the FIRST number is the mean, and the second is median-based. s.3 used the means and
  called them median-based.
- **Median-based values (Ra / Rb):** K4a 4.805 / 4.800 ms, K4b 4.143 / 4.169 ms; sum 8.95-8.97 ms/step.
- **Effect on the estimate.** Achieved bandwidth is then K4a 0.88 TB/s and K4b 1.02 TB/s. The fused 5.08 GB at 0.88-1.02 TB/s
  takes 5.0-5.8 ms, so the saving is **3.2-4.0 ms/step**. The low end (~0.7) and the keep rule are unchanged.
- **Same mislabel in my L5 stage 3 report.** The median-based CASIM kernel sums are SP 55.34 / 55.29 vs DP 80.98 / 80.90
  ms/step, a ratio of 0.683 in both pairs. The means give 0.686 / 0.685. Both pass the 0.8 rule; the L5 report uses 0.683.
