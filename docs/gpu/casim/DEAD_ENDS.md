# CASIM on GPUs: dead ends

What was tried and dropped, or never proven, so that nobody repeats it without a reason to expect a different result.
Times are CASIM milliseconds per step on one A100-40GB with nvfortran 25.7 and production flags, unless stated. "Small
case" is 100x100x99 ice, about a third of points active. Details are in [records/](records/), at the section given.

**Read "why" with care.** Most causes are hypotheses, because nobody tested them. Each entry says which.

## Summary

| # | Idea | Expected | Measured | Status |
|---|---|---|---|---|
| 1 | One GPU thread per column | a useful speed-up | about 245 ms; slower than 96 CPU cores | replaced by point kernels; still the default path |
| 2 | Run-time loop bound for the number of fields | no cost | every kernel 10-25x slower | fixed |
| 3 | Skip sedimentation at empty points | 2.2 to 1.6 ms | 0.01 ms saved | off; `-DCASIM_GPU_SEDSKIP` |
| 4 | Compacted lists for sedimentation | 10-28 ms saved (500x500) | whole step 18.5% slower (300x300) | dropped, code not here |
| 5 | Run-time bound in KI3 once points are compacted | keep its 19% gain | 28% slower | off; `-DCASIM_GPU_KI3RT` |
| 6 | Fast-maths flags | some speed-up | nothing, or 3% with the dynamics changed too | not used |
| 7 | Single-precision CASIM | 13-50% less CASIM time | 32% less, but not verified | parked, code not here |
| 8 | Fusing the last two kernels | 3.2-4.0 ms (300x300) | 1.9 ms | **kept**; prediction wrong |

## 1. One GPU thread per column

- **Tried:** CASIM's own structure, with each column given to one GPU thread.
- **Result:** correct, but about 245 ms. One CASIM step on 96 CPU cores takes about 17 ms.
- **Why:** only as many threads as columns, each carrying the whole scheme and large per-column arrays. Not separated
  by experiment, but the point kernels changed exactly this and take about 10 ms.
- **Try again if:** never for speed. It is useful as a reference for checking the point kernels.
- **Records:** REPORT_D s.2, s.7.3 and s.9.2.

## 2. Run-time loop bound for the number of fields

- **Tried:** one copy of the code for warm (6 fields) and ice (12), with the count as a variable.
- **Result:** every point kernel became 10-25x slower. Answers stayed correct, so only timing showed it.
- **Why (shown by the compiler output):** nvfortran moved the parallelism from the grid points to the short loops over
  fields, so each block of 128 threads worked on one point.
- **Fix:** an explicit `gang vector collapse(2)` on every point loop, then compile-time counts, with the source
  compiled twice. Compile-time counts gave another 5.5%.
- **Lesson:** check the loop schedule in every build.
- **Records:** REPORT_D s.3, s.6 and s.7.

## 3. Skip sedimentation at empty points

- **Tried:** leave the sedimentation kernels early at points with nothing falling through them.
- **Result:** 63% of points were skipped and the answers were identical, but the saving was 0.01 ms. The warm case
  gained 30% in one small kernel (0.02 ms).
- **Why (hypothesis):** GPU threads run in groups of 32, here 32 levels of one column. Most groups contain at least one
  busy point, so the whole group still does the work.
- **Lesson:** skipping work per point saves little. Work has to disappear for whole groups of 32.
- **Try again if:** most columns are entirely clear.
- **Records:** REPORT_D s.10, DESIGN_D s.13.

## 4. Compacted lists for sedimentation

- **Tried:** the answer to entry 3. Build a list of the points that matter, then run sedimentation only on those. This
  had worked well for the ice processes (17.2 to 14.4 ms).
- **Result (300x300):** sedimentation got 9.1 ms faster, as predicted, but building the lists cost 33.8 ms. The whole
  step went from 129 to 153 ms.
- **Why:** the cost was estimated from the ice list, which tests one flag per point. The sedimentation list has to read
  ten fields at two levels, twice per build. That the memory access pattern made it worse is a hypothesis.
- **Lesson:** cost the list as carefully as the work it saves. A five-minute timing test would have caught this before
  the correctness tests were run.
- **Try again if:** the flags are produced by kernels that already hold the data. Estimated net gain 0-6 ms of about
  80. Designed as "R1b", not started.
- **Records:** DESIGN_L4, DESIGN_L1 (rank 4b), REPORT_D s.13.3.

## 5. Run-time bound in KI3

- **Tried:** KI3 got 24% slower with compile-time counts (entry 2), so it was given its run-time bound back.
- **Result:** that worked, until the ice kernels were moved to the list of active points. Then the run-time version was
  28% slower than the compile-time one. The compile-time version is the default again.
- **Why:** not known. The first explanation, too many registers, was ruled out by this result.
- **Lesson:** a tuning result holds only for the code around it. Re-test earlier choices after a structural change.
- **Records:** REPORT_D s.7.3, s.8.2 and s.9.2.

## 6. Fast-maths flags

- **Tried:** `-gpu=fastmath`, then adding `-Mfprelaxed`.
- **Result:** the first left the point kernels' machine code byte-identical, so it tested nothing. The second cut CASIM
  time by 3.2-3.4%, but also changed the dynamics and some CPU code. No whole-model gain was measured.
- **Lesson:** check that a flag changes the compiled code before timing it.
- **Try again if:** someone builds only the CASIM files with the flag. Not done.
- **Records:** REPORT_D s.8.3 and s.9.3.

## 7. Single-precision CASIM

- **Tried:** CASIM's rates in single precision, with the model state and some sums kept in double.
- **Result (300x300):** CASIM 81 to 55 ms, whole step 128 to 104 ms. Seven scalar statistics agreed with the CPU ensemble,
  but the wind profiles differed at more levels than the limit set beforehand, so it **failed its gate**.
- **Why it is unresolved:** the limit was never calibrated, so this is neither an error found nor a pass. The runs were
  also slightly warmer at 8-12.5 km, and five members are too few to settle it.
- **Found on the way:** two process rates were wrong by orders of magnitude from single-precision range errors, and the
  broader CPU tests had passed anyway. Only comparing process rates one by one showed them.
- **Try again if:** you can afford at least six members each of single and double with the same seeds, and a test whose
  false-alarm rate is worked out first. Also keep pressure and Exner in double in `condevp`.
- **Records:** DESIGN_L5, REPORT_D s.13.4.

## 8. Fusing the last two kernels (kept)

- **Tried:** merge the final tidy-up and final tendency, which read the same data.
- **Result:** kept, but it saved about half of what was predicted.
- **Why (hypothesis):** the estimate assumed both kernels were limited by memory traffic. The fused one seems not to be.
- **Lesson:** do not assume that merging more kernels will pay off in proportion.
- **Records:** DESIGN_L6, REPORT_D s.13.5.

## Considered, not tried

DESIGN_L1 ranks these with estimates: unpacking by point instead of by column; folding the first active-point search
into the first kernel; larger chunks of columns (one test gave 4% for 2.7 times the memory); dropping the copy in and out.

---

## How to record a dead end

Add an entry when an idea is dropped, misses its prediction, or cannot be proven. Do it the same day, while the numbers are
to hand. Add a row to the summary table as well.

```
## N. Short name of the idea

- **Tried:** what was changed, in a sentence or two.
- **Expected:** the gain predicted, written down before the test.
- **Result:** what was measured, on which case, machine, compiler and flags. Were the answers still correct?
- **Why:** the cause. Say "shown by ..." or "hypothesis".
- **Lesson:** what to do differently, if it applies beyond this case.
- **Try again if:** what would have to change for it to be worth another go.
- **Code:** the commit, branch or patch, or "not kept".
- **Records:** where the details are.
```

Rules that make the list useful:

1. **Separate "does not work" from "not proven".** They call for different next steps.
2. **Never state a guess as a cause.** A wrong reason stops people trying things that would work.
3. **Always fill in "try again if".** A new GPU, compiler or grid size can turn a dead end into a good idea.
4. **Keep the code**, as a switch that is off by default if it is small, or as a branch or patch if it is large. Too many
   switches make the code hard to read, so move old ones out when they stop being useful.
5. **Keep wrong predictions too**, even for changes that were kept. They show where the reasoning is weak.
6. **Tell agents to read the list before proposing work**, for example from `CLAUDE.md` or `AGENTS.md`.
