# 5. The target test again, close to the target

## The experiment

In experiment 2 the test starts where the episode starts, and the hand is still far away. Maybe a policy looks at the target only when it is close. So we
repeat the test from later in the episode.

- We take the policy's own normal episodes from experiment 1 and repeat the recorded commands exactly, up to 32 steps before the last step without
  contact (LingBot-VA: the last start of a chunk that is at least 20 steps before it). LingBot-VA first lives through the episode, so that it has its real memory.
- From there, the same eight cells as in experiment 2: live view, target in the future, arm in the future.
- The arm in the video does what the policy really did next, or the same 3 cm to the side.
- We measure where the hand is sideways, one step before it first touched the target in the recorded episode, as a share of the shift shown.

Up to 104 starts per model, two action seeds. A start is left out before the model runs if the shown arm does not end 2.5 to 3.5 cm to the
side, or if the target is touched too early.

## Results

<!-- table: target -->
| Response, as a share of the shift shown | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| Target and arm both moved (main test) | 0.63 [0.54, 0.73] | 0.83 [0.75, 0.92] | 0.56 [0.50, 0.63] |
| **Only the target moved** | -0.07 [-0.11, -0.03] | -0.06 [-0.09, -0.03] | -0.12 [-0.19, -0.06] |
| **Only the arm moved** | 0.70 [0.59, 0.83] | 0.89 [0.80, 0.98] | 0.68 [0.59, 0.77] |
| Live view: target really moved | 0.20 [0.09, 0.28] | 0.06 [-0.04, 0.15] | 0.31 [0.22, 0.39] |
| Everything moved: live view, target, arm | 0.85 [0.80, 0.91] | 0.90 [0.83, 0.95] | 0.90 [0.85, 0.94] |
| Extra effect when target and arm agree | -0.01 [-0.04, 0.00] | 0.00 [-0.02, 0.01] | -0.01 [-0.02, 0.01] |
| Extra effect when live view and future agree | 0.01 [-0.01, 0.03] | 0.00 [-0.01, 0.01] | 0.00 [-0.01, 0.02] |
| The model's own future, target really moved | 0.70 [0.57, 0.84] | 0.54 [0.42, 0.65] | 0.78 [0.66, 0.89] |
<!-- end -->

Compared with experiment 2, on the same starts:

<!-- table: change -->
| Later start minus the start of the episode, same starts | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| Target and arm both moved | -0.09 [-0.19, 0.03] | 0.00 [-0.06, 0.08] | -0.10 [-0.21, 0.04] |
| Only the target moved | 0.00 [-0.03, 0.03] | 0.03 [-0.02, 0.07] | -0.01 [-0.08, 0.06] |
| The model's own future, target really moved | 0.15 [-0.01, 0.32] | 0.33 [0.19, 0.47] | 0.07 [-0.24, 0.32] |
<!-- end -->

<!-- table: verdicts -->
| Main test | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| Target and arm both moved | sensitive (p 0.0002) | sensitive (p 0.0002) | sensitive (p 0.0002) |
| Only the target moved | inconclusive (p 0.0002) | not sensitive (p 0.0002) | inconclusive (p 0.0002) |
<!-- end -->

<!-- table: starts -->
| Starts | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| Used | 90 | 92 | 94 |
| Left out | 14 | 12 | 10 |
<!-- end -->

## What this shows

- The picture stays the same close to the target. The hand follows the shown arm, not the shown target.
- The test could have found a response: from here all three policies follow a target that *really* moves by half or more, also LingBot-VA, which
  hardly did so from the start of the episode.
- For Fast-WAM and OpenWAM the interval of "only the target moved" goes a little below -0.10, so the fixed rule says "inconclusive" and not "not sensitive". There is no sign that
  the hand goes *towards* the shown target.

## Files

- `starts/<model>.json`: per start, `touch` (step at which the hand first touches the target), `start` (where the test begins), `steps` (how long it is), and why it
  was left out, if it was.
- `hand_paths/<model>.npz`: the hand in each cell, named as in experiment 2.
