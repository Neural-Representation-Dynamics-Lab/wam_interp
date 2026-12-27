# 2. One-chunk tests: what in the future moves the hand?

## The experiment

The policy sees the start of an episode, but its imagined video is replaced by one we drew. The simulator draws a scripted reach to the target,
the model's own video encoder turns it into latents, and these take the place of what the model imagined. Then the policy acts for one chunk of
32 steps (LingBot-VA: two chunks, 28 steps), and we record where the hand goes.

**The target (E1).** Three things are switched independently, which gives eight cells per start:

| Letter | 0 | 1 |
|---|---|---|
| `L`, live view | target at its place | target really moved 3 cm sideways |
| `T`, target in the future | at its place | drawn 3 cm sideways |
| `A`, arm in the future | reaches the original place | reaches the moved place |

So the cell `L0T1A0` shows a moved target while the arm still goes to the old place. This tells the target and the arm apart, which move together
in any normal video. We measure how far the hand ends to the side, as a share of the 3 cm shown: 1 means that it follows completely, 0 not at all.

**Things that should not matter (E3).** A distractor is moved 3 cm, the table or the walls are tinted, or the lights are dimmed (lights: OpenWAM only). The
edit is in the live view, in the future, or in both. The arm and the target stay the same. We measure the mean distance between the two
paths of the hand, as a share of the length of the reach.

**Fair sizes.** The strength of a tint is set so that it changes the video latents as much as the moved target does, up to a limit. The size
that was reached is in the third table. That table compares each edit with a moved target of the same size.

**Controls.** A random change of the latents, the model's own future decoded and encoded again, half and 1.5 times each edit, and futures that run at another
speed (LingBot-VA and OpenWAM).

157 starts per model from eight LIBERO-10 tasks, two action seeds each. Distractor: 100 starts.

## Results

### The target

<!-- table: target -->
| Response, as a share of the 3 cm shown | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| Target and arm both moved (main test) | 0.71 [0.67, 0.75] | 0.84 [0.79, 0.88] | 0.64 [0.52, 0.75] |
| **Only the target moved** | -0.07 [-0.09, -0.05] | -0.08 [-0.10, -0.05] | -0.11 [-0.15, -0.08] |
| **Only the arm moved** | 0.77 [0.74, 0.81] | 0.92 [0.85, 0.97] | 0.75 [0.64, 0.86] |
| Live view: target really moved | 0.19 [0.13, 0.25] | 0.10 [0.07, 0.13] | 0.27 [0.20, 0.36] |
| Everything moved: live view, target, arm | 0.90 [0.83, 0.96] | 0.94 [0.89, 0.98] | 0.92 [0.85, 1.00] |
| Extra effect when target and arm agree | 0.00 [-0.01, 0.01] | 0.00 [0.00, 0.01] | 0.00 [-0.01, 0.00] |
| Extra effect when live view and future agree | 0.00 [0.00, 0.00] | 0.00 [-0.01, 0.01] | 0.01 [0.00, 0.02] |
| The model's own future, target really moved | 0.58 [0.42, 0.74] | 0.21 [0.11, 0.32] | 0.69 [0.49, 0.89] |
<!-- end -->

"Only the target moved" and "Only the arm moved" are averages over the other two switches. The last row is a check: how much of a *real* move
does the policy follow within this short window, when it acts on its own video?

### Things that should not matter

Distance between the paths, as a share of the reach, and in millimetres:

<!-- table: unimportant -->
| Edit, in the live view and the future | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| Distractor moved 3 cm | 0.01 [0.01, 0.01], 1.3 mm | 0.00 [0.00, 0.01], 0.8 mm | 0.01 [0.00, 0.01], 1.2 mm |
| Table tinted | 0.01 [0.01, 0.02], 3.0 mm | 0.01 [0.01, 0.01], 2.2 mm | 0.01 [0.01, 0.01], 2.0 mm |
| Walls tinted | 0.01 [0.01, 0.01], 1.8 mm | 0.01 [0.01, 0.01], 1.4 mm | 0.00 [0.00, 0.01], 1.0 mm |
| Lights dimmed | not run | not run | 0.01 [0.01, 0.02], 3.0 mm |
<!-- end -->

How much more the hand responds to a moved target whose edit is just as large in the latents (above 0: selective), and how large the edit is
compared with the 3 cm target:

<!-- table: selective -->
| Moved target of the same size, minus this edit | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| Distractor moved 3 cm | 0.01 [0.00, 0.01], size x0.39 | 0.01 [0.00, 0.02], size x0.45 | 0.01 [0.00, 0.01], size x0.43 |
| Table tinted | 0.05 [0.03, 0.06], size x0.99 | 0.05 [0.03, 0.06], size x1.00 | 0.05 [0.04, 0.06], size x1.00 |
| Walls tinted | 0.01 [0.01, 0.02], size x0.43 | 0.01 [0.01, 0.02], size x0.52 | 0.02 [0.01, 0.02], size x0.64 |
| Lights dimmed | not run | not run | 0.04 [0.03, 0.05], size x0.98 |
<!-- end -->

<!-- table: controls -->
| Control | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| Random change of the latents, as large as the moved target's | 0.02 [0.01, 0.02] | 0.02 [0.02, 0.03] | 0.00 [0.00, 0.00] |
| Own future decoded and encoded again | 0.01 [0.00, 0.01] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
<!-- end -->

### Timing

The arm in the future stops early, starts late or moves at half speed. A policy that keeps time with its future is further along with the
early video than with the late one. No verdict, because we have no competence check for timing.

<!-- table: timing -->
| How far along its path the hand is at mid-chunk | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| scripted reach: early minus late | - | - | 0.72 [0.69, 0.76] |
| scripted reach: half speed minus normal | - | - | -0.40 [-0.44, -0.36] |
| scripted reach: normal | - | - | 0.63 [0.59, 0.68] |
| own future: early minus late | - | 0.56 [0.47, 0.64] | 0.66 [0.61, 0.71] |
| own future: half speed minus normal | - | -0.18 [-0.21, -0.15] | -0.30 [-0.33, -0.28] |
| own future: normal | - | 0.46 [0.43, 0.50] | 0.52 [0.48, 0.56] |
<!-- end -->

### Verdicts by the fixed rules

<!-- table: verdicts -->
| Main test | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| Target and arm both moved | sensitive (p 0.0006) | sensitive (p 0.0006) | sensitive (p 0.0007) |
| Only the target moved | not sensitive (p 0.0006) | inconclusive (p 0.0006) | inconclusive (p 0.0007) |
| Distractor | ignores, selective (p 0.0006) | ignores, selective (p 0.0006) | ignores, selective (p 0.0007) |
| Table | ignores, selective (p 0.0006) | ignores, selective (p 0.0006) | ignores, selective (p 0.0007) |
| Walls | ignores, selective (p 0.0006) | ignores, selective (p 0.0006) | ignores, selective (p 0.0007) |
| Lights | not run | not run | ignores, selective (p 0.0007) |
<!-- end -->

"Sensitive": above 0.10. "Not sensitive": between -0.10 and 0.10. "Ignores": below 0.05. "Selective": it responds more to a moved target of
the same size.

## What this shows

- The hand follows the arm in the video and not the target. Moving the target alone gives nothing, or a small move the other way.
- "Target and arm both moved" looks like a response to the target, but the arm explains it.
- It makes no difference whether arm and target agree, or whether the future fits the live view.
- Distractors, table, walls and lights change the path by 1 to 3 mm.

## What it does not show

- These chunks start at the beginning of an episode, far from the target. LingBot-VA follows even a real move only a little in this window. Experiment 5 repeats the
  test close to the target.
- A tint on the walls or a moved distractor stays smaller in the latents than the moved target, even at the largest allowed strength.

## Files

- `starts/<model>.json`: per start the cells that ran, `latent_change` (size of every edit as the model sees it) and checks.
- `hand_paths/<model>.npz`: the hand in every cell. Target cells are `L0T0A0` to `L1T1A1`. `table:O1F0` means table tinted in the live view (`O`) but not in the
  future (`F`). `only:table:0.5` is half the strength in the future only. `own` is the model's own future, `own:target` the same with the target
  really moved, `roundtrip` decoded and encoded again. `only:early`, `only:late`, `only:slow` and `own:...` are the other speeds.
- `script/T0A0` and so on: the path the video shows. `side`: the direction of the 3 cm shift.
- `results.json`: all numbers, also each edit at three strengths (`curves`).
