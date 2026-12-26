# 7. The arm or the objects: which part of the future is needed?

## The experiment

The earlier edits were small. Here a whole part of the future goes. As in experiment 4, the policy acts at every call on a drawing of its own plan. In that drawing

| Condition | What is changed |
|---|---|
| `no_arm` | the arm, the gripper and the robot's base are missing |
| `no_objects` | every object and fixture is missing. Table and walls stay |
| `arm_frozen` | the arm stands still, the objects move as planned |
| `objects_frozen` | the objects stand still, the arm moves as planned |
| `all_frozen` | nothing moves, a still picture |

![The six futures at three moments: front and wrist camera, one row per condition](futures.jpg)

*Fast-WAM, task 4, while the mug is carried. Three moments of the video, each from the front and from the wrist camera.*

Deleting the arm also removes its look and its place. The frozen futures separate its *motion* from that. But a frozen arm also contradicts
objects that move on their own. `objects_frozen` has the same kind of contradiction and keeps the motion of the arm, so the four futures form a 2 x 2:

| | Arm and objects agree | They contradict each other |
|---|---|---|
| **The arm moves** | unedited | `objects_frozen` |
| **The arm stands still** | `all_frozen` | `arm_frozen` |

**Full episodes** on LIBERO-10 count how many are solved. Deletions also ran on LIBERO-Plus for Fast-WAM. OpenWAM also ran the two edits of experiment 4.
An episode ends as not solved when the hand has stayed within 1 cm for 300 steps. The same rule is applied to the unedited episodes.

**One chunk** explains the episodes. From two points of normal episodes, on the way to the target (`reach`) and while an object is carried (`carry`), we measure how far the
hand goes along the way the video showed before the edit. Before the target is touched the objects do not move, so `arm_frozen` and `all_frozen` are the same at `reach`.

## Results

### Is it the arm's motion?

<!-- table: square -->
| Solved, on the episodes that ran in all four | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| Future unedited | 95.5% of 200 | 98.0% of 50 | 95.0% of 100 |
| `objects_frozen`: arm moves, objects stand still | 96.5% of 200 | 94.0% of 50 | 99.0% of 100 |
| `arm_frozen`: arm stands still, objects move | 52.0% of 200 | 0.0% of 50 | 0.0% of 100 |
| `all_frozen`: still picture | 75.0% of 200 | 0.0% of 50 | 0.0% of 100 |
<!-- end -->

<!-- table: effects -->
| Cost in points | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| **A still arm** | +32.5 [+18.0, +48.0] | +96.0 [+91.0, +100.0] | +97.0 [+93.0, +100.0] |
| The contradiction between arm and objects | +11.0 [+1.2, +22.8] | +2.0 [-3.0, +7.0] | -2.0 [-6.5, +1.0] |
| Difference of the two | +21.5 [+4.5, +41.0] | +94.0 [+84.0, +100.0] | +99.0 [+96.0, +100.0] |
<!-- end -->

### All edits

<!-- table: episodes -->
| Model | Episodes | Future | Solved | Unedited, same episodes | n | Loss in points | Lost / won |
|---|---|---|---|---|---|---|---|
| Fast-WAM | LIBERO-10 | `no_arm` | 89.0% | 95.5% | 200 | +6.5 [-0.5, +14.5] | 18 / 5 |
| Fast-WAM | LIBERO-10 | `no_objects` | 92.5% | 95.5% | 200 | +3.0 [-2.5, +8.5] | 13 / 7 |
| Fast-WAM | LIBERO-10 | `arm_frozen` | 52.0% | 95.5% | 200 | +43.5 [+25.0, +63.0] | 90 / 3 |
| Fast-WAM | LIBERO-10 | `objects_frozen` | 96.5% | 95.5% | 200 | -1.0 [-7.0, +4.0] | 4 / 6 |
| Fast-WAM | LIBERO-10 | `all_frozen` | 75.0% | 95.5% | 200 | +20.5 [+6.5, +37.0] | 43 / 2 |
| Fast-WAM | LIBERO-Plus | `no_arm` | 47.9% | 59.6% | 280 | +11.8 [-5.5, +27.1] | 57 / 24 |
| Fast-WAM | LIBERO-Plus | `no_objects` | 57.1% | 59.6% | 280 | +2.5 [-5.1, +8.9] | 31 / 24 |
| LingBot-VA | LIBERO-10 | `no_arm` | 57.0% | 92.0% | 100 | +35.0 [+12.0, +59.0] | 39 / 4 |
| LingBot-VA | LIBERO-10 | `no_objects` | 86.0% | 92.0% | 100 | +6.0 [-4.0, +18.0] | 11 / 5 |
| LingBot-VA | LIBERO-10 | `arm_frozen` | 0.0% | 98.0% | 50 | +98.0 [+92.0, +100.0] | 49 / 0 |
| LingBot-VA | LIBERO-10 | `objects_frozen` | 94.0% | 98.0% | 50 | +4.0 [-6.0, +14.0] | 3 / 1 |
| LingBot-VA | LIBERO-10 | `all_frozen` | 0.0% | 98.0% | 50 | +98.0 [+92.0, +100.0] | 49 / 0 |
| OpenWAM | LIBERO-10 | `no_arm` | 73.5% | 97.0% | 200 | +23.5 [+10.5, +36.5] | 50 / 3 |
| OpenWAM | LIBERO-10 | `no_objects` | 95.5% | 97.0% | 200 | +1.5 [-3.5, +7.0] | 8 / 5 |
| OpenWAM | LIBERO-10 | `arm_frozen` | 0.0% | 95.0% | 100 | +95.0 [+87.0, +100.0] | 95 / 0 |
| OpenWAM | LIBERO-10 | `objects_frozen` | 99.0% | 95.0% | 100 | -4.0 [-13.0, +2.0] | 1 / 5 |
| OpenWAM | LIBERO-10 | `all_frozen` | 0.0% | 95.0% | 100 | +95.0 [+87.0, +100.0] | 95 / 0 |
| OpenWAM | LIBERO-10 | Arm drifts 3 cm | 63.0% | 97.0% | 200 | +34.0 [+19.5, +48.0] | 72 / 4 |
| OpenWAM | LIBERO-10 | Table tinted | 97.5% | 97.0% | 200 | -0.5 [-5.5, +4.0] | 4 / 5 |
<!-- end -->

"Loss" is unedited minus edited, so negative numbers mean that the edit did better.

### Verdicts by the fixed rules

<!-- table: verdicts -->
| Main test | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| The objects | inconclusive (p 0.063) | inconclusive (p 0.51) | not needed (p 0.013) |
| The arm | inconclusive (p 0.78) | inconclusive (p 0.069) | needed (p 0.039) |
| The arm's motion | needed, and it costs more than the contradiction (p 0.0076) | needed, and it costs more than the contradiction (p 0.0004) | needed, and it costs more than the contradiction (p 0.0004) |
| The contradiction | inconclusive (p 0.92) | does not hurt (p 0.025) | does not hurt (p 0.0004) |
<!-- end -->

Each main test asks whether the loss lies above or below 10 points, not whether it differs from 0.

### One chunk

On the way to the target:

<!-- table: reach -->
| Share of the way shown that the hand goes | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| As it was | 1.00 [0.99, 1.01] | 1.00 [1.00, 1.01] | 1.00 [0.99, 1.00] |
| `no_arm` | 0.85 [0.82, 0.88] | 0.93 [0.87, 0.97] | 0.88 [0.85, 0.91] |
| `no_objects` | 0.99 [0.98, 1.01] | 0.99 [0.98, 1.00] | 1.00 [0.99, 1.00] |
| `arm_frozen` | 0.79 [0.76, 0.83] | 0.20 [0.15, 0.27] | 0.22 [0.19, 0.27] |
| `objects_frozen` | 1.00 [0.99, 1.01] | 1.00 [1.00, 1.01] | 1.00 [0.99, 1.00] |
| `all_frozen` | 0.79 [0.76, 0.84] | 0.20 [0.15, 0.27] | 0.22 [0.19, 0.27] |
| The model's own future | 0.98 [0.94, 1.00] | 0.99 [0.98, 1.01] | 0.99 [0.99, 1.00] |
<!-- end -->

While something is carried:

<!-- table: carry -->
| Share of the way shown that the hand goes | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| As it was | 0.99 [0.98, 1.01] | 1.01 [1.00, 1.02] | 1.00 [0.99, 1.01] |
| `no_arm` | 0.95 [0.92, 0.97] | 0.95 [0.93, 0.97] | 0.98 [0.96, 0.99] |
| `no_objects` | 0.97 [0.93, 1.01] | 1.00 [0.99, 1.01] | 1.00 [0.97, 1.02] |
| `arm_frozen` | 0.90 [0.87, 0.94] | 0.25 [0.15, 0.36] | 0.44 [0.38, 0.51] |
| `objects_frozen` | 1.01 [1.00, 1.03] | 1.02 [1.00, 1.03] | 1.01 [0.99, 1.02] |
| `all_frozen` | 0.86 [0.83, 0.88] | 0.18 [0.12, 0.24] | 0.32 [0.27, 0.39] |
| The model's own future | 0.99 [0.96, 1.00] | 1.00 [0.99, 1.01] | 0.98 [0.95, 1.00] |
<!-- end -->

## What this shows

- **All three policies need the arm's motion.** With a still arm LingBot-VA and OpenWAM solve nothing, and in one chunk they go only 18 to 44% of the way.
- **It is not the contradiction.** `objects_frozen` contradicts the arm as well, and costs almost nothing.
- **Fast-WAM depends on its future much less.** It solves 75% with a still picture and goes 79 to 86% of the way. For Fast-WAM the contradiction may add something: `arm_frozen` (52%) is
  worse than `all_frozen` (75%), and the verdict on it is open.
- **Deleting the arm hurts less than freezing it.** The wrist camera still moves in `no_arm` and gives the motion away.
- **Deleting all objects costs 2 to 6 points on LIBERO-10.** Only on OpenWAM is it settled that this is less than 10.

## What it does not show

- A still arm can also be read as "stay where you are". That is why `no_arm` stands next to it.
- The 2 x 2 of LingBot-VA rests on 50 episodes, OpenWAM's on 100, Fast-WAM's on 200.
- Not needed *in the future* does not mean not needed: the policies still see the objects in the live view.

## Files

- `episodes/<model>/<condition>.json`: the episodes. `future` counts the calls. The `unedited` episodes of Fast-WAM and LingBot-VA are those of `../4_edited_future_episodes`.
- `one_chunk/<model>/reach.json` and `carry.json`: per start, where in the episode the test begins and how much of the picture each edit changes.
- `one_chunk/<model>/..._hand_paths.npz`: the hand under each condition. `plain` is the video without an edit, `own` the model's own future, `script/plain` what the video shows.
- `results.json`: `full episodes` and `one chunk`.
