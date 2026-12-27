# 4. Full episodes with an edited future

## The experiment

Experiment 2 looks at one chunk. Here the future is edited at **every call** of a whole episode, and we count how many episodes are solved.

At each call

1. the policy makes its own plan,
2. the simulator carries the plan out, draws it, and puts everything back,
3. the drawn video, with or without an edit, replaces the imagined one, and the policy acts on it.

`unedited` is this procedure without an edit. All edits are compared with it on the same episodes, so the cost of drawing the video is not counted.

| Condition | Edit of the drawn video |
|---|---|
| `arm` | the arm drifts 3 cm to one side. A control: what does a harmful edit of this size cost? |
| `table`, `wall` | tinted |
| `distractor` | an object the task never uses is drawn 3 cm away |
| `table_both` | the table is tinted in the video and also in the real scene |

- Fast-WAM: 200 LIBERO-10 episodes and 280 LIBERO-Plus episodes (140 variants, two seeds).
- LingBot-VA: 200 LIBERO-10 episodes, `arm` and `table` only.
- OpenWAM did not run here. Its `arm` and `table` are in experiment 7.

## Results

<!-- table: success -->
| Model | Episodes | Edit of the future | Solved | Unedited, same episodes | n | Difference in points | Lost / won | McNemar p |
|---|---|---|---|---|---|---|---|---|
| Fast-WAM | LIBERO-10 | Arm drifts 3 cm | 63.0% | 95.5% | 200 | -32.5 [-46.0, -19.5] | 69 / 4 | 2.4e-16 |
| Fast-WAM | LIBERO-10 | Table tinted | 94.0% | 95.5% | 200 | -1.5 [-8.0, +5.5] | 8 / 5 | 0.58 |
| Fast-WAM | LIBERO-10 | Walls tinted | 95.0% | 95.5% | 200 | -0.5 [-4.5, +4.0] | 5 / 4 | 1 |
| Fast-WAM | LIBERO-10 | Distractor drawn 3 cm away | 98.0% | 95.0% | 100 | +3.0 [+0.0, +11.0] | 0 / 3 | 0.25 |
| Fast-WAM | LIBERO-10 | Table tinted in the future and for real | 96.5% | 95.5% | 200 | +1.0 [-4.0, +6.0] | 4 / 6 | 0.75 |
| Fast-WAM | LIBERO-Plus | Arm drifts 3 cm | 39.3% | 59.6% | 280 | -20.4 [-34.7, -6.6] | 76 / 19 | 3e-09 |
| Fast-WAM | LIBERO-Plus | Table tinted | 60.0% | 59.6% | 280 | +0.4 [-6.2, +6.1] | 21 / 22 | 1 |
| Fast-WAM | LIBERO-Plus | Walls tinted | 62.8% | 58.6% | 266 | +4.1 [-1.0, +9.2] | 9 / 20 | 0.061 |
| Fast-WAM | LIBERO-Plus | Distractor drawn 3 cm away | 51.4% | 56.1% | 148 | -4.7 [-13.9, +6.7] | 13 / 6 | 0.17 |
| Fast-WAM | LIBERO-Plus | Table tinted in the future and for real | 61.1% | 59.6% | 280 | +1.4 [-11.1, +13.4] | 36 / 40 | 0.73 |
| LingBot-VA | LIBERO-10 | Arm drifts 3 cm | 8.5% | 89.5% | 200 | -81.0 [-89.0, -71.5] | 162 / 0 | 3.4e-49 |
| LingBot-VA | LIBERO-10 | Table tinted | 84.0% | 89.5% | 200 | -5.5 [-13.5, +1.5] | 23 / 12 | 0.09 |
<!-- end -->

"Lost" are episodes that `unedited` solves and the edit does not, "won" the other way round. The intervals resample tasks, McNemar's test treats episodes as
independent.

## What this shows

- An arm that is 3 cm off in the video costs a lot: about a third of the LIBERO-10 episodes on Fast-WAM and almost all on LingBot-VA.
- Tinted tables or walls and a moved distractor cost nothing that we can detect. Most differences are within 5 points.
- The tinted table on LingBot-VA is the least settled: 5.5 points lower, with an interval that includes 0.

## Files

- `episodes/<model>/<condition>.json`: `episode` says which task, initial state or variant and seed. `future.latent_change` is the size of the edit.
- `unedited_hand_paths_<model>.npz`: the hand in the unedited episodes, one after the other (`length` gives the steps of each). Experiment 7 needs
  them for its rule about a hand that stands still.
