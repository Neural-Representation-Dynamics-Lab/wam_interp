# 8. The same motion in both looks: does it hurt when video and live view look different?

## The experiment

In experiment 6, giving the normal view to one side only sometimes made things much worse. Two things changed there at once: the video looked different from the live view,
and the model may also have imagined another motion. Here the motion is right in every condition, and only the look changes.

At every call the policy first makes a plan from the normal look of the scene. The simulator carries that plan out, draws it, and puts everything back. The policy then acts on
the drawn video. The video and the live view can each have the changed or the normal look:

| | Live view changed | Live view normal |
|---|---|---|
| **Video changed** | `changed` | `live_normal` |
| **Video normal** | `video_normal` | `normal` |

![One scene per kind of change, in the changed and in the normal look, front and wrist camera](looks.jpg)

*One scene of each kind. The normal look on the right is the original LIBERO-10 scene.*

- The same 80 LIBERO-Plus scenes and seeds as in experiment 6: 20 each for light, background, sensor noise and camera.
- Fast-WAM with five seeds (400 episodes per condition), LingBot-VA and OpenWAM with two (160).
- Three effects, in points of success:
  - **Mismatch:** the mean of the two conditions in which video and live view look different, minus the mean of the two in which they look the same.
  - **Changed look:** `changed` - `normal`. What the look costs when both sides see it and the motion is right.
  - **Right motion:** `changed` here - `both_shifted` in experiment 6, where the policy acts on its own video in the same changed scene.

## Results

<!-- table: success -->
| Model | Change | Episodes per condition | `changed` | `video_normal` | `live_normal` | `normal` |
|---|---|---|---|---|---|---|
| Fast-WAM | All four | 400 | 68.0% | 45.0% | 74.5% | 81.2% |
| Fast-WAM | Light | 100 | 92.0% | 27.0% | 95.0% | 94.0% |
| Fast-WAM | Background | 100 | 50.0% | 59.0% | 71.0% | 90.0% |
| Fast-WAM | Sensor noise | 100 | 57.0% | 45.0% | 68.0% | 55.0% |
| Fast-WAM | Camera | 100 | 73.0% | 49.0% | 64.0% | 86.0% |
| LingBot-VA | All four | 160 | 78.8% | 78.8% | 80.6% | 83.8% |
| LingBot-VA | Light | 40 | 90.0% | 70.0% | 92.5% | 87.5% |
| LingBot-VA | Background | 40 | 87.5% | 92.5% | 85.0% | 75.0% |
| LingBot-VA | Sensor noise | 40 | 72.5% | 90.0% | 65.0% | 87.5% |
| LingBot-VA | Camera | 40 | 65.0% | 62.5% | 80.0% | 85.0% |
| OpenWAM | All four | 160 | 73.1% | 60.6% | 66.2% | 77.5% |
| OpenWAM | Light | 40 | 82.5% | 77.5% | 85.0% | 87.5% |
| OpenWAM | Background | 40 | 82.5% | 82.5% | 82.5% | 82.5% |
| OpenWAM | Sensor noise | 40 | 70.0% | 62.5% | 75.0% | 70.0% |
| OpenWAM | Camera | 40 | 57.5% | 20.0% | 22.5% | 70.0% |
<!-- end -->

<!-- table: effects -->
| Model | Change | Mismatch | Changed look on both sides | Right motion instead of its own |
|---|---|---|---|---|
| Fast-WAM | All four | -14.9 [-22.2, -7.0] | -13.2 [-24.6, -0.9] | +4.8 [-17.2, +27.0] |
| Fast-WAM | Light | -32.0 [-45.5, -14.4]: costs success (p 0.0028) | -2.0 [-10.4, +5.0]: not settled (p 0.69) | +12.0 [-10.5, +33.7] |
| Fast-WAM | Background | -5.0 [-16.7, +5.7]: not settled (p 1) | -40.0 [-56.4, -16.4]: costs success (p 0.002) | +3.0 [-12.6, +25.3] |
| Fast-WAM | Sensor noise | +0.5 [-20.0, +16.2]: not settled (p 1) | +2.0 [-13.1, +21.5]: not settled (p 1) | -11.0 [-50.8, +40.0] |
| Fast-WAM | Camera | -23.0 [-38.0, -7.6]: costs success (p 0.0081) | -13.0 [-36.5, +4.2]: not settled (p 0.48) | +15.0 [-21.3, +40.6] |
| LingBot-VA | All four | -1.6 [-9.6, +6.1]: costs less than 10 points (p 1) | -5.0 [-18.8, +6.9]: not settled (p 1) | +1.9 [-8.9, +12.9]: costs less than 10 points (p 1) |
| LingBot-VA | Light | -7.5 [-21.4, +5.0] | +2.5 [-11.9, +15.0] | +5.0 [-9.4, +19.6] |
| LingBot-VA | Background | +7.5 [-10.0, +19.2] | +12.5 [-14.3, +33.9] | +2.5 [-13.6, +22.5] |
| LingBot-VA | Sensor noise | -2.5 [-15.2, +9.7] | -15.0 [-43.3, +9.1] | -2.5 [-23.8, +21.4] |
| LingBot-VA | Camera | -3.8 [-18.2, +14.5] | -20.0 [-43.2, -2.9] | +2.5 [-22.5, +23.1] |
| OpenWAM | All four | -11.9 [-26.4, -1.1] | -4.4 [-13.0, +2.7] | -9.4 [-35.3, +13.8] |
| OpenWAM | Light | -3.8 [-16.7, +4.4]: not settled (p 1) | -5.0 [-15.6, +0.0]: not settled (p 0.85) | -17.5 [-44.1, +0.0] |
| OpenWAM | Background | +0.0 [-10.7, +7.3]: not settled (p 1) | +0.0 [-10.7, +8.3]: not settled (p 1) | -17.5 [-42.5, +0.0] |
| OpenWAM | Sensor noise | -1.2 [-10.0, +6.7]: not settled (p 1) | +0.0 [-7.1, +7.1]: costs less than 10 points (p 1) | +10.0 [-39.5, +57.9] |
| OpenWAM | Camera | -42.5 [-73.5, -16.7]: costs success (p 0.0028) | -12.5 [-36.4, +10.7]: not settled (p 1) | -12.5 [-43.3, +21.1] |
<!-- end -->

Rows without a verdict were not main tests. The rules were fixed in two steps, [light and camera](../code/PROTOCOL_5.md) for Fast-WAM and OpenWAM first,
[the rest](../code/PROTOCOL_6.md) after that. The four tests of a model in each step are corrected together, for LingBot-VA the three of its first row. "Costs less than 10 points"
is the fixed wording for "a loss of 10 points or more is ruled out". For the right motion on LingBot-VA it does not rule out a gain.

The two halves of the mismatch, and the same mismatch when the policy acts on its own video:

<!-- table: sides -->
| Model | Change | `video_normal` - `changed` | `live_normal` - `normal` | Mismatch with its own video (experiment 6) |
|---|---|---|---|---|
| Fast-WAM | All four | -23.0 [-38.0, -7.4] | -6.8 [-18.4, +6.1] | -5.9 [-12.5, +1.7] |
| Fast-WAM | Light | -65.0 [-91.5, -31.0] | +1.0 [-7.1, +7.4] | -26.0 [-42.1, -5.6] |
| Fast-WAM | Background | +9.0 [-8.3, +26.3] | -19.0 [-34.7, -1.4] | +2.0 [-12.7, +13.8] |
| Fast-WAM | Sensor noise | -12.0 [-39.0, +6.7] | +13.0 [-12.4, +38.9] | +4.0 [-4.3, +14.0] |
| Fast-WAM | Camera | -24.0 [-45.6, +5.5] | -22.0 [-44.4, -4.7] | -3.5 [-21.9, +8.2] |
| LingBot-VA | All four | +0.0 [-10.4, +12.1] | -3.1 [-17.5, +9.0] | +1.6 [-2.7, +5.9] |
| LingBot-VA | Light | -20.0 [-47.8, +2.8] | +5.0 [-5.3, +15.9] | +5.0 [-2.1, +13.8] |
| LingBot-VA | Background | +5.0 [-10.5, +21.9] | +10.0 [-18.8, +32.5] | +3.8 [-4.6, +14.1] |
| LingBot-VA | Sensor noise | +17.5 [+1.9, +36.8] | -22.5 [-47.4, +0.0] | -5.0 [-14.6, +3.8] |
| LingBot-VA | Camera | -2.5 [-32.0, +34.2] | -5.0 [-25.0, +13.3] | +2.5 [-6.2, +11.5] |
| OpenWAM | All four | -12.5 [-29.8, -0.5] | -11.2 [-25.7, +1.6] | -16.2 [-28.5, -7.0] |
| OpenWAM | Light | -5.0 [-25.0, +8.8] | -2.5 [-10.0, +0.0] | +0.0 [-4.3, +4.7] |
| OpenWAM | Background | +0.0 [-13.2, +10.4] | +0.0 [-10.0, +7.7] | +0.0 [+0.0, +0.0] |
| OpenWAM | Sensor noise | -7.5 [-22.5, +0.0] | +5.0 [+0.0, +15.0] | -3.8 [-10.9, +1.5] |
| OpenWAM | Camera | -37.5 [-82.1, +1.7] | -47.5 [-73.7, -13.9] | -61.3 [-81.5, -44.7] |
<!-- end -->

## What this shows

- **A video that looks different from the live view can be enough to lose the task.** This is clear in three cases: Fast-WAM on light (-32 points) and on camera changes (-23), and
  OpenWAM on camera changes (-42.5). The motion was right, so a wrongly imagined motion cannot be the reason. For light
  there is a second explanation, see below.
- **It is enough to explain two results of experiment 6.** Fast-WAM on light and OpenWAM on camera changes lose from the mismatch with their own videos too (-26 and -61 points). Fast-WAM on
  camera changes does not (-3.5), so there it only shows with the drawn video.
- **It is not a general rule.** On background and noise changes it is not settled for Fast-WAM and OpenWAM, and on light not for OpenWAM. LingBot-VA loses less than 10 points over all four
  kinds together.
- **On light it only hurts in one direction.** A normal video on a dark live view drops Fast-WAM to 27%. A dark video on a normal live view costs nothing (95% against 94%).
- **Fast-WAM loses a lot on changed backgrounds even when both sides agree.** It solves 50% against 90% with the normal look, although its video shows the right motion.
- **LingBot-VA:** in experiment 6 its own video failed when the scene looked different. We wanted to know if that video shows a wrong motion or if its look is the problem. Neither
  the right motion (+1.9 points) nor the changed look (-5) gives a clear effect, so this is not settled.

### Could the video simply look too much like training?

A video with the normal look differs from a changed live view, but it also looks like the scenes the policy was trained on. That could mislead it as well. The camera
changes can tell the two apart, because in `live_normal` it is the *live view* that looks like training and the video that does not:

<!-- table: camera -->
| Camera: `live_normal`, in points | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| minus `normal` (same live view, normal video) | -22.0 [-44.4, -4.7] | -5.0 [-25.0, +13.3] | -47.5 [-73.7, -13.9] |
| minus `changed` (same kind of video, live view shifted too) | -9.0 [-29.6, +8.0] | +15.0 [+1.6, +31.6] | -35.0 [-69.4, -4.8] |
<!-- end -->

OpenWAM loses clearly in both rows and Fast-WAM in the first. So on camera changes a video that looks like training cannot be the only reason. For light it stays possible, because only
the normal video hurt there. [Experiment 9](../9_brightness) looks at that. These comparisons were made after the results were known.

## What it does not show

- **A drawn video is not the model's own.** Even with the normal look on both sides Fast-WAM solves 81% with it and 97.5% with its own:

<!-- table: drawn -->
| Drawn video minus own video, normal look on both sides | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| All four | -16.2 [-29.0, -4.0] | -9.4 [-19.4, +1.5] | -3.8 [-10.9, +0.0] |
| Light | -6.0 [-13.3, +0.0] | -5.0 [-19.0, +10.5] | +2.5 [+0.0, +10.0] |
| Background | -7.0 [-15.4, +1.5] | -15.0 [-36.8, +10.0] | -2.5 [-9.1, +0.0] |
| Sensor noise | -38.0 [-64.3, -5.3] | -7.5 [-20.0, +5.0] | -2.5 [-11.1, +0.0] |
| Camera | -14.0 [-30.6, -3.0] | -10.0 [-25.0, +6.7] | -12.5 [-35.7, +0.0] |
<!-- end -->

- **The noise scenes say little about Fast-WAM.** It solves only 55% of them when nothing looks different. The likely reason is the instruction. LIBERO-Plus ends it in the name of the
  variant, and for noise and camera changes that is long ("... view 0 0 100 0 0 initstate 0 noise 6" instead of "... light 10"). All variants of task 4 start from the same state, so
  they show it best. Only Fast-WAM with the drawn video fails with the long ending. This was not tested on its own:

<!-- table: endings -->
| Task 4, normal look on both sides, solved | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| Drawn video, short ending | 36 of 40 | 10 of 16 | 16 of 16 |
| Drawn video, long ending | 6 of 25 | 8 of 10 | 10 of 10 |
| Own video, short ending | 40 of 40 | 14 of 16 | 16 of 16 |
| Own video, long ending | 25 of 25 | 10 of 10 | 10 of 10 |
<!-- end -->

- The plan comes from the normal look, so `changed` is not normal operation. It asks if the policy can act in the changed look once its video shows the right motion.
- There are 20 scenes per kind of change, so only large effects can be settled.

## Files

- `episodes/<model>/<condition>.json`: `episode.category` is the kind of change, `instruction` the exact text. `future.latent_change` is how far
  apart the two looks of the first video are for the model, the same number in all four conditions. `future.action_change` is how far the actions are from the plan, per call.
- `results.json`: the tables. `own video` holds the same effects for experiment 6. `added later` holds what the protocols did not plan: the last three tables.
- `looks.jpg`: LIBERO-Plus variants 2278, 9, 1573 and 709.
