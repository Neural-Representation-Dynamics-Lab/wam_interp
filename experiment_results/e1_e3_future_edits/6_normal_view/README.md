# 6. The normal view for one side: what fails when the scene looks different?

## The experiment

On LIBERO-Plus the policies fail more often when only the *look* of the scene changes. Two parts of the model see that look: the part that imagines the video, and
the part that turns the video and the live view into actions. We show one of them the normal scene and the other the changed one, and see which of the two brings the
success back.

A second simulator holds the original scene. Before every picture it takes over where the robot and all objects are, so it draws the same moment without the change.

| Condition | The imagination sees | The action side sees |
|---|---|---|
| `both_shifted` | changed scene | changed scene |
| `imagination_normal` | normal view | changed scene |
| `action_normal` | changed scene | normal view |
| `both_normal` | normal view | normal view |

The model always acts on a video it imagined itself. In the two mixed conditions it runs twice per call with the same seed. The video of the first run replaces that
of the second.

- 80 LIBERO-Plus variants that only change the look: 20 each for light, background, sensor noise and camera.
- Fast-WAM with five seeds (400 episodes per condition), LingBot-VA and OpenWAM with two (160).
- Two more conditions for Fast-WAM on light, with the changed scene on both sides. `decoded`: its video decoded to frames and encoded again. `matched`: the same, with
  the colours of the imagined frames brought back to those of the live view.

## Results

<!-- table: success -->
| Model | Change | Episodes per condition | `both_shifted` | `imagination_normal` | `action_normal` | `both_normal` | Reading by the fixed rule |
|---|---|---|---|---|---|---|---|
| Fast-WAM | All four | 400 | 63.2% | 65.2% | 83.8% | 97.5% | the action side fails |
| Fast-WAM | Light | 100 | 80.0% | 30.0% | 98.0% | 100.0% | the action side fails |
| Fast-WAM | Background | 100 | 47.0% | 75.0% | 73.0% | 97.0% | both sides fail |
| Fast-WAM | Sensor noise | 100 | 68.0% | 82.0% | 87.0% | 93.0% | the action side fails, the other side is not clear |
| Fast-WAM | Camera | 100 | 58.0% | 74.0% | 77.0% | 100.0% | one normal view does not help, it takes both |
| LingBot-VA | All four | 160 | 76.9% | 95.6% | 77.5% | 93.1% | the imagination fails |
| LingBot-VA | Light | 40 | 85.0% | 95.0% | 92.5% | 92.5% | no clear loss to explain |
| LingBot-VA | Background | 40 | 85.0% | 95.0% | 87.5% | 90.0% | no clear loss to explain |
| LingBot-VA | Sensor noise | 40 | 75.0% | 95.0% | 65.0% | 95.0% | no clear loss to explain |
| LingBot-VA | Camera | 40 | 62.5% | 97.5% | 65.0% | 95.0% | the imagination fails |
| OpenWAM | All four | 160 | 82.5% | 66.2% | 65.0% | 81.2% | no clear loss to explain |
| OpenWAM | Light | 40 | 100.0% | 87.5% | 97.5% | 85.0% | no clear loss to explain |
| OpenWAM | Background | 40 | 100.0% | 85.0% | 100.0% | 85.0% | no clear loss to explain |
| OpenWAM | Sensor noise | 40 | 60.0% | 70.0% | 55.0% | 72.5% | no clear loss to explain |
| OpenWAM | Camera | 40 | 70.0% | 22.5% | 7.5% | 82.5% | no clear loss to explain |
<!-- end -->

What each normal view gains over `both_shifted`, in points:

<!-- table: gains -->
| Model | Change | Normal view for the imagination | Normal view for the action side | For both |
|---|---|---|---|---|
| Fast-WAM | All four | +2.0 [-13.1, +20.0] | +20.5 [+9.7, +32.9] | +34.2 [+20.6, +49.2] |
| Fast-WAM | Light | -50.0 [-83.5, -7.6] | +18.0 [+2.5, +36.2] | +20.0 [+4.0, +38.2] |
| Fast-WAM | Background | +28.0 [+2.7, +55.2] | +26.0 [+7.4, +44.7] | +50.0 [+25.0, +74.3] |
| Fast-WAM | Sensor noise | +14.0 [-6.3, +40.9] | +19.0 [+4.7, +34.4] | +25.0 [+4.0, +46.4] |
| Fast-WAM | Camera | +16.0 [-14.4, +44.3] | +19.0 [-13.3, +43.2] | +42.0 [+11.2, +65.5] |
| LingBot-VA | All four | +18.8 [+6.6, +33.3] | +0.6 [-7.6, +8.2] | +16.2 [+4.9, +29.5] |
| LingBot-VA | Light | +10.0 [+0.0, +23.7] | +7.5 [-5.6, +27.5] | +7.5 [-7.5, +25.0] |
| LingBot-VA | Background | +10.0 [-7.5, +30.8] | +2.5 [-9.4, +12.5] | +5.0 [-12.5, +22.2] |
| LingBot-VA | Sensor noise | +20.0 [-2.6, +47.6] | -10.0 [-26.3, +5.3] | +20.0 [-2.6, +47.6] |
| LingBot-VA | Camera | +35.0 [+11.8, +60.7] | +2.5 [-25.0, +25.0] | +32.5 [+7.1, +57.9] |
| OpenWAM | All four | -16.2 [-40.4, +3.9] | -17.5 [-29.0, -7.5] | -1.2 [-28.8, +21.9] |
| OpenWAM | Light | -12.5 [-35.7, +0.0] | -2.5 [-10.0, +0.0] | -15.0 [-41.2, +0.0] |
| OpenWAM | Background | -15.0 [-40.0, +0.0] | +0.0 [+0.0, +0.0] | -15.0 [-40.0, +0.0] |
| OpenWAM | Sensor noise | +10.0 [-33.3, +52.9] | -5.0 [-15.0, +0.0] | +12.5 [-36.1, +60.0] |
| OpenWAM | Camera | -47.5 [-83.3, -20.0] | -62.5 [-81.8, -40.0] | +12.5 [-16.7, +33.3] |
<!-- end -->

<!-- table: repair -->
| Fast-WAM, light | Solved | Against `both_shifted` | Against `decoded` |
|---|---|---|---|
| `decoded` | 76.0% | -4.0 [-20.0, +8.2] | - |
| `matched` | 92.0% | +12.0 [-1.0, +28.3] | +16.0 [-4.0, +45.7] |
<!-- end -->

## What this shows

- **Fast-WAM:** it is mostly the action side that fails. The normal view there brings back 20.5 points, for the imagination 2. On background changes both sides fail.
- **LingBot-VA:** the opposite. The normal view for the imagination brings back 19 points, for the action side 1. This is clear for camera changes. The other kinds have
  too little loss to explain on their own.
- **OpenWAM:** it loses nothing overall on these scenes, so there is nothing to bring back.
- **A mismatch can hurt by itself.** On light, Fast-WAM drops from 80 to 30% when only its imagination sees the normal view. On camera changes OpenWAM drops from
  70% to 22.5% and 7.5% in the mixed conditions. There the video and the live view look different from each other.
- On light, matching the colours of Fast-WAM's own video helps by 12 points, but the interval includes 0. Its imagined frames are 15% brighter than the live view.

## What it does not show

- In the mixed conditions the look jumps between the live view and the video. A small gain can therefore hide a larger one.
  [Experiment 8](../8_same_motion) repeats this with the same motion in both looks.
- There are only 20 scenes per kind of change, so the rows per kind are uncertain.
- LIBERO-Plus ends each instruction in the name of the variant ("... light 12"). It is the same in all four conditions, so `both_normal` is not quite the original task.

## Files

- `episodes/<model>/<condition>.json`: `episode.category` is the kind of change, `instruction` the exact text.
- `scenes.json`: the check that the changed scene and its normal copy are the same apart from their look.
- `results.json`: the tables. `reading` is the wording of the fixed rule in `../code/PROTOCOL_3.md`.
