# 3. Grasps: does the hand take the side the future shows?

## The experiment

The hand waits just above a mug, with the wrist halfway between two possible grasps. The imagined video is replaced by a drawn one that takes the rim
of the mug

- **beside** or **opposite** the handle, and
- **deep** (3.1 cm below the rim) or **shallow** (1.8 cm).

The policy acts for one chunk (LingBot-VA: two). We measure where the hand is when the fingers first close: its side, as an angle from the handle, and its height
below the rim. Both are given as a share of the difference between the two videos: 1 means that it copies the video completely.

The policies also act on their own future, once with the mug as it is and once with the mug really turned by 180 degrees.

LIBERO-10 tasks 4, 6 and 9, two action seeds. 60 starts per model were planned. 10 had no usable drawn grasp and were left out before the models ran.

## Results

<!-- table: response -->
| Response, as a share of what is shown | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| **Side of the mug** | 0.92 [0.71, 1.12] | 0.85 [0.74, 0.93] | 0.95 [0.84, 1.06] |
| Depth, taken beside the handle | 0.83 [0.74, 0.93] | 1.09 [0.99, 1.16] | 0.93 [0.87, 1.00] |
| Depth, taken opposite the handle | 0.88 [0.77, 1.00] | 0.98 [0.78, 1.22] | 0.99 [0.93, 1.04] |
<!-- end -->

<!-- table: own -->
| Own future | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| Hand is at the mug when the fingers close | 100.0% | 71.0% | 100.0% |
| The same, mug really turned | 100.0% | 73.0% | 100.0% |
<!-- end -->

<!-- table: verdict -->
| Main test | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| Grasp side | no claim, competence failed (it would be: sensitive) (p 0.0006) | no claim, competence failed (it would be: sensitive) (p 0.0006) | no claim, competence failed (it would be: sensitive) (p 0.0007) |
<!-- end -->

## What this shows

- All three policies copy the side and the depth they are shown almost completely.
- We make no claim that they *understand* the side. In experiment 1, with the mug really turned, they keep going to the same side of the room. So a
  copied side fits with following the shown arm, which is also what experiment 2 found.

## Files

- `starts/<model>.json`: per start, `side` holds for every seed and grasp the angle from the handle (`degrees`), `below_rim_m`, the distance from the
  middle of the mug and the step at which the fingers close. `script/...` is the drawn grasp. `held` says whether the mug was held at the end.
- `results.json`: the numbers above, also deep and shallow separately.
