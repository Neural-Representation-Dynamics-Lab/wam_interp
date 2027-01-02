# E9: which types of shift need the imagined future most?

The Roadmap asks where a policy relies on its imagined future more and where less, per type of shift (hypothesis H6). This folder answers it
from episodes that are already saved. Nothing new was run.

## The experiment

We take the 140 LIBERO-Plus variants of E7: seven types of shift with 20 variants each, half at level 2 and half at level 4. Every model ran
them with its future and with its future removed or mostly hidden. We ask for each type which share of the normal successes is lost.

| Model | How the future is taken away | Episodes per type and condition | Source |
|---|---|---|---|
| Fast-WAM | the path without a future (`first_frame`), which it was trained with | 100 (5 seeds) | E7.11, E7.19, E7.21 |
| Faster-WAM | 90% of the first future frame hidden | 20 (1 seed) | E7.1, E7.2 |
| Long-WAM | 90% of each imagined frame hidden | 40 (2 seeds) | E7.23 |
| LingBot-VA | 71% of each imagined frame hidden | 40 (2 seeds) | E7.24 |

The control keeps the future and adds an action change of the same size that was recorded in another state. It shows how much a
disturbance of that size costs anyway. The reference is the same loss on the normal LIBERO-10 scenes.

OpenWAM is missing, because its runs with a hidden future do not exist yet. The models hide different amounts, so compare the types within
a model and not the models with each other.

## Results

![Share of the normal successes that is lost, per type of shift and model](lost_share.png)

Share of the normal successes that is lost, with the control in brackets:

| Type of shift | Fast-WAM | Faster-WAM | Long-WAM | LingBot-VA | Mean rank (7 = loses most) |
|---|---|---|---|---|---|
| Sensor noise | 46.5% (14.1) | 77.8% (-11.1) | 42.9% (25.0) | 50.0% (46.4) | 6.0 |
| Background | 24.4% (-7.3) | 83.3% (16.7) | 58.3% (25.0) | 38.7% (38.7) | 5.5 |
| Camera | 39.0% (-6.8) | 82.4% (29.4) | 46.4% (0.0) | 27.3% (18.2) | 5.25 |
| Language | 45.4% (13.4) | 73.7% (26.3) | 23.7% (26.3) | 25.6% (28.2) | 3.75 |
| Object layout | 26.0% (21.9) | 52.6% (31.6) | 25.6% (33.3) | 37.1% (20.0) | 3.25 |
| Robot start | 25.9% (13.6) | 69.2% (15.4) | 29.4% (20.6) | 18.8% (12.5) | 2.75 |
| Light | 17.5% (2.5) | 70.0% (25.0) | 7.9% (31.6) | 18.4% (31.6) | 1.5 |
| Normal scenes | 3.2% (2.8) | 34.0% (22.0) | 42.0% (27.0) | 25.5% (30.6) | |

Fast-WAM in detail, the model with the most episodes and a trained path without a future (95% intervals over variants):

| Type of shift | With the future | Without | Share lost | Lost beyond the control | p of the loss (Holm) |
|---|---|---|---|---|---|
| Sensor noise | 71% | 38% | 46.5% [21.1, 70.4] | 32.4 [5.1, 56.9] | 0.048 |
| Background | 41% | 31% | 24.4% [-2.4, 52.0] | 31.7 [-3.1, 89.3] | 0.14 |
| Camera | 59% | 36% | 39.0% [15.1, 62.5] | 45.8 [23.9, 75.0] | 0.059 |
| Language | 97% | 53% | 45.4% [25.5, 65.6] | 32.0 [11.6, 52.0] | 0.007 |
| Object layout | 96% | 71% | 26.0% [10.2, 44.7] | 4.2 [-13.5, 23.2] | 0.049 |
| Robot start | 81% | 60% | 25.9% [6.1, 47.1] | 12.3 [-11.1, 37.5] | 0.12 |
| Light | 80% | 66% | 17.5% [3.8, 34.2] | 15.0 [-3.4, 38.5] | 0.12 |

Do the types differ?

| Test | Result |
|---|---|
| Within Fast-WAM, share lost | not settled, p 0.34 (0.38 with types compared inside each task) |
| Within Faster-WAM, share lost | not settled, p 0.59 (0.73) |
| Do the four models rank the types alike? | yes, Kendall's W 0.58, p 0.015 |
| The same after taking off what the task mix predicts | W 0.55, p 0.018 |
| The same after taking off the control | W 0.50, p 0.042. With E7's second control, which replays changes in order: W 0.38, p 0.17 |
| Do the tasks differ within a type? (Fast-WAM, points lost) | yes, p 0.0001. The task explains 37% of the variance, the type 8% |

## What this shows

- **No type of shift does well without the future on Fast-WAM.** It loses 32% of its successes on shifted scenes and 3% on normal ones. Each type
  loses at least 17%. After the correction for seven tests the loss is clear for language, sensor noise and object layout.
- **The four models put the types in a similar order.** On average over the models, sensor noise, background and camera changes lose the
  most and light the least. Together
  the first three lose more than the other four types in every model: 39 against 29% on Fast-WAM, 81 against 66% on Faster-WAM, 49 against 21% on
  Long-WAM, 40 against 25% on LingBot-VA.
- **More than in normal scenes?** On Fast-WAM and Faster-WAM every type loses more than the normal scenes do. On Long-WAM only the first three types do, and over
  all types neither Long-WAM nor LingBot-VA loses clearly more than in normal scenes (E7.23, E7.24).
- **Within one model the differences between types are not settled.** 20 variants per type are too few for that.
- **For Fast-WAM the task matters more than the type.** On the two tasks that put a mug on a plate it loses 90% of its successes. Language and sensor
  noise have eight of their 20 variants in these tasks, more than any other type, which explains part of their large loss. On Long-WAM and
  LingBot-VA another task loses most, the one with two moka pots.
- **A harder level does not mean more reliance.** Level 4 solves fewer episodes than level 2, but loses the same share: 33 against 32% on Fast-WAM,
  72 against 70% on Faster-WAM.

Two earlier results on the same variants add to this:

- **Which part of the future is needed** (Fast-WAM on drawn futures, 40 episodes per type, [experiment 7](../e1_e3_future_edits/7_arm_or_objects)). Deleting
  the arm costs most on camera changes, 40 points [22.5, 57.5], and the types differ (p 0.009, inside each task 0.015). Letting the arm drift
  3 cm costs 5 to 30 points, and there the types do not differ clearly (p 0.36).
- **Where the failures come from** ([experiment 6](../e1_e3_future_edits/6_normal_view), the four types that only change the look). Fast-WAM fails mostly on the side that acts. On
  background and camera changes it needs the normal view on both sides. LingBot-VA fails in its imagination, clearly on camera changes.

## What it does not show

- The analysis was written after E7's results were known, so it is exploratory, and the p values in the third table are not corrected for
  the number of tests. The grouping of the first three types was chosen after seeing the table.
- The four models saw the same 140 variants. Their agreement is about these variants, and other variants of a type could behave differently.
- Long-WAM and LingBot-VA are counts from the Results Log (E7_details, E7.23 and E7.24), so their rows have no intervals. On LingBot-VA the loss is no larger
  than its control overall.
- On Faster-WAM the types do differ in points lost (p 0.018). That follows from the start: background solves only 30% with the future and can lose no more than that.
- LIBERO-Plus writes the name of the variant into the instruction of every type except language, which rewords it ("... table 19", "... view 0 0 100 0 0 initstate 43").
  So every type also changes the text. This alone does not explain the order: robot start has the same long ending as noise and camera, and loses little.
- Covered are the look of the scene, the camera, the layout of the objects, the start of the robot and the wording. New objects, new combinations, new tasks and
  other physics are not in this benchmark.
- The reference with little training data is missing. We have no checkpoint that was trained on less data.

## Files

- `analyze.py` recomputes everything from the saved episodes and checks the totals against E7's. Run it from any folder. It takes about 15 seconds.
- `results.json` holds every number above and more.
