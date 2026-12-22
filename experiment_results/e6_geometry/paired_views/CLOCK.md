# Checking the camera clock

We tested the first slot of task 0 before scoring any new render. The native simulator goal checks matched, but replaying the pose used for the cached conditions left a small discrepancy from the recorded camera. The gripper sensor and the goal cache do not have identical timestamps in this setup.

We compared three geometric alignments on the four recorded observations from each of five ordinary runs. We measured the largest absolute coordinate error of the gripper at each observation and the mean absolute pixel error against its original camera image. We chose the pose that best reproduced the sensors. Reader predictions and ground-truth outcomes played no role in this choice.

Direct forward dynamics use the saved integrated joint coordinates. The existing cached predicate restoration backs up one Euler position increment. For the **camera only** we now back up two increments with the available velocity. The second increment is an approximation because the earlier velocity is unavailable. We retain the original predicate clock and record the camera errors. We compare the two re-rendered appearances using identical joint coordinates and check the restored end effector and tracked object centers across appearances.

| Position offset in simulation substeps | Mean maximum gripper coordinate error | Mean absolute pixel error |
|---:|---:|---:|
| 0 | 158.61 µm | 0.2451 |
| −1 | 79.45 µm | 0.1787 |
| −2 | 0.61 µm | 0.0326 |

The [camera check](../numbers/clock_probe.json) used observations T−5, T−4, T−1 and T from one ordinary start across all five policies. These 20 images also appear in the full check. Pixel error is averaged over RGB channels on an 8-bit scale. The gripper statistic is the mean of the largest absolute error across its three coordinates, measured in micrometers. The logged errors had three decimal places in micrometers and five in pixel units.

This is an observational rendering check on existing execution states. It does not establish that a different rendering would have caused the policy to take the same actions.

## Repeat this check

With the original [study recordings and simulator environment](README.md#recompute-the-comparison), run the command below from the repository root.

```bash
bash experiment_results/e6_geometry/paired_views/render.sh idb --clock
```

The [check](clock_probe.py) reconstructs the original three poses for the 20 calibration images and compares twelve statistics to the saved file. It reads only the first ordinary assignment. It writes no new images and does not use a policy or reader. A different renderer may produce different pixel statistics.
