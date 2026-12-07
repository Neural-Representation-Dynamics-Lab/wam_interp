# E7 arm A checks: distance zero, roundtrip, time offset, call level, results 11-29 13:00 KST

Setup and measures as in PROTOCOL.md, fixed before these episodes. All runs from 4e747d9 (feat/e7-rescue-checks),
clean, every report complete. Numbers from summary.json (analyze_checks.py). Action differences are the mean
absolute difference between the executed and the normal chunk over the 10 executed steps, in the model's action
space.

Checks: --future native reproduced the normal run bitwise on the three seed 42 episodes (207, 721, 1652). In
every source condition the first call is at distance 0, and under roundtrip the anchor error is 0 at every call.
The arm A rerun repeats the first run in all 245 episodes: same outcomes (118/245), actions, simulator states and
per-call match distance and latent difference. So the call-level analysis describes the same episodes as #27.

## Source episodes (49, one per variant, each on its source seed)

Without intervention all 49 succeed, since each repeats its source rollout.

| condition | successes | 95% Wilson | median executed difference |
|---|---|---|---|
| rollout, offset 0 | 19/49 | 0.26 to 0.53 | 0.065 |
| roundtrip | 32/49 | 0.51 to 0.77 | 0.006 |

Exact McNemar, rollout against roundtrip: 2 episodes succeed only under rollout, 15 only under roundtrip,
p = 0.0023. The rendered real future breaks more of these episodes than Fast-WAM's own future after the same
decode and encode path, and moves the executed actions about ten times as much. The pipeline alone still breaks
17 of 49.

Dose-response over the time offset of the source future, descriptive:

| offset (steps) | -8 | -4 | 0 | +4 | +8 |
|---|---|---|---|---|---|
| successes | 14/49 | 24/49 | 19/49 | 14/49 | 8/49 |
| median executed difference | 0.131 | 0.085 | 0.065 | 0.087 | 0.115 |

The action difference is smallest at offset 0 and grows in both directions. Success falls with the offset ahead
of the arm (+4, +8) and two frames behind (-8), but is highest one frame behind (-4), with intervals that
overlap offset 0 (-4: 0.36 to 0.63).

## Call level

Spearman correlation between match distance and the executed difference, 95% interval from resampling variants
(10,000 draws), and the median executed difference by distance bin:

| episodes | calls | Spearman | 95% interval | 0 to 1 cm | 1 to 2.4 cm | 2.4 to 5 cm | above 5 cm |
|---|---|---|---|---|---|---|---|
| arm A rerun (245) | 12,851 | 0.45 | 0.34 to 0.56 | 0.038 | 0.065 | 0.089 | 0.108 |
| source, rollout | 2,710 | 0.41 | 0.27 to 0.55 | 0.038 | 0.066 | 0.085 | 0.091 |
| source, roundtrip | 2,246 | 0.26 | 0.14 to 0.38 | 0.006 | 0.006 | 0.007 | 0.007 |

Calls per bin in the rerun: 3,103, 4,997, 2,851 and 1,900. Under rollout the executed chunk moves further from
the normal chunk as the match gets worse, by a factor of 2.9 from the first bin to the last in the rerun and 2.4
on the source episodes. Within 1 cm it still moves about seven times as much as under roundtrip.

The roundtrip calls also show a positive correlation, although their future does not come from the source. So
some of the distance correlation tracks something else that changes with distance, not only the mismatch of the
source future. Across the bins the roundtrip difference grows by a factor of 1.3 (0.0056 to 0.0073).

## Caveats

- These are the episodes each source came from, picked because they succeeded. Any perturbation may move them back
  toward the variant's usual rate: on the evaluation seeds normal succeeds on 143/245 (0.58) of these variants.
  Roundtrip (0.65) is near that rate and rollout (0.39) below it. This is a reading, not something these runs
  test.
- One source rollout per variant, and one episode per variant per condition.
- Time offsets only. Shifting positions would need moving the arm and objects in the scene copy.

Source-episode results by factor are in summary.json (source_by_factor). Most cells are below 10 episodes.

## Files

The report JSONs are as the runner wrote them, with the paths of the machine they ran on. The rollouts (actions and
simulator states of every episode) are not in the repo; where the analysis compares rollouts, it ran with them and
the result is in summary.json. PROTOCOL.md was fixed before the runs and is kept as it was, so its paths name the
working folders: explore/e7_checks is fastwam_e7_checks here, e7_armB fastwam_e7_unperturbed, e7_branch
fastwam_e7_branch, e7_validity fastwam_e7_validity, e7_imagined fastwam_e7_imagined, e7_matched fastwam_e7_matched,
e7_firstframe fastwam_e7_first_frame, e7_lingbot lingbot_e7_validity, e7_longwam longwam_e7_validity, e7_rescue
fastwam_e7_rescue, and e7_fastwam the normal runs in fastwam_e7_normal, fastwam_e7_seeds and fastwam_e7_rescue/normal.
feat/e7-rescue-checks, named here and in PROTOCOL.md, was a working branch and was not pushed; its commits are in
#34.
