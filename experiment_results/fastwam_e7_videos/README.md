# E7 P2: imagined futures next to the arm A clips, 12-05 KST (descriptive)

Mannes's P2 (12-04): look at a couple of natively imagined futures against the arm A render videos and see whether
anything stands out. Nothing here was fixed in advance.

## Films

Fast-WAM Optional IDM, bdc8ec6, three seed 42 source episodes (film.py): variants 207 (Background
Textures) and 721 (Camera Viewpoints), where arm A fails and the roundtrip succeeds, and 305 (Robot Initial
States), where both succeed. Each is followed along the normal episode (videos/native) and along the arm A episode
(videos/rollout). Both passes repeat the earlier runs bitwise (native 3/3, arm A 1/3).

Per episode: an mp4 with every call's nine frames, the decoded generated future above the clip arm A gives at that
call; a png with four calls spread over the episode; a json with the frame differences.

Mean absolute difference between the imagined frames and the arm A clip (uint8 levels, mean over calls):

| episode | calls | frame 1 | frame 8 |
|---|---|---|---|
| normal, 207 | 22 | 5.9 | 18.2 |
| normal, 721 | 29 | 7.8 | 17.4 |
| normal, 305 | 26 | 5.0 | 11.2 |
| arm A, 207 (fails) | 70 | 13.0 | 17.5 |
| arm A, 721 (fails) | 70 | 10.2 | 13.8 |
| arm A, 305 (succeeds) | 26 | 8.2 | 13.1 |

Along the normal episodes the two are closest at the first frame and drift apart over the horizon.

## What stands out: the clip after the source has ended

Arm A shows, at live step t, the source rollout's frames from t on, and holds the source's last state once the
source runs out. The sources of 207 and 721 end after 217 and 287 policy steps. Their arm A episodes run to 700,
and from then on every call's clip is the same still image of the finished task (calls 23, 46 and 69 in
videos/rollout/seed42_207.png), while the live arm stays about where it is.

Over all 49 arm A source episodes, from the saved simulator states (after_source_end.py, after_source_end.json),
with the roundtrip run on the same episodes as the comparison:

| | arm A | roundtrip |
|---|---|---|
| failed episodes | 30 | 17 |
| share of a failed episode after the source's end, median (range) | 45% (16 to 69%) | 44% (16 to 67%) |
| arm joint motion per step before the source's end, median | 0.0041 rad | 0.0049 rad |
| after it | 0.0009 rad | 0.0026 rad |
| ratio after / before, median | 0.23 | 0.57 |
| failed episodes with a ratio below one half | 24 of 30 | 7 of 17 |
| arm's last pose from the source's last pose, median | 0.25 rad | 0.31 rad |
| successes that finish more than 32 steps after the source's end | 6 of 19 | 7 of 32 |

On the 15 episodes that fail under both, the ratio is 0.24 under arm A and 0.57 under the roundtrip, lower under
arm A in 11 of 15 (sign test p = 0.12).

So in a failed arm A episode almost half of the steps come after the source has ended, with a future in which
nothing moves, and over those steps the arm moves about a quarter as much as before, against more than half in the
roundtrip's failed episodes. The arm does not generally go to the source's last pose (within 0.07 rad in 5 of 30),
and an episode that is behind the source can still succeed (6 of 19 successes finish more than 32 steps late).

What this does not show: why an arm A episode falls behind its source in the first place, and whether the still
future is what stops the arm. The comparison is between different sets of failed episodes except for the 15
paired ones, where it is not significant. A direct test would let the source's motion continue or hand the
episode back to the model's own future once the source has ended.

## Files

videos/ has the films (mp4), a png of four calls per episode and the frame differences (json); runs/ has the
reports of the two passes. after_source_end.py reads the rollouts of fastwam_e7_checks/source and the source
rollouts in fastwam_e7_rescue/sources; the former are not in the repo, so it ran with them, and its output is
after_source_end.json.
