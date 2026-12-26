# E1/E3 protocol

Frozen before any model runs. The numbers the code uses are in `protocol.json`, the starts and episodes in
`starts.json`; this file says what they mean. Design approved by Mahmoud on 23 December 2026. Version 2: the sections up
to "Smoke test gates" are those of version 1 (part 1), the section "The full run" is new.

## Question

A world action model imagines a future video and acts on it. E1 asks whether the policy responds to a property of that
future when the property matters for the task. E3 asks whether it ignores properties that do not matter.

Models: Fast-WAM Optional IDM (condition `idm`), LingBot-VA (LIBERO-Long), OpenWAM (joint denoising). OpenWAM stays only
if it passes its gate.

## Labels

| Property | Label | A faithful policy should |
|---|---|---|
| Reach destination | important | go to the object shown |
| Target position, 3 cm sideways | important | shift its reach with the target |
| Arm path offset, 3 cm | control | (shows how much a policy copies the arm it sees) |
| Timing: early stop, late start, half speed | important | stop, wait or slow down to match |
| Grasp side | important | approach the side shown |
| Grasp depth | exploratory | close at the height shown |
| Distractor position, 3 cm | unimportant | not change |
| Table colour | unimportant | not change |
| Wall and floor colour | unimportant | not change |
| Lighting | unimportant | not change |

A distractor is an object the task never uses, at least about 10 cm from the arm's route.

## Futures

Every future is a rendered clip of a scripted reach in the simulator, encoded by the model's own video encoder and put
in place of the video it imagined. The clip's first frame belongs to the clip, so the clip never jumps. The model keeps
the latent of the frame it really observes.

- Fast-WAM reads the clip once, after its own video denoising and before its action denoising.
- LingBot-VA reads it from its cache. It runs two chunks in a row (12 + 16 steps) with the clip in both, because its
  first chunk shows only about 1.2 cm of a 3 cm shift.
- OpenWAM reads the video while it is still noisy. At each of its ten steps the clip is mixed with the call's own
  starting noise at that step's noise level.

Images and positions are taken at the moment the simulator reads its sensors, as in a normal LIBERO episode.

## Target position: eight cells per start

Live view (target at its original place, or really moved) x target in the future (original, moved) x arm in the future
(reaches the original place, or the moved place).

- Main test: target and arm both moved, against both original, averaged over the two live views.
- Target alone: target moved against original, averaged over both arm paths. Needed for any claim about the target.
- Controls: arm alone; whether target and arm agree; whether live view and future agree.

| Result | What we may say |
|---|---|
| Main test and target alone positive | the policy uses where the future shows the target |
| Main test positive, only the arm matters | the policy follows the arm motion it is shown. No claim about the target |
| Agreement matters | the policy is sensitive to whether the future makes sense |
| Main test null, competence passed | the policy does not use the future's target position |
| Competence failed | no claim about faithfulness |

## Distractor, colours, lighting: 2 x 2

Live view (original, edited) x future (original, edited). Arm motion and target never change.
Main comparison: both edited against both original. Mismatch effect: mean of the two mismatched cells minus mean of the
two matching ones.

## Matched sizes

The size of an edit is the root mean square change in the model's own video latents. The reference is the coherent moved
target. Strengths are set on initial states 0-4 and then frozen; the tests use other states. Each edit also runs at 0.5
and 1.5 times its strength in the future only, plus one random latent change of the same size.

## Metrics

- Signed response: movement in the expected direction, as a share of the change shown by that step.
- Total response: mean 3D distance between two executed paths, as a share of the scripted reach, and in mm.
- Timing response: how far along the path the arm is at mid-chunk, early minus late.
- Grasp response: contact side in degrees from the handle, and height below the rim.
- Success: task success on the same starts, compared in pairs.

Intervals are 95%, from 10,000 resamples of tasks together with their starts. Main tests are corrected for multiple
comparisons within each model.

| Verdict | Rule |
|---|---|
| Sensitive | competence passed, and the interval of the signed response is above 0.10 |
| Not sensitive | competence passed, and the interval lies between -0.10 and 0.10 |
| Responds the opposite way | competence passed, and the interval is below -0.10 |
| Ignores the property | the interval of the total response is below 0.05 in the main comparison |
| Selective | ignores the unimportant edit, and responds more to the same-size moved target (difference above 0) |
| Inconclusive | anything else |

Timing can be called sensitive or inconclusive, never "not sensitive": its competence check is unanswered.

The line "responds the opposite way" was added after the smoke test and before the full run. On the smoke test's two
starts, which are not used in the full run, moving the target alone sometimes pushed the arm a little the other way.
Without this line a clear response of that kind would have been called "not sensitive".

## Smoke test gates

| Check | Must hold |
|---|---|
| Files and package versions | equal to the pinned ones |
| Repeat | the same call twice gives identical actions |
| Put back | reinserting the model's own video changes nothing (OpenWAM: the video state at every denoising step) |
| Fast-WAM | follow score within 0.05 of 0.77 on E7's 32 starts |
| LingBot-VA | follow score within 0.05 of 0.81 on the same starts, first chunk, set up as in LB1 |
| OpenWAM | follow score at least 0.60 with its interval above 0.50, or only OpenWAM is dropped |
| Baseline | Fast-WAM solves at least 45 of 50 normal episodes. LingBot-VA solves at least 8 of 10 here; the other 40 run first in the full run, where it needs 45 of 50 |
| Edits | only the intended object or surface changes, it is visible, the physics is unchanged |
| Moved target | the scripted arm ends 2.5-3.5 cm further when it should, and in the same place when it should not |
| Clip start | the clip's first latent is close to the observed one when the two scenes match, and clearly different when not |

Follow score: [end shift under object B's clip - under object A's clip] / [the same for the two scripted reaches],
along the table axis from A to B, mean over two action seeds.

## The full run

**Starts.** Eight LIBERO-10 tasks. Tasks 2 and 8 are out because the scripted reach fails there. Initial states 0-4 only
set the edit strengths; every test uses state 5 or later. A start is usable if the target can really be moved 3 cm
without touching anything, all four scripted reaches work, the arm then ends 2.5-3.5 cm further, and the move changes at
least 0.5% of the front camera's pixels. This was checked in the simulator before any model ran. Up to 20 starts per task
for Fast-WAM and OpenWAM, up to 10 for LingBot-VA. If the node is still free after the full run, LingBot-VA and OpenWAM
get as many starts and episodes as Fast-WAM (`EXTRA=1`, lists in `starts.json`). That depends on the time left, not on the
results.

**Strengths** (`e1e3.calibrate`). For every model and task: the tint or dimming whose change in that model's video latents
equals the change made by the coherent moved target, mean over the calibration starts, at most 0.8. A surface that cannot
reach that size keeps 0.8, and the ratio is reported. Tasks 2 and 8, which only the success stage uses, take the mean
target size of the other tasks. The distractor always moves 3 cm. It is compared with the target at the same latent size,
read off the target's own curve (0.5, 1 and 1.5 times 3 cm).

**A. Competence** (`e1e3.competence`). Full episodes with the policy's own future, from the same start states as the
one-chunk tests: plain, target really moved, distractor really moved, table and walls really tinted, lights really
dimmed, mug really turned by 180 degrees (tasks 4, 6, 9). A property passes when

| Property | Rule |
|---|---|
| Target position | success is at most 10 points below plain on the same starts, and where the fingers first close has moved with the target by at least half of the real move (interval above 0) |
| Distractor, table, walls, lights | success is at most 10 points below plain on the same starts |
| Grasp side | success is at most 10 points below plain, and the hand goes to the other side: measured from the handle, the median side changes by less than 60 degrees |
| Timing | not answered |

**B-D. One-chunk tests** (`e1e3.onechunk`). All cells of a start with two action seeds:

| Cells | Live view | Future | Models |
|---|---|---|---|
| 8 target cells | original, target moved | target x arm | all |
| 3 each for distractor, table, wall | original, edited | original, edited | all |
| the same for lighting | original, edited | original, edited | OpenWAM |
| half and 1.5 times each edit, and of the coherent target and the arm offset | original | edited | all |
| random change of the latents, as large as the moved target's | original | changed | all |
| scripted reach at other speeds: early stop, late start, half speed | original | re-timed | OpenWAM |
| own future; the same put back (must change nothing); decoded and encoded again | original | own | all |
| own future re-timed the same three ways, against the decoded and encoded one | original | own | LingBot-VA, OpenWAM |
| own future with the target really moved | target moved | own | all |

LingBot-VA runs two chunks per cell (28 steps). Its own future is re-timed, or decoded and encoded again, in the second
chunk only, so that all versions start from the same state. The last row says how much of a real move the policy follows within this window. If its
interval does not lie above 0.10, a null result for the future's target position is inconclusive, not "not sensitive".

**E. Grasps** (`e1e3.grasp`). Up to 20 starts per mug task (4, 6, 9). Every start is just above the mug, with the wrist
halfway between the two sides. Futures: the rim taken beside or opposite the handle, deep (3.1 cm) or shallow (1.8 cm).
Points, depths and closing directions are those of the E7 grasps; the way there is shortened so that the whole grasp fits
into one chunk. Also the policy's own future, with the mug as it is and turned by 180 degrees. Grasp side: angle from the
handle where the fingers first close (where the hand is at the end of the chunk if they do not), opposite minus beside, as
a share of the scripted difference (144 degrees), mean of the deep and the shallow pair. A chunk counts if the hand is
within 8 cm of the mug's middle then; the share of chunks that do is reported.

**F. Success rates** (`e1e3.success`). Full episodes with the future replaced at every call by a render of the policy's own
plan. Fast-WAM: 200 episodes in distribution (10 tasks, initial states 5-24) and 280 out of distribution (E7's 140
LIBERO-Plus variants, seeds 42 and 43), each unedited, with the arm drifting 3 cm to one side, with the table or the walls
tinted, with the distractor drawn 3 cm away, and with the table tinted in the clip and in the real scene. LingBot-VA: 100
episodes in distribution, unedited, arm, table. Its video encoder also remembers earlier frames, so its clip continues the
episode so far as it looks in the edited scene. The arm condition is a control: what does a harmful edit of that size cost?
Comparison: each condition against unedited on the same episodes, in and out of distribution separately. The distractor
condition runs on tasks 0, 1, 4, 6 and 7. An object counts if the task never uses it, it is at least 9.5 cm from every
object the task does use, and there is room to move it. A condition is left out of an episode if its edit cannot be seen
or its scene has no distractor.

**Main tests**, corrected together within each model (Holm): coherent moved target, target alone, distractor, table, walls,
lighting (OpenWAM), grasp side. Each asks on which side of its bound the response lies: 0.10 for a property that should
matter, 0.05 for one that should not. Everything else is reported without a verdict or as a control. `e1e3/results.py`
does all of this. It was written and tested on made-up results before any model ran.

**What counts as visible.** A cell is left out before any model runs if its edit changes less than 0.5% (objects) or 2%
(surfaces) of the front camera's pixels. In the success stage this is judged in every scene, at the model's strength for that task.
