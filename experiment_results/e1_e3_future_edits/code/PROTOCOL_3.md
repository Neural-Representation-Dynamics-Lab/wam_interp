# E1/E3 protocol, part 3

Frozen before any of its models run. Mahmoud approved both runs on 24 December 2026. The numbers and lists the code uses
are in `more.json`. Models, seeds of the one-chunk tests, video encoding, intervals and the wording of the verdicts are
those of `PROTOCOL.md`.

## 1. Target position, closer to the grasp (`e1e3.late`)

**Why.** Part 2 starts its one-chunk tests where an episode starts. For LingBot-VA and OpenWAM the result for the target
alone was inconclusive. LingBot-VA's own future followed a really moved target by only 24% there, because its two chunks end
long before the hand is at the target. The protocol says that the test is then repeated from a later start. All three models
run it, so that they can be compared.

**Starts.** The policy's own normal episodes of part 2 (stage A, condition plain): up to 104 per model, eight tasks. The
recorded commands are repeated exactly from the same first state, up to a point shortly before the hand first touches the
target:

- Fast-WAM and OpenWAM: 32 steps before the last step without contact, or the start of the episode if that is later.
- LingBot-VA: the latest start of a chunk that lies at least 20 steps before that step. The model first lives through the
  recorded part of the episode, so it has the memory it would really have.

**Cells.** The same eight as in part 2: live view (target in place, or really moved 3 cm since the start of the episode) x
target in the future x arm in the future, two action seeds. The arm in the future does what the policy really did next (A0),
or goes the same way 3 cm to the side (A1, the shift grows over 16 steps). Only two runs are rendered, A0 with the target in
place and A1 with the target really moved. In both, the target is also drawn at its other place without being moved. So the
arm moves exactly alike in the two clips that differ only in the target. Also the policy's own future, with the target in
place and really moved.

**What is measured.** Where the hand is sideways, one step before the hand first touched the target in the recorded episode
(at most 32 steps after the start), as a share of the shift shown there.

**A start is left out**, before the model runs, if the hand touches the target within the first 16 steps after the start; if
the moved target is touched before the start; if the shown arm does not end 2.5-3.5 cm to the side; or if the moved target
changes less than 0.5% of the pixels in both cameras.

**Rules.** As in part 2. Main tests: target and arm together, target alone, corrected together within each model (Holm).
Sensitive: the interval lies above 0.10. Not sensitive: it lies between -0.10 and 0.10, and the policy's own future follows a
really moved target within this window (interval above 0.10). Responds the opposite way: it lies below -0.10. Anything else is
inconclusive. Also reported: the difference to the same start at the beginning of the episode.

## 2. The normal view for one side (`e1e3.views`)

**Question.** When a scene looks different, which part of the model fails: the imagined future, or the side that turns it into
actions?

**Episodes.** E7's 80 LIBERO-Plus variants that only change the look: 20 each for light, background, sensor noise and camera.
Fast-WAM: seeds 42-46 (400 episodes per condition). OpenWAM and LingBot-VA: seeds 42 and 43 (160 per condition).

**The normal view.** A second simulator holds the original scene. Before every picture it takes over where the robot and all
objects are in the changed scene at that instant, and draws them with its own table, walls, lights and camera and without
noise. In our tests it gives the pictures of the original scene to the last pixel. Every pair of scenes is opened and compared
before any model runs.

| Condition | The imagination sees | The action side sees |
|---|---|---|
| `both_shifted` | the changed scene | the changed scene |
| `imagination_normal` | the normal view | the changed scene |
| `action_normal` | the changed scene | the normal view |
| `both_normal` | the normal view | the normal view |

The model acts on its own imagined future in all four. In the two mixed conditions it is called twice at every step, with the
same seed: once with the imagination's view, then with the action side's view and the video of the first call in place of its
own. The action side's view is the frame it currently observes (LingBot-VA: also all frames it remembers).

- OpenWAM imagines and acts together. In its second call the video states of the first call are put in at every denoising step,
  and only the observed frame stays its own.
- LingBot-VA has one memory per view. Both are told what was really done.

In both mixed conditions the look jumps between the observed frame and the video. The jump is the same size in both, so
comparing the two is fair. LIBERO-Plus ends the instruction of a variant in its name ("... light 12"). It stays like that in
all four conditions, as in E7, so `both_normal` is not quite the original task.

**Light, Fast-WAM only.** Two more conditions, with the changed scene on both sides. `decoded`: its own video decoded to frames
and encoded again. `matched`: the same, with the colours of every imagined frame brought back to the frame it really observes: one
factor per colour and camera, fitted on the half of the camera's pixels that fit best.

**What is compared.** Success on the same episodes. The seeds of a scene are averaged first, then tasks and the scenes inside
them are resampled.

- Loss: `both_normal` minus `both_shifted`.
- Imagination: `imagination_normal` minus `both_shifted`. Action side: `action_normal` minus `both_shifted`. These two are the main
  tests of a model, over all 80 scenes, corrected together (Holm). They are also shown for each kind of change.

| Result | Reading |
|---|---|
| The interval of the loss does not lie above 0 | no clear loss to explain |
| Only the imagination's gain is clear, and it is clearly larger than the action side's | the imagination fails |
| Only the action side's gain is clear, and it is clearly larger | the action side fails |
| Both gains are clear | both sides fail |
| Neither is clear | one normal view does not help, it takes both |

If only one gain is clear but the two do not differ clearly, we say so. With a moved camera the two views disagree about where
the arm is, so a null result there is harder to read. The colour match helps if `matched` minus `decoded` has an interval above 0.
