# E1/E3 protocol, part 4: the arm or the objects

Frozen before any of its models run. Mahmoud approved it on 24 December 2026, with the frozen futures he asked for. The numbers
and lists the code uses are in `more.json`. Models, video encoding, the render of the policy's own plan and the intervals are those
of `PROTOCOL.md`.

## Question

Part 2 showed that all three policies follow the arm they see in their future and hardly react to anything else that was changed
in it. Those edits were small. Here a whole part of the future goes. Does the policy need the objects in its future, or the arm? If
it is the arm, is it the arm's motion, or its look and place?

## Futures

At every call the policy acts on a render of its own plan, as in part 2, stage F. In that render

| Name | What is changed |
|---|---|
| `no_arm` | the arm, the gripper and the robot's base are left out |
| `no_objects` | every object and fixture is left out (cabinet, stove, basket and so on). Table and walls stay |
| `arm_frozen` | the arm stays as it is at this moment, the objects move as planned. The wrist camera sits on the hand, so its view stands still too |
| `objects_frozen` | the objects stay as they are at this moment, the arm moves as planned |
| `all_frozen` | nothing moves: a still picture |

What is left out is missing from the clip's first frame on. The model always keeps the frame it really observes. LingBot-VA's clip
continues the episode so far as it looks in the edited scene. With `no_arm` the wrist camera still moves as planned and gives the
hand's motion away; `arm_frozen` closes that gap.

The three frozen futures and the unedited one form a 2 x 2:

| | Arm and objects agree | Arm and objects contradict each other |
|---|---|---|
| The arm moves | unedited | `objects_frozen` |
| The arm stands still | `all_frozen` | `arm_frozen` |

A still arm costs: mean of the upper row minus mean of the lower row. The contradiction costs: mean of the left column minus mean of
the right column.

## Full episodes (`e1e3.parts`)

| Model | Left out (two conditions) | Frozen (three conditions) | Compared with |
|---|---|---|---|
| Fast-WAM | 200 LIBERO-10 and 280 LIBERO-Plus episodes of stage F | the 200 LIBERO-10 ones | unedited, from part 2 |
| LingBot-VA | the 100 LIBERO-10 episodes of stage F | 50 of them (initial states 5-9) | unedited, from part 2 |
| OpenWAM | the 200 LIBERO-10 episodes of Fast-WAM | 100 of them (initial states 5-14) | unedited, run here |

OpenWAM also gets the arm drifting 3 cm and the tinted table, as the other two did in stage F.

An episode ends as not solved when the hand has stayed within 1 cm along every axis for 300 steps (15 seconds). In part 2 this would
have cut off 5 of 1,845 solved Fast-WAM episodes and none of LingBot-VA's. The analysis applies the same rule to the unedited
episodes of part 2.

**Main tests**, on LIBERO-10, corrected together within each model (Holm). Each asks whether the loss of success lies above or below 10
points:

| Loss | Above 10 points | Below 10 points |
|---|---|---|
| `no_objects` against unedited | the objects are needed | not needed |
| `no_arm` against unedited | the arm is needed | not needed |
| a still arm | the arm's motion is needed | not needed |
| the contradiction | it hurts | it does not hurt |

We say that the motion counts more than the contradiction only if the difference of the two losses has an interval above 0. A still
arm can also be read as "stay where you are", so `arm_frozen` and `all_frozen` are always reported next to `no_arm`. The LIBERO-Plus
episodes are reported without a verdict.

## One chunk (`e1e3.partchunk`)

Before the first touch the objects do not move, so `arm_frozen` and `all_frozen` show the same there. One-chunk tests at two points
of the policy's own normal episodes (part 2, stage A, plain) keep the two phases apart:

- `reach`: the later start of part 3, shortly before the hand first touches the target.
- `carry`: in the middle of the time between lifting the first object by 4 cm and letting it go (LingBot-VA: at the start of a
  chunk in that time).

The clip shows what the policy really did next, as it was and with each of the five edits. Two action seeds, 104 starts for Fast-WAM
and OpenWAM, 56 for LingBot-VA. We report how far the hand goes along the way the clip showed, as a share of that way, 32 steps
later or just before the target is touched or the object is let go. A start is left out if fewer than 16 steps are left at that
point or if the hand moves less than 3 cm. These numbers explain the episodes. They get no verdict.
