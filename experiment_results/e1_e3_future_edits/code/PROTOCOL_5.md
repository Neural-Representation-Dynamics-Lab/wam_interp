# E1/E3 protocol, part 5: the same motion with and without the change of look

Written on 26 December 2026, after the Fast-WAM and OpenWAM results of run 2 and before any model of this part ran. Mahmoud asked for it as
the fallback of run 2 and approved it for light and camera. `more.json` holds the lists. Models, seeds, scenes, the normal view and
the render of a plan are those of `PROTOCOL.md` and `PROTOCOL_3.md`.

## Question

In run 2, showing the normal view to one side only sometimes made things much worse. Fast-WAM solved 80% of the light episodes, but 30%
when only its imagination saw the normal view. OpenWAM did the same on camera changes with either side. Two things differ there at once: the video
looks different from the live view, and the model may imagine another motion. Here the motion is the same in all conditions.

## Conditions

At every call the policy first makes a plan from the scene's normal look. The simulator carries that plan out, draws it, and puts
everything back. The policy then acts on the drawn video. Only the look of the video and of the live view changes:

| | Live view changed | Live view normal |
|---|---|---|
| **Video changed** | `changed` | `live_normal` |
| **Video normal** | `video_normal` | `normal` |

Fast-WAM's video starts with the first frame of its own look, as in run 2. OpenWAM always keeps the frame it really observes.

E7's 20 light and 20 camera variants, the episodes of run 2. Fast-WAM with seeds 42 to 46 (800 episodes), OpenWAM with 42 and 43 (320).
The first seed runs first.

## Analysis

Seeds of a scene are averaged first. Then 10,000 resamples of tasks and of the scenes inside them, 95% intervals.

- **Mismatch** = (`video_normal` + `live_normal` - `changed` - `normal`) / 2: what it costs that video and live view look different.
- **Changed look** = `changed` - `normal`: what the look costs when both sides see it and the motion is right.

These two for light and for camera are the four main tests of a model, corrected together (Holm).

| Result | Verdict |
|---|---|
| corrected p < 0.05, below 0 | costs success |
| corrected p < 0.05, above 0 | raises success |
| otherwise, lower end above -10 points | costs less than 10 points |
| otherwise | not settled |

The same mismatch is worked out from run 2, where the policy acts on its own video. If it costs success in both, the clash of the two
looks is enough to explain run 2. If only in run 2, it is what the model imagines.

## What this does not show

- The plan comes from the normal look, so `changed` is not normal operation. It asks whether the policy can act in the changed look
  once its video shows the right motion.
- A drawn video is not the model's own. `normal` shows what that alone costs, compared with run 2's normal view on both sides.
- LIBERO-Plus ends the instruction of every variant in its name. It is the same in all four conditions.
- 20 scenes per kind of change: only large effects can be settled.

## Checks

Before the episodes of a model start, on its real weights and one scene of each kind: the plan of the first call is the same in all four
conditions, the two looks of the video differ, and `normal` gives the same path as the original scene in which the policy acts on a
render of its own plan (at most 0.001 apart).
