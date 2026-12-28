# E1/E3 protocol, part 6: the same motion with and without the change of look, the rest

Written on 27 December 2026, after the results of part 5 and before any model of this part ran. Part 5 ran this experiment for Fast-WAM and
OpenWAM on light and camera changes. This part adds what was left out, so that all three models have all four kinds of change of run 2.
Conditions, scenes, seeds and the render of a plan are those of `PROTOCOL_5.md`. The lists are in `more.json` under `rest`.

## Question

- **LingBot-VA.** In run 2 it lost success when the scene looked different (76.9% against 93.1% with the normal view on both sides), and it
  got it back when only its imagination saw the normal view (95.6%). So its video fails. Does that video show a wrong motion, or is it the
  changed look of the video? Here the motion is right in every condition.
- **Fast-WAM and OpenWAM.** Does a clash between the looks of video and live view also cost success on background and noise changes?

## Episodes

| Model | Kinds of change | Scenes | Seeds | Episodes (four conditions) |
|---|---|---|---|---|
| LingBot-VA | light, background, noise, camera | 80 | 42, 43 | 640 |
| Fast-WAM | background, noise | 40 | 42 to 46 | 800 |
| OpenWAM | background, noise | 40 | 42, 43 | 320 |

These are the episodes of run 2. The first seed runs first, with the kinds of change taking turns, so an early stop leaves a complete
smaller experiment.

## LingBot-VA's memory

LingBot-VA remembers its episode. Its plan always comes from a memory in which everything looked normal, its actions from one in which
everything looked like the live view. Where these two differ it has both, as in run 2, and both are told what was really done. Its drawn
video continues the episode so far in the look of the video.

## Sensor noise

The normal look has no noise, in the drawn video as in the live view. The changed look gets the noise of the variant, drawn anew for every
frame.

## Analysis

As in part 5: the seeds of a scene are averaged, then 10,000 resamples of tasks and of the scenes inside them, 95% intervals.

- **Mismatch** = (`video_normal` + `live_normal` - `changed` - `normal`) / 2
- **Changed look** = `changed` - `normal`
- **Right motion** = `changed` here - `both_shifted` in run 2, where the policy acts on its own video. Same episodes, changed look on both sides

Main tests, corrected together (Holm):

- LingBot-VA: these three, over all four kinds together. Its loss in run 2 was clear there, and of the single kinds only on camera. The
  single kinds are reported with intervals and without a verdict.
- Fast-WAM and OpenWAM: mismatch and changed look, for background and for noise, four tests per model. The four tests of part 5 stay as they
  are. Right motion is reported without a verdict.

| Result | Verdict |
|---|---|
| corrected p < 0.05, below 0 | costs success |
| corrected p < 0.05, above 0 | raises success |
| otherwise, lower end above -10 points | costs less than 10 points |
| otherwise | not settled |

How we will read LingBot-VA:

| Right motion | Changed look | Reading |
|---|---|---|
| raises success | costs less than 10 points | its own video showed a wrong motion |
| does not raise it | costs success | the look of the video is the problem |
| raises success | costs success | both |
| anything else | | not settled |

## What this does not show

The limits of part 5 hold here too. In addition, `right motion` compares a drawn video with an imagined one. How much that alone changes can
be seen where nothing looks different: `normal` here against `both_normal` in run 2.

## Checks

Before the episodes of a model start, on its real weights and one scene per kind of change (LingBot-VA: noise and camera): those of part 5.
For LingBot-VA also: in a scene without any change, the way with two memories gives the same path as the way with one (at most 0.001 apart).
