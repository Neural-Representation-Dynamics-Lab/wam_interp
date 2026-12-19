# LB1 · Does LingBot-VA follow a future we write for it?

**32 initial states · 8 LIBERO-10 tasks · 2 action seeds · 768 open-loop chunks · LingBot-VA libero-long**

**Does it follow a scripted future?** Yes. When the first chunk's video is replaced by a simulator render of a scripted approach to one of two objects, the 12 executed actions separate 0.81 [0.79, 0.83] as far as the two scripted runs do.

**Does it read a slowed clip by its speed?** Not shown. A clip that shows the run at half the rate is followed less (0.58 [0.56, 0.60] lower), but it also shows less distance. The executed ratio, slowed over as rendered, is 0.28 [0.25, 0.31]; the slowed clip shows 0.28 [0.26, 0.31] of the scripted separation. The chunk goes as far as the clip shows, start by start (r = 0.97).

**Does lighting matter?** Dimming the observation and the future together changes the follow by -0.023 [-0.031, -0.017], inside the pre-set band of +-0.05. The change comes from the dimmed future. Dimming only the observation does nothing under a scripted clip, so the 2 x 2 shows no mismatch effect (-0.005 [-0.012, 0.001]).

![Setup](figures/lb1_setup.png)

![Follow per clip](figures/lb1_follow.png)

| Clip (first chunk, 13 frames) | Follow [95% CI] | Contrast [95% CI] | Tasks with the sign of the mean |
|---|---|---|---|
| As rendered | 0.81 [0.79, 0.83] | gate, > 0.05 | 8/8 |
| Slowed (frames at steps s // 2) | 0.23 [0.20, 0.26] | as rendered - slowed 0.58 [0.56, 0.60] | 8/8 |
| Future dimmed x0.5 (frames 1-12) | 0.77 [0.76, 0.79] | future dimmed - as rendered -0.036 [-0.045, -0.028] | not tested |
| Observation dimmed x0.5 | 0.81 [0.80, 0.83] | observation dimmed - as rendered 0.003 [-0.004, 0.009] | not tested |
| Both dimmed x0.5 | 0.79 [0.76, 0.80] | both - as rendered -0.023 [-0.031, -0.017] | 8/8 |
| Mismatch (2 x 2 interaction) | | -0.005 [-0.012, 0.001] | 4/8 |

**Method.** Follow = (executed shift under object B's clip - under object A's clip) / (the same for the two scripted runs), along the tabletop axis from A to B, after 12 controls, mean over the two action seeds. The clip replaces the clean video input of the first chunk, so the action stream's keys and values come from it. Frame 0 is the policy's own observation. Raw scale: the scripted runs separate 10.4 cm [8.3, 12.0]; the executed chunks 8.4 cm [6.7, 9.6]. 95% percentile intervals from 10,000 resamples of tasks with their starts. Task counts use an exact sign-flip test over the 8 task means (after the fact; 8/8 gives p = 0.0078, the lowest possible).

**Render validity.** LB1 has no roundtrip arm and no render of the model's own plan. Every contrast compares two renders built the same way. On this checkpoint, a render of the model's own chunk moves its action 4.4 times as far as its own decoded future does ([lingbot_e7_validity](../lingbot_e7_validity/summary.json)).

**Limits.** First chunk only, open loop, ID starts only. Speed is not separated from distance here (see [scripted_timing_tm](../scripted_timing_tm/README.md)). The two action seeds give near-identical chunks. The figure's frames are E7's render of the same scripted run (task 0, initial state 0), taken from [fastwam_e7_scripted_future](../fastwam_e7_scripted_future/checks/task0_state0).

Files: `numbers/lb1.json` (the pre-registered read), `numbers/lb1_extra.json` (raw separations, slowed-clip ratio against the shown distance, sign-flip and leave-one-task-out checks, recomputed from the same runs), `figures.py` (rebuilds `figures/`).
