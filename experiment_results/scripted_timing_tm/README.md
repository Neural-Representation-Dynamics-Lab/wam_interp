# TM1 and TM2 · Do explicit-video policies follow when the future moves, not only how far?

**32 initial states · 8 LIBERO-10 tasks · 2 action seeds · 2 models (LingBot-VA, Fast-WAM IDM) · open-loop first chunk**

**Do they read timing?** Yes, both. Three clips show the same scripted run and end at the same place. "Early" gets there by the middle frame and holds; "late" holds the first frame until the middle, then moves. At the middle control step the arm is far ahead under early and has barely moved under late: tau = 0.51 [0.48, 0.54] for LingBot-VA and 0.48 [0.42, 0.54] for Fast-WAM IDM (pre-set band +-0.10).

**Do they differ?** Yes, after a fast future stops. LingBot-VA keeps moving through the hold and ends where the normal clip ends (+0.044 [0.016, 0.068]). Fast-WAM IDM stops when the clip holds and ends short (-0.30 [-0.36, -0.24]).

**Why does late end short in both?** The late move starts half a chunk later and the chunk ends first. Over its moving steps the late arm covers about what early covered in the same number of steps: -0.034 [-0.052, -0.018] (LingBot-VA) and 0.014 [-0.023, 0.059] (Fast-WAM IDM) of the scripted separation.

![Clips](figures/tm_clips.png)

![Separation over the chunk](figures/tm_separation.png)

| | LingBot-VA (TM1) | Fast-WAM IDM (TM2) |
|---|---|---|
| Chunk, frames | 12 controls, 13 frames at steps 0-12 | 32 controls, 9 frames at steps 0, 4, ..., 32 |
| Gate: normal at chunk end | 0.81 [0.79, 0.83] | 0.77 [0.75, 0.81] |
| Early at midpoint | 0.51 [0.48, 0.53] | 0.53 [0.45, 0.62] |
| Late at midpoint | -0.002 [-0.003, -0.001] | 0.055 [0.013, 0.090] |
| **tau = early - late at midpoint** | **0.51 [0.48, 0.54]**, 8/8 tasks | **0.48 [0.42, 0.54]**, 8/8 tasks |
| E = early - normal at end | 0.044 [0.016, 0.068] | -0.30 [-0.36, -0.24] |
| L = late - normal at end | -0.34 [-0.36, -0.32] | -0.17 [-0.25, -0.10] |
| Raw: scripted / normal executed separation | 10.4 / 8.4 cm | 23.6 / 18.2 cm |

**Method.** Separation at step t = (executed shift under object B's clip - under object A's clip) along the tabletop axis from A to B, mean over two action seeds, divided by the scripted runs' separation at the chunk's end. All clips start at the observation and end on the same scripted frame. LingBot-VA: the clip replaces the first chunk's clean video input. Fast-WAM IDM: the clip is encoded and replaces the generated future latents. 95% percentile intervals from 10,000 resamples of tasks with their starts. Task counts use an exact sign-flip test over the 8 task means (after the fact; 8/8 gives p = 0.0078, the lowest possible).

**Render validity.** Neither study has a roundtrip arm or a render of the model's own plan. All three clips are the same rendered frames in a different order, so a render offset they share cannot by itself produce tau. On these checkpoints a render of the model's own chunk moves the action 4.4 times (LingBot-VA, [lingbot_e7_validity](../lingbot_e7_validity/summary.json)) and 2.6 times (Fast-WAM IDM, [fastwam_e7_validity](../fastwam_e7_validity/summary.json)) as far as the model's own decoded future, on ID.

**Limits.** First chunk only, open loop, ID starts only. Timing resolution is coarse: LingBot-VA's 13 frames become 4 latent frames and Fast-WAM's 9 become 3. Under Fast-WAM's late clip the arm is not still during the hold (up to 4.4 mm per step, against at most 0.2 mm for LingBot-VA). L for Fast-WAM sits on the band edge: over 100 bootstrap seeds, 65 would read it as inconclusive. The figure's frames are E7's render of one scripted run (task 0, initial state 0), shown as TM2's clips; TM1 uses the same run at every control step.

Files: `numbers/tm1.json`, `numbers/tm2.json` (the pre-registered reads), `numbers/tm_extra.json` (full separation curves, speeds, raw separations, sign-flip and leave-one-task-out checks, recomputed from the same runs), `figures.py` (rebuilds `figures/`).
