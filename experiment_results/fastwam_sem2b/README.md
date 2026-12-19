# Does Fast-WAM's action model need the target object in its future, and does it read the arm's colour?

**32 initial states · 8 LIBERO-10 tasks · 2 action seeds · 13 render-edit cells · Fast-WAM Optional IDM**

- **The target object does not need to be in the future frames.** Erasing it from the scripted future only changes how far the chunk follows the future by -0.033 [-0.048, -0.019] of the object separation, inside the ±0.05 equivalence band.
- **Objects in the present frame pull the action.** Erasing the target from the present lowers the follow-through and erasing the other object raises it, whether or not the future is edited. The pre-registered consistent-removal contrast, -0.191 [-0.280, -0.106], measures this present-frame pull, not a need for the target in the future.
- **A mild red tint on the arm changes the action no more than the same tint on an equal patch of scene:** +0.020 [+0.009, +0.031].
- **No mismatch effect for either edit:** -0.015 [-0.023, -0.005] for removal and -0.010 [-0.014, -0.005] for the tint.

![Result](figures/sem2b_result.png)

| Pre-registered primary | Value [95% CI] | Verdict (SESOI 0.05) | Prediction |
|---|---|---|---|
| N1 consistent: C = O1F1(target removed) - O1F1(other removed) | -0.191 [-0.280, -0.106] | outside: changes the action (see above for what it measures) | inside ±0.05: missed |
| N1 mismatch: M(target) - M(other) | -0.015 [-0.023, -0.005] | no mismatch effect | about 0 or below: held |
| N2 consistent: C = O1F1(arm tint) - O1F1(scene tint) | +0.020 [+0.009, +0.031] | ignores the arm tint | inside ±0.05: held |
| N2 mismatch: M(arm) - M(scene) | -0.010 [-0.014, -0.005] | no mismatch effect | below -0.05: missed |

M(x) = mean(O0F1x, O1F0x) - mean(O0F0, O1F1x). O = present (frame 0), F = future (frames 1-8); 1 = edited. Four primaries, each read at 95% with no multiplicity correction.

## Setup

- Model: Fast-WAM Optional IDM (`yuanty/fastwam` at revision `8eaceeb24c3cc92ff2a9c9a9d266a4941b836705`, `libero_optional_idm_2cam224.pt`), condition `idm`, bf16, 10 inference steps, on NVIDIA GB10 GPUs (one GPU type for the whole sample).
- Future pathway: a scripted simulator render replaces the model's generated future, as in the E7 scripted-future protocol (`experiment_results/fastwam_e7_scripted_future`): after 30 warm-up steps, one 32-control chunk from the same restored state, with a nine-frame two-camera clip of the arm approaching the first (clip A) or second (clip B) object of a fixed pair.
- N1 edit: the frame re-rendered with every geom of one pair object hidden (the table and anything behind show through). Each clip's target is the object it approaches.
- N2 edit: multiply by (1.0, 0.6, 0.6) on the robot and gripper pixels (arm), or on an equal number of scene pixels in a fixed compact patch at the mirror of the frame-0 arm centroid (control).
- O1 cells edit the policy's observation too, with a fresh anchor latent from inference on the edited observation.
- Starts: the 32 of 50 LIBERO-10 ID starts that the E7 run used (tasks 2 and 8 have none). Action seeds 0 and 1. Every cell is paired on start and seed.
- Measure: toward = endpoint shift after the chunk along the tabletop axis from the first to the second object, as a share of their separation (0.13 to 0.30 m), for clip B minus clip A; mean over the two seeds. The unedited toward is 0.773, 0.182 m (E7 `summary.json`).
- Interval: 95% percentile bootstrap over tasks, each task's starts kept together, 10,000 draws.
- The primaries, SESOI and predictions were fixed on 2026-12-11 before any SEM2b code was written. The reproduction check (same 32 starts; unedited toward 0.7733 vs E7's 0.7731) passed.

## Render checks

Run on the same 32 starts before any model output, and again on the GPU renders: every edit leaves physics and the native render unchanged; each pair object is visible at frame 0 at every start; the arm is visible in every agentview frame; the control patch has the arm's pixel count at every frame and does not overlap the robot or the pair objects; no robot pixel farther than 1 px from a removed object changes.

## Files

- `numbers/sem2b.json`: the reader's output. The reader printed this JSON to a text log and no separate file was saved; this file is that output, unchanged, renamed to `.json`.
- `numbers/sem2b_derived.json`: single-edit differences from the unedited cell, computed from point estimates in `sem2b.json` (no intervals).
- `figures.py` rebuilds `figures/sem2b_result.png` (`python figures.py --out DIR`). No frames from this run are on hand, so there is no setup picture.
- Code: `scripts/sem1_scripted_edits.py --sem2b` (runner), `src/experiments/simulator_edits.py` (edits), `scripts/sem2b_render_check.py` (render checks), `scripts/sem2b_read.py` (reader).

Limits: one model, one chunk per start (not closed-loop success), ID starts only, one tint strength, four uncorrected primaries. The future is a simulator render; edits are compared with the unedited render, not with the model's own generated future.
