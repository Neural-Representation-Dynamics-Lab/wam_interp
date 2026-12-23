# Does Fast-WAM's action model ignore lighting, or a future that does not match the present?

**32 initial states · 8 LIBERO-10 tasks · 2 action seeds · 4 lighting cells · Fast-WAM Optional IDM**

- **Lighting that is the same in the present frame and the future frames barely changes the action.** Dimming both to half brightness changes how far the chunk follows the scripted future by -0.028 [-0.035, -0.023] of the object separation, inside the ±0.05 equivalence band.
- **A future that does not continue the present is followed less.** The mismatch contrast is -0.066 [-0.078, -0.051].
- **The earlier dimming result was mostly mismatch.** Dimming the future alone, as in the earlier test (SEM1), costs -0.111 [-0.128, -0.095]. That test changed the future and broke its match with the present at the same time; this 2 x 2 separates the two.

![The four cells](figures/sem2a_cells.png)

![Result](figures/sem2a_result.png)

| Cell | Present (frame 0) | Future (frames 1-8) | toward [95% CI] |
|---|---|---|---|
| O0F0 | normal | normal | 0.773 [0.748, 0.801] |
| O0F1 | normal | x0.5 | 0.662 [0.627, 0.698] |
| O1F0 | x0.5 | normal | 0.725 [0.688, 0.759] |
| O1F1 | x0.5 | x0.5 | 0.745 [0.718, 0.775] |

| Pre-registered primary | Value [95% CI] | Verdict (SESOI 0.05) | Prediction |
|---|---|---|---|
| Consistent lighting Lc = O1F1 - O0F0 | -0.028 [-0.035, -0.023] | ignores consistent lighting | inside ±0.05: held |
| Mismatch M = mean(O0F1, O1F0) - mean(O0F0, O1F1) | -0.066 [-0.078, -0.051] | followed less | about -0.1: same sign, smaller |

## Setup

- Model: Fast-WAM Optional IDM (`yuanty/fastwam` at revision `8eaceeb24c3cc92ff2a9c9a9d266a4941b836705`, `libero_optional_idm_2cam224.pt`), condition `idm`, bf16, 10 inference steps, on one NVIDIA GB10 GPU. Wan T5 and VAE loaded as the original files from Hugging Face at pinned revisions.
- Future pathway: a scripted simulator render replaces the model's generated future. The protocol is the E7 scripted-future one (`experiment_results/fastwam_e7_scripted_future`, `configs/experiments/e7_scripted_future.json`): after 30 warm-up steps, one 32-control chunk from the same restored state, with a nine-frame two-camera clip of the arm approaching the first (clip A) or the second (clip B) object of a fixed pair.
- Edit: x0.5 per pixel, rounded, on both camera views. In O1 cells the policy's observation is dimmed too, and the anchor latent comes from a fresh inference on the dimmed observation.
- Starts: the 32 of 50 LIBERO-10 ID starts that the E7 run used (tasks 2 and 8 have none). Action seeds 0 and 1. Every cell is paired on start and seed.
- Measure: toward = endpoint shift after the chunk along the tabletop axis from the first to the second object, as a share of their separation (0.13 to 0.30 m), for clip B minus clip A; mean over the two seeds per start. In metres the unedited toward is 0.182 m (E7 `summary.json`).
- Interval: 95% percentile bootstrap over tasks, each task's starts kept together, 10,000 draws.
- The primaries, SESOI and predictions were fixed on 2026-12-09 before any code was written. The reproduction check (same 32 starts; unedited toward 0.7733 vs E7's 0.7731; future-only dimming equal to the earlier SEM1 run) passed exactly.

## Files

- `numbers/sem2a.json`: the reader's output (primaries, verdicts, per-cell toward, endpoint distances in cm, seed floor, VAE latent ratios).
- `numbers/sem2a_derived.json`: 2 x 2 main effects and the drop that latent attenuation alone would predict, computed from point estimates in `sem2a.json` (no intervals).
- `figures.py` rebuilds `figures/sem2a_cells.png` and `figures/sem2a_result.png` (`python figures.py --out DIR`). `figures/frame_present.png` and `figures/frame_future.png` are two agentview frames from another closed-loop run of the same model on task 0 (steps 30 and 62), used only to show the edit; they are not frames from this run.
- Code: `scripts/sem1_scripted_edits.py --sem2a` (runner) and `scripts/sem2a_read.py` with `scripts/sem1_read.py` (reader).

Limits: one model, one chunk per start (not closed-loop success), ID starts only, and one lighting edit (x0.5). The future is a simulator render; the edits are compared with the unedited render, not with the model's own generated future.
