# Fast-WAM IDM goal reader on generated frames (exploratory)

Per goal question, a frame checker trained on real LIBERO-10 frames (DINOv2 probe or tracked-point geometry; logistic
or boosted trees; trained on real or real plus round-trip frames; 0.5 or calibrated threshold) is cross-fitted over
144 CORR2 Fast-WAM IDM episodes (20 ID, 124 LIBERO-Plus) and scored on held-out real, round-trip and generated frames.
Generated frames are scored against the simulator at the same step of the executed episode. Not certified on generated
frames (no human labels).

- `numbers/reader2.json`: per type `baseline_probe1` (the PROBE1 setting), `picked` (best variant, picked and scored on
  the same folds), `nested` (each outer fold scored with the variant picked on the other folds), and `sample` (the frames
  on the example page).
- `numbers/summary.json`: pooled numbers over the gate-passing types under nested selection.
- `figures/changed_agreement.png`: agreement on frames whose goal state changed within the chunk, real vs generated.
- `figures/example_pair.png`: one generated frame next to the real frame at the same step.
