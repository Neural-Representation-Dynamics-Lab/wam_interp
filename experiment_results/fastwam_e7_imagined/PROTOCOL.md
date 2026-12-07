# E7 intervention validity, imagined condition (fixed 11-30 KST, before the fit check and any imagined run)

Added to explore/e7_validity/PROTOCOL.md at Mannes's request (11-30 15:22 and 17:00 KST): a simulator render
of the model's imagined future, rather than of what its chunk does in the simulator (the render condition), with
everything matched as far as possible, so that against the roundtrip only the path into the model differs and
against render only the content does.

Code: scripts/e7_fastwam_validity.py with --replacements imagined, and scripts/e7_scene_fit.py, on
feat/e7-imagined (36809c1). With the default replacements the runner is meant to do exactly what 2875a37
does. At every call, for each decoded frame 1 to 8 of the generated future, the scene copy's joint positions (arm
and fingers, the pose of each free body, each fixture joint) are searched for the state whose render without
sensor noise is closest to the frame in mean absolute difference over the paired-camera frame:
- starts: the nine states the render condition reaches (frame steps 0 to 32), the state found for the frame
  before, and that state moved on by the realized motion between the two steps; the closest renders first;
- Nelder-Mead by block (20 evaluations per dimension), on the frames shrunk by 4, then 2, then at full size; at
  each size the robot, then the other blocks that one step along a position axis already brings closer, and at
  full size the robot again; a block keeps its result only if it lowers the difference;
- a free body both fingers touch moves rigidly with the end effector while the arm is searched.
The states found are rendered with the episode's sensor noise as in render, frame zero being the current
observation. Poses can be matched; whatever else the imagined frames show (an object changing shape, appearing
or vanishing, the decoder's blur) cannot, and stays in the frame difference.

Fit check before any imagined run (explore/e7_imagined/check_fit.py): one source episode per scene from
e7_checks/source_plain.txt, four calls each, frames of the normal rollout rendered, encoded and decoded by the VAE,
and searched from the rollout 6 steps earlier with 0.03 rad of noise on each arm joint (fixed seed), so that no
start is the true state. Criteria, over all frames: median end-effector error at most 1 cm, 90th percentile at
most 3 cm, median error of the furthest-off object at most 1 cm. If it fails, no imagined runs; the result and the
search are reported instead. In development on exact renders (no VAE) of four scenes, the same setup reached a
median end-effector error of 0.34 cm (90th percentile 1.9 cm) at about 4 s per frame.

Smoke after the fit check, on variant 10's source episode (seed 44), --execute native with all three
replacements: the actions and states equal the normal run's bitwise, and the roundtrip and render records equal
those of the validity smoke (explore/e7_validity/smoke), so adding imagined changes nothing else.

Measures per call, added to those of the other conditions: per frame, the start chosen, the difference at the
start and at the end of the search, renders and seconds; how far the states found are from the render condition's
(end effector, fingers, furthest object), i.e. how far the imagined future is from what the chunk does.

Comparisons (episode medians, exact sign-flip, ID and OOD separately): imagined against roundtrip (path only),
imagined against render (content only), in action deviation, latent difference, VAE reconstruction error and
frame-to-frame differences; and the frame difference from the decoded native future, imagined against render.

Runs: which episodes, and whether closed loop as well as open loop, depend on the cost per call, which the fit
check measures; they are fixed in an amendment here before any imagined run. The search makes about 30 s per call
at the development speed, and the normal runs have 1,735 calls on the 49 OOD source episodes and 1,234 on the 50 ID
episodes.

Amendment 12-01 KST, before any imagined run. The fit check passed on 11-30 (check_fit.json: median end-effector
error 0.19 cm, 90th percentile 0.83 cm, median object error 0.06 cm, 4.0 s per frame over 28 calls in the 7 scenes
of the plain source episodes) and so did the smoke (smoke.log, 11-30 23:22 KST: native bitwise equal to the normal
run, the roundtrip and render records equal to the validity smoke over its 30 calls; the search took about 37 s per
call). Runs, on 36809c1, in run_e7_imagined.sh after the validity queue has finished:
- open loop on the 50 ID episodes (seed 42) and the 49 OOD source episodes: --execute native with all three
  replacements, so that every call carries roundtrip, render and imagined from the same state;
- closed loop on the 49 OOD source episodes: --execute imagined with the imagined replacement only, compared by
  exact McNemar with the roundtrip and render closed-loop runs of the validity study and with arm A (19/49).
The smoke showed a difference left after the search of about 11 (start about 12) against 2.2 in the fit check, so
the imagined frames hold much that poses do not reproduce; that difference is reported per call and by arm (ID,
where the scene is the training one, and OOD), and the comparisons are read with it.
