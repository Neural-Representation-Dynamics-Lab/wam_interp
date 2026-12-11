# E7 intervention validity (fixed 11-30 KST, before any analysed episode)

Mannes, 11-30 05:04 to 05:41 KST: before more arms that inject simulator-rendered futures, establish why the
rendered source future (arm A at distance zero, 19/49 on the source episodes) acts so differently from Fast-WAM's
own future after the decode and encode path (roundtrip, 32/49), with a small study comparing, from the same
states and seeds, the native future, the native future decoded and re-encoded, a simulator render of the same
trajectory, and that render processed to match the native pipeline.

Question: when the future shows the trajectory the model's own chunk produces, so that its content is the model's
plan, does a simulator render of it act on the action expert like the model's own future, and how do the frames
and latents differ?

Model and protocol as in explore/e7_rescue/PROTOCOL.md: Fast-WAM Optional IDM, condition idm, 10 inference
steps, 30 warm-up steps, horizon 32, replan 10, 256 px, 700 max policy steps.

Code: scripts/e7_fastwam_validity.py on feat/e7-validity (bbfb1eb). At every call, from the same state and seed:
- native: the model runs with its own generated future;
- roundtrip: the generated future decoded to uint8 frames, frame zero set to the current observation, encoded
  again (as --future roundtrip in the arm A checks);
- render: a copy of the live simulator (copy_episode_state, explore/e7_branch/clone_check_2.log) executes the
  native chunk for 32 steps, and the states at steps 4 to 32 are rendered in the episode's scene with its sensor
  noise, frame zero being the current observation.
--execute picks which chunk the episode executes.

Amendment 11-30 13:02 KST, before any ID episode was analysed: the first ID run (bbfb1eb) stopped at task 3,
initial state 1, because the scene copy rendered the reset state differently. The ID episodes reuse one environment
per task across its five initial states, and each reset places the fixed bodies (here the white cabinet and the
wine rack) anew, in the model rather than the simulator state, so the copy had them about 1 cm elsewhere. 2875a37
copies the live body positions and orientations into the scene copy at every reset; with that the reset renders are
pixel-identical. The OOD episodes use a fresh environment each, where the copy already matched, so the change
should leave them as they were; the bitwise checks against normal and the arm A roundtrip test that for the OOD
runs on either revision. The stopped ID run is kept in runs_failed/id_bbfb1eb and all ID runs are made on 2875a37.

Condition 4 (the render matched to the training pipeline) is not in this protocol. The training frames are stored
at 512x512 and resized to 224 (data.train.shape_meta of the Fast-WAM config); ours are rendered at 256x256. How the
training set stores its frames (image or compressed video) is not known here and is asked of Mannes. It will be
added as an amendment before any of its episodes.

Measures, per call, for roundtrip and render:
- action deviation: mean absolute difference from the native chunk over the 10 executed steps and the 32-step
  chunk, in the model's action space;
- latents: per-channel mean and standard deviation of the two future latent frames, for native, roundtrip and
  render; the mean absolute latent difference from the generated future;
- frames: mean absolute difference from the decoded native future, frames 1 to 8 (uint8 units);
- VAE reconstruction error: the clip decoded from its own latents against the clip, frames 1 to 8; for roundtrip
  this is the error on the model's own frames, for render on rendered frames;
- temporal consistency: mean absolute difference between consecutive frames, for the decoded native future,
  roundtrip and render;
and, per episode, task success.

Episodes:
- ID: the 10 original libero_10 tasks with 5 initial states each, seed 42 (normal: 50/50).
- OOD: the 49 source episodes of the arm A checks (each variant on its source seed; normal 49/49, arm A 19/49,
  roundtrip 32/49).
Runs: each episode set with --execute native (the open-loop measures, the episodes being the normal ones), render
and roundtrip (closed loop).

Primary measures:
- Open loop (--execute native): per call, render against roundtrip in action deviation, latent difference, VAE
  reconstruction error and frame-to-frame differences; summarised per episode (median over calls) and compared
  across episodes with the exact sign-flip test, ID and OOD separately; median and interquartile range per call.
- Closed loop: successes under render and under roundtrip with 95% Wilson intervals; exact McNemar of render
  against roundtrip on the same episodes, ID and OOD separately; on OOD also against arm A (19/49).

Descriptive: the frame difference of the render from the decoded native future by frame (how far the model's
imagined frames are from the simulated outcome of its own plan); latent statistics per channel; by task (ID) and
factor (OOD).

Checks:
- --execute native repeats the normal run: bitwise in actions and states on the 49 OOD source episodes (against
  explore/e7_fastwam/seeds), in outcome, steps and calls on the ID episodes (the ID normal run has no saved states).
- --execute roundtrip on the 49 OOD source episodes repeats the roundtrip runs of the arm A checks bitwise.
- Under --execute native the rendered frames at steps 4 and 8 are compared with the observations the live
  episode reaches there (mean and largest pixel difference per camera). A replay of variant 10's source rollout
  (11-30) found the live observation closest to the render of the same state (mean difference 0.06 to 0.39
  agentview, 0.7 to 1.6 wrist, largest pixel 110 to 171) and further from the neighbouring states, so the renders
  are not shifted by a step but are not pixel-identical to the observations either. Reported, not a pass
  criterion; Sensor Noise variants differ by their noise draw.
- The roundtrip frame difference from the decoded native future is zero for frames 1 to 8.
- Smoke on variant 10's source episode (seed 44): native and roundtrip bitwise as above, render completes.

Order: smoke; native on ID and OOD; render; roundtrip. Two lanes when no other job uses the GPU, the 5 Sensor
Noise variants as their own tasks.

Caveats fixed in advance:
- The render shows the outcome of the native chunk in the simulator, which is the trajectory the model planned
  only as far as its actions realise it.
- Frame zero is the live observation in roundtrip and render, but in the decoded native future it is the model's
  decoded anchor frame; frame-to-frame differences from frame 0 to 1 are therefore not compared.
- In closed loop the episodes diverge after the first call, so later calls are not matched across conditions.

Note 12-01 KST: the runs were stopped by hand at 11-30 13:44 KST to free the GPU for another job. The native OOD
runs of seed 42 (27 plain and 3 Sensor Noise episodes) had finished and are kept; the interrupted seed 43 run is in
runs_failed/interrupted_1130_seed43 and seeds 43 to 46 are run again from the start on 2875a37.
