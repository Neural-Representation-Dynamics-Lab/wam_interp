# E7 intervention validity on LingBot-VA (fixed 12-05 KST, before any analysed episode)

The Fast-WAM validity study (explore/e7_validity) on a second model, as Mannes asked on 12-04 (P1) and confirmed
on 12-05: the same episodes and the same treatment as Fast-WAM.

Question: when the video written into LingBot-VA's cache shows the trajectory its own chunk produces, does a
simulator render of it act on the action stage like the model's own video, and how far does decoding and encoding
its own video move the action?

Model: robbyant/lingbot-va-posttrain-libero-long, revision 0e89d1e753019988aba484e8da2dc0810e264d9f, condition
video; 128 x 128 cameras, chunks of 16 actions all executed, 20 video and 50 action steps, 5 wait steps, 796
policy steps at most (src/models/lingbot_va/README.md).

Code: scripts/e7_lingbot_validity.py on feat/e7-lingbot-validity. At every call, from the same cache state and
seed:
- native: the model runs with its own video;
- roundtrip: the generated latents decoded to uint8 frames by a streaming decoder that follows the observed
  frames, and encoded again;
- render: a copy of the live simulator executes the native chunk, the state after each of its 16 steps is
  rendered in the episode's scene with its sensor noise at 128 x 128, and the frames are encoded.
The replacement latents are written at the pass that fills the video cache, through a hook in the runtime; an
episode's first chunk keeps the observation's latent as its first frame. --execute picks the chunk the episode
executes.

Not in this protocol: a render through the training video path. LingBot-VA's training frames are 128 x 128 H.264
video (x264, crf 23), so our render differs from them by that round trip alone, and on Fast-WAM the round trip
of its training video did not bring the render closer to native (explore/e7_matched). It can be added as an
amendment. An imagined condition (pose search) is not planned here either.

Measures, per call, for roundtrip and render:
- action deviation: mean absolute difference from the native chunk over its executed actions, in the model's
  normalized action space (16 actions, 12 in an episode's first chunk);
- latent difference from the generated video latents; per-channel mean and standard deviation of the latents;
- frames: mean absolute difference from the decoded native video (render);
- VAE reconstruction error: the frames decoded from their own latents against the frames;
- frame-to-frame differences, for the decoded native video too;
and, per episode, task success.

Episodes, those of the Fast-WAM study:
- ID: the 10 original libero_10 tasks with 5 initial states each, seed 42.
- OOD: the 49 LIBERO-Plus source episodes (explore/e7_checks/source_plain.txt and source_noise.txt, each variant
  on its source seed). They were chosen for Fast-WAM, where normal succeeds on all 49; LingBot-VA's own outcome on
  them is what --execute native gives.
Runs: each set with --execute native (open loop; the episodes are the model's normal ones), roundtrip and render
(closed loop, the executed replacement only).

Analysis, fixed now (analyze_lingbot.py):
- Open loop: per episode the median over its calls, render against roundtrip over episodes by exact sign-flip
  (two-sided), ID and OOD separately, in action deviation (primary), latent difference, reconstruction error
  and frame-to-frame differences; medians and interquartile ranges over calls and over episodes; the render's
  frame difference from the decoded native video; by task and by factor.
- Closed loop: successes under native, roundtrip and render with 95% Wilson intervals; roundtrip against native,
  render against native and render against roundtrip by exact McNemar on the same episodes, ID and OOD
  separately.
- Next to Fast-WAM: the same table for both models. The action spaces are each model's own normalized space,
  so deviations are compared as the ratio of render to roundtrip within a model, not across models.

Checks:
- Smoke on the committed revision (run_smoke.sh <revision>): on variant 10 with seed 44, --execute native with
  replay, roundtrip and render repeats the plain adapter's episode bitwise in actions and states, and replay
  (the generated latents written back) gives the native chunk at every call. The runner raises if replay ever
  changes the action. Passed on the uncommitted tree on 12-05 (smoke.log).
- The scene copy must render the reset state exactly as the live simulator did (checked at every reset, as in
  the Fast-WAM study).
- The closed-loop runs must cover the episodes of the native run, and every report must be complete and from
  the clean committed revision.
- Rendered frames against the observations the episode then reaches (mean and largest pixel difference per
  camera): reported, not a criterion; sensor-noise variants differ by their noise draw.

Reading. If render is above roundtrip in action deviation (p < 0.05), a simulator render moves LingBot-VA's
action further than its own decoded video does, as on Fast-WAM; the ratio of the two says how much. If not, the
render acts on this model like its own video. With 50 and 49 episodes the closed loop can only show large
differences and is read with its counts; where native itself fails on most episodes of an arm, the closed loop of
that arm is reported as such and not interpreted.
