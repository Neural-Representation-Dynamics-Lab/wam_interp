# E7 intervention validity on Long-WAM (fixed 12-06 KST, after the smoke episode and before the main runs)

The Fast-WAM validity study (explore/e7_validity) on a third model, after LingBot-VA (explore/e7_lingbot): the
same episodes and the same treatment, as Mannes asked on 12-04 (P1) and confirmed on 12-05.

Question: when the future Long-WAM's action expert reads shows the trajectory its own chunk produces, does a
simulator render of it act on the action like the model's own video, and how far does decoding and encoding its
own video move the action?

Model: Efficient-Large-Model/Long-WAM-LIBERO-IDM, revision eca2710140fc0d03a2b0259db1d49d5ca60d5122, condition
idm; two 256 x 256 cameras resized to 224 x 448, chunks of 32 actions with 10 executed, 10 action steps, 30 wait
steps, 700 policy steps at most (src/models/longwam/README.md, the settings of the Fast-WAM study).

What is different on this model. The action expert never reads a clean future. Per call the model encodes 13
observed frames (48 steps of history, every fourth) into four clean latent frames, denoises two future latent
frames from noise in four steps, stopping at sigma 0.9, and denoises the actions against both. In training that
place holds the latents of the eight frames that followed, mixed with noise at sigma 0.9: 0.1 of the video and
0.9 of the noise. A replacement is therefore a clean future and a noise draw. The call's draw is the noise its
future was denoised from (the request's seed), and its own video is the clean future the generated latents hold
with that draw, (latents - 0.9 noise) / 0.1. Decoded, it is a blurred estimate of the next frames, sharp where
the scene does not move (look/, from the smoke episode).

Code: scripts/e7_longwam_validity.py on feat/e7-longwam-validity. No change under src: latents are captured and
replaced with the shared FutureAdapter. At every call, with the same history and seed:
- native: the model runs with its own future;
- rebuilt: its own video mixed with the call's noise again. This differs from the generated latents by
  rounding only (bfloat16), and gives the floor of what any replacement does to the action;
- renoise: its own video mixed with another draw (seed + 100000), which shows what the draw alone does;
- roundtrip: its own video decoded to uint8 frames after the history and encoded again, with the call's noise;
- render: a copy of the live simulator executes the native chunk for 32 steps, the states at steps 4 to 32 are
  rendered in the episode's scene with its sensor noise, and the frames are encoded after the observed history,
  with the call's noise.
Clips are noised by FutureAdapter.from_clip with the request's seed; the runner raises if that is not the clip's
clean latents with the call's noise. --execute picks the chunk the episode executes.

Not in this protocol: a render through the training video path, an imagined condition (pose search), and a
future denoised further than the model does (to sigma 0), which the action expert was not trained on.

Measures, per call:
- action deviation: mean absolute difference from the native chunk over its 10 executed actions, in the model's
  normalized action space (rebuilt, renoise, roundtrip, render);
- latent difference from the generated latents, as the action expert reads them (all four) and between the clean
  latents and the model's own video (roundtrip, render);
- frames: mean absolute difference from the decoded own video (render);
- VAE reconstruction error: the frames decoded from their own clean latents against the frames;
- frame-to-frame differences, for the decoded own video too;
and, per episode, task success.

Episodes, those of the Fast-WAM and LingBot-VA studies:
- ID: the 10 original libero_10 tasks with 5 initial states each, seed 42.
- OOD: the 49 LIBERO-Plus source episodes (explore/e7_checks/source_plain.txt and source_noise.txt, each variant
  on its source seed). They were chosen for Fast-WAM, where normal succeeds on all 49; Long-WAM's own outcome on
  them is what --execute native gives.
Runs: each set with --execute native (open loop with rebuilt, renoise, roundtrip and render; the episodes are
the model's normal ones), roundtrip and render (closed loop, the executed replacement only).

Analysis, fixed now (analyze_longwam.py, written before the runs finish):
- Open loop: per episode the median over its calls, compared over episodes by exact sign-flip (two-sided), ID
  and OOD separately. Primary, as on the other models: render against roundtrip in action deviation. On this
  model also roundtrip against rebuilt (does decoding and encoding move the action beyond rounding) and render
  against renoise (the video's content against the noise draw). Render against roundtrip also in clean latent
  difference, reconstruction error and frame-to-frame differences; medians and interquartile ranges over calls
  and over episodes for all four; the render's frame difference from the decoded own video; by task and by
  factor.
- Closed loop: successes under native, roundtrip and render with 95% Wilson intervals; roundtrip against native,
  render against native and render against roundtrip by exact McNemar on the same episodes, ID and OOD
  separately.
- Next to Fast-WAM and LingBot-VA: the same table for the three models. The action spaces are each model's own
  normalized space, so deviations are compared as the ratio of render to roundtrip within a model.

Checks:
- Smoke on the committed revision (run_smoke.sh <folder> <revision>): on variant 10 with seed 44, --execute native
  with all five replacements repeats the plain adapter's episode bitwise in actions and states, and replay (the
  generated latents written back) gives the native chunk at every call. The runner raises if replay ever changes
  the action or if two runs of a call generate different futures.
- The scene copy must render the reset state exactly as the live simulator did (checked at every reset, as in
  the Fast-WAM study).
- The closed-loop runs must cover the episodes of the native run, and every report must be complete and from
  the clean committed revision.
- Rendered frames at steps 4 and 8 against the observations the episode then reaches (mean and largest pixel
  difference per camera): reported, not a criterion; sensor-noise variants differ by their noise draw.

What was seen before fixing this. The smoke ran on the uncommitted tree on variant 10 with seed 44, which is one
of the 49 OOD episodes (smoke_dev.log, 29 calls, open loop): action deviation rebuilt 0.0011, roundtrip 0.0016,
render 0.0054, renoise 0.0079 (means over calls). Rebuilt was added to the main runs because of it: rounding
alone moves the action almost as far as the roundtrip did there. No closed-loop episode has been run.

Reading. If render is above roundtrip in action deviation (p < 0.05), a simulator render moves Long-WAM's action
further than its own decoded video does, as on Fast-WAM and LingBot-VA; the ratio says how much, and rebuilt says
how much of the roundtrip is rounding. If roundtrip is not above rebuilt, decoding and encoding its own video
does nothing to the action that rounding does not. If renoise is above render, the noise draw moves the action
more than the video's content does, and replacements on this model have to hold the draw fixed. The model's own
video is a blurred estimate and the render is sharp, so the two differ in more than their path on this model, more
than on the other two. With 50 and 49 episodes the closed loop can only show large differences and is read with
its counts; where native itself fails on most episodes of an arm, the closed loop of that arm is reported as such
and not interpreted.
