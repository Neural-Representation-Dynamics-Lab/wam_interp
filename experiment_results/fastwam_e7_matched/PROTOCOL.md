# E7 intervention validity, condition 4: the render matched to the training pipeline (fixed 12-04 KST, before any matched run)

Mannes's fourth condition (11-30): the simulator render of what the model's chunk does, with its frames made the
way the training frames were. He settled on 12-04 that only the future frames are matched and the observed frame
stays as it is, since matching it too would change the native run. Background in
explore/e7_validity/condition4_pipeline.md.

## What is matched

The released training frames are 512 x 512, upright, stored per camera as a 20 fps AV1 video by LeRobot's
encode_video_frames (libsvtav1, yuv420p, a key frame every 2 frames, crf 30), decoded with torchcodec 0.4.0,
resized to 224 x 224 per camera with torchvision (bilinear, antialias) and put side by side. Our live observations
and every render so far are 256 x 256, resized with PIL, with no video.

Code: scripts/e7_training_frames.py and --replacements matched uncompressed in scripts/e7_fastwam_validity.py, on
feat/e7-matched (bdc8ec6, on top of feat/e7-imagined 36809c1). At every call the scene copy executes the native chunk as in
render and keeps all 32 states. A third copy of the scene, created at 512 x 512 with the same seeds, renders the
live state and those 32 states. Each camera's 33 frames are rotated upright and
- matched: written as one video with LeRobot's options through PyAV, decoded, resized with torchvision, put side
  by side and rounded to uint8;
- uncompressed: the same without the video, so that only the rendering size and the resize differ from render.
Frames 4, 8, ..., 32 become frames 1 to 8 of the clip and frame zero is the current observation, as in every
other condition.

Checked before fixing this (explore/e7_matched/check):
- PyAV 16.0.1 has the libavformat that muxed the released files (62.3.100; it bundles SVT-AV1 3.1.0) and decodes
  the four released sample videos (1,102 frames) to exactly the RGB frames torchcodec 0.4.0 gives
  (decode_compare.py), so PyAV does both steps.
- The encoder puts a key frame at every even frame as in the released files, and gives the same video for lp 1, 2,
  4 and its default, so lp=2 only limits its threads (svt_threads.py).
- A released training frame next to our frames of the same task's reset state shows the same scene, camera and
  lighting (training_look.py, training_look.png); the agentview channel means are 134.5 / 124.7 / 112.7 in the
  training frame, 136.0 / 126.4 / 114.7 for our 256 path and 135.1 / 125.3 / 113.2 through the training path.

What stays different from training, by choice or for lack of information:
- crf is not stored in the files; 30 is LeRobot's default and fits their bit rate (condition4_pipeline.md). Which
  encoder version wrote them, and whether the frames went through JPEG first, is not known.
- The eight future frames are all key frames (even frames of a video that starts at the live state). In training
  a clip falls on odd frames as often as on even ones; on the released frames encoded again the error of the two
  is the same (1.357 and 1.358 levels).
- Training does not round to uint8 after the resize. Rounding moves a value by at most half a level.
- Frame zero is the live observation (256 x 256, PIL), as decided.
- Sensor-noise variants are left out: their corruption is defined on the 256 x 256 camera image and has no place
  in the training path. That leaves 44 of the 49 OOD source episodes.

## Checks before the runs

- Reset: the 512 x 512 copy must place the arm and objects exactly as the live simulator at the reset, and its
  reset render, resized as in training, must be within RESET_GAP uint8 levels (mean absolute difference) of the
  observation; the gap is recorded per episode. RESET_GAP = 3.0, from check/reset_gap.py (reset_gap.json): over
  all 94 episodes of the study the gap is 0.55 to 1.13 on ID and 0.42 to 1.55 on OOD, and for the 20 texture and
  light variants it is 11.6 to 67.3 when the copy shows the unperturbed scene instead.
- Smoke (run_smoke.sh, check_smoke.py) on variant 10's source episode (seed 44), --execute native with roundtrip,
  render, matched and uncompressed: actions and states equal the normal run's bitwise, and the roundtrip and
  render records equal those of the validity smoke, so the third scene copy and the new conditions change nothing
  else.

## Runs (run_e7_matched.sh, two lanes)

- Open loop, the 50 ID episodes (seed 42) and the 44 OOD source episodes without sensor noise: --execute native
  with render, matched and uncompressed at every call. The roundtrip records of the same calls are taken from the
  validity native runs, after checking that native repeats them bitwise and that the render records are equal
  call by call.
- Closed loop, the same 50 and 44 episodes: --execute matched with the matched replacement only.

## Analysis, fixed now (analyze_matched.py)

Open loop, per episode as the median over its calls, compared over episodes by exact sign-flip (two-sided), ID and
OOD separately:
- primary: executed action deviation from native, matched against render;
- the same measure for matched against the roundtrip, uncompressed against render (size and resize alone) and
  matched against uncompressed (the video alone);
- the share of the render's excess over the roundtrip that matched removes, (render - matched) / (render -
  roundtrip), from the medians over episodes, as for imagined;
- secondary: chunk action deviation, latent difference from the generated future, VAE reconstruction error,
  frame-to-frame differences, and the frame error of the new frames against the render's and of the video alone.

Closed loop: successes with Wilson intervals; matched against the closed-loop render and roundtrip runs of the
validity study on the same episodes by exact McNemar, ID and OOD, and on OOD also against the imagined run and
arm A.

Reading. If matched is lower than render in executed action deviation (p < 0.05), the training path removes part
of what the render does to the action, and the share and the step it comes from (size and resize, or the video)
are reported. If it is not, the three differences matched here are not what moves the action under render. With
50 and 44 episodes the closed loop can only show large differences and is read with its counts.
