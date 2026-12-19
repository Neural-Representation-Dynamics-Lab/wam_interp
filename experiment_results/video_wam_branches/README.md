# Does the robot execute the future it sampled?

**Fast-WAM IDM · 20 LIBERO-10 episodes · 253 restored states · 4 video × 2 action seeds per state · pre-registered**

**Answer.** Yes, for Fast-WAM IDM in distribution. From one restored state, the executed outcome looks more like the
video the model sampled for it than like the videos it sampled with other seeds: crossed minus matched +84 [59, 109]
mean squared pixel difference, 95% of 506 cases positive. The video seed, not the action seed, sets where the hand
ends up: 97% [96, 98] of the endpoint variance.

![Crossed minus matched, and endpoint spread by seed](figures/branches.png)

| Measure | Value [95% CI] | Reference |
| --- | ---: | --- |
| Crossed minus matched, hand crop (primary) | +84 [59, 109] (t); [72, 97] (bootstrap) | real vs real across video seeds 198; ratio 0.43 |
| Cases with crossed > matched | 481/506 (95%) | median case +37.8 |
| Endpoint sd from video seed / action seed / residual | 0.43 / 0.07 / 0.04 px | at 224 px |
| Share of endpoint variance from the video seed | 0.97 [0.96, 0.98] | var video - var action +0.18 [0.15, 0.22] px² |

"t" is a t-interval over the 20 episodes (df 19). The bootstrap resamples episodes within task (10,000 draws).

## Setup

- Model: Fast-WAM with the optional inverse-dynamics model,
  [yuanty/fastwam](https://huggingface.co/yuanty/fastwam/tree/8eaceeb24c3cc92ff2a9c9a9d266a4941b836705)
  `libero_optional_idm_2cam224.pt`, IDM mode, 10 inference steps, horizon 32, replan every 10 steps.
- Future pathway: generated frames. The model fully denoises a 9-frame video, then its inverse-dynamics head reads it.
  The video seed sets the video noise and the action seed sets the action noise.
- Sample: LIBERO-10 tasks 0-9 × inits 3 and 4, seed 42; 20/20 episodes succeeded. At every second replan the
  simulator state is saved, and 8 branches (4 video × 2 action seeds) each run one chunk from it. Branches add no
  initial states.
- Crossed minus matched: for each state and action seed, mean squared pixel difference between the imagined and the
  executed frame at +8 steps, in a crop of side W/8 around the executed hand. Matched pairs a video with its own
  execution; crossed pairs it with the executions of the other video seeds. Averaged per episode. Under no coupling the
  expected value is 0.
- Endpoint spread: projected simulator hand position at +8 steps, per state a 4 × 2 table, two-way decomposition into
  video, action and residual variance, pooled per episode.
- Fixed before the run (6 December 2026): crossed minus matched is a primary, present if the interval excludes 0;
  prediction > 0. The endpoint split is descriptive.

## Limits

One model in distribution, all episodes successful. Hand position and a crop around it only. Crossed minus matched
cannot separate a picture-level plan from coupling inside the model. The shifted-crop control was not run on this
model. The future is the model's own sample, not an edited one. LingBot-VA's run of the same design is not in this
folder yet. The E6 release (`e6_correspondence`, `numbers/branch_comparison.json`) asks the same question on five
policies with a different reader and design.

## Files

- [numbers/idm_id_conf.json](numbers/idm_id_conf.json): crossed minus matched (bootstrap), real vs real, fraction
  positive; also the trajectory comparison of the same episodes.
- [numbers/idm_id_sens.json](numbers/idm_id_sens.json): t-intervals, median case, normalized value.
- [numbers/idm_id_varcomp.json](numbers/idm_id_varcomp.json): endpoint variance split.
- Readers: `scripts/corr2_confirm/posthoc.py` (`own_plan_image`, `c2`), `scripts/corr2_confirm/sens.py`,
  `scripts/corr2_confirm/varcomp.py`. Capture: `scripts/corr2_capture.py`.
- `python figures.py` rebuilds the figure.
