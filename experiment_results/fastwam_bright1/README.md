# Does Fast-WAM IDM imagine dark LIBERO-Plus scenes brighter than they turn out?

**94 episodes · 62 LIBERO-Plus variants (10 Light Conditions, 52 other) · 1 model · pre-registered**

**Answer.** Yes. In Light Conditions variants the imagined frame 8 control steps ahead is 10.6% brighter than the
executed frame at the same step (ratio 1.106). In the other OOD variants the ratio is close to 1 (0.994). The difference is
+0.112 [0.092, 0.132]. The video encoder round trip does not brighten frames. This is an observation: it does not show
that the brighter future causes any failure.

Brighter imagined futures were reported before (arXiv 2607.28993). This folder measures the size of the drift on one
model, with a pre-registered test. The same result is summarised in
[video_wam_correspondence](../video_wam_correspondence/README.md) section 4, which has no saved JSON.

![Imagined over executed brightness per variant](figures/brightness.png)

| Measure (imagined / executed mean intensity) | Light Conditions (10 variants) | Other OOD (52 variants) | Light minus other [95% CI] |
| --- | ---: | ---: | ---: |
| +8 steps (primary) | 1.106 | 0.994 | +0.112 [0.092, 0.132] |
| +4 steps | 1.056 | 0.996 | +0.060 [0.049, 0.071] |
| Encoder round trip of the executed frame, +8 | 0.999 | 1.001 | -0.002 [-0.004, -0.001] |

Intervals are the wider bounds of a percentile bootstrap over variants within each group (10,000 draws) and a Welch
t-interval on variant means. Group values are means of per-variant means, seeds averaged.

## Setup

- Model: Fast-WAM with the optional inverse-dynamics model,
  [yuanty/fastwam](https://huggingface.co/yuanty/fastwam/tree/8eaceeb24c3cc92ff2a9c9a9d266a4941b836705)
  `libero_optional_idm_2cam224.pt`, IDM mode, 10 inference steps, horizon 32, replan every 10 steps.
- Future pathway: generated frames. The model fully denoises a 9-frame video before its inverse-dynamics head reads it.
  We decode that video with the model's Wan2.2 VAE. Frames at +4 and +8 control steps are compared with the
  simulator's agentview frame at the same step (224 px).
- Scenes: LIBERO-Plus variants of the LIBERO-10 tasks, init 0, seeds 52 and 53. Light Conditions is LIBERO-Plus's own
  lighting factor; its levels are not matched to a target darkness.
- Measure: per episode, b = mean over chunks of mean pixel intensity of the imagined frame divided by that of the
  executed frame. Per variant, b is averaged over seeds.
- Primary, fixed before any confirmatory episode was read (7 December 2026): light minus other mean of per-variant b at
  +8. Smallest effect of interest 0.03. "Present" if the lower bound exceeds 0.03. Prediction: present, about +0.10.
  Result: present; the prediction held.
- Validity checks, fixed with the primary: round-trip ratio within 0.01 of 1 for every episode (max deviation 0.003)
  and round-trip light minus other within ±0.01 (-0.002). Both passed.
- Sample: 94 of 124 recorded episodes. The 30 episodes that suggested the test were excluded. Light: 16 episodes over
  10 variants. Other: 78 episodes over 52 variants.

## Limits

One model and one benchmark. Intensity only, not colour or texture. The measure is a ratio, so a fixed brightness
offset would give a larger ratio in a darker scene; the absolute difference was not computed. How dark each light
variant is was not saved. Observational: no intervention on brightness and no link to success.

## Files

- [numbers/bright1_conf.json](numbers/bright1_conf.json): primary, secondary and validity results, and one row per
  episode (variant, factor, seed, b at +4 and +8, round trip).
- [numbers/group_means.json](numbers/group_means.json): per-group means of the per-variant values, written by
  `figures.py`.
- Reader: [bright_conf.py](../video_wam_correspondence/source/bright_conf.py) (sha256 prefix c59c6f0890b6b606), run
  with `PYTHONPATH=scripts`. Capture: `scripts/corr2_capture.py`.
- `python figures.py` rebuilds the figure and `group_means.json`.
