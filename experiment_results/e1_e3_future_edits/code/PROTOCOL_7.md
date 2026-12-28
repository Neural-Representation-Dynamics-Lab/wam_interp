# E1/E3 protocol, part 7: is it the mismatch, or does the video look too much like training?

Written on 28 December 2026, after the results of part 5 and before any model of this part ran. Mannes asked for this test.

## Question

In part 5, Fast-WAM solved 92% of the light episodes when video and live view both had the variant's light, and 27% when the video had
normal light instead. The motion was right in both. There are two explanations:

- **Mismatch.** The video looks different from the live view.
- **Training look.** The video looks like the training scenes instead of the changed scene. ST-WAM describes such videos.

In that condition both are true. The opposite case of part 5 (dark video, normal live view) cost nothing: 95% against 94%. So part 5 cannot
separate the two for light, and it speaks against a mismatch in every direction being harmful.

## Conditions

Fast-WAM, the 20 light variants of run 2, seeds 42 to 46, eight conditions: 800 episodes. All 20 variants are darker than the normal scene. One
step of brightness is the variant's mean brightness divided by the normal scene's, per camera, measured in the first picture (never below 0.4).
Pictures are multiplied or divided by it. The motion is the policy's own plan from the normal look, as in part 5.

| Condition | Video | Live view |
|---|---|---|
| matched | dark | dark |
| brighter_video | one step up | dark |
| darker_video | one step down | dark |
| darker_live | dark | one step down |
| both_darker | one step down | one step down |
| normal | normal | normal |
| beyond_normal | one step up | normal |
| both_brighter | one step up | one step up |

## Main tests

Success under the mismatch, minus the mean of the conditions without a mismatch that share its video or its live view. Seeds are averaged per
scene, then 10,000 resamples of tasks and scenes, 95% intervals. The four tests are corrected together (Holm).

1. brighter_video - matched. Brightness alone should bring the failure of part 5 back. If not, the rest says little about it
2. **darker_video** - mean(matched, both_darker). A mismatch away from training
3. darker_live - mean(matched, both_darker). The video is brighter than the live view, but still dark
4. **beyond_normal** - mean(normal, both_brighter). The video is brighter than the live view and away from training

Verdicts as in part 5: "costs success", "raises success", "costs less than 10 points", "not settled".

## How we will read it

This needs test 1 to cost success.

| Test 2 | Test 4 | Reading |
|---|---|---|
| costs success | costs success | the mismatch itself hurts, in both directions |
| costs less than 10 points | costs success | a video brighter than the live view hurts, whether it looks like training or not |
| costs success | costs less than 10 points | a mismatch away from training hurts in a dark scene |
| costs less than 10 points | costs less than 10 points | the mismatch alone does not explain it. It fits the training look |
| anything else | | not settled |

Test 3 helps to read this. If it costs success, a video does not have to have normal light to hurt.

## Limits

- One model, one kind of change. Brightness of the whole picture, not shadows.
- Bright pictures are cut off at white. Each episode notes the share. `both_brighter` shows what this costs without a mismatch.
- A step down changes the pixels less than a step up, because the factor is the same.

## Check before the episodes start

On the real weights, one light scene, two calls per condition: the motion is the same in all eight, the brightness goes the way it should, and
`matched` and `normal` give the paths of part 5's `changed` and `normal` (at most 0.001 apart).
