# 9. Only the brightness: the mismatch, or a video that looks too much like training?

## The experiment

In experiment 8 Fast-WAM solved 92% of the light episodes when video and live view were both dark, and 27% when the video had normal light. There are two explanations:

- **Mismatch.** The video looks different from the live view.
- **Training look.** The video looks like the scenes the policy was trained on instead of the scene in front of it. ST-WAM describes such videos.

In that condition both are true. So here the video also becomes brighter or darker in ways that lead *away* from training. The motion is right in every condition, as in experiment 8.
Only the brightness of the pictures changes, by multiplying or dividing them. One step is what separates the dark scene from the normal one: its mean brightness divided by that of
the normal scene, per camera (never below 0.4).

![The five brightness levels, front and wrist camera](steps.jpg)

*One of the scenes. The third picture has about the mean brightness of the fourth, but still the shadows and contrast of the dark scene.*

Fast-WAM, the 20 light scenes of experiments 6 and 8, five seeds: 100 episodes per condition. All 20 scenes are darker than the normal one.

## Results

<!-- table: success -->
| Condition | Video | Live view | Solved |
|---|---|---|---|
| `matched` | dark | dark | 92.0% |
| `brighter_video` | one step up | dark | 78.0% |
| `darker_video` | one step down | dark | 88.0% |
| `darker_live` | dark | one step down | 83.0% |
| `both_darker` | one step down | one step down | 88.0% |
| `normal` | normal | normal | 94.0% |
| `beyond_normal` | one step up | normal | 53.0% |
| `both_brighter` | one step up | one step up | 80.0% |
<!-- end -->

Each main test compares a mismatch with the conditions that have none and share its video or its live view:

<!-- table: tests -->
| Main test | What it asks | Points | Verdict |
|---|---|---|---|
| `brighter_video` - `matched` | Brighter video, towards training | -14.0 [-39.1, +10.7] | not settled (p 0.82) |
| `darker_video` - mean(`matched`, `both_darker`) | Darker video, away from training | -2.0 [-16.1, +8.3] | not settled (p 0.91) |
| `darker_live` - mean(`matched`, `both_darker`) | Darker live view | -7.0 [-19.6, +4.0] | not settled (p 0.82) |
| `beyond_normal` - mean(`normal`, `both_brighter`) | Brighter than normal video, away from training | -34.0 [-65.9, -0.6] | not settled (p 0.19) |
<!-- end -->

p is corrected for the four tests. What brightness costs without a mismatch:

<!-- table: controls -->
| No mismatch | Points |
|---|---|
| `both_darker` - `matched` | -4.0 [-12.9, +0.0] |
| `both_brighter` - `normal` | -14.0 [-32.9, +0.9] |
| `matched` - `normal` | -2.0 [-10.4, +5.0] |
<!-- end -->

## What this shows

- **The question stays open.** [The rules](../code/PROTOCOL_7.md) needed the first test to bring the failure of experiment 8 back. It did not: 78% against 92%, and the interval includes 0. None of the four
  tests is settled.
- **The mean brightness alone does not explain why the video with normal light failed.** The dark video, made just as bright, solves 78% where the video with normal light solves 27%. So something else in that
  light seems to matter, such as shadows or contrast. We did not test which. This comparison was made after the results were known:

<!-- table: light -->
| Video on the dark live view | Solved |
|---|---|
| `matched`: dark | 92.0% |
| `brighter_video`: dark, made as bright as normal | 78.0% |
| Experiment 8's `video_normal`: the scene's real normal light | 27.0% |
| The last minus the second, in points | -51.0 [-83.5, -15.8] |
<!-- end -->

- **There is a hint that a video can also hurt away from training.** `beyond_normal` has the lowest success (53%), but after the correction it is not settled (p 0.19). The loss comes from three
  tasks. Tasks 0, 1 and 4 drop to 9 of 45 there, against 43 of 45 in each of its two controls:

<!-- table: tasks -->
| Task | Episodes | `matched` | `brighter_video` | `darker_video` | `darker_live` | `both_darker` | `normal` | `beyond_normal` | `both_brighter` | Front picture cut off in `beyond_normal` |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 5 | 5 | 4 | 5 | 5 | 5 | 5 | 0 | 5 | 8% |
| 1 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 9 | 20 | 9% |
| 2 | 15 | 10 | 15 | 9 | 9 | 6 | 12 | 4 | 5 | 62% |
| 3 | 15 | 14 | 10 | 15 | 9 | 14 | 15 | 15 | 9 | 55% |
| 4 | 20 | 20 | 8 | 20 | 17 | 20 | 18 | 0 | 18 | 7% |
| 5 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 1% |
| 9 | 15 | 13 | 11 | 9 | 13 | 13 | 14 | 15 | 13 | 21% |
<!-- end -->

- Darker pictures cost little: 83 to 88% in the three conditions with a step down.

## What it does not show

- It is one model and one kind of change, with 20 scenes from 7 tasks. The intervals are wide because the tasks differ so much.
- Bright pictures are cut off at white. In tasks 2 and 3 more than half of the front picture is at the limit, and task 2 also fails without a mismatch (`both_brighter`, 5 of 15).
- A step down changes the video less than a step up, although the factor is the same.

## Files

- `episodes/fastwam/<condition>.json`: `future.brightness` holds the size of a step, the mean brightness of the first video and live view, and the share of pixel values at the limit (0 or 255), per camera.
- `results.json`: the tables. `added later` holds what the protocol did not plan. `matched` and `normal` are the same as `changed` and `normal` in experiment 8, and all 200 episodes came out
  exactly the same.
- `steps.jpg`: LIBERO-Plus variant 2456, made from the pictures of the scene check.
