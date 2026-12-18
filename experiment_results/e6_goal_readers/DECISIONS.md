# Decisions for the final comparisons

We recorded these choices locally on 18 December 2026, before the additional physical starts or either 8B run. The earlier 600 episodes and the public RoboJudge results had already been analyzed. The paper's reference values were known. We commit this protocol with the analysis for transparency. Local file hashes can catch substitutions. They are **not** an independent timestamp or a public preregistration.

## Physical starts

We observed that including the true simulator bit at replan time reduced repeated false alarms on the 600. Comparing images within a window reduced them further. We had seen the timing failure at the last command. The separate test asks whether the change detection improvement survives fresh physical starts with a fixed method.

- Use the 11th and 12th starts under the original hash order per task, without replacement. For each zero-based task sort indices 35 through 49 by the SHA-256 digest of the UTF-8 string `e6-15dec-v1:{task}|{index}`. The first ten are excluded. Use the previous capture settings and new seeds `500000 + 6000 * task + 1000 * slot`, with slot 0 or 1. Use all five frozen policies and both appearances. Take the next unused setting of type camera, background or light according to `(task + slot) % 3` in that order. If none remain, take the next unused camera.
- Default to 20 starts and 200 executions. If the earlier GPU queue leaves insufficient time, use only the first slot for each task, giving 10 starts and 100 executions. Choose **once, before any rollout**, using elapsed time and resource availability. No selection by outcome. Interrupted cases may resume identically. A partial panel cannot count as a complete test.
- At all complete +8 windows including the first, compare the known opening with the simulator value after eight commands, one requirement at a time. Use the same locked visual margins, selected gradient boosting baseline and second-stage relative model. No further fitting, threshold changes or replacement by a secondary variant. Retain all five policies. The forecast is a separate prediction against subsequent execution.
- Require fewer errors than repeating the opening and higher change F1 than the initial-state plus end-score model on **each** of camera and reconstructed inputs. Require both task-bootstrap differences on each input to exclude zero in the correct direction for a stronger conclusion. Use paired draws of starts within tasks where meaningful and task-level sensitivity, 10,000 repetitions, seed 18122026.
- For the separate timing question, share T−8, T−4, the episode reference and the known initial bit at T−8. Replace only the final image by T−1 or T. Score complete-task pairs on successes and double negatives on timeouts. Neither query knows the other answer.

## Two released reward readers

- Compare the pinned supervised RoboReward-8B and Robotic Reward-R1 with their own prompts on exactly the same sampled videos. Use 33 images at 512 square with 2 fps metadata. Greedy generation, bfloat16. On paired physical endings use the same first 32 images in both calls. Test eight 256-square images separately. Do not tune on the results.
- On the 506 successful executions require a negative immediately before, then positive at success. On the 800 public generated clips and the 1,200 WorldFailBench records compare balanced accuracy. Grade 5 means complete. Unknowns earn no correct answers. Keep the alternative threshold 4, rankings and lower resolution secondary.
- On all 2,831 released RoboRewardBench test rows measure mean absolute error of grades 1 through 5. Evaluate the emitted grades and a fixed equal mixture of the two conditional distributions over digit tokens. Use the smallest median grade. Missing logits fall back to an emitted integer and an unparsed result to grade 3. Also give individual bounds. Compare R1 minus supervised and mixture minus R1. Reuse the same rows and group assignments for each method. Give paired 95% intervals over rows and grouped attempts and wider 97.5% intervals for the two grouped comparisons.
- As a separate sensitivity check, include RoboJudge instruction alignment. Compare three-way majority, unanimity and the mean expected rating at 4.5. Count feasible one- and two-cutoff rules using every distinct score block. Report ceilings without choosing a cutoff. Success on a different benchmark cannot authorize E12 classifications.

## Commitments

Each identifier is a SHA-256 digest of a frozen local record. All assignments are aggregate commitments. The identifiers below contain no rows or model responses.

| Record | Digest |
|---|---|
| Initial-state analysis | `75ebb652bbff544786aef52f8360686028af3f407c998de85d270ee9d8ee8a8a` |
| Within-window follow-up | `a23bf9b240a5943fb9e48a47a6beeda7d3ac27518c767da5f86aa519fd17648c` |
| New physical starts protocol | `8ba5df8c029f3177667c0ed9c4a7bedb304d8645364d7a0f971db96db7ac46aa` |
| Combined selections and dependencies | `d0e40d4d0c3b9b2a85ae9c370d26cdbb6c241dce88fc4011a6d3ef8eb12d469a` |
| 20-start assignment | `d03b922c8f4a16629d6211487ea55f387529486d68879a6a51fcfa74a9d6f5a8` |
| 10-start fallback assignment | `290964b4827702f474323639249823deebc35e2d229362d8f47c9ff124f60765` |
| Reasoning checkpoint protocol | `e38601a244393e7a3bd14af7d7ef51e1bacd2f967178e19e3441bba16a8a3ce0` |
| Matched 8B protocol | `84eaa916b30fade2f862186706bcb05d52b3e69d49139ba6d6f9c7640ce6ddb9` |
| Committee and cutoff protocol | `1608165d8531cb8dc790748da4ce911104e150e8bafbe0f1b1ee85c072e3d662` |

## Later diagnostic on selected stopping times

19 December 2026, Malaysia time. The three analyses below started **after** the preceding nine records. We inspected the 600 earlier episodes, the WorldFailBench results and the additional public LIBERO clips. We had not collected the later physical starts. No rule below can change the earlier study or authorize labeling an imagined outcome.

- Compare the v23 front-view minimum margin with its change from four commands earlier and with mean absolute RGB change on the same two pictures. Keep every preselected fresh episode. Test the two paired differences in balanced accuracy, rise minus level and rise minus pixels. Use 97.5% intervals for each, resampling starts within task when feasible and whole tasks separately. Repeat 10,000 times with seed 19122026. In successes report correct classifications one command before and at completion jointly. Keep the rolling four-command lag on each call. Report the number of successes receiving an early positive among the four preceding checks.
- For each score, classify strictly above the second highest of 94 earlier timeout scores, except the original unshifted readings. Keep the all-head change and two fixed logistic models as secondary checks. The first model uses only endings. The second includes the negative picture immediately preceding each success. The change threshold is 0.9660296440124512. The [score code](stop_reader.py) specifies the two fits.
- Initial-frame agreement with task-specific medians favored a left–right reflection on both external releases. Apply one orientation to each entire release and retain both original and aligned judgments. This is retrospective. The local E6 convention is unchanged.
- After inspecting the aligned results we added two stricter comparisons. Predict positive only if the four-command rise exceeds 1.2137200832366943. The binary variant otherwise answers negative. The selective variant answers negative below 0.57951819896698 and abstains in between, including equality. Keep both. Report the pre-existing descriptive coverage and error targets on both endpoint and adjacent comparisons. No guarantee about conditional error is implied.

The new stopping plan has digest `37b1e410b2b9047b45537f546aec4669de2f6d0f39e11aecef0ced9ccfb0b429`. The fitted score record has digest `3e09b31a902bc89d298c9ea7e649c3d4575951268fdaeb83a4f903d29c6b2de5`. The camera registration and conservative decisions have digests `ff22c9fab80b7107c28d89b2b3341237054a92860e68ad547b0eff41427d858b` and `e3bcc04262edb6c9c00ed911a7126c9e9fade2f82efcc0bd762b21457c3923ef`. [Analysis and controls](ENDINGS.md)
