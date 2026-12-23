# Could a tool-assisted supervisor judge a robot's progress?

The [Ora team](https://ora-omni.github.io/) describes a frontier vision-language model that consults the simulator for object poses, contacts and failure signals. It can intervene in training by returning to an earlier state and giving advice. We used that idea to ask a narrower question. At a particular step, how much of a vision-language model's apparent ability to judge completion can be explained by a tool?

We did not run the Ora policy, reproduce its supervisor, train through DAgger or test whether advice helps recovery. We used [Qwen3-VL-4B-Instruct and Molmo3-8B](READERS.md) on our own recorded executions. Their scores do not estimate the frontier supervisor's performance. The [Amazon release](https://github.com/amazon-far/Ora/tree/c7198cb8c6ff0d595ae7601c99a8643bfa03511e) does not give us an exact off-the-shelf judge for our videos.

## What the supervisor saw

We specified the [test](SUPERVISION_PLAN.md) after seeing earlier experiments on the 600 executions, while separate collection of 200 executions was in progress. No outcomes from those 200 had been opened for analysis. We kept the comparisons separate. All ten tasks are familiar. There were no new human judgments.

We presented four camera images in reading order in a single 256 × 256 montage. Three were fixed for both decisions, the first recorded observation and the ones eight and four commands before stopping. Only the lower right image changed. We used independent, shuffled queries. We supplied no episode time, filename, policy name, seed, prior answer or terminal reward. Both the task and the earlier images were the same within an episode.

- **Instruction** uses the ordinary task sentence. **Checklist** also states each required condition. In task 8 the simulator requires the stove to be on even though the ordinary instruction only mentions the two pots.
- **Geometry** adds current physical measurements and explicit limits. We restored the archived dynamic state in the original simulator. For an object in a container we compared coordinate differences with the region bounds. We used the simulator's site convention, including the 10 mm extension below a container. For a physical plate we checked contact, height and the 30 mm horizontal limit. Marked support regions use site-relative position and parent contact when required. We checked drawer, microwave and stove joint values against their prescribed limits. The [tool](supervisor_inputs.py) reads no saved success flag or predicate value. It has enough privileged information to implement the benchmark by construction. See the [physics replay](PHYSICS.md) for the distinction between restored and cached measurements.
- **RGB margins** adds one signed value per requirement from the [frozen visual reader](READERS.md). It uses only these four pictures at inference. The reader was fitted with simulator supervision on earlier data. This is the tool one could supply for an imagined frame, provided the same inputs exist. It lacks independent evidence of success in the imagined world.
- **Gray** replaces all four pictures with the same uniform gray image. The monitor still reads measurements computed on the original evidence. **Opposite time** retains the original pictures and substitutes the other instant's numbers from that episode. It deliberately allows later measurements in an earlier query. We only use this corruption to diagnose the source of an answer. **Individual flags** supplies one pass or fail per individual check instead of the corresponding measurements. This can make the answer trivial, especially when a single check suffices.

We also applied both sets of comparisons directly without a VLM. In particular, the RGB comparator uses the [fixed-history convention](HELD.md), which gives **210/506** exact pairs on the first sample. The earlier 217 result used a different history.

The [frozen model interface](supervisor_runtime.py) chooses the more probable first token from Yes and No, with ties assigned to No. We separately retained the first token's unconstrained class. Non-option outputs get no credit in a second, stricter comparison. The two control rows are deterministic and have no token interface. We did not train a classifier, vary the prompt after scoring or use the same case twice to select among verdicts.

## Reading the tables

Each row covers every episode of its panel. **Exact** means the answer changed from no to yes at the true first success. **Early** counts successful attempts already called complete on the preceding step. **Any timeout alarm** counts a positive at either instant of a timeout. **End BA** is balanced accuracy on successful endings versus timeouts. **Adjacent BA** is balanced accuracy for discriminating the two instants within successful attempts. A model can have high terminal accuracy yet almost always be one step early.


**Neither VLM improved on applying the same RGB detector directly.** The additional 200 executions are the main comparison. We required an increase of at least five percentage points in exact pairs, positive lower limits in both resampling schemes, no more early positives, and no increase in timeouts with an alarm. Only the numerical RGB condition with the original images counted toward this criterion. All 32,000 first responses across both models and samples began with a valid answer token. Counting other tokens as incorrect gave the same exact-pair totals.

## What happened on the 200 new executions?

![Qwen and Molmo each recognized more transitions from RGB scores when the associated pictures were hidden. Neither exceeded the direct RGB rule.](figures/supervisor-tools.png)

### Qwen3-VL-4B-Instruct

| Evidence | Exact | Early | Final TP | Any timeout alarm | Final FP | End BA | Adjacent BA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apply geometric tests directly | 162/168 | 6/168 | 168/168 | 0/32 | 0/32 | 100.00% | 98.21% |
| Apply RGB cutoffs directly | 67/168 | 13/168 | 80/168 | 2/32 | 2/32 | 70.68% | 69.94% |
| Instruction | 0/168 | 0/168 | 0/168 | 0/32 | 0/32 | 50.00% | 50.00% |
| Checklist | 1/168 | 10/168 | 10/168 | 0/32 | 0/32 | 52.98% | 50.00% |
| Geometry | 7/168 | 0/168 | 7/168 | 0/32 | 0/32 | 52.08% | 52.08% |
| Geometry, gray | 0/168 | 0/168 | 0/168 | 0/32 | 0/32 | 50.00% | 50.00% |
| Geometry, opposite time | 0/168 | 7/168 | 0/168 | 0/32 | 0/32 | 50.00% | 47.92% |
| Geometry, individual flags | 15/168 | 0/168 | 15/168 | 0/32 | 0/32 | 54.46% | 54.46% |
| RGB margins | 5/168 | 2/168 | 6/168 | 2/32 | 2/32 | 48.66% | 51.19% |
| RGB margins, gray | 56/168 | 4/168 | 60/168 | 2/32 | 2/32 | 64.73% | 66.67% |
| RGB margins, opposite time | 1/168 | 6/168 | 2/168 | 2/32 | 2/32 | 47.47% | 48.81% |
| RGB margins, individual flags | 67/168 | 13/168 | 80/168 | 2/32 | 2/32 | 70.68% | 69.94% |

### Molmo3-8B

| Evidence | Exact | Early | Final TP | Any timeout alarm | Final FP | End BA | Adjacent BA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apply geometric tests directly | 162/168 | 6/168 | 168/168 | 0/32 | 0/32 | 100.00% | 98.21% |
| Apply RGB cutoffs directly | 67/168 | 13/168 | 80/168 | 2/32 | 2/32 | 70.68% | 69.94% |
| Instruction | 6/168 | 28/168 | 30/168 | 2/32 | 1/32 | 57.37% | 50.60% |
| Checklist | 10/168 | 64/168 | 66/168 | 6/32 | 6/32 | 60.27% | 50.60% |
| Geometry | 45/168 | 16/168 | 59/168 | 3/32 | 3/32 | 62.87% | 62.80% |
| Geometry, gray | 61/168 | 5/168 | 66/168 | 3/32 | 3/32 | 64.96% | 68.15% |
| Geometry, opposite time | 4/168 | 58/168 | 19/168 | 3/32 | 3/32 | 50.97% | 38.39% |
| Geometry, individual flags | 122/168 | 5/168 | 127/168 | 1/32 | 1/32 | 86.24% | 86.31% |
| RGB margins | 31/168 | 12/168 | 38/168 | 1/32 | 1/32 | 59.75% | 57.74% |
| RGB margins, gray | 65/168 | 8/168 | 73/168 | 2/32 | 2/32 | 68.60% | 69.35% |
| RGB margins, opposite time | 2/168 | 37/168 | 10/168 | 1/32 | 1/32 | 51.41% | 41.96% |
| RGB margins, individual flags | 66/168 | 12/168 | 78/168 | 2/32 | 2/32 | 70.09% | 69.64% |

The RGB reader alone got 67/168 success pairs right. With the same numbers and the pictures, Qwen got five and Molmo got 31. Against the direct rule, the paired differences were

| Model | Change in exact pairs, points | Starts, 95% | Tasks, 95% |
| --- | ---: | ---: | ---: |
| Qwen | −36.90 | [−41.82, −32.06] | [−58.90, −14.55] |
| Molmo | −21.43 | [−25.90, −17.07] | [−37.93, −7.18] |

Both VLMs gave fewer exact answers with pictures than with the numerical RGB scores on gray backgrounds. Qwen went from 56 to five and Molmo from 65 to 31. The gray control also changes the visual input distribution and the instruction about what is visible. It does not establish that pictures generally hurt these models.

Supplying individual RGB pass/fail flags instead of numerical readings brought Qwen to 67 and Molmo to 66. Across all 400 instants their verdicts then agreed with the direct rule on 400 and 397 calls respectively. Converting the numbers to flags helped recover what the visual detector knew. It did not resolve its errors.

### Did the models actually use the monitor?

In 134 of the 400 questions the direct RGB answer differed between the two instants. Holding the pictures fixed and exchanging the measurements switched the model verdict in five of those questions for Qwen and 53 for Molmo. Every one of those switches followed the sign of the substituted evidence. These 134 questions come from 67 paired episodes. They are dependent.

With geometry, Molmo got 45 exact pairs from numerical readings, four when the readings came from the opposite instant and 122 with individual flags. The [time-matched replay](PHYSICS.md) raised that last number to 127 while the rule using the same simulator information reached 168. The imagery in that experiment comes from an execution for which such information exists. Inferring poses and contact from a generated scene is a separate measurement problem. The [camera movement analysis](VISIBILITY.md) shows one reason this can be difficult.

## How did this compare with the earlier 600 executions?

These observations informed the design. Both models again gave more correct pairs with gray pictures and numerical RGB scores than with the original pictures and the same scores. The direct reference still gave more exact pairs than either. The following tables repeat the common references so each contrast is readable separately.

### Qwen3-VL on earlier executions

| Evidence | Exact | Early | Final TP | Any timeout alarm | Final FP | End BA | Adjacent BA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apply geometric tests directly | 488/506 | 18/506 | 506/506 | 0/94 | 0/94 | 100.00% | 98.22% |
| Apply RGB cutoffs directly | 210/506 | 54/506 | 261/506 | 2/94 | 2/94 | 74.73% | 70.45% |
| Instruction | 0/506 | 0/506 | 0/506 | 0/94 | 0/94 | 50.00% | 50.00% |
| Checklist | 0/506 | 20/506 | 18/506 | 3/94 | 3/94 | 50.18% | 49.80% |
| Geometry | 13/506 | 0/506 | 13/506 | 0/94 | 0/94 | 51.28% | 51.28% |
| Geometry, gray | 0/506 | 0/506 | 0/506 | 0/94 | 0/94 | 50.00% | 50.00% |
| Geometry, opposite time | 0/506 | 14/506 | 0/506 | 0/94 | 0/94 | 50.00% | 48.62% |
| Geometry, individual flags | 30/506 | 0/506 | 30/506 | 0/94 | 0/94 | 52.96% | 52.96% |
| RGB margins | 13/506 | 3/506 | 16/506 | 0/94 | 0/94 | 51.58% | 51.28% |
| RGB margins, gray | 183/506 | 9/506 | 189/506 | 1/94 | 1/94 | 68.14% | 67.79% |
| RGB margins, opposite time | 0/506 | 13/506 | 2/506 | 0/94 | 0/94 | 50.20% | 48.91% |
| RGB margins, individual flags | 210/506 | 54/506 | 260/506 | 2/94 | 2/94 | 74.63% | 70.36% |

### Molmo3 on earlier executions

| Evidence | Exact | Early | Final TP | Any timeout alarm | Final FP | End BA | Adjacent BA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apply geometric tests directly | 488/506 | 18/506 | 506/506 | 0/94 | 0/94 | 100.00% | 98.22% |
| Apply RGB cutoffs directly | 210/506 | 54/506 | 261/506 | 2/94 | 2/94 | 74.73% | 70.45% |
| Instruction | 10/506 | 68/506 | 68/506 | 6/94 | 6/94 | 53.53% | 50.00% |
| Checklist | 19/506 | 179/506 | 184/506 | 21/94 | 19/94 | 58.08% | 50.49% |
| Geometry | 123/506 | 51/506 | 171/506 | 9/94 | 9/94 | 62.11% | 61.86% |
| Geometry, gray | 153/506 | 38/506 | 190/506 | 4/94 | 4/94 | 66.65% | 65.02% |
| Geometry, opposite time | 7/506 | 166/506 | 56/506 | 10/94 | 9/94 | 50.75% | 39.13% |
| Geometry, individual flags | 346/506 | 18/506 | 364/506 | 1/94 | 1/94 | 85.44% | 84.19% |
| RGB margins | 81/506 | 8/506 | 87/506 | 4/94 | 2/94 | 57.53% | 57.81% |
| RGB margins, gray | 186/506 | 20/506 | 205/506 | 2/94 | 2/94 | 69.19% | 68.28% |
| RGB margins, opposite time | 4/506 | 88/506 | 10/506 | 4/94 | 4/94 | 48.86% | 42.29% |
| RGB margins, individual flags | 197/506 | 54/506 | 248/506 | 2/94 | 2/94 | 73.44% | 69.17% |

## Did the score rise even when the answer stayed negative?

Qwen answered No to all 400 instruction-only queries on the new executions. We consequently added this descriptive check **after seeing the Qwen answers**. Each cell gives the number of successes with a strictly higher Yes-minus-No logit at T, followed by the number of ties. Subtract both counts from the column total for the number of decreases. The two instants use the same task and history. We fitted no new cutoff.

| Evidence | Qwen 506 | Qwen 168 | Molmo 506 | Molmo 168 |
| --- | ---: | ---: | ---: | ---: |
| Instruction | 238 / 128 | 85 / 36 | 216 / 2 | 80 / 0 |
| Checklist | 249 / 133 | 79 / 42 | 225 / 2 | 83 / 1 |
| Geometry | 291 / 46 | 98 / 10 | 363 / 1 | 126 / 0 |
| Geometry, gray | 234 / 44 | 75 / 18 | 428 / 0 | 135 / 0 |
| Geometry, opposite time | 197 / 52 | 67 / 9 | 168 / 1 | 72 / 0 |
| Geometry, individual flags | 477 / 17 | 156 / 1 | 497 / 0 | 162 / 0 |
| RGB margins | 362 / 39 | 121 / 14 | 327 / 1 | 114 / 0 |
| RGB margins, gray | 376 / 35 | 130 / 11 | 364 / 0 | 112 / 0 |
| RGB margins, opposite time | 126 / 21 | 41 / 5 | 158 / 0 | 58 / 0 |
| RGB margins, individual flags | 291 / 120 | 92 / 35 | 348 / 3 | 126 / 0 |

A strict increase is necessary for a fixed threshold to yield No then Yes. It is insufficient because the threshold must also fall between the two scores. With individual geometric flags Qwen's score rose on 156/168 fresh successes, but only 15 pairs crossed the decision boundary correctly. With the ordinary instruction its score rose on 85 and tied on 36. This distinction prevents a constant hard answer from being mistaken for a constant score. The counts rely on the original batch grouping. The off-diagonal cells in the numerical record independently check the direction for answers that did change.

## Implication for automatic labeling

For saved executions, use the benchmark outcome or the independently checked physics calculation. For the generated videos, we can report forecast scores against subsequent behavior and retain unknown labels for imagined completion. A successful rollout does not supply the ground truth for a different video trajectory.

## Rechecking the results

The [numerical record](numbers/supervision.json) contains outcome patterns by task, policy and appearance, format diagnostics, restoration counts, tool-dependence checks and paired intervals. For each group the first four bins count no/no, no/yes, yes/no and yes/yes on successful attempts, followed by the same order on timeouts. Unconstrained counts use a three-by-three matrix in the order other, no, yes per instant, first for successes and then for timeouts. Restoration totals give the number of component tests, three component error counts and three overall error counts. Each triple compares replay to archive, independent geometry to archive and independent geometry to replay, in that order.

Use `python -B verify_supervisor.py` for an offline check and `python -B resample.py` to reproduce paired differences. The [calculation](supervisor_stats.py) uses 10,000 draws of whole starts within tasks and separately of whole tasks, including every policy and appearance on a sampled start. Intervals describe these particular tasks and fitted tools. We did not adjust them for examining several conditions.

The public interface works on new histories. To repeat the RGB condition with the same processor, supply four uint8 upright front images of size 128 × 128, a zero-based task number, the base instruction and the matching seventeen scores for the last instant. Use the checkpoint revisions in the interface. Input images, model caches and the trained visual network are outside this aggregate release.

```python
from supervisor_inputs import montage, query, visual
from supervisor_runtime import load, score

processor, model = load("qwen")
card = visual(task, margins)
prompt = query(task, instruction, "vision", card)
decision = score(processor, model, [(montage(pictures), prompt)])[0]
```

For simulator-only diagnostics, call `physical(core, core.parsed_problem["goal_state"])` on the restored inner environment immediately after its forward pass. Use `"state"` in place of `"vision"` and pass the physical card. The tool is specific to the tested LIBERO-10 assets and conventions. A simulated replay of the issued commands is a different observation from the model's generated future.
