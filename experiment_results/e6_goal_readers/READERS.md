# What each instrument measures

The five **policies** produced the trajectories. A separate set of **readers** estimated what the images show. A camera with an executed trajectory, a reconstruction through the video codec and a model forecast are three different inputs. The simulator can verify an executed trajectory and provides a reference for its reconstruction. We never equated a positive reader response on a generated image with a known successful imagined episode.

## Frozen checkpoints

Each link identifies the exact model revision. Inputs were predecoded, upright front-camera images. We used a fresh context for every question, left padding on generative heads, SDPA, inference mode and local checkpoints. We supplied no simulator state, success bit, policy name, time to termination or hidden instructions. The adapted questions were given directly to the frozen models. An ability to order two attempts under a reward rubric does not imply an ability to tell which adjacent frame first passed a simulator test.

| Short name | Source | Our use |
|---|---|---|
| molmo | [Molmo3-8B](https://huggingface.co/allenai/Molmo3-8B/tree/db451fdf86e5802c4ec6f391409c698752b1391f) | Single image, history and a separate point-then-crop test |
| qwen | [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17) | Single image and history. Also the base checkpoint for the joint reward model |
| judge | [RoboJudge-9B](https://huggingface.co/HuggingFriends/RoboJudge-9B/tree/54b5fd7b93e0288bc91a8827af03b72eec7ffad1) | Adapted questions, instruction alignment and public physical adherence tests |
| floraq4 | [Flora-Rewarder](https://huggingface.co/nvidia/Flora-Rewarder/tree/0c0e03a698dc0ecbdba565ff205b0131338b99ef) | Adapted questions and a one-criterion rubric with quantized weights |
| dense | [DenseReward 3-frame thinking](https://huggingface.co/densereward/densereward-3frame-thinking/tree/e9c4ed9c7662c53ba742db71a52b4ccd5589757d) | Three images with the checkpoint's system prompt and a requested outcome |
| atlas | [RoboFailAtlas Joint RM](https://huggingface.co/LianGroup-NJU/RoboFailAtlas-Joint-RM/tree/f060e46636d488cb4b86eafa242bc414af189a3f) | Chronological visual observations and task text with a trained reward head |

We could not access the restricted weights for [Cosmos-Reason2-8B](https://huggingface.co/nvidia/Cosmos-Reason2-8B/tree/a9fae2cf89dc64db96b12860417f0eb403013bb9). It has no result and contributes no vote. We used BF16 on a 40 GB A100. The 27B model uses bitsandbytes NF4 with double quantization and BF16 computation. A finding for this setup cannot be quoted as an evaluation of full-precision Flora.

## Prompts and answer rules

The [experiment protocol](METHODS.md) gives the requirement list, input order, selection criterion, and treatment of missing answers. The substitution `{q}` below is a yes/no question about one visible requirement. We used this same question across checkpoints. For a single image the introduction is `Look at this image. `. The history introduction is `These images are in chronological order. Answer about the last image only. `. The two-image crop condition uses `The second image is a zoomed-in crop of the first. Both show the same instant. `.

| Prompt | Text after the introduction |
|---|---|
| Brief | `{q} Reply with exactly one word: Yes, No, or Unknown.` |
| Strict | `{q} Judge only the visible state at this instant. Being close, hovering or moving toward the goal is not sufficient. Answer Yes if satisfied, No if visibly unsatisfied, or Unknown if obscured. Use exactly one word.` |
| Task | `A robot is trying to reach a goal. Goal check: {q} Is this goal already achieved in the final view? Reply with one word: Yes, No, or Unknown.` |

We disabled optional thinking in the adapted chat templates, used greedy decoding and verified that each allowed word was a single token. We recorded the first full-vocabulary output and all three scores. A malformed first token is a failed response. A literal Unknown is a valid response without a decision. Both count against coverage. A forced choice among the three words is a separate sensitivity test. The system does not use the labels to reorder or re-prompt an answer.

### Reward and grading functions

These are descriptive applications. They do not enter the selection of an off-the-shelf reader. We converted the requirement to an imperative with the same object and destination. For example, the question about the soup can becomes `put the alphabet soup can inside the basket`. For public clips we kept the released instruction.

* **RoboJudge** uses the released alignment template for the imperative, here with three chronological frames. The integer rating is mapped to (rating − 1) / 4 when comparing scalar endpoints. The separate public benchmark uses the released video sampler and keeps the original 1–5 scale. [BENCHMARKS.md](BENCHMARKS.md) describes the alternative reading of the same five logits.
* **Flora** uses the checkpoint rubric with a single criterion asking whether the observable goal is satisfied at the end. The allowed grades are 0 for visibly unmet, 0.5 for uncertain, 1 for clearly met. We used a 48-token cap with optional thinking off and accepted a single parsable grade. This is an adaptation of its reward interface.
* **DenseReward** uses the three pictures as separate image inputs. We used the supplied system text, generated greedily for at most 32 tokens and extracted a final numeric grade after the reasoning delimiter. An incomplete or unparsable answer stays unresolved. We constrained parsed values to [0, 1].
* **RoboFailAtlas** uses the checkpoint's processor and its pinned Qwen base. We checked that the loaded low-rank matrices match the adapter weights, used right padding, the final unpadded token and the sigmoid of the T head. We retained the A output separately. Neither score has a universal interpretation as a probability of completing this task.

Each scalar model has its own output scale, input conventions and training objective. For ordered pairs we report higher on the positive side, ties, reversals and missing calls. On the hard demonstration transitions we also show cutoffs 0.5, 0.8 and 1.0. We did not fit a cutoff to those pairs.

## How strong is a pass?

A reader can achieve high pooled accuracy by recognizing common unchanged scenes. To test sensitivity to the transition itself, count both sides of the same change and require a definite answer at each. Keep the episode with a timeout in the denominator for false alarms. To test deployment on a new appearance, hold out the physical start across policies. To test the meaning of a forecast, use the executed action as one outcome and preserve the gap between that outcome and a label for the imagined pixels.

The 2% false-positive criterion in [METHODS.md](METHODS.md) is a descriptive threshold. Consider a separate idealized calculation with independent identically distributed binary trials and no observed failures. A one-sided 95% upper limit on failure probability solves `(1 − p)^n = 0.05`. Even with zero failures it is 39.3% for six trials and 4.87% for 60, and would require at least 149 independent trials to get below 2%. A start is not a single condition reading, the ten tasks differ, and the real observations within each episode are dependent. Those illustrative numbers are **not** confidence limits for the reported cells.

### What other verification tasks would require

[No Free Checker](https://arxiv.org/abs/2609.09250) separates how often a verifier can be queried from the reliability of its verdict. The distinction matters for our latency measurements. [HDH](https://arxiv.org/abs/2611.14834) scores candidate actions for a frozen policy. [World-VLA-Loop](https://arxiv.org/abs/2602.06508) predicts rewards jointly with future frames. Neither task has the same inputs or target as classifying a requirement in an independent RGB image.

[Knowing When to Stop](https://arxiv.org/abs/2612.19947) distinguishes the first successful instant from continuing to satisfy a goal. Our simulator ends an episode on success. A correct judgment at that instant says nothing about retention after release, safety of a stopping policy or what would have happened if the robot continued. We do not deploy a controller based on these readings.

[Zhao et al.](https://arxiv.org/html/2612.26425v1) report that a judge agreed with human outcomes on 97.1% of recorded trials. In a separate check on generated rollouts the authors estimated that the judge rejected 34.5% of attempts the reviewers accepted (Appendix S6). Those percentages have different denominators. They illustrate why even successful validation on recorded video would leave a separate question about transfer to imagination. Our [generated-video comparisons](LEVELS.md) use existing public annotations. They supply no labels for the five policies' own forecasts.
