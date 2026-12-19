# How much faster is a specialized reader?

**128.69× higher throughput** was the median paired ratio for one specific setting. A network trained on the simulator answered a fixed inventory of questions about one photograph at a time. Its comparison was RoboJudge-9B in a one-token generative interface, with twelve queries per batch. All three passes exceeded 100× in that setting. At batch size one the ratio was 42.81×. The single-image reader got only 160 of 430 transition pairs completely right.

These are implementation timings. We made no measurement suggesting 100× better accuracy, faster policy rollouts, lower training cost or faster inference than every competing method.

![Paired end-to-end time ratios across three passes](figures/reader-cost.png)

## 1. Same endpoint queries, original one-token interface

We fixed the small network (v01), primary comparison (RoboJudge at batch 12) and question set before fitting that network. Both language models used their development prompts. Each method received the same upright photograph and requirement, independently for each side of the transition. We included all 860 endpoint queries of the restored demonstrations, including multiple questions on a shared picture. The last batch had eight items. The single-query check used the first 120 in the same blinded order.

We warmed both methods on one A100, switched order within batches and between passes, and synchronized device work. The wall clock runs from in-memory RGB images and question strings through processing, host-to-device transfers, classification and CPU decisions. It excludes downloads, loading, disk access, training and serialization. We report elapsed time for a whole pass divided by query count. The median of three ratios can differ from the ratio of median times. The models had bfloat16 inference paths. Shared graphics workloads could affect the wall clock. These are repeated measurements on one machine.

| Comparison | Batch | Queries | v01 ms/query | Other ms/query | Three elapsed-time ratios | Median |
|---|---:|---:|---:|---:|---|---:|
| RoboJudge-9B | 12 | 860 | 0.262 | 33.779 | 128.69, 131.72, 123.23 | 128.69× |
| Qwen3-VL-4B | 12 | 860 | 0.275 | 17.102 | 63.11, 57.59, 62.51 | 62.51× |
| RoboJudge-9B | 1 | 120 | 2.820 | 120.710 | 42.81, 43.32, 42.14 | 42.81× |
| Qwen3-VL-4B | 1 | 120 | 2.605 | 71.520 | 27.16, 27.45, 27.33 | 27.33× |

At batch 12 in the primary test the respective throughputs were 3,816 and 29.6 questions per second. Each attempted all queries. No repeated pass changed a decision at fixed batch size. Changing the batch from 12 to 1 changed two RoboJudge decisions, one Qwen decision and zero v01 decisions among the 120 matched queries.

| Reader | Correct /860 | False positives /430 | Both endpoints correct /430 |
|---|---:|---:|---:|
| v01 | 589 | 46 | 160 |
| RoboJudge-9B | 452 | 149 | 37 |
| Qwen3-VL-4B | 428 | 158 | 14 |

[All pass durations and response counts](numbers/timing.json) · [Question and model definitions](READERS.md)

## 2. Remove generation overhead

We planned this check after seeing the first two speed passes. Could the software path explain the ratio? We replaced the language models' generation loop with a direct forward pass for the final token. We used an on-device mapping to a decision, without a persistent KV cache, token decoding or probability extraction. This favors lower overhead. We did not optimize all models to the limit of the hardware.

We repeated the 860 comparisons at batch sizes 12 and 48. End-to-end times still include CPU image and text processing and a decision returned to the CPU. A second, device-input measurement starts from resident tensors and ends at device decisions, with GPU synchronization and CPU dispatch time included.

The ratio is model time divided by v01 time. The last column compares the model's first direct pass to its original generation result at batch 12. It counts decision changes, including abstentions. Times are median milliseconds per question over the three passes. Ratios are medians of within-pass comparisons.

| Model | Timing | Batch | v01 ms | Model ms | Ratio | Disagreements /860 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RoboJudge | End to end | 12 | 0.727 | 46.834 | 64.72× | 0 |
| RoboJudge | On device | 12 | 0.372 | 42.612 | 114.49× | 0 |
| RoboJudge | End to end | 48 | 0.246 | 101.858 | 412.86× | 6 |
| RoboJudge | On device | 48 | 0.159 | 98.793 | 628.03× | 6 |
| Qwen | End to end | 12 | 0.766 | 27.949 | 37.14× | 0 |
| Qwen | On device | 12 | 0.411 | 24.165 | 58.82× | 0 |
| Qwen | End to end | 48 | 0.120 | 22.794 | 191.86× | 4 |
| Qwen | On device | 48 | 0.101 | 19.565 | 178.64× | 4 |

**Removing generation matters.** At batch 12 the end-to-end ratio fell from 128.69× to 64.72× against RoboJudge and from 62.51× to 37.14× against Qwen. At batch 48 all three end-to-end passes exceeded 100× against each comparator. Those larger ratios do not describe single decisions. Even the direction of the change in milliseconds per item with larger batches differed between the two language models.

The A100 also rendered images for another workload. The three batch-12 RoboJudge passes took 40.28, 32.18 and 148.79 seconds for 860 end-to-end questions. The paired v01 passes took 0.622, 0.625 and 1.594 seconds. At batch 48 the end-to-end ratios ranged from 307.28× to 531.62× against RoboJudge and from 122.37× to 211.67× against Qwen. Both scheduling and batch shape can affect these times. Because jobs shared a machine, we cannot isolate a causal effect of changing the batch size or infer time on a dedicated GPU.

Every batch-12 decision matched the earlier one-token interface. At batch 48, six RoboJudge answers differed. Its correct count stayed at 452, false positives rose from 149 to 151, and correct pairs went from 37 to 38. Four Qwen answers changed. Its correct count went from 428 to 430, false positives from 158 to 157, and correct pairs from 14 to 16. v01 kept all its decisions. At fixed batch size, repeating the measurement and switching between end-to-end and on-device timing left every decision unchanged. [Direct timing records](numbers/timing-direct.json)

## 3. Time the reader we selected for the larger experiment

The fast v01 network in the first two tests only reads one photograph. The reader we took forward combines **three** networks. We timed that blend twice, first in its ordinary PyTorch implementation and then using CUDA graphs to reuse a recorded sequence of operations. Capture and warm-up times are in the [separate cost record](numbers/deployment.json). We include the cost of moving new observations to the device and returning each answer.

For each of 100 earlier executions we used both final photographs and asked about every requirement. That gave 380 questions. We used the same four images for the blend and the language model, including the episode reference and observations seven and four commands before the query. In the **One** column the language model only saw the current picture. It answered with a direct forward pass in both comparisons. The input order was independent of the outcomes. Neither method received the other endpoint as an extra hint. The batch-12 comparison uses all 380 questions, including a last partial batch. Batch one uses the first 120. Within each pass we rotated which method went first.

| Model | Batch | Blend ms | Graph ms | Four ms | One ms | Four / blend | Four / graph | One / blend |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RoboJudge | 12 | 1.972 | 1.051 | 308.728 | 127.071 | 156.57× | 293.68× | 64.44× |
| RoboJudge | 1 | 24.449 | 17.777 | 563.654 | 392.999 | 22.44× | 32.38× | 16.00× |
| Qwen | 12 | 1.268 | 0.288 | 71.798 | 25.111 | 50.21× | 221.04× | 18.19× |
| Qwen | 1 | 12.517 | 4.346 | 136.947 | 120.390 | 11.56× | 31.51× | 9.12× |

At batch 12, the ordinary blend completed **156.57×** as many four-picture questions per second as RoboJudge and **50.21×** as many as Qwen. The three individual ratios were 185.97, 156.57 and 143.59 against RoboJudge, and 50.21, 46.74 and 74.85 against Qwen. For one question at a time these medians fell to 22.44× and 11.56×. If a system replans one robot at a time, those last measurements are more relevant.

CUDA graph replay changed **zero decisions** in all passes at both batch sizes. We applied this optimization only to the fixed-shape reader. The recorded setup cost for batch 12, including the last partial batch shape, was 0.923 seconds in the RoboJudge session and 0.620 seconds in the Qwen session. The higher steady-state rate will matter less for a short job. The timings include no disk reads, model loading or graph capture.

### What did those calls get right?

| Comparison | Method | Correct /380 | Exact on success | Both no on timeout | Both right /100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RoboJudge | Blend | 315 | 32 | 12 | 44 |
| RoboJudge | Graph | 315 | 32 | 12 | 44 |
| RoboJudge | Four | 236 | 6 | 12 | 18 |
| RoboJudge | One | 181 | 1 | 11 | 12 |
| Qwen | Blend | 315 | 32 | 12 | 44 |
| Qwen | Graph | 315 | 32 | 12 | 44 |
| Qwen | Four | 182 | 1 | 12 | 13 |
| Qwen | One | 172 | 2 | 11 | 13 |

The first count is per requirement. For the last three columns every applicable requirement must be met to call a task complete. There were 88 successes requiring a negative and then a positive, and 12 timeouts requiring two negatives. The blend made 10 false positives and missed 55 requirements. The four-image versions made 46 false positives and 98 misses for RoboJudge, and 26 false positives and 172 misses for Qwen. The one-image Qwen version abstained 12 times and received no credit for those items. Every run at a fixed batch size reproduced its own decisions. The blend agreed with the reference predictions from the earlier experiment.

This is a cost comparison on **known examples**. The specialized model learned from simulator labels for a fixed list of questions. The language models also accept questions outside that list. The final-pair result on 100 executions includes only 32 exact transitions for the blend, which limits its use even when it is fast.

## 4. Does the result hold in a second session?

The first measurements shared the device with rendering jobs. We [specified one repeat](SPEED_REPEAT.md) after those results were known. The same A100 ran the same program and weights with the same inputs and ordering. At approximately five-second intervals we sampled the GPU process list. We found no competing process at any of the 51 RoboJudge checks or 30 Qwen checks. These are sampled instants. We did not randomize machine load.

The regular three-network reader retained a large throughput advantage. **The size varied with batch and session.** Relative to RoboJudge at batch 12, the median was 156.57× in the first session and 98.44× in the second. Against Qwen it was 50.21× and 55.94×. Single-query ratios were much smaller. None of the six batch-12 ratios for the regular blend in the second session reached 100×.

The First and Second columns give the median of three paired ratios with four images for both methods. Pass columns break out the second session. Single uses one image for the language model. Graph substitutes CUDA graph replay for the regular reader. The language model uses a direct last-token forward pass throughout.

| Model | Batch | First | Second | Pass 1 | Pass 2 | Pass 3 | Single / blend | Four / graph |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RoboJudge | 12 | 156.57× | 98.44× | 98.44× | 94.91× | 99.53× | 38.98× | 372.31× |
| RoboJudge | 1 | 22.44× | 16.39× | 16.32× | 16.39× | 16.42× | 13.43× | 105.51× |
| Qwen | 12 | 50.21× | 55.94× | 52.72× | 58.32× | 55.94× | 19.41× | 188.03× |
| Qwen | 1 | 11.56× | 9.41× | 9.41× | 9.36× | 9.41× | 8.37× | 59.18× |

The times below are second-session medians in **milliseconds per question**. Each timing starts with host images and ends with host decisions. We sum warm-up and graph capture separately in seconds. The median of paired ratios can differ from the ratio of two medians. Different calls compares every decision against the corresponding call in the first session for all four methods and three passes.

| Model | Batch | Blend | Graph | Four images | One image | Setup (s) | Different calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RoboJudge | 12 | 0.825 | 0.222 | 82.149 | 32.679 | 6.32 | 0/4560 |
| RoboJudge | 1 | 9.203 | 1.429 | 150.764 | 122.912 | 1.03 | 0/1440 |
| Qwen | 12 | 0.822 | 0.246 | 45.983 | 15.997 | 3.96 | 0/4560 |
| Qwen | 1 | 8.956 | 1.424 | 84.242 | 75.438 | 0.75 | 0/1440 |

All 12,000 repeated decisions agreed with the first session. The CUDA graph also matched the ordinary blend on every call in both sessions. Only the specialist was optimized with a graph. The graph's higher throughput cannot establish a model-quality advantage. The measured speed applies to these implementations of a fixed question set and does not imply a speedup of an entire robot rollout.

[Second-session timing sums and process counts](numbers/time-repeat.json) · [Rebuild both tables](verify_repeat.py) · [Program and first session](numbers/deployment.json)
