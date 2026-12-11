# LingBot-VA CORR2 handoff results

Completed on 11–12 December 2026, Malaysia time, using an NVIDIA A100 PCIe with 40 GB VRAM.

We executed [Praneeth's CORR2 handoff](../../docs/corr2_handoff.md) to measure how closely LingBot-VA's imagined gripper motion corresponds to the motion the robot executes. All 69 assigned episodes were captured and measured. The saved data include the final imagined and executed frames needed for subsequent goal labeling.

## Study and results

The LIBERO-Plus run used the 49 variants selected in the handoff, with initial state 0 and seed 42. These variants were selected using earlier FastWAM outcomes. The success rate describes this selected sample. Ordinary LIBERO-10 used tasks 0–9 with initial states 7 and 8 and seed 42, giving 20 episodes. These samples have different selection rules, so the success counts below serve as descriptive outcomes.

| Sample | Episodes captured and measured | Task successes |
| --- | --- | --- |
| Selected LIBERO-Plus variants | 49 | 35/49 |
| Ordinary LIBERO-10 | 20 | 20/20 |

The primary LIBERO-Plus analysis compared imagined gripper trajectories with a nearest-state lookup baseline. Forecasts were compared with execution within each replanning interval. Errors are measured in pixels at image resolution 128.

| Primary quantity | Estimate |
| --- | --- |
| Imagined trajectory error | 1.9013 px |
| Nearest-state lookup error | 4.1504 px |
| Lookup error minus imagined error | 2.2491 px |
| 95% cluster bootstrap interval for the difference | [1.8122, 2.6877] px |
| Eligible replanning intervals | 602/1,227 |
| Variants contributing eligible intervals | 49/49 |

The bootstrap resampled variants within base tasks, using 10,000 replicates. The positive interval meets the preregistered criterion that the imagined trajectory predicts execution more accurately than the lookup baseline. A sensitivity analysis using the motion-history baseline also yielded a positive difference of 1.2100 px, with a 95% interval of [0.8066, 1.6075] px. The results support correspondence between forecast motion and execution within a plan interval. Establishing a causal effect on task success requires intervention evidence.

| LIBERO-Plus perturbation | Task successes |
| --- | --- |
| Background textures | 10/10 |
| Camera viewpoints | 5/10 |
| Language instructions | 2/2 |
| Light conditions | 8/10 |
| Object layouts | 3/4 |
| Robot initial states | 6/8 |
| Sensor noise | 1/5 |

## Validation and provenance

The initial episode passed the handoff's simulator replay, visible-gripper projection, benchmark identity, and final-frame checks. Automated tracking and alignment gates passed for both samples, including all seven LIBERO-Plus perturbation groups. The primary estimate is conditional on the predefined interval-quality filter, which retained 602 intervals.

Capture and GPU measurement used commit `e273af7319a716a5e1b9d63c3a8f8fd0b625ce46`. The checkpoint was `robbyant/lingbot-va-posttrain-libero-long` at revision `0e89d1e753019988aba484e8da2dc0810e264d9f`.

The OOD CPU report initially failed when it requested a goal question absent from one perturbation group. Commit `2a58eb792b4b2b6d45f7a90c6cb102d0f3eef137` fixes the question selection to require a question to be present and passing both suite and group gates. That report was regenerated from the saved measurements. The original failure, recovery log, and passing regression tests are included in the full handoff archive. The confirmatory and sensitivity readers ran at the frozen capture revision.

## Numerical files and remaining work

- [handoff-results.json](handoff-results.json) records sample sizes, success counts, descriptive results by perturbation, and the first-episode checks.
- [ood_conf.json](ood_conf.json) contains the frozen primary analysis and its intervals.
- [ood_sens.json](ood_sens.json) contains the sensitivity analyses.
Dun Li retains the complete `LingBot-CORR2-handoff.zip` for transfer to Praneeth's team. It contains all 14 capture and analysis archives, including per-episode data, simulator checks, full reports, labeling pages, provenance, and checksums.

Independent human goal labels and the matched OOD-minus-ID comparison remain assigned to Praneeth's team. The full reports mark manual labeling as pending. The setup guide covers installation, reproduction commands, and migration to a replacement GPU host. [Cloud setup](../../docs/corr2_cloud.md)
