# Imagined vs executed video in video world-action models (CORR2)

Does a video world-action model do what its imagined video shows? We record the video the policy imagines next to what
the robot then does, from the same states, for LingBot-VA (the main model), Fast-WAM's optional-IDM checkpoint and
Faster-WAM (for comparison). In-distribution runs use LIBERO-10 in simulation; out-of-distribution runs use
LIBERO-Plus (E7's variants).

Code: capture, frozen analysis scripts and tests are in the code PR this one depends on. Out-of-distribution runs,
the dark-scene check and the goal buckets are still running; their rows say so and are filled in as they finish.

Protocol: for every confirmatory run the measure, decision rule, smallest effect of interest and prediction were
written before the run, and the analysis code was frozen (sha256 below). Fresh starts (LIBERO-10 inits 3-6) that the
pilot never used. Intervals are 95%: "t" is an episode-level t-interval, "boot" a cluster bootstrap over episodes
stratified by task (10,000 draws). Pixels are at each model's frame size (LingBot-VA 128 px, Fast-WAM and Faster-WAM
224 px).

## 1. The robot carries out the future it imagined

From one restored state we sample 4 imagined videos x 2 action seeds and execute each. "Crossed minus matched": the
real outcome is compared with the video it came from (matched) and with the other sampled videos (crossed), as mean
squared pixel difference in a crop around the hand.

| Finding | Numbers | Status |
|---|---|---|
| LingBot-VA's real outcome matches its own imagined video better than the other sampled videos | crossed - matched +140 [61, 220] (t), [92, 190] (boot); 87% of 242 state x action-seed cases; 0.26 of the real-outcome spread; crop shifted away from the hand: +0.1 [-1.6, 1.8] | confirmed (20 fresh episodes; pilot +216) |
| Faster-WAM does too, more weakly | +8.7 [5.2, 12.3] (t); 80% of 292 cases; 0.10 of the real-outcome spread | confirmed (20 fresh episodes) |
| LingBot-VA: the sampled video, not the action sampler, decides most of where the hand ends up | spread (sd) from the video 0.63 px, the action sampler 0.26, residual 0.07; share from the video 0.85; var video - var action +0.27 [0.12, 0.42] px^2 (t) | confirmed (20 fresh episodes) |
| Faster-WAM: video and action sampler matter about equally | sd 0.26 / 0.35 / 0.11 px; share from the video 0.34; -0.049 [-0.132, +0.034] px^2 | confirmed, as predicted |

The two LingBot-VA rows were the run's two primaries: Holm-adjusted p 0.003 each. The imagined frames are identical
across action seeds (121 / 121 states), so the action-seed spread is not shown in the video.

## 2. The imagined hand path matches the executed one

| Finding | Numbers | Status |
|---|---|---|
| LingBot-VA's imagined hand path tracks the executed one closely | path error 1.43 px (run 1) / 1.41 px (run 2); hold still and keep velocity are worse by 8.3 / 8.5 px | confirmed |
| The imagination beats looking up the nearest state in another run of the same task | LingBot-VA +1.86 [1.08, 2.63] px (t), replicated +1.92 [1.23, 2.61]; lookup that also matches recent motion +1.46 / +1.28; Faster-WAM +3.15 [1.94, 4.36], motion-matched +2.03 [1.17, 2.88] | confirmed (LingBot-VA twice, Faster-WAM once) |
| It does not know more than the present state | another sampled run from the same restored state predicts the path to 0.38 px (LingBot-VA) / 0.30 px (Faster-WAM); the tracked imagination 1.48 / 2.49 px | check on the pilot; the wording "beyond the present" is retired |

## 3. Fast-WAM IDM under scripted futures (E7's 32 starts)

Same starts and scripted futures as `experiment_results/fastwam_e7_scripted_future`, edited. "Toward" is how far the
chunk moves toward the scripted target, as a fraction of the object separation. Unedited: 0.7733 (E7: 0.7731).

| Finding | Numbers | Status |
|---|---|---|
| It reads the video's timing | half-speed video: the chunk goes 69% as far; dT 0.237 [0.179, 0.310] | pre-registered, one run |
| It is not invariant to a dimmed imagined future (observation not dimmed) | follows the video 0.111 [0.095, 0.128] less (14%); endpoint moves 1.96 cm vs a seed floor of 0.24 cm | pre-registered, one run; the prediction (invariant) was wrong |
| A consistently darker scene barely matters; a future that looks worse than the present does | E7's Light Conditions variants -0.028 [-0.037, -0.020]; Sensor Noise -0.100 [-0.164, -0.036] | lead (post hoc) |

## 4. Out of distribution (LIBERO-Plus, Fast-WAM IDM): running

62 E7 variants x seeds 52 and 53 (held out from E7's seeds 42-51), init 0, 124 episodes.

| Finding | Numbers | Status |
|---|---|---|
| Recording does not change the policy | success 33 / 76 vs 32.0 expected from E7's per-variant 5-seed rates; 0 successes on E7's 13 never-solved variants | check (76 of 124 episodes) |
| In dark scenes the imagined future is brighter than what happens | imagined / executed brightness 1.06-1.15 at 8 steps ahead, rising with the horizon; other variant types 0.96-1.04; familiar scenes 1.00; the video encoder round trip 1.00 | lead (4 episodes); confirmatory run on the unread episodes in progress |
| Imagined path vs nearest-state lookup out of distribution, and OOD minus ID | - | running |

## 5. Goal buckets (imagined goal x success): blocked on labels

| Finding | Numbers | Status |
|---|---|---|
| Qwen2.5-VL-7B cannot label goal facts on these frames | balanced accuracy 0.5 on every type (answers "no") | failed the gate |
| Claude (blind contact sheets) labels some goal facts reliably | passes the gate (balanced accuracy >= 0.85 on real and round-trip frames) on 4 of 17 types: stove on, bowl in drawer, mug left of plate, mug on plate | gate read on 29 LingBot-VA episodes |
| The last goal fact of each task cannot be checked yet | 9 types: successful episodes end at the success step, so no chunk-end frame shows the finished goal | fix running: final frames saved by the new captures |

## Limits

Simulation only. Hand position only: objects and contact are not measured yet. Crossed minus matched shows the
execution follows the sampled video but cannot separate a picture-level plan from coupling inside the model.
LingBot-VA is read at 128 px.

## Frozen analysis code (sha256, first 16)

| File | sha256 |
|---|---|
| `scripts/corr2_confirm/conf.py` | 8ad7e504595d4109 |
| `scripts/corr2_confirm/posthoc.py` | cd245e276f268a4b |
| `scripts/corr2_confirm/sens.py` | a4f41ca37addc6d4 |
| `scripts/corr2_confirm/varcomp.py` | 36bebe6df34e4590 |
| `scripts/corr2_confirm/c1_checks.py` | f831e0665790468f |
| `scripts/corr2_confirm/tci.py` | fc9c50f0565236f0 |
| `scripts/corr2_confirm/clab.py` | f31169888aaa57ba |
| `scripts/corr2_confirm/ood.py` | 5d4ce7bba5e5a025 |
| `scripts/sem1_read.py` | 86496dcd54937bc9 |
