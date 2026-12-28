# E1 and E3: which parts of the imagined future does the policy use?

A world action model imagines a short video of the future and then acts on it. These experiments change one thing in that video, or in
the scene the model sees, and measure what the policy does.

- **E1, semantic sensitivity:** does the policy respond to a part of the future that matters for the task, such as where the target is?
- **E3, selectivity:** does it ignore parts that do not matter, such as the colour of the table?

Experiments 1 to 4 are the main run, 5 to 9 follow up on what it showed. They use Fast-WAM (Optional IDM), LingBot-VA (LIBERO-Long)
and OpenWAM. There are two exceptions. OpenWAM did not run in experiment 4, but ran two of the same edits later, in experiment 7. Experiment 9 is
Fast-WAM only.

## The experiments

Each folder has a README that first explains the experiment and then gives the results.

| Folder | Question | Short answer |
|---|---|---|
| [`1_competence`](1_competence) | Can the policies still do the task if the scene really changes in this way? (needed to read the rest) | Yes, except when the mug is turned around |
| [`2_one_chunk_edits`](2_one_chunk_edits) | Does the hand follow the target, the arm, a distractor or the colours shown in the future? | It follows the arm (75 to 92% of a 3 cm shift), not the target alone (-7 to -11%). The rest moves it by 1 to 3 mm |
| [`3_grasp_side`](3_grasp_side) | Does it take the mug at the side the future shows? | It copies the side and the depth. No claim about the side, because experiment 1 failed for it |
| [`4_edited_future_episodes`](4_edited_future_episodes) | What do such edits cost over whole episodes? | An arm that drifts 3 cm costs 32.5 points on Fast-WAM and 81 on LingBot-VA. Colours and distractors: no clear loss |
| [`5_later_start`](5_later_start) | Is the target used after all when the hand is close to it? | No, the same picture |
| [`6_normal_view`](6_normal_view) | When the scene looks different, does the imagination fail or the side that acts? | Fast-WAM: mostly the acting side. LingBot-VA: the imagination. OpenWAM: no loss to explain |
| [`7_arm_or_objects`](7_arm_or_objects) | Does the policy need the arm or the objects in its future? | It needs the arm's motion. Deleting the objects costs 2 to 6 points |
| [`8_same_motion`](8_same_motion) | Does it hurt when the video looks different from the live view, although its motion is right? | Yes in three cases: Fast-WAM on light and camera changes, OpenWAM on camera changes. Not in general |
| [`9_brightness`](9_brightness) | Is that the mismatch, or a video that looks too much like training? (Fast-WAM, light) | Not settled. The mean brightness alone does not explain it |

## What the results say together

- All three policies use the future as a guide for their own motion: they go where the shown arm goes.
- They hardly use what the future shows about the task itself. A target drawn somewhere else does not move the hand along with it, and
  most LIBERO-10 episodes are still solved when every object is missing from the future.
- The models differ in how much they depend on the future. With a completely still picture Fast-WAM still solves 75%, LingBot-VA and
  OpenWAM solve nothing.
- The look of the future matters too, but not everywhere. When the video does not look like the live view, Fast-WAM and OpenWAM can lose the
  task although the shown motion is right. LingBot-VA shows no such loss.

## What they do not say

- Most futures here are drawn by the simulator from a planned motion. They are not the model's own videos (experiment 6 is the exception). In
  experiment 8 Fast-WAM solves 81% with drawn videos and 97.5% with its own, when nothing looks different.
- A mismatch between video and live view is not a general cause of failure. It clearly costs success in three of the eight cases tested one
  by one, all with drawn videos. Whether the light case is the mismatch or a video that looks too much like training is open.
- "Not needed" is only settled statistically where the tables say so. For the objects in experiment 7 that is OpenWAM alone.
- "The target alone" is a clean "not sensitive" for Fast-WAM in experiment 2 and for LingBot-VA in experiment 5. In the other cases the
  arm moves slightly the *other* way, and the interval touches the -0.10 bound, so the fixed rule calls it inconclusive.
- All tasks are from LIBERO-10 and LIBERO-Plus.

## Files

Every experiment folder has the same kinds of files:

| File | What it holds |
|---|---|
| `README.md` | the experiment, the results, the limits |
| `results.json` | every number of the tables and more, per model: mean, 95% interval (`low`, `high`), `n`, `p`, verdicts |
| `episodes/<model>/<condition>.json` | one record per full episode, one per line: `success`, `steps`, seed, task, when and where the fingers closed |
| `starts/<model>.json` | one record per start of a one-chunk test, one per line: cells, size of each edit in the video latents, checks |
| `hand_paths/<model>.npz` | the paths of the hand in the one-chunk tests, one array per cell: starts x seeds x steps x xyz in metres. `starts` and `seeds` name the first two axes, NaN means that the start has no such cell or step. `script/...` is what the video shows |

A name like `t4_s12` is LIBERO-10 task 4, initial state 12. `v2248_42` is LIBERO-Plus variant 2248 with seed 42. A record with `"skipped"`
was left out before the model ran, and says why.

Also here:

- `setup/`: the strength of every tint, the smoke test, and the checks each model had to pass before its long runs.
- `code/`: the code as it ran, with the protocols. `PROTOCOL.md` covers experiments 1 to 4, `PROTOCOL_3.md` 5 and 6, `PROTOCOL_4.md` 7,
  `PROTOCOL_5.md` and `PROTOCOL_6.md` 8, `PROTOCOL_7.md` 9.
- `tables.py`: recomputes everything from the raw records.

```bash
python tables.py --check      # numpy only, under a minute, changes nothing
```

The hand paths of all full episodes (about 570 MB) are not included, except those the analysis needs.

## How it was run

- 23 to 28 December 2026 on H200 GPUs. MuJoCo 3.3.2 and robosuite 1.4.1, pictures drawn on the CPU (OSMesa). `src/` as at commit `10e5131`.
- The questions, starts, edits and rules were fixed before the models ran. One line was added after the smoke test, on starts that are not
  used here: a verdict for an arm that clearly moves the opposite way.
- More starts for LingBot-VA and OpenWAM were planned from the beginning, if time was left. They ran, so all three models have 157 starts in experiment
  2, and 104 per model in experiment 1. `PROTOCOL.md` still gives the smaller first numbers.
- Intervals are 95%, from 10,000 resamples of tasks and of the starts or scenes inside them. The main tests of a model are corrected
  together (Holm). In the verdicts, p is the corrected value. In experiments 6, 8 and 9 it asks whether the effect differs from 0, in the
  others whether it lies beyond its bound.
- `code/` is the last version of the package. Experiments 1 to 8 ran on earlier versions of it. The parts they share were extended in between,
  and up to experiment 7 each new version first repeated recorded episodes of the earlier one exactly. Experiment 9 repeated 200 episodes of
  experiment 8 as part of its design, all with exactly the same outcome.
- Experiments 8 and 9 were planned after the results of 6 and 8 were known. Their rules were again fixed before their models ran. What was compared
  only afterwards is marked in the text and kept under `added later` in `results.json`.
- On the node one of the package's own tests failed, because it asked for a distance of exactly 0 and got 2.6e-16 m. Experiments 5 to 7 were
  started without that set of tests. The checks on the real models ran and passed before each of experiments 5 to 9
  (`setup/checks_before_the_long_runs.json`).
