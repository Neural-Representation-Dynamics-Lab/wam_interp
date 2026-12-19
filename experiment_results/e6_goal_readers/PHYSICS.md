# Which physical instant does a saved state describe?

While preparing the [supervisor comparison](SUPERVISION.md), we observed a surprising failure before running a VLM. The geometric reader and the simulator agreed with one another when we restored the earlier 600 executions. They both disagreed with the recorded success signal at **18 of 1,200** instants. All 18 occurred one command before a real success. All 600 final determinations agreed. A test using only final outcomes would have missed this.

We wrote a [separate replay plan](PHYSICS_PLAN.md) after discovering those 18 cases and before examining the 200 new executions. Both calculations use the same archived state. Neither looks at the saved predicate truth or recorded positions to construct the evidence.

## Why one dynamics step could matter

In this configuration, a control command spans multiple physics updates. During the last update the simulator computes object transforms and contacts, then integrates velocities and positions. A success check can use both the most recent joint position and cached transforms. Running forward dynamics again on the saved integration state refreshes those transforms. An object crossing a boundary in that small interval can get a different answer.

We compared two restorations. **Forward** loads the saved positions and velocities, then refreshes the derived geometry. **Cached** starts from the same state but inverts only the final position update for the derived quantities. For [semi-implicit Euler](https://mujoco.readthedocs.io/en/3.3.2/computation/index.html#integrators), position advances with the updated velocity. We passed that velocity and one negative physics timestep to [MuJoCo's position integrator](https://mujoco.readthedocs.io/en/3.3.2/APIreference/APIfunctions.html#mj-integratepos), including quaternion updates. We refreshed transforms and contacts there and restored the integrated joint readings for switches and doors without refreshing the geometry again. See [measurement_clock.py](measurement_clock.py).

This tests what was present when the data were recorded. It does not undo a whole robot command, reconstruct arbitrary earlier states or move a video frame. It relies on this integrator and control loop. Use a temporary environment and discard it after reading the measurements.

## A check against independent coordinates

We compared every object coordinate with the original float32 measurements. The position statistic for a snapshot is its largest absolute coordinate difference over all objects and axes. We show the number of snapshots with any error above one micrometer, the maximum error in millimeters and mismatches with saved overall success. Component-level comparisons and arithmetic means of the snapshot maxima are in the [numerical record](numbers/measurement-clock.json).

| Sample | Appearance | Geometry | Above 1 micrometer | Max error (mm) | Task disagreements |
| --- | --- | --- | ---: | ---: | ---: |
| 600 | Ordinary | Forward | 596/600 | 2.3735678 | 8/600 |
| 600 | Ordinary | Cached | 0/600 | 0.0000595 | 0/600 |
| 600 | Altered | Forward | 479/600 | 2.3670340 | 10/600 |
| 600 | Altered | Cached | 0/600 | 0.0000587 | 0/600 |
| 200 | Ordinary | Forward | 196/200 | 2.3654349 | 3/200 |
| 200 | Ordinary | Cached | 0/200 | 0.0000595 | 0/200 |
| 200 | Altered | Forward | 160/200 | 2.3944638 | 3/200 |
| 200 | Altered | Cached | 0/200 | 0.0000566 | 0/200 |

**The discrepancy repeated on the new starts.** After an ordinary forward call we again found six premature positives on 400 instants, three under each appearance. The largest absolute coordinate difference was 2.3945 mm. Recovering the cached geometry brought every coordinate to within 0.000060 mm of its recorded float32 value.

On this second panel the recovered simulator and the independent rule each agreed with **all 800 component values** and **all 400 whole-task outcomes**. The original 600 executions supplied 2,400 component values and 1,200 outcomes. The same calculation reproduced every one of them. This establishes a way to check archived execution labels on these pinned tasks. It requires the simulator state and knowledge of the exact success criteria.

## Would a vision-language model notice?

We repeated the four physical-tool arms with exactly matched query ordering for the two restorations. **Main** is the original forward run, interleaved with the other six arms. **Repeat** uses those same inputs in the new batches. **Cached** uses the adjusted measurements in the same order as Repeat. The matched comparison is Cached minus Repeat. The other contrast measures the effect of grouping the same examples differently.

The first three result columns count exact no-to-yes transitions among successful attempts. Percentage-point intervals resample starts within task. The final two columns count changes in the forced binary reply among inputs where numerical or flag text changed and among byte-identical prompts and images, respectively. Both counts span successes and timeouts. The accuracy of a physical-tool verdict says nothing by itself about inferring those measurements from generated images.

| Model | Executions | Evidence | Main | Repeat | Cached | Change, pp [95%] | Changed replies | Identical input flips |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | 600 | Readings | 13/506 | 14/506 | 14/506 | +0.00 [-0.59, +0.60] | 2/1107 | 0/93 |
| Qwen | 600 | Gray | 0/506 | 0/506 | 0/506 | +0.00 [+0.00, +0.00] | 0/1107 | 0/93 |
| Qwen | 600 | Opposite time | 0/506 | 0/506 | 0/506 | +0.00 [+0.00, +0.00] | 3/1107 | 0/93 |
| Qwen | 600 | Flags | 30/506 | 30/506 | 31/506 | +0.20 [+0.00, +0.59] | 0/21 | 1/1179 |
| Qwen | 200 | Readings | 7/168 | 7/168 | 7/168 | +0.00 [-1.20, +1.27] | 4/363 | 0/37 |
| Qwen | 200 | Gray | 0/168 | 0/168 | 0/168 | +0.00 [+0.00, +0.00] | 0/363 | 0/37 |
| Qwen | 200 | Opposite time | 0/168 | 0/168 | 0/168 | +0.00 [+0.00, +0.00] | 0/363 | 0/37 |
| Qwen | 200 | Flags | 15/168 | 15/168 | 15/168 | +0.00 [+0.00, +0.00] | 0/7 | 0/393 |
| Molmo | 600 | Readings | 123/506 | 121/506 | 130/506 | +1.78 [+0.60, +2.99] | 21/1107 | 0/93 |
| Molmo | 600 | Gray | 153/506 | 153/506 | 152/506 | -0.20 [-1.79, +1.41] | 23/1107 | 0/93 |
| Molmo | 600 | Opposite time | 7/506 | 8/506 | 6/506 | -0.40 [-1.17, +0.20] | 18/1107 | 0/93 |
| Molmo | 600 | Flags | 346/506 | 346/506 | 363/506 | +3.36 [+2.04, +4.73] | 16/21 | 1/1179 |
| Molmo | 200 | Readings | 45/168 | 45/168 | 44/168 | -0.60 [-2.87, +1.71] | 8/363 | 0/37 |
| Molmo | 200 | Gray | 61/168 | 60/168 | 64/168 | +2.38 [+0.57, +4.32] | 4/363 | 0/37 |
| Molmo | 200 | Opposite time | 4/168 | 3/168 | 3/168 | +0.00 [+0.00, +0.00] | 5/363 | 0/37 |
| Molmo | 200 | Flags | 122/168 | 122/168 | 127/168 | +2.98 [+1.18, +4.85] | 5/7 | 0/393 |

### Which differences are large enough to matter?

The timing correction changed the text of 1,107/1,200 numerical reports in the original sample and 363/400 in the new one. Only 21 and seven reports differed when reduced to individual pass/fail flags. We count every check separately, including checks that cannot change whole-task success because another requirement already fails.

For Molmo with flags the matched change was **346 to 363** exact transitions on the 506 earlier successes and **122 to 127** on the 168 new successes. On the latter sample the difference was +2.98 percentage points [1.18, 4.85]. The numerical geometry result on new starts moved from 45 to 44. Qwen's flags produced only 15 exact transitions on the new successes under either restoration. The direct rule gave 162 exact transitions after an ordinary forward call and 168 after matching the recorded clock.

The two models each changed one flag-based verdict among the 1,179 earlier queries whose own text and pictures were identical across restorations. Qwen's one extra correct pair in that row therefore cannot be attributed to its own flag text changing. The models also sometimes changed an answer between the original and regrouped forward runs. These controls caution against treating a single changed answer as a timing effect. On the 200 new episodes there were zero reply changes in any matched arm with unchanged individual inputs.

[All estimates, timeout alarms and disagreement counts](numbers/measurement-clock.json) · [Paired resampling](clock_statistics.py) · [Offline checks](verify_clock.py)

The original video comparison still uses the archived step labels. These checks supplement it. The limitation applies when a downstream analysis restores a trajectory and recomputes contacts or derived positions. It does not change the labels captured directly during execution.

## Reproduce the timing effect without a recording

A [two-body test](../../tests/test_e6_goal_reader_release.py) uses MuJoCo 3.3.2 with no robot assets. A free sphere moves 2 mm in 2 ms, closing a 1 mm gap. A separate joint moves from 0.499 to 0.501 during that same step. Immediately after the step, the joint has crossed its threshold but the cached contact count is zero. Forwarding the saved state gives one contact. [Restoring the cached geometry](measurement_clock.py) recovers zero contacts and the recorded pose, while preserving the integrated joint value. The test also checks that a fourth-order Runge–Kutta integrator is refused.

From the repository root, with `numpy`, `pytest` and `mujoco==3.3.2` installed, run

```bash
python -m pytest -q tests/test_e6_goal_reader_release.py -k cached_contact
```

The optional physics test skips when MuJoCo is absent. The aggregate checks require no simulator.
