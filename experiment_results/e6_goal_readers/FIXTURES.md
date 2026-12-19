# A saved state can omit the target location

A demonstration can pass a check on every value of the saved simulator state and still give a different success label after a reset. Across **120 demonstrations**, changing the reset seed changed 49 of 63,943 individual requirement labels. Sixteen demonstrations contained at least one difference. In three, the first whole-task success moved by up to 39 commands. In a fourth, success occurred at only one of the two settings.

The discrepancy appeared when checking whether two previous rendering experiments used identical labels. It led to the following controlled replay. This is a finding about restoring demonstration states in the tested version of LIBERO. It does not imply a problem with any policy's perception or the recorded label in its own simulator.

## What moves when a demonstration is restored?

The LIBERO [state setter](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/envs/env_wrapper.py) assigns the flattened simulation state. The [fixture initializer](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/envs/bddl_base_domain.py) writes the placement of a fixed object directly into the MuJoCo model's body position and orientation. Restoring the state does not overwrite these model fields.

For each of the ten tasks we read the saved state sequences for demonstrations 38–49 from the [pinned LIBERO release](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_10). We checked that the two rendering experiments used byte-identical state sequences. The first used reset seed `20261215 + task`, the second `20261217 + task`, with zero-based task numbers. We evaluated all 33,081 states under four conditions.

1. Use the first reset. Save the position and quaternion of every fixture root in the model.
2. Use the second reset. Save the same fields. Evaluate each requirement again.
3. Keep the second environment, substitute the first reset's fixture poses and restore the same states again.
4. Restore the second environment's fixture poses and repeat the check.

Both resets reproduced their own archived truth sequences exactly. All six fixture roots moved. The largest change in position was 11.19 mm. The orientations stayed the same. **All 63,943 answers matched the first reset after step 3. All matched the second after step 4.** We do not know the intended fixture pose at the original demonstration recording from the state vector alone.

| Task | Fixture with changed labels | Translation | Demonstrations affected /12 | Requirement labels changed | Changes in first onset, requirement / whole task |
|---|---|---:|---:|---:|---:|
| 5 | Desk caddy | 11.19 mm | 7 | 31 | 3 / 3 |
| 8 | Stove | 7.13 mm | 1 | 9 | 1 / 1 |
| 9 | Microwave | 9.33 mm | 8 | 9 | 8 / 0 |
| Other seven | No changed labels | Up to 8.55 mm | 0 of 84 | 0 | 0 / 0 |

There were 40 whole-task disagreements in eight demonstrations. A difference in one requirement can leave the task answer unchanged if another requirement remains false. The first onset is the first observed false-to-true change, counting the absence of any change on one side as a disagreement. The command counts are correlated within a demonstration. Twelve of 228 requirement histories changed their first onset. These are counts on two chosen seeds.

The earlier four-appearance bank agreed internally on all truth histories. The later two-appearance bank did too. We kept each image paired with the label in its own model. [The timing comparison](STRESS.md) also reports a sensitivity check restricted to the 104 demonstrations where both banks agreed.

## Could a single-picture reader see the difference?

We took all 49 states where one requirement disagreed. In one environment per affected task, we restored the dynamic state and changed only the fixture poses. We verified the simulator answer before scoring, then reapplied the second placement to check that the photographs repeated. Each image was an upright 128 × 128 front view, encoded at JPEG quality 94. We queried the frozen single-picture readers in shuffled order with their original thresholds. Each model saw **one picture per call**. No timing, reset or pairing information was supplied.

Every pair differed in the raw camera and in the decoded JPEG. The mean absolute channel difference on a 0–255 scale was 0.93 before encoding and 1.14 afterward. The 98 decoded photographs were all distinct and none matched the training photographs we checked.

| Reader | Correct on first setting /49 | Correct on second /49 | Positive scored higher /49 | Both decisions right /49 | Both whole-task decisions right /40 |
|---|---:|---:|---:|---:|---:|
| v01 | 40 | 11 | 24 | 2 | 0 |
| v23 | 32 | 18 | 30 | 1 | 0 |
| v24 | 32 | 17 | 25 | 0 | 0 |

No reader tied the scores of a pair. None flipped the answer to any of the 18 unchanged companion requirements. The two settings had 13 and 36 positive answers among the 49 affected requirements. Calling all 49 negative would get 36 right in the first setting, 13 right in the second and both decisions right in zero pairs.

These cases were selected **because** a small physical shift flipped the simulator answer. Adjacent instants share trajectories, and only three fixture types contributed. Their failure rate cannot estimate the overall error rate. Compare the [larger fixed-arm changes](STRESS.md), where v24 answered 652 of 720 pairs correctly. The two experiments differ in the type and size of the edit. We did not use these 49 pairs for fitting or cutoff selection.

## Does this change the comparison between appearances?

We ran the standalone seed replay on all ten tasks. It reproduced both complete sets of archived predicate answers and the substitution and reversal checks. We then checked the actual reset protocol of the policy experiment. That experiment already paired the effective seed with each initial state across policies and appearances. It did not reuse one bank's answers for a different reset.

We reconstructed the 60 assignments on both suites at both policy camera resolutions, 128 and 256, without loading a policy. All **240 resets** restored the requested dynamic state exactly. At each resolution all 60 ordinary and variant pairs had identical dynamic states and fixture transforms. The first front-camera image differed on every pair. Thirty starts included at least one fixture root, giving 36 root comparisons per resolution. The remaining 30 had no fixture in this registry. Comparing resolutions within each suite also reproduced all dynamic states and poses.

We compared position differences in Euclidean norm and orientation differences componentwise after allowing either quaternion sign, using tolerance 10⁻⁸. All measured differences here were zero. This tests the recorded reset procedure, before any policy-specific warm-up commands. It cannot reconstruct unlogged simulator changes in a past process.

### Additional starts

We repeated the independent resets on the 20 additional physical starts before collecting the new outcome panel. All **80 resets** restored the requested simulator state exactly. Ordinary and altered views agreed on the dynamic state on 20/20 starts at each resolution. The 12 registered fixture roots on the ten applicable starts agreed in both position and orientation at both resolutions. None of the ordinary and altered front-camera frames was byte-identical. Repeating each scene at the other resolution also gave the same state and registered poses. This checks placement and appearance differences at reset. It cannot establish equivalence of the trajectories after an action.

## How to verify a restoration

When comparing two appearances, fix the reset seed as well as the state. Compare each fixture's root transform after applying the saved state. Check the actual goal predicates even when the gripper, joints and movable objects appear to match. If a study needs to restore the exact scene later, retain the fixture transforms or full scene model with its state.

The [optional replay](replay_fixtures.py) checks every state bank and the four complete sets of predicate answers against the [aggregate record](numbers/fixtures.json). This command needs the repository installed in the ordinary LIBERO environment, h5py, the simulator assets and ten HDF5 files. It does not need policy weights. Use the same simulator checkout and dependency versions as the captured study. From the repository root on Linux run

```bash
export DEMOS=/path/to/LIBERO-datasets/libero_10
export PYTHONPATH="$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
python -B experiment_results/e6_goal_readers/replay_fixtures.py --demos "$DEMOS" --task 5
# Remove --task 5 to repeat all ten tasks.
```

The environment is closed after each test. This utility changes the diagnostic model in memory and never writes to the input directory. The offline [count checks](verify_fixtures.py) do not load the simulator.
