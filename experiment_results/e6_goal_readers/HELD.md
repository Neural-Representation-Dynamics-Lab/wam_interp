# Does a change detector transfer to the instant of success?

## Hold history fixed and vary one picture

At the end of an execution, take the front-camera images at T−8 and T−4. Complete that history once with T−1 and again with T. Keep the reference picture, opening bit at T−8 and all earlier inputs identical. The two calls are independent. Neither receives the other terminal picture. The first interval is seven commands, the second eight. We never tell the reader which call it is answering.

On a success, a reader must say **no at T−1 and yes at T** for the conjunction of the task requirements. On a timeout it must say no to both. The simulator stops at the first success. We checked the history and both answers against the command log. This test conditions on being close to the end and does not ask when the robot should stop. It addresses a potential confound in the [rolling history comparison](ONSET.md), where previous context could change between adjacent calls.

### What happened on the original 600 executions?

Success columns partition 506 episodes. A yes at both times is an early alarm even when the answer at T is correct. Timeout counts show how often the reader correctly rejected both pictures.

| Method | Correct pair | Both no | Both yes | Reversed | Both no on timeout /94 |
|---|---:|---:|---:|---:|---:|
| Copy the opening | 0 | 506 | 0 | 0 | 94 |
| Single image | 193 | 286 | 24 | 3 | 91 |
| Locked ensemble | 210 | 242 | 51 | 3 | 92 |
| Opening and endpoint | 214 | 247 | 45 | 0 | 91 |
| Additional end scores | 181 | 310 | 14 | 1 | 92 |
| Differences alone | 167 | 306 | 33 | 0 | 94 |
| Within-window comparison | 193 | 269 | 44 | 0 | 93 |
| Same model, alternate cutoff | 198 | 261 | 47 | 0 | 93 |

The [within-window comparison](CHANGE.md) reduced false alarms at ordinary +8 samples. It gave up exact timing here. Against opening and endpoint, it won 17 success pairs and lost 38, a difference of −4.15 percentage points. A 95% interval over starts within task was [−6.92, −1.55] and one over tasks was [−7.36, −1.56]. On the ordinary scenes the counts were 119 versus 138 out of 296. On the variants they were 74 versus 76 out of 210.

The single-image and within-window readers each got 193 pairs right but agreed on only 160 correct pairs. One pair in 600 had identical decoded end pictures. We retained all 600. The locked ensemble scored 210 pairs in this experiment and 217 when the history could move. Since both the history convention and the seven-command input differ, the gap does not isolate a single feature.

[Exact counts, uncertainty and paired comparisons](numbers/fixed-prefix.json) · [Reader selection](CHANGE.md) · [Code for reproducing the intervals](resample_change.py)

## The separate test on later starts

We designed the test after seeing the exploratory results above. We froze the models, operating points, inputs and comparison on both views before the new runs. The record is local. No public preregistration is implied. Each physical start occurs with all five policies and two appearances. The ten instructions and simulator scenes are familiar. All assignments are made without using outcomes.

Before the first new rollout on 19 December 2026 we committed to the full allocation of **200 executions**. These use 20 distinct starts (two per task), five policies, and both the ordinary and altered appearances. Of the 20 assigned appearance variants, nine change the camera, six the background and five the lighting. Both suites passed initial-state checks before collection. The assignment file has SHA-256 `d03b922c8f4a16629d6211487ea55f387529486d68879a6a51fcfa74a9d6f5a8`. Neither its contents nor outcomes from this panel were used to tune the detectors.

For the primary test we use **all complete +8 windows**, including the first available window. We count changes in the individual requirements. The new method must make fewer absolute errors than copying the starting bit **and** increase change F1 over the opening-and-endpoint classifier in **both** camera and reconstructed images. A stronger criterion asks whether both differences exclude zero with the right sign on each stream when entire tasks are resampled. The forecast is scored separately against the subsequent execution. It cannot make the controls pass. The exact completion comparison above is secondary.

Each score is pooled over eligible questions. We make 10,000 paired bootstrap draws retaining all policies and appearances for each start. We resample the same number of starts with replacement within each task, then separately resample ten whole tasks. The second interval measures sensitivity to task composition. It does not establish performance on unseen tasks. Seed 18122026 is used for the new panel and both boundary checks. The [earlier change analysis](CHANGE.md) used 20261217.

We also replayed the observation pipeline across devices on three ordinary task-0 examples for each policy. The locked ensemble on a laptop GPU and on the A100 agreed on 1,938 of 1,938 binary calls, two requirements on each of 969 image histories. Continuous margins differed by up to 0.04167. This numerical replay checks input alignment and the ensemble decisions for those examples. It gives no guarantee of bitwise equality or of agreement on a new example.
