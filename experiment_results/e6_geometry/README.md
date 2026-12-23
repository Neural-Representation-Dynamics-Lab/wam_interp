# E6 • Can an image reader tell exactly when a robot succeeds?

**The reader often noticed progress but missed the moment of completion.** On fresh executions, our combined reader's score rose at the success step in 250 of 260 cases. It correctly said **no one command before success and yes at success in 146/260**. The Qwen3-VL hard-negative reader we retrained from [PR 56](https://github.com/Neural-Representation-Dynamics-Lab/wam_interp/pull/56) got **49/260** on the same executions. The simpler matched RGB reader got **139/260**.

We would use these readers to prioritize clips for review. **The study does not validate automatic goal labels for imagined futures or E12 bucket assignment.** It uses simulator truth for execution images and their codec reconstructions. Whether an imagined image shows a different outcome remains an open question.

[Full numerical tables](TABLES.md) · [Methods](METHODS.md) · [Aggregate JSON](numbers) · [Reproduction and image-only inference](../../scripts/e6_geometry/README.md)

## What was tested?

We trained on 1,400 attempts and set cutoffs on 200 others. We [published the scoring code](https://github.com/Neural-Representation-Dynamics-Lab/wam_interp/commit/c7e7a1c6cd1b3347fd5846c403b8278c138fae4e) and then [froze the reader choices, weights by digest, cutoffs and fresh assignment](https://github.com/Neural-Representation-Dynamics-Lab/wam_interp/commit/3355ee36868a043f83010709c67d0554410c6880) before scoring either comparison panel.

* **Prior replication** reuses [200 attempts with published baselines](../e6_goal_readers/HELD.md). We recovered the previous 60 and 67 exact pairs on its 168 successes.
* **Fresh confirmation** uses 30 previously unused starts on the same ten LIBERO-10 tasks. Each start has five policies and two appearances, giving 300 attempts. All were retained. The 150 LIBERO-Plus attempts include 60 camera, 45 background and 45 lighting variants. Other tasks and perturbations remain untested here.

All readers receive the task ID and front-camera RGB. The history readers also get the image four commands earlier. Each frame is judged separately. The reader never receives simulator measurements, a stopping flag or the other member of a known success pair. At the default cutoff all required margins must exceed zero.

| Image reader | Prior exact / 168 | Fresh exact / 260 | Fresh rate | Fresh yes at timeout / 40 |
| --- | ---: | ---: | ---: | ---: |
| Earlier single image, v23 | 60 | 97 | 37.3% | 3 |
| Earlier four-image vote | 67 | 110 | 42.3% | 4 |
| Qwen3-VL-2B hardq, seed 0 | 39 | 49 | 18.8% | 7 |
| Matched RGB | 92 | 139 | 53.5% | 5 |
| Physical distances alone | 96 | 145 | 55.8% | 6 |
| Object patches alone | 88 | 143 | 55.0% | 4 |
| Physical distances and patches | 91 | 138 | 53.1% | 4 |
| Same architecture without auxiliary losses | 91 | 145 | 55.8% | 4 |
| Both additions, ordering and history | 96 | 151 | 58.1% | 5 |
| RGB, ordering and history | 98 | 150 | 57.7% | 6 |
| Fixed combined reader | 97 | 146 | 56.2% | 5 |

The combined reader averages three designs, each with three training seeds. It was fixed before these panels. The highest fresh point estimate among 22 systems is a descriptive observation. We keep the original comparisons. Conditioning on successful executions changes the mix of cases across policies and appearances.

![Counts of exact, late, premature and reversed decisions on the fresh panel](figures/transitions.png)

## Did physical supervision help?

**The primary comparison gave one fewer exact transition than matched RGB.** Adding both physical and spatial training targets changed accuracy by −0.4 percentage points, with a paired 95% interval of [−3.9, +3.1]. The physical-only arm gained 2.3 points [0.0, +4.7]. The history arm with auxiliary targets got one more transition than its RGB counterpart, +0.4 points [−3.1, +3.9]. These results leave small benefits or harms plausible.

With the same architecture, the extra losses reduced mean projected object-center error from **19.13 to 5.30 pixels per coordinate** on a 128-pixel grid. A fixed per-question training median gave 11.90. The supervised arm got 138 exact transitions versus 145 without the losses. The paired difference was −2.7 points [−6.3, +1.1]. The projections include occluded objects.

![Object localization improved while success timing remained uncertain](figures/localization.png)

The combined reader gained **37.3 points** [30.9, 43.8] over Qwen seed 0 and **2.7 points** [−0.4, +5.8] over matched RGB. The systems differ in architecture, training and history access. These contrasts do not isolate the effect of physical supervision. We resampled starts within each task 10,000 times, keeping policies and appearances paired. The intervals are pointwise, conditional on these tasks and fitted readers. [Paired counts and intervals](numbers/prospective/paired.json)

![Matched changes in exact-transition rate with paired intervals](figures/paired.png)

## What did Qwen learn?

We retrained the default single-frame `hardq` arm with [Praneeth's pinned training code](https://github.com/Neural-Representation-Dynamics-Lab/wam_interp/tree/65ec3e28aedaf8f0347f5ba6017b25c2ca7c8ea7/scripts/gr3). We used our own observations, sampler inputs and splits. We did not have his fitted adapters. His published scores come from different rollouts. [Training details and support](METHODS.md#qwen-reproduction)

On **18,000 individual visual questions** across 9,346 fresh execution images, Qwen reached 88.6% balanced accuracy. On the two adjacent whole-task decisions, balanced accuracy fell to 57.9%. Getting both answers right is stricter still. Qwen got 49 pairs right, called both frames incomplete 100 times, called both complete 103 times and reversed the order eight times. The upstream metric code agreed with the four counts for all 22 systems. [Upstream scorer output](numbers/prospective/pr56.json)

A separate check gave the untuned Qwen base and all three LoRA fits identical batches of eight from the last five execution images of every attempt. On fresh starts the base got **7/260**, the three fits got **49, 33 and 44**, and their mean margins got **49**. The mean improved over the base by 16.2 points [12.0, 20.4]. Matched RGB exceeded that mean by 34.6 points [28.4, 40.6]. On prior starts the corresponding counts were 3 for the base, 39, 28 and 32 for the fits and 36 for their mean out of 168.

Re-batching seed 0 changed 28/1,500 whole-task calls on fresh starts and 21/1,000 on the prior panel. The exact totals stayed the same. The primary run used batches of 12 across all streams. Use the [separate sensitivity experiment](numbers/prospective/repeats.json) for comparisons across fits.

![Qwen before and after fine-tuning on the last five execution images](figures/qwen.png)

## Can we automate the decision?

At the fixed zero cutoff, the combined reader got 146 pairs right, 66 late and 48 premature. In 104 cases its score rose without crossing zero. Ten scores failed to rise. A cutoff can split a rising pair in isolation, but different pairs may require incompatible cutoffs. A single cutoff chosen on development got 149 pairs right. With the ending reject rule, both frames received an answer on only 59/260 successes, with 47 exact. [Fresh decisions](numbers/prospective/summary.json)

**How much could recalibration possibly recover?** In a post hoc check, even a shared cutoff chosen with full knowledge of the answers could get at most **161/260** exact with the combined scores. Allowing a different cutoff for each of the ten tasks raised the ceiling to **172/260**. For Qwen seed 0 the same limits were **54/260** and **83/260**. A cutoff can fall between the two scores of one attempt and miss the gap on another. These are mathematical limits on this panel for the existing whole-task scores. They ignore timeouts. We kept no fitted cutoffs from this check. [Derivation](METHODS.md#limits-on-changing-a-cutoff) · [Counts](numbers/cutoff_bounds.json)

![Counts with the original cutoff alongside hindsight limits and the total number of rising scores](figures/cutoffs.png)

**The evaluation time matters.** At the final execution frame the combined reader was right on 194 of 199 yes calls. At eight commands after each eligible replan, it was right on only 15 of 230. Just 19 of the 7,960 scheduled windows landed on a true success. Retrospectively selecting only the last available +8 window retained all 15 hits and removed 200 false positives. The positive share changes because execution stops at success or timeout. A scheduled image can miss the exact success step, and a yes at an earlier window can precede a later success. The three rows below overlap. Only the first uses every eligible window. [Selection counts](numbers/prospective/combined.json)

![Precision of the same reader at all scheduled windows, the last window and the final frame](figures/sampling.png)

Looking at individual requirements highlights the role of persistence. Only 197/15,371 scheduled answers changed over eight commands. Copying the simulator's initial answer got 15,174 right overall and **0/197** right on changes. The combined reader got 14,737 right overall and **173/197** on changes from real images. Using a reconstruction gave 172/197. Using the forecast gave agreement with execution on 154/197. This last count combines forecast differences and reading errors. It cannot separate them. [Detailed tables](numbers/prospective/combined.json)

For the combined reader, only the microwave-door question cleared the pooled execution and reconstruction checks on development, prior and fresh panels. It changed only once on the fresh panel. Under the selective rule, just 14/190 detailed cells passed both measured streams on fresh starts, 21 failed and 155 lacked support. A pooled pass provides little evidence for reliable reading of rare new events. [Support by question](numbers/prospective/requirements.json)

## What changes on LIBERO-Plus?

**The gap persists when we compare the same successful starts and policies.** On fresh starts the policies completed 147/150 ordinary attempts and 113/150 Plus attempts. All 113 Plus successes also had a successful ordinary run. These common successes came from 28 of the 30 starts. On that subset the combined reader timed 75/113 ordinary and 51/113 Plus transitions correctly. Both calls were exact in 39 pairs, ordinary alone in 36, Plus alone in 12 and neither in 26. The difference was −21.2 percentage points [−32.7, −8.3]. The prior panel showed a similar direction at 54/70 and 28/70.

Matched RGB went from 70 to 51 and Qwen seed 0 from 24 to 18 on the 113 fresh pairs. These exploratory comparisons select on both runs succeeding. They cannot tell us how well readers perform on failures. Even with the same starting state and seed, a policy can take different paths across scenes. [Paired appearance counts](numbers/appearance.json)

**What if we hold the motion fixed?** In a separate post hoc check we rendered the same recorded poses under both appearances. On successful trajectories originally run in ordinary scenes, the combined reader was exact on 86/147 ordinary renders and 62/147 Plus renders, a difference of −16.3 points [−25.2, −8.1]. On trajectories from Plus scenes the counts were 61/113 and 50/113, or −9.7 points [−15.8, −3.9]. Qwen's direction differed between the two groups.

All 300 attempts passed the geometry and native-image checks, but small differences remained. Even re-rendering the original appearance changed the combined reader's exact status on 16/260 successes and Qwen's on 21/260. The comparison provides evidence for reader sensitivity to appearance. We cannot assign the full gap between different executions to appearance alone. [Controls, counts and rerun instructions](paired_views/README.md)

![Exact rates after re-rendering the same states in ordinary and Plus scenes](figures/views.png)

## Verification

We reran task 0, slot 0, seed 600000 through the [public simulator driver](../../scripts/e6_geometry/README.md#optional-first-case-check). All ten runs, one per policy and appearance, reproduced the original outcome, actions, saved simulator and object states, predicates, camera bytes, forecast and reconstruction bytes, sampled times and seeds exactly. This checks one assignment on the same A100 and software stack. Other machines may differ. [Replay counts](numbers/replay.json)

Two extraction passes agreed at 187,171 recorded instants across 2,100 attempts. The checks cover 386,713 underlying predicate evaluations. No exact decoded input crossed splits in the 128- or 224-pixel checks. This does not rule out similar scenes or pretraining exposure. [Full audit](numbers/full_audit.json) · [Re-extraction](numbers/full_targets.json) · [Overlap checks](numbers/full_exposure.json)

We separately ran the packaged readers on the last five images of all 500 held attempts. Both CPU and GPU versions of the combined reader matched the original **4,750 binary answers**. Qwen processed one request at a time on the GPU. Its exact count stayed at 39/168 on the prior panel, with eight pairs changing status. On fresh starts six pairs became correct and four became incorrect, giving 51/260. The original batched 49/260 remains the primary result. [Portability checks](numbers/kit.json)

Using the saved predictions, a CPU rerun in the original Linux environment reproduced 93/93 analysis files byte for byte. Windows reproduced 89/93 exactly. Only one training reference median and 177 sums of absolute physical errors differed, all by less than 7 × 10⁻¹⁶ in relative terms. The two calculations gave the same cutoffs and decision counts. All 5,000 blind images matched the decoded and resized source recordings pixel for pixel. [Host comparison](numbers/host_check.json) · [Rebuild procedure](METHODS.md#rebuilding-the-analysis)

From the root of this repository, with Python and NumPy installed in the active environment, run

```bash
python -I experiment_results/e6_geometry/verify.py
python -I experiment_results/e6_geometry/tables.py --check
```

The verifier checks the submitted counts, uncertainty calculations, source digests and file inventory without downloading weights. [The study driver](../../scripts/e6_geometry/README.md) explains how to collect, train and evaluate on Linux. The optional warm start and historical comparisons use private checkpoints. Raw images, private keys for the blind panel, per-image scores and trained weights are excluded from this release.
