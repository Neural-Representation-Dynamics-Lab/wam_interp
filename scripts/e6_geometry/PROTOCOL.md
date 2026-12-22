# Physical supervision for the E6 visual goal reader

The primary question is whether supervising **distance to a task boundary** and the **visual location of the participating objects** improves an image-only reader on new physical starts. Each decision must stand alone. A reader never gets simulator geometry, outcome, initial state index, replan index, ending flag, or another reader's verdict as evidence at deployment. It may use the requested task and its normal RGB frames. We do not give it an ordered pair known to straddle success.

## Data and allocation

No new fitting on the final 200 E6.17 runs. Those 20 starts have prior published aggregate results and are a replication set, not a newly blind test. Hold all seeds, policies and appearance variants for a given start together.

* Train on the earlier E6.7–11 panel of 1,000 runs at 40 starts and 400 E6.12 runs at 40 more starts (slots 0–3). Repetitions of one start are dependent.
* Tune on the other 200 E6.12 runs (slots 4–5, 20 starts). Fit thresholds and abstention here only. Use this split for all exploratory comparisons. Account separately for any image or physical-state overlap.
* Freeze the choice, code, weights, thresholds and calibration before scoring the E6.17 panel. If available, evaluate an additional prospective panel using the remaining unused held-out starts with that same lock. Keep all results including failures.

## Comparisons

Compare the released E6 visual rule and a matched RGB-only baseline with auxiliary signed geometric constraints, learned spatial attention to projected objects, both together, the addition of an ordering loss across adjacent decisions, and an ensemble with a reject option. Keep fitted input streams explicit, especially for any history variant. Retain the two-pot conjunction, strict versus inclusive joint thresholds, and contact as a separate discrete quantity. Use replayed geometry at the observation clock and check against stored object transforms and predicates before training. Keep object and destination annotations training-only.

Try the PR 56 hardq recipe on the same split if the environment permits. Report retraining on this panel as a separate comparison from the team's original checkpoint. Do not attribute divergences solely to method when the training schedule or images differ.

## Outcomes

Primary outcome is both decisions correct at T−1 and T, conditional on a successful execution. Report late (no/no), premature (yes/yes), and reversed (yes/no) counts. Alongside this report false alarms on timeouts, class-balanced accuracy on terminal decisions, coverage and conditional errors under abstention, and error on regularly scheduled +8 decisions. Check how often a detector would already have fired earlier. Keep all denominators. Exact transition performance at the end alone is insufficient for deployment. Report by policy and by domain. For paired comparisons, resample physical starts within tasks, retaining their policies and variants together.

Evaluate score behavior on forecast frames at the same planning offset as the measured execution. Reconstructed camera frames support a separate appearance control. Neither agreement with execution nor automated model agreement certifies imagined content. Human labels, E12 bucket assignment and any claim of validated success on generated video are outside the scope of this automatic evaluation.
