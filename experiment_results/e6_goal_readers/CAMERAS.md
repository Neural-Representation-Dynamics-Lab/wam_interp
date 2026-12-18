# Does a second camera help catch the instant of success?

The hand can hide an object at contact. We asked whether a real wrist image at the same instant helps a reader tell that a whole task has just become complete. The test uses a **single observation per decision**. There is no previous photograph, action, simulator bit, command index or indication that an episode is about to end. A positive decision requires the full instruction to hold at that instant.

These observations come from the same executions as the [common-history comparison](HELD.md). The wrist image is an extra sensor. Its presence in a simulator archive does not give us a corresponding wrist prediction in the front-camera forecasts. We never insert a real wrist camera into an imagined clip. This addendum cannot validate E12.

## What we froze before collecting additional executions

We formed the hypothesis after analyzing the 600 earlier executions. All 600 are **development data for this addendum**. Positions 0 to 3 within each task supplied 40 physical starts, 400 executions, 339 successes and 14,604 paired observations for fitting. Positions 4 and 5 supplied 20 more starts, 200 executions, 167 successes and 7,438 observations for development. No resized front photograph was identical across the two splits. The same held for the wrist images. This check cannot exclude near duplicates.

Every replan, the opening and each of the last nine commands contributed a pair of photographs. We used the union of these timestamps, so each instant counted once. We verified the timestamp set against the policy schedule, including the 12-command initial chunk of LingBot-VA. We corrected the front orientation from the episode record and kept the stored wrist orientation, then resized each full view to 128 × 128 using bicubic interpolation. The visual classifiers received just the designated camera. The task number chooses the required outputs from the same 17 visual checks used in the [first camera study](METHODS.md).

### Fitting

We initialized both views from the single-image v23 reader trained with fixed-arm comparisons and short rollouts. Each view received two separate fits with seeds 1801 and 1807. The architecture and update schedule were the same. The two answers for the current task use the minimum of the corresponding logits. The one-requirement book task uses its own logit. We averaged task logits across networks and used an equal mean across cameras. For a two-network comparison at matched ensemble size we also paired one network per view at each seed.

Each minibatch of 24 contained six successful endpoints and their immediate predecessors, six earlier pictures sampled two through eight commands before termination, three random negatives and three late negatives from timed-out runs. Training used paired color and geometric augmentation within the positive and negative pairs. The objective combined whole-task binary cross-entropy, 0.45 times the average requirement cross-entropy and 0.5 times a ranking penalty. For a successful pair the penalty was `softplus(1 + previous score − terminal score)`. The order and terminal label were available for fitting only. We used AdamW with weight decay 0.012, 80 warmup updates, a cosine learning rate schedule with nominal maximum 0.00042 and a floor of 8% of that value. We evaluated exponentially averaged weights at updates 500 and 1,500.

### Operating point and comparison

An incorrect pair adds one error. A successful execution requires **no then yes** at T−1 and T. A timeout requires **no at both times**. Add a separate penalty of one for any observed positive before T−1 in that episode. A single episode can incur both penalties. We cannot count alarms at unobserved instants between replans.

For each method, we selected the cutoff with the lowest total penalty on development. Each distinct score for the two final calls and the maximum earlier call defines a possible split. We included the all-positive option. A call is positive strictly above the cutoff. Ties favor fewer earlier alarms, then fewer failed timeout pairs, then more correct success pairs, then a higher cutoff. We chose the checkpoint step shared by all views using the sum of the front, wrist and combined penalties. Update 500 scored 364 versus 369 for update 1,500. Both original v01 and v23 are also evaluated with a single additional shift on their original task margins.

| Development method | Exact /167 | Episodes with earlier alarms /200 | Incorrect timeout pairs /33 | Penalty | Cutoff |
|---|---:|---:|---:|---:|---:|
| Front only | 72 | 16 | 1 | 112 | 1.933594 |
| Wrist only | 27 | 9 | 0 | 149 | 1.921875 |
| Both | 81 | 16 | 1 | 103 | 0.550781 |
| Both, first seed only | 74 | 19 | 1 | 113 | 0.357422 |
| Both, second seed only | 85 | 18 | 2 | 102 | 0.435547 |
| v01 with shift | 71 | 12 | 1 | 109 | 0.078125 |
| v23 with shift | 61 | 8 | 1 | 115 | 0.812500 |

Only the new physical starts test generalization. The main comparison in this addendum is the combined penalty relative to front only. A favorable point estimate is insufficient for an unqualified improvement. We also require more exact successes and no increase in episodes with earlier alarms or failed timeout pairs. We report paired intervals resampling tasks and, with two slots, starts within task. The same weighting applies to both methods. Each of 10,000 draws preserves the ten paired executions of each sampled start, with seed 18122026.

For a separate diagnostic, swap the two final photographs of just one camera on successes and keep each other input fixed. Check whether the score order or the negative-then-positive pattern survives. The mixed views have no joint physical label. With equal logit weighting, the two mixed orderings have opposite signs unless the original score changes tie. This diagnostic measures dependence on input views in the reader. It tells us nothing about how the action policy uses vision.

Local design digest `8dc46c35a5764207c2d855e75952ff13559ac0a8f59379366e4aac73919e4a32`. Development selection digest `6108b8487009cb889edb4b92f1bcd75e72ef25f932a10266758f3ee7ffb37f4a`. Both were fixed before the additional physical starts. The offline check recomputes the second digest from the embedded selection and reconstructs the checkpoint choice from the development counts. Neither digest is an independent timestamp.
