# How far did the object move just before success?

A monitor can recognize a basket full of groceries and still miss when the second item crossed its rim. We asked a more specific question about the last command. How often did a new placement become true when the object's projected center moved less than a pixel?

This is an [exploratory split](VISIBILITY_PLAN.md) of the [paired supervisor test](SUPERVISION.md). We chose it after seeing the earlier reader mistakes and the [physics replay](PHYSICS.md). Neither VLM had run on this test and the later 200 outcomes remained sealed. No distance is an input to the monitor.

## Measurement

We took the simulator's stored object coordinates at both instants of each successful attempt. First we identified all the goal conditions that became true. If any of them involved a joint, like switching on a stove or closing a door, we kept that attempt in a separate category. The center of a rotating object need not move when its orientation changes.

For the rest we [projected](visible_displacement.py) each newly placed object's origin into the front camera using the saved extrinsic and intrinsic matrices. We expressed both coordinates on the 128 × 128 grid seen by the visual monitor and measured their Euclidean distance. Image reflections preserve this length. If a center was outside the frame at either instant we kept the episode separate. For simultaneous placements we took the larger displacement. Every successful attempt contributes once. There is no placement threshold for timeouts, which remain in the main comparison.

## When the condition first became true

A correct pair requires No at the preceding command and Yes at success. The four columns are the direct conjunction of locked RGB scores, the VLM with the checklist alone, the VLM with the numerical visual margins and the VLM with simulator geometry. These are the original [monitor conditions](SUPERVISION_PLAN.md), including the forward restoration in the geometry arm. The direct RGB column repeats for ease of comparison. The observations are shared.

| Model | Executions | New condition | Direct RGB | Checklist | RGB margins | Geometry |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Qwen | 600 | Articulation | 83/98 | 0/98 | 1/98 | 0/98 |
| Qwen | 600 | Off screen | 3/13 | 0/13 | 1/13 | 0/13 |
| Qwen | 600 | Below 1 px | 14/233 | 0/233 | 5/233 | 13/233 |
| Qwen | 600 | At least 1 px | 110/162 | 0/162 | 6/162 | 0/162 |
| Qwen | 200 | Articulation | 21/32 | 0/32 | 0/32 | 0/32 |
| Qwen | 200 | Below 1 px | 6/75 | 1/75 | 4/75 | 7/75 |
| Qwen | 200 | At least 1 px | 40/61 | 0/61 | 1/61 | 0/61 |
| Molmo | 600 | Articulation | 83/98 | 2/98 | 3/98 | 1/98 |
| Molmo | 600 | Off screen | 3/13 | 0/13 | 0/13 | 0/13 |
| Molmo | 600 | Below 1 px | 14/233 | 3/233 | 8/233 | 106/233 |
| Molmo | 600 | At least 1 px | 110/162 | 14/162 | 70/162 | 16/162 |
| Molmo | 200 | Articulation | 21/32 | 0/32 | 1/32 | 0/32 |
| Molmo | 200 | Below 1 px | 6/75 | 2/75 | 2/75 | 39/75 |
| Molmo | 200 | At least 1 px | 40/61 | 8/61 | 28/61 | 6/61 |

![The camera reader classified more pairs correctly above one pixel, with most of the separation in three basket tasks.](figures/object-displacement.png)

Among the 506 earlier successes, 98 involved a newly satisfied articulation requirement and 13 had a relevant center outside the image. The remaining 395 had a median movement of 0.647 pixels. Of these, 233 fell below one pixel. The fixed-history RGB reader classified both frames correctly on **14/233** below one pixel compared with **110/162** at or above one pixel. Among the 98 joint transitions it was correct on 83.

These images are not interchangeable across tasks. The three basket tasks account for 139 of the 162 larger movements, including 106 of the 110 exact successes in that group. Every in-frame placement in the two-mug task and the book task fell in the smaller group. The reader missed all of those pairs. Only six tasks had examples on both sides of the split. In those tasks the difference averaged **+35.70 points** when each task had equal weight, compared with the much larger pooled difference. The direction favored greater movement in tasks 0, 1, 6 and 7 and reversed in tasks 2 and 8. The latter two have only four and one larger examples respectively.

### Did the pattern recur?

On the 168 new successes, 32 involved a newly satisfied joint requirement. The RGB rule identified 21 of those exactly. All 136 remaining examples passed the center-in-frame test. Median motion was 0.708 pixels. The reader identified **6/75 (8.0%)** of the pairs below one pixel and **40/61 (65.6%)** at or above it.

All 40 correct larger movements occurred in basket tasks, which accounted for 54 of the 61 examples in that group. Only three tasks supplied examples in both groups. Comparing within those three reduced the pooled gap of **57.57 percentage points** to **23.34** under equal task weighting. The overlapping tasks had just 11 small and 43 larger examples. Even a replication of the pooled difference leaves very little evidence for a universal one-pixel threshold.

Molmo with RGB margins also did better on the larger movements (28/61 versus 2/75). The pattern ran the other way when Molmo received physical measurements (6/61 versus 39/75). Different tasks require different comparisons of contacts, coordinates and joint readings. The groups therefore change both visual and numerical difficulty.

These are associations. A small change in projected position can be visible at edges, through motion of the gripper or through a change in orientation. A large change may be occluded. The analysis does not establish a minimum detectable movement, isolate the effect of resolution or certify any judgment about an imagined scene.

[All paired outcome counts, premature calls, percentiles and task contrasts](numbers/displacement.json) · [Offline checks](verify_visibility.py)
