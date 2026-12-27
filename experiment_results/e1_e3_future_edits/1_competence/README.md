# 1. Competence: can the policy do the task when the scene really changes?

## The experiment

Before asking whether a policy responds to a change in its *future*, we check that it can handle the same change in the *real scene*. If it
cannot, a missing response later would say nothing about the future.

- Full LIBERO-10 episodes in which the policy acts on its own imagined future, as usual.
- The real scene is changed in one way: the target object is moved 3 cm sideways, an object the task never uses is moved 3 cm, the table or the
  walls are tinted, the lights are dimmed, or the mug is turned by 180 degrees.
- Every changed episode is compared with the normal one from the same initial state and seed.
- 104 starts per model in eight tasks (2 and 8 are left out). Distractor: 65 starts, only tasks that have one. Mug: 39 starts in tasks 4, 6 and 9.

A change is **passed** if success is at most 10 points below normal. The moved target must also move the place where the hand closes, by at
least half of the real move. The turned mug must also be taken at its new side (median change below 60 degrees, seen from the handle).

## Results

Success with the change, against the same episodes without it:

<!-- table: success -->
| Change in the real scene | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| Target moved 3 cm | 97.1% against 97.1% (n=104), passed | 95.2% against 94.2% (n=104), passed | 96.2% against 98.1% (n=104), passed |
| Distractor moved 3 cm | 100.0% against 96.9% (n=65), passed | 98.5% against 96.9% (n=65), passed | 100.0% against 96.9% (n=65), passed |
| Table tinted | 97.1% against 97.1% (n=104), passed | 96.2% against 94.2% (n=104), passed | 96.2% against 98.1% (n=104), passed |
| Walls tinted | 97.1% against 97.1% (n=104), passed | 98.1% against 94.2% (n=104), passed | 100.0% against 98.1% (n=104), passed |
| Lights dimmed | 99.0% against 97.1% (n=104), passed | 95.2% against 94.2% (n=104), passed | 98.1% against 98.1% (n=104), passed |
| Mug turned by 180 degrees | 66.7% against 94.9% (n=39), **failed** | 64.1% against 89.7% (n=39), **failed** | 71.8% against 94.9% (n=39), **failed** |
<!-- end -->

<!-- table: grasp -->
| Where the hand first closes | Fast-WAM | LingBot-VA | OpenWAM |
|---|---|---|---|
| Moves with the moved target, share of the real move | 0.72 [0.58, 0.85] | 0.67 [0.50, 0.81] | 0.84 [0.71, 0.97] |
| Mug turned by 180 degrees: median change of the side taken, seen from the handle (0 = turned along) | 172 degrees | 170 degrees | 167 degrees |
<!-- end -->

## What this shows

- All three policies handle every change except the turned mug, so their responses in experiments 2, 4 and 5 can be read.
- With the mug turned by 180 degrees they keep closing the hand at the same place in the room, which is now the other side of the mug, and
  solve fewer episodes. That is why experiment 3 makes no claim about the grasp side.

## Files

- `episodes/<model>/plain.json`: the normal episodes. `target`, `distractor`, `table`, `wall`, `light`, `turned`: the changed ones.
- In each record, `change` holds what was changed, `closings` where the hand and all objects were each time the fingers closed.
- `results.json`: the numbers above, with intervals and the lost and won episodes.
