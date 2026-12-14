# E7 arm B, moka pot: design notes (12-10, before any design is fixed)

Probes (check/, no policy run, Fast-WAM normal rollouts of seeds 42 to 51 from explore/e7_fastwam):
policy_moka.py (135 successful rollouts of tasks 2 and 8) and policy_moka_f.py (all 30 rollouts of the F variants).

## Variants

- F (solved in at most 1 of seeds 42 to 51): 9 (task 2, Background Textures, 1/10), 23 (task 2, Background
  Textures, 0/10), 1871 (task 8, Sensor Noise, 1/10).
- S rule of the pilot (solved under all of seeds 42 to 46, not Language Instructions): task 2 has 13, 15, 365,
  381, 382, 734, 752, 1573, 1588, 1604, 1607, 2248, 2258, 2278. Task 8 has none (best 1870 and 2029, 4/5).

## What Fast-WAM does

- Task 2 ("turn on the stove and put the moka pot on it"), 94 successes over 19 variants: the stove first in all
  94 (median step 112), then the moka pot on the cook region (median 280).
- Task 8 ("put both moka pots on the stove"): the stove is on from step 0 (the goal includes turnon); in all 41
  successes moka_pot_2 first, then moka_pot_1.
- Grasp (first step both finger pads touch the pot), in the pot's frame (handle toward +y, spout toward -y; body
  an octagonal prism of radius about 3 cm, from z -0.067 to 0.067; handle geoms g11 to g15 at y 0.042 to 0.075):
  - task 2 (83 with a pinch): pads on the handle 42, handle and wall 22, wall 17 (g11, the handle's upper root,
    in 48; the handle-side wall g4 in 32). Grip site median (0.004, 0.046, 0.040), y 10 to 90% 0.041 to 0.068;
    fingers tilted a median 16 degrees from straight down; opening median 2.3 cm.
  - task 8 (41): handle 19, wall 15, handle and wall 7. Grip site median (0.006, 0.045, 0.045); tilt median 31
    degrees; opening median 4.0 cm.
  - 11 task 2 successes place the pot without both pads ever touching it.

## Where the F variants fail

- 9 and 23: the stove is turned on in all 20 episodes (steps 116 to 239), and both pads never touch the pot in
  any of them; 9 seed 48 is the one success, placed without a pinch.
- 1871: moka_pot_2 is placed in all 10 (steps 191 to 205); moka_pot_1 is pinched in 2 (steps 528, 623) and placed
  in 1 (the success, seed 42).

So in all three F variants the first subgoal succeeds and the episode fails on the moka pot that comes after it.
A future scripted from the first call on the first subgoal, as in the pilot, would show what Fast-WAM already does.
