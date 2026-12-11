# E7 arm B, unperturbed render (fixed 11-29 KST, before any arm B episode)

Mannes, 11-28 16:30 and 22:56 KST: arm A gives a future from a successful rollout of the same shifted scene, arm B
a future with no shift in it, compared on the same variants. For visual shifts arm B is the unperturbed render;
Camera Viewpoints, Objects Layout and Robot Initial States get scripted motion (a separate arm, not here).

Question: on the same episodes, does the source future rendered without the shift rescue more, or break less,
than the same future rendered with it (arm A)? Since only the appearance of frames 1 to 8 differs between the two
arms, a difference is the effect of the shift's presence in the future.

Model and protocol as in explore/e7_rescue/PROTOCOL.md: Fast-WAM Optional IDM, condition idm, 10 inference steps,
30 warm-up steps, horizon 32, replan 10, 256 px, 700 max policy steps.

Variants: the 25 of the 49 with a visual shift, Background Textures 10, Light Conditions 10, Sensor Noise 5
(variants_b.txt). explore/e7_armB/scene_check.md shows that their original libero_10 scenes have the same physics
and take the source states unchanged.

Code: scripts/e7_fastwam_rescue.py --future unperturbed on feat/e7-arm-b (9d3abd9). Sources, matching (nearest
source state after warm-up by end-effector, gripper joint and object positions), frame offsets, frame zero (the
live, shifted observation) and the two-pass recording are those of arm A. The only change is that frames 1 to 8
are rendered in the original scene without sensor noise. At reset the script checks that the original scene puts
the arm and objects where the live scene has them.

Episodes:
- Source episodes: each of the 25 variants on its source seed (42: 13, 43: 6, 44: 5, 45: 1). Without intervention
  they all succeed. The distance-zero check for this rendered future, as for arm A.
- Evaluation episodes: seeds 47 to 51, 125 episodes, the same as in arm A (explore/e7_checks/eval) and normal
  (explore/e7_fastwam/eval).

Already known before this protocol, from earlier results: on these 25 variants normal succeeds in 62/125 and
arm A in 52/125 evaluation episodes, and on the source episodes arm A in 8/25 and roundtrip in 14/25.

Primary measures:
- Arm B against arm A on the 125 evaluation episodes: successes with 95% Wilson intervals, exact McNemar over
  episodes, and with the variant as the unit, a bootstrap over the 25 variants (10,000 draws) and the exact
  sign-flip test on the per-variant difference, as in #27.
- Arm B against normal on the same episodes: rescue (normal failures arm B solves) and break (normal successes arm
  B fails), with the same tests.
- Source episodes: successes out of 25 under arm B, against arm A (rollout) and roundtrip, exact McNemar.

Descriptive: by factor; per call the executed-chunk difference from the normal chunk against match distance, in
the bins of the arm A checks (0 to 1, 1 to 2.4, 2.4 to 5, above 5 cm), next to arm A's.

Checks:
- --future native on the seed 42 episodes of variants 207, 721 and 1652 reproduces the normal run bitwise
  (9d3abd9 changes only the unperturbed path).
- The reset check in the script on every episode; the first source-episode call at distance zero.
- Smoke on seed 52 (in no analysis): variants 10 and 1652 under unperturbed and rollout. Both arms generate the same
  future at the first call (same state and seed), so the first call's latent difference from the replacement must
  differ between them, which shows the replacement was rendered in a different scene.

Order: check, smoke, the 25 source episodes, then seeds 47 to 51. Two lanes when no other job uses the GPU,
the 5 Sensor Noise variants as their own tasks.

Caveats fixed in advance:
- As Mannes noted, an unperturbed render gives the action expert clean information about the scene, so a rescue
  shows that the future channel is sufficient, not that the video model would produce that future.
- Frame zero is the shifted observation and frames 1 to 8 are not, so the clip changes appearance after frame
  zero. That is the design of this arm.
- 25 variants, one source each; the factor breakdown has 5 to 10 variants per cell.
