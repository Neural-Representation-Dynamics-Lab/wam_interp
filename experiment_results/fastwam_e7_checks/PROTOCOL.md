# E7 arm A checks: distance zero, roundtrip, time offset, call level (fixed 11-29 KST, before any of these episodes)

Follows explore/e7_rescue/PROTOCOL.md (arm A) and Mannes's requests of 11-28 22:56 KST. Model, protocol,
variants and sources as there: Fast-WAM Optional IDM, condition idm, 10 inference steps, 30 warm-up steps,
horizon 32, replan 10, 256 px, 700 max policy steps; the 49 variants and their source rollouts
(sources.json).

Questions:
1. Does a rendered real future break Fast-WAM when it starts where the arm is? (distance zero)
2. Does Fast-WAM's own generated future break it once it goes through the same decode and encode path?
   (separates "rendered real" from "went through the pipeline")
3. How do success and the executed action depend on a known time offset of the source future?
4. Per call, does the executed chunk's departure from the normal chunk grow with match distance?

Code: scripts/e7_fastwam_rescue.py on feat/e7-rescue-checks. In every call with a replaced future the
model first runs with its generated future (the normal chunk), then with the replacement; the script
stops if the two runs generate different futures. Per call it records the match, the latent difference
and the mean absolute difference between the executed and the normal chunk, over the 10 executed steps
and over the 32-step chunk, in the model's action space.

Episodes:
- Source episodes: each variant on the seed of its source rollout (seed 42: 30 variants, 43: 9, 44: 8,
  45: 1, 46: 1). Without intervention each of them is its source rollout, which succeeded, so the measure
  is how many break. At the first call the live state equals the source state at the end of warm-up, so
  the match is at distance zero.
- Evaluation episodes: the 245 of arm A (seeds 47 to 51).

Conditions on the 49 source episodes:
- rollout: arm A unchanged (offset 0). The first call gets the episode's own future, rendered.
- roundtrip: the generated future decoded to uint8 frames, frame zero set to the current observation,
  encoded again, and put in place of the generated future.
- rollout with the source future shifted by -8, -4, +4 and +8 steps (two and one frames behind, one and
  two ahead; clamped at the first and last source state). Offset 0 is the rollout condition.
On the evaluation episodes: arm A rerun (rollout, offset 0) with the per-call recording.

Primary measures:
- Source episodes: successes out of 49 under rollout and under roundtrip, with 95% Wilson intervals; the
  exact McNemar test of rollout against roundtrip. One episode per variant, so the variant is the unit.
- Dose-response, descriptive: successes and the median executed-chunk difference by offset.
- Call level, on the arm A rerun: Spearman correlation between match distance and the executed-chunk
  difference over all calls, with a 95% interval from resampling variants (10,000 draws); the median
  executed-chunk difference by distance bin (0 to 1, 1 to 2.4, 2.4 to 5, above 5 cm). The same on the
  source-episode conditions, descriptive. The roundtrip calls give the difference the pipeline alone
  causes.

Checks:
- --future native on the seed 42 episodes of variants 207, 721 and 1652 reproduces the normal run bitwise
  (the code now runs the model before rendering the source clip).
- The arm A rerun reproduces the first arm A run bitwise in actions and simulator states in all 245
  episodes. If any episode differs, the call-level analysis uses the rerun's own records and the
  differences are reported.
- In the source episodes the first call is at distance zero.
- roundtrip: the anchor error is zero at every call.
- Smoke before the runs: roundtrip and rollout +4 on seed 52, variant 10. Seed 52 is in no analysis.

Order: check, smoke, rollout and roundtrip on the source episodes, offsets -4, +4, -8, +8, then the arm A
rerun. One lane while another job uses the GPU, two otherwise (the 5 Sensor Noise variants apart).

Caveats fixed in advance: one source rollout per variant; the source episodes are the ones each source
came from, so under rollout the early calls see that episode's own future; the dose-response uses time
offsets only, since shifting positions would need moving objects and the arm in the scene copy.

## Note, 11-29 02:35 KST, before any source episode finished and before looking at any of their outcomes

The first call is at distance zero on every seed, not only on the source seed: the warm-up ends in the
same state under every seed, and all 245 first calls of the earlier arm A run were within 6e-15 m. What the
source episodes add is the sampling seed: it is also the source's, so without intervention each of them
would repeat its source rollout, and the source future is the episode's own real future for as long as it
stays on the source's path. The design and the measures are unchanged. The smoke (seed 52) ran from
4e747d9 without errors: roundtrip anchor error 0 at every call.
