# S rule comparison, after the fact, 12-11 15:10 KST

Mannes, 12-11 15:08 KST: compare the OOD variants that pass arm B's S rule with ID, since those variants hold up
under seed changes. Not in PROTOCOL.md; run on the E7.11 and E7.19 episodes, nothing new was run. Numbers from
srule_summary.json (analyze_srule.py).

Picking variants on the same episodes that are scored puts idm at 100% by construction, so the main comparison
holds one seed out: a unit counts on seed s if idm solves it on the other four of seeds 42 to 46, and both
conditions are scored on s. The same rule is applied to ID. Intervals resample units 10,000 times, each arm on its
own.

| | units with a counted seed | episodes | idm | first_frame | relative drop (95%) |
|---|---|---|---|---|---|
| ID | 50 of 50 | 246 | 245 | 237 | 3.3% (0.8 to 6.4) |
| OOD | 95 of 140 | 407 | 390 | 273 | 30.0% (21.1 to 39.3) |
| OOD without Language Instructions | 76 of 120 | 316 | 300 | 224 | 25.3% (15.5 to 35.6) |

OOD minus ID: 26.7 points (17.3 to 36.6); without Language Instructions 22.1 points (11.8 to 32.7).

Picked and scored on the same seeds: 78 OOD variants are solved with the future on all five seeds, and first_frame
solves 262 of their 390 episodes; on ID 49 units, 236 of 245. Without Language Instructions 60 variants, 213 of 300.

Held-out episodes by factor (idm, first_frame of episodes): Background Textures 20, 19 of 22; Camera Viewpoints 35,
23 of 37; Language Instructions 90, 49 of 91; Light Conditions 50, 49 of 54; Objects Layout 80, 65 of 84; Robot
Initial States 55, 38 of 58; Sensor Noise 60, 30 of 61.

Reading: on a held-out seed these OOD variants succeed with the future almost as often as ID (95.8% against 99.6%),
and without it they lose 30% against 3%. So the larger OOD drop is not carried by variants that are unstable from
seed to seed. Holding up under a seed change is not the same as holding up under an action change of first_frame's
size; the injected action change tests that.
