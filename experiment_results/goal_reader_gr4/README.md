# GR4 · Does a second, closer look find the exact success step?

**80 Fast-WAM rollouts run 30 steps past success · 10 LIBERO-10 tasks · goal reader hardq, 2 seeds**

**Answer.** No. A two-pass labeler (pass 1 places one switch on coarse frames, pass 2 reads every step around it, on the full frame or a crop around the goal objects) does not beat the per-frame reader at calling the exact success step. Neither arm is adopted, on either reader seed. Training the reader on crops too (GR4a) fixes crop accuracy (window BA 0.40 -> 0.75) but not exact calls (crop 16 / 14 vs the reader's own 16 / 11; the rule needs +8).

![Example: crop prediction early](figures/gr4-tail-s60a_seed60_0_4.png)

| 80 tails, seed 0 / 1 | exact | within 2 | early | never | window BA |
|---|---|---|---|---|---|
| GR4: reader per frame | 26 / 22 | | 31 / 37 | | 0.739 / 0.689 |
| GR4: two-pass, full frame | 14 / 11 | 32 / 28 | 23 / 36 | 22 / 19 | 0.747 / 0.691 |
| GR4: two-pass, crop | 3 / 2 | 6 / 8 | 20 / 24 | 45 / 39 | 0.396 / 0.407 |
| GR4a: reader per frame | 16 / 11 | | 50 / 32 | | 0.743 / 0.734 |
| GR4a: two-pass, full frame | 8 / 8 | 33 / 26 | 57 / 33 | 4 / 16 | 0.732 / 0.746 |
| GR4a: two-pass, crop | 16 / 14 | 26 / 25 | 30 / 20 | 25 / 30 | 0.752 / 0.743 |

Reader per frame: "exact" = right at both the success step s and s - 1. Two-pass: exact = the call is s.

**Rule (pre-registered).** Adopt an arm iff on both seeds: exact >= reader + 0.10 (8 of 80), early <= reader + 0.05, window BA >= reader - 0.02. GR4: full and crop fail exact; crop also fails BA. GR4a: crop fails exact (+0 / +3).

**Method.** Tails: Fast-WAM source arm (replan 10), seeds 60-63, starts 3-4, run 30 steps past the first success (`scripts/cl_timing.py --tail 30`); 80/80 succeed. Frames are rendered from the saved simulator states (action replay is not exact on 6 of 10 tasks). Pass 1: every 8th step, task margin = min over the task's questions, one switch -> t1. Pass 2: every step in t1 - 8 .. t1 + 8. Crop: a square box around the goal objects at the last step, rendered at 512 px, resized to 224. GR4a retrains hardq (1500 steps) on frames2 plus crops and tail frames.

**Limits.** One rollout source (Fast-WAM), two reader seeds. The crop box uses simulator object positions. Some crops are very tight (drawer and caddy tasks). The GR4 reader is +13 over GR3's on the stop set (outside the 10 check), compared in-job as pre-registered.

Files: `numbers/gr4_seed{0,1}.json`, `numbers/gr4a_seed{0,1}.json` (`tails` = the 80 primary rollouts; `stop` = the 416 stop-at-success transitions, descriptive). `figures/`: per example, the frames at s - 1 and s with each call marked (PNG) and the window as a clip (MP4); `figures/index.json` lists why each was picked. Code: `scripts/gr3/gr4.py`, `twopass.py`, `dense.py`, `perq.py`, `frames.py --crop --tail-every`; figures from `scripts/gr3/evidence.py gr4a`.
