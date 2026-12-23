# BL1 · Can off-the-shelf robot reward models tell the success step from the step before?

**416 held-out success transitions · LIBERO-10, Fast-WAM (380) and LingBot-VA (36) rollouts · 2 reward models**

**Answer.** No. Each model sees the clip up to the step before success and the clip up to the success step; it is right if it says "not done", then "done". RoboReward-4B gets 6 of 416, Robometer-4B 18; the goal reader hardq-v2 gets 104 on the same transitions.

![Example transition](figures/cl1-n10a_seed47_0_3.png)

| Model (done if) | both right | done at s | done at s - 1 | adjacent BA | AUROC |
|---|---|---|---|---|---|
| RoboReward-4B (score = 5) | 6 | 53 | 49 | 0.505 | 0.508 |
| RoboReward-4B (score >= 4) | 8 | 245 | 239 | 0.507 | |
| Robometer-4B (success > 0.5) | 18 | 393 | 387 | 0.507 | 0.549 |
| hardq-v2 (reference) | 104 | | | 0.603 | |

RoboReward gives the same score at both steps on 392/416. Robometer's median success probability is 0.83 at s and 0.81 at s - 1.

**Method.** Clips are the reader's 224 px frames2 frames (all saved steps up to and including s, or s - 1), judged at the last frame with the LIBERO-10 instruction. RoboReward-4B `teetone/RoboReward-4B@4dec8af`; Robometer-4B `robometer/Robometer-4B@beef63b` (on Qwen3-VL-4B-Instruct). Robometer-4B-LIBERO was not run: it is a LoRA adapter that needs a different loader.

**Limits.** Simulated LIBERO only. Clips are the saved frames (9-36 per clip), not full-rate video.

Files: `numbers/{roboreward_4b,robometer_4b}.json` (summaries, with model revisions), `numbers/*_rows.json` (per transition, both clips). `figures/`: 7 transitions (4 random, the first LingBot-VA one, and each model's first fully right one), frames at s - 1 and s with each model's call (PNG) and the clip (MP4); `figures/index.json`. Code: `scripts/gr3/baselines.py`; figures from `scripts/gr3/evidence.py bl1`.
