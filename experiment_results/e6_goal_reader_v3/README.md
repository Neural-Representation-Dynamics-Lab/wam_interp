# E6 · Goal reader v3: can a fine-tuned image reader find the success step?

E6 ([#53](https://github.com/Neural-Representation-Dynamics-Lab/wam_interp/pull/53)) found that a locked image reader scored the first successful frame above its predecessor on 487 of 506 successful episodes, yet read both sides of the success step correctly on only 217/506 (E6 `RESULTS.md`, "All" row). The 67/168 in E6's README is a different figure: the direct RGB rule on 168 newer successes. This study trains a small open reader on simulator labels and asks the same question with the same metric.

**Training lifts the reader from 9 to 104 of 416 held-out successes read correctly on both sides of the success step. The most common remaining error is reading the success frame as not complete.**

| Reader | Both sides correct | Late (both No) | Premature (both Yes) | Reversed | Frame BA | CORR2 BA executed / generated |
|---|---|---|---|---|---|---|
| zero (no training) | 9 | 229 | 154 | 24 | 0.597 | 0.652 / 0.655 |
| base (random negatives) | 89 | 246 | 71 | 10 | 0.880 | 0.854 / 0.848 |
| hard (negatives 1-5 steps before a change) | 90 | 287 | 36 | 3 | 0.890 | 0.864 / 0.844 |
| hardq (hard, each batch from one question) | 104 | 168 | 126 | 18 | 0.863 | 0.861 / 0.845 |
| hardq, seed 1 | 99 | 78 | 227 | 12 | 0.857 | 0.813 / 0.798 |
| hardq, previous + current frame | 100 | 78 | 215 | 23 | 0.858 | 0.866 / 0.838 |
| hard + codec round trip | 77 | 268 | 62 | 9 | 0.891 | 0.861 / 0.840 |
| latent probe (VAE latents) | 158 | 191 | 57 | 10 | 0.857 | 0.606 / 0.618 |

Each row is one seed (0 unless marked) on the 416 successful held-out rollouts. The four count columns are E6's paired counts (`measurement.complete_pairs`) at the first step where every goal requirement holds and the step before. They sum to 416. Frame BA is balanced accuracy over every rendered frame and question. The CORR2 columns score 27,952 frame-question pairs from CORR2 episodes against executed simulator truth. We call the generated stream "imag" in the code.

## Setup

- **Frames.** We re-rendered saved closed-loop LIBERO-10 rollouts of Fast-WAM (IDM) and LingBot-VA from their simulator states. Frames are dense around every goal-requirement change (5 steps before to 1 after) and every 60 steps elsewhere. Labels come from the task's own BDDL predicates at every step. There are 1,367 rollouts. Initial states 0-2 train the reader (825 rollouts). States 3-4 are held out (542 rollouts, 416 successes, 380 Fast-WAM and 36 LingBot-VA).
- **Reader.** Qwen3-VL-2B-Instruct answers each goal question with Yes or No. The score is logit(Yes) − logit(No). Questions are the CORR2 goal questions (`scripts/corr2/vlm.py`). Fine-tuning follows AutoEval's success-detector recipe ([zhouzypaul/auto_eval](https://github.com/zhouzypaul/auto_eval)): LoRA rank 8 on all language projections, lr 2e-5, effective batch 16, 1,500 steps, colour jitter and a 240/256 crop. One run takes about 30 minutes on one H100.
- **Variants.** The codec arm swaps half the training frames for their Wan2.2 VAE round trip. That VAE is the one Fast-WAM and LingBot-VA use. The latent probe is a logistic probe per question on pooled VAE latents, in the style of DiWA. One-switch decoding (`scripts/gr3/temporal.py`) forces each question to change at most once per rollout. The two-frame arm (`run.py --pair`) shows the reader the previous rendered frame and the current one.

## What we learned

1. **The main error is a missed success frame, not a false alarm.** With hard negatives, 287 of 416 successes are still read as not complete at the success step, and only 36 are read as complete one step early. Rollouts stop one step after success, so we cannot see whether the reader would switch a few frames later. Of 777 single requirement changes, hard never reads 276 as Yes, and 271 of those have at most two rendered frames after the change.
2. **Balancing by question helps rare questions at the cost of earlier Yes.** Questions with few positives were stuck at BA 0.50 under hard. hardq lifts them: both moka pots 0.51 → 0.83, black book 0.50 → 0.69, mug on right plate 0.51 → 0.61. hardq also fixes the bowl-in-drawer early Yes (0.43 → 0.08 one to five steps before the change). In return, premature reads rise from 36 to 126 and frame BA drops by 0.027. hardq is our default reader.
3. **The codec round trip did not help on generated frames.** Generated-frame BA was 0.840 for hard + codec against 0.844 for hard.
4. **The latent probe is best in simulation but does not transfer.** It reads 158/416 transitions correctly, but it reaches only 0.606 BA on executed CORR2 frames. That rules it out for labeling generated video.
5. **Per-question thresholds made every arm worse.** For each question we fit the cut-off that maximised BA on one held-out start and applied it to the other. hardq fell to 87/416 and BA 0.847. Premature reads rose on every arm (hardq 126 → 233).
6. **One-switch decoding adds a few transitions.** hardq gained 104 → 112, hard 90 → 95 and base 89 → 93. hard + codec stayed at 77, and the latent probe fell from 158 to 149.
7. **The previous frame did not help.** The two-frame hardq reader reads 100/416 transitions correctly with frame BA 0.858, inside the range of the two single-frame seeds (99-104, 0.857-0.863). Its shift from late to premature reads matches what seed 1 did alone.

## Limits

- One seed per reader, except hardq (two seeds). Both-sides counts and frame BA agree across the two seeds (104 and 99; 0.863 and 0.857). The late/premature split does not: seed 1 reads Yes more often, so 90 fewer late reads become 101 more premature ones.
- Our 416 successes and E6's 506 (and 168) come from different policies and starts. The two "both sides" counts are the same metric but not the same test.
- Simulator labels only. No human labeled these frames, and a blinded labeling page (`scripts/gr3/label_page.py`) has not been used yet.
- Images, weights and per-frame scores stay outside this release. `numbers/round2.json` holds the aggregates.

## Reproduce

Install the `gr3` extra in its own environment, since Qwen3-VL needs transformers 5. The data step also needs the LIBERO environment and saved rollouts with simulator states.

```bash
pip install -e ".[gr3]"
python scripts/gr3/frames.py --out FRAMES --size 224 RUN_DIR...            # re-render with labels (LIBERO)
python scripts/gr3/run.py --data FRAMES --out OUT --arm hardq --steps 1500 --bs 4 --accum 4 --lr 2e-5 --seed 0 \
    --corr2 CORR2_EPISODE_DIR...                                            # train + score (one GPU)
python scripts/gr3/read.py --data FRAMES --out numbers.json OUT...          # all metrics, CPU
```

Check the table against the aggregates (standard library only):

```bash
python -B experiment_results/e6_goal_reader_v3/verify.py
```
