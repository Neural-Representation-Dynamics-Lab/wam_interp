# Handoff: world-action model correspondence experiments

For Dun Li Chan and his agent, from Praneeth (2026-12-06). Question behind all of them: does the robot do what its
model's imagined video shows? Run the experiments in the order below. Each lists the question, the rule fixed before
any data, exact commands, cost, outputs and what to send back.

Rules for the agent:
- Do not edit the analysis code or the rules. If something must change (cluster headers, a crash), change only that,
  and write down what and why.
- Record every job id, GPU type and the commit you ran.
- A result that misses the rule is reported as a miss, not re-run until it passes.
- Ask Praneeth before running anything not in this file.

Running on our side, do not repeat: the LingBot-VA branch confirmation (CONF2-LB, LIBERO-10 inits 5-6).

## Code and environment

| Branch on `psamin/wam_interp` | Contents |
|---|---|
| `corr2` | CORR2 capture (LingBot-VA, Faster-WAM), measure and analysis code (`scripts/corr2`), confirmatory readers (`scripts/corr2_confirm`), this file |
| `results/fasterwam-imagination` (PR #29) | Faster-WAM K/V runner (`scripts/experiments/fasterwam_kv.sbatch`), used by F1R |

- Jobs are Slurm scripts. Their `#SBATCH` headers (partition `general`, `--gres=gpu:gb10:1` for capture and K/V runs,
  `--gres=gpu:l4:1` for analysis, log paths under `/nethome-instruction/pi34`) are for our cluster (Futurama): change
  them for yours. The `/nethome` to `/nethome-instruction` rewrite inside the scripts is a no-op elsewhere.
- Everything else is self-contained: each job builds its env with uv, pins LIBERO to `8f1084e`, downloads checkpoints
  from Hugging Face at pinned revisions (LingBot-VA `robbyant/lingbot-va-posttrain-libero-long@0e89d1e`, Faster-WAM
  `hustvl/FasterWAM@6bf9471`), runs its tests first and writes to `$HOME/kv_results/<name>-<jobid>`.
- One GPU per job. Our numbers come from GB10 (capture, K/V) and L4 (analysis). Another GPU type is not bit-identical,
  so each experiment starts with a reproduction check against a number we already have.

## 1. F1R: video vs language at other replan rates (ready)

Question. The model gets an imagined future (its video K/V) from task A and the instruction of task B. At replan 10 the
robot does A, not B (D = rate A - rate B = 0.81 [0.69, 0.91], 16 ordered pairs). Does that hold when it replans every
4 or every 32 steps?

Setup. Faster-WAM, LIBERO-Goal (all tasks share one scene, so both goals are scored), 10 trials per cell (starts 0-9),
closed loop. Branch `results/fasterwam-imagination`. 8 ordered pairs A->B: 1->9, 7->0, 2->8, 5->6, 0->4, 6->2, 8->1,
4->8. Conditions: fight `swap:Lall/kv/future@task|prompt={told}` and language reference `none|prompt={told}`.

Rule (pre-registered 2026-12-06, before any data). Per replan value: a pair is eligible if the language reference
reaches B in >= 5/10. D = mean over eligible pairs of (rate A - rate B) under the fight, 95% bootstrap over the 8
pairs. CI > 0: video wins; CI < 0: language wins; otherwise inconclusive. Prediction: D ~ 0.8 at both replan values.

Step 0, reproduction check (one job, ~30 min). Pair 2->8 at replan 10. At replan 10 we got fight A 9/10 and language B
10/10. Within 2/10 of each on another GPU type is a pass; otherwise stop and report.

```
COND=("none|prompt={told}" "swap:Lall/kv/future@task|prompt={told}")
F=(--wan-hf --experiment none --suites libero_goal --closed-loop-trials 10 --score-prompt-task \
   --closed-loop-conditions "${COND[@]}")
sbatch -J f1r -t 3:00:00 scripts/experiments/fasterwam_kv.sbatch "${F[@]}" --prefix-steps 10 \
  --task-ids 2 --told libero_goal:2=8 --output-name f1r-check
```

Step 1, six jobs (~9 GPU-h in total; a 10-trial block took 12-15 min at replan 10, expect ~2x at replan 4):

```
sbatch -J f1r -t 3:00:00 scripts/experiments/fasterwam_kv.sbatch "${F[@]}" --prefix-steps 32 --task-ids 1 7 2 5 \
  --told libero_goal:1=9 libero_goal:7=0 libero_goal:2=8 libero_goal:5=6 --output-name f1r-p32a
sbatch -J f1r -t 3:00:00 scripts/experiments/fasterwam_kv.sbatch "${F[@]}" --prefix-steps 32 --task-ids 0 6 8 4 \
  --told libero_goal:0=4 libero_goal:6=2 libero_goal:8=1 libero_goal:4=8 --output-name f1r-p32b
sbatch -J f1r -t 3:00:00 scripts/experiments/fasterwam_kv.sbatch "${F[@]}" --prefix-steps 4 --task-ids 1 7 \
  --told libero_goal:1=9 libero_goal:7=0 --output-name f1r-p4a
sbatch -J f1r -t 3:00:00 scripts/experiments/fasterwam_kv.sbatch "${F[@]}" --prefix-steps 4 --task-ids 2 5 \
  --told libero_goal:2=8 libero_goal:5=6 --output-name f1r-p4b
sbatch -J f1r -t 3:00:00 scripts/experiments/fasterwam_kv.sbatch "${F[@]}" --prefix-steps 4 --task-ids 0 6 \
  --told libero_goal:0=4 libero_goal:6=2 --output-name f1r-p4c
sbatch -J f1r -t 3:00:00 scripts/experiments/fasterwam_kv.sbatch "${F[@]}" --prefix-steps 4 --task-ids 8 4 \
  --told libero_goal:8=1 libero_goal:4=8 --output-name f1r-p4d
```

Analysis (frozen, sha256 prefix a7cb675ec4b6fc1b), once per replan value:

```
python scripts/experiments/analysis/fight_analysis.py f1r_p32.json 10000 0 ~/kv_results/f1r-p32a-* ~/kv_results/f1r-p32b-*
python scripts/experiments/analysis/fight_analysis.py f1r_p4.json 10000 0 ~/kv_results/f1r-p4?-*
```

Reference at replan 10 (same 8 pairs, fight A / B / neither, language B): 1->9 1.0/0/0, 0.9; 7->0 0.9/0/0.1, 1.0;
2->8 0.9/0/0.1, 1.0; 5->6 1.0/0/0, 1.0; 0->4 0.3/0.1/0.6, 1.0; 6->2 0.5/0/0.5, 0.9; 8->1 1.0/0/0, 0.9; 4->8 1.0/0/0, 1.0.

Send back: both analysis jsons, every run's `closed_loop_summary.json`, job ids, GPU type, commit.

## 2. CORR2 out of distribution: LingBot-VA on LIBERO-Plus (code lands on `corr2` today)

Question. Does the robot still do what it imagined in unfamiliar scenes (camera, light, background, noise, layout,
robot start), and do failures come from a bad imagined plan or from not following a good one? This run also supplies
the failures the goal buckets need (in distribution, LingBot-VA failed 2 of 58 episodes).

Design. The 49 LIBERO-Plus variants of the LIBERO-10 tasks that Fast-WAM failed under some seeds and solved under
others (`experiment_results/fastwam_e7_rescue/variants.txt`, Jiwon's E7), seed 42, one episode each, trajectory only.
Then the measure job and the trajectory analysis, read against our in-distribution numbers.

Status: wait. The capture's LIBERO-Plus support, the commands and the pre-registered rule will be added to this
section, and Praneeth will message you when they are in.

## 3. DEPTH1: does a sharper imagined video get followed more closely? (needs a small build)

Question. Faster-WAM normally acts on a one-pass, blurry imagined future. With 3 or 9 extra denoising steps of its own
video before the action expert reads it, does the sampled video decide more of where the hand goes?

Build. `FutureRunner` (`src/experiments/fasterwam_future.py`) already has `VideoSource(denoise_steps=k)`, k in [0, 10).
The CORR2 Faster-WAM capture (`FasterwamImagery` in `src/experiments/corr_capture.py`) needs a flag that passes it.
Default 0 must stay byte-identical (the capture tests compare npz bytes on fakes).

Design. LIBERO-10, inits 3-4 (the k = 0 arm is our existing confirmatory run), k = 3 and k = 9, branch-every 2,
4 video x 2 action seeds, as `scripts/cluster/corr2_capture_fw.sbatch`. Primary: `scripts/corr2_confirm/varcomp.py` per
k (how much of the executed endpoint spread comes from the video seed vs the action seed; simulator positions only, no
tracker). Secondary: the image test (`conf.py` C2) per k. Sharper frames are also easier to track, so hand-path errors
across k are not comparable as evidence of closer following. Ask Praneeth to freeze the rule before running.

## 4. CORR2 on Fast-WAM with its IDM head (needs a build)

Question. Do the CORR2 results hold on a second model that fully generates its video before acting (Fast-WAM Optional
IDM, `libero_optional_idm_2cam224.pt`, as in Jiwon's E7)? Build an imagery adapter like `LingbotImagery` /
`FasterwamImagery` in `src/experiments/corr_capture.py` that returns the decoded generated video per replan, then run
the same capture format on LIBERO-10 inits 3-4. Ask Praneeth before running.

## Running the CORR2 measure and readers (for sections 2-4)

```
EPISODES=~/kv_results/<capture-run>/episodes OUT_NAME=corr2/an-<capture-run> sbatch scripts/cluster/corr2.sbatch
export PYTHONPATH=scripts:scripts/corr2_confirm
python scripts/corr2_confirm/conf.py <episodes dir> <measures dir> > conf.json        # C1 hand path, C2 image test
python scripts/corr2_confirm/sens.py <episodes dir> <measures dir> > sens.json        # t-intervals, motion-history null
python scripts/corr2_confirm/varcomp.py <episodes dir> > varc.json                    # video vs action seed
```

Frozen sha256 prefixes: posthoc.py cd245e276f268a4b, conf.py 8ad7e504595d4109, sens.py a4f41ca37addc6d4, varcomp.py
36bebe6df34e4590, c1_checks.py f831e0665790468f, tci.py fc9c50f0565236f0, clab.py f31169888aaa57ba.
