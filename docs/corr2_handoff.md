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
| `corr2` | CORR2 capture, measure and analysis code, readers (`scripts/corr2_confirm`) and this file. Used by sections 2-4 |
| `results/fasterwam-imagination` (PR #29) | Faster-WAM K/V runner (`scripts/experiments/fasterwam_kv.sbatch`). Used by section 1 |

Commits on `corr2`, oldest first: abe6b05 measure and analysis code; a2a2026 readers; 525b0ba LingBot-VA capture
(exactly the code of our in-distribution LingBot-VA runs); 03c7a04 Faster-WAM capture (exactly the code of our
Faster-WAM run; the LingBot-VA path now branches from an exact snapshot in the main env); 1fcb14f DEPTH1 option;
9eb2ff7 DEPTH1 reader; 6625964 LIBERO-Plus variants. Run everything from the branch head.

- Jobs are Slurm scripts. Their `#SBATCH` headers (partition `general`, `--gres=gpu:gb10:1` for capture and K/V runs,
  `--gres=gpu:l4:1` for analysis, log paths under `/nethome-instruction/pi34`) are for our cluster (Futurama): change
  them for yours. The `/nethome` to `/nethome-instruction` rewrite inside the scripts is a no-op elsewhere.
- Everything else is self-contained: each job builds its env with uv, pins LIBERO to `8f1084e`, downloads checkpoints
  from Hugging Face at pinned revisions (LingBot-VA `robbyant/lingbot-va-posttrain-libero-long@0e89d1e`, Faster-WAM
  `hustvl/FasterWAM@6bf9471`), runs its tests first and writes to `$HOME/kv_results/corr2/<run>` (capture) or
  `$HOME/kv_results/<name>-<jobid>` (analysis, K/V runs). Submit every job from the repo root: jobs copy
  `$SLURM_SUBMIT_DIR`.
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

## 2. CORR2 out of distribution: LingBot-VA on LIBERO-Plus (ready)

Question. Does the robot still do what it imagined in unfamiliar scenes (camera, light, background, noise, layout,
robot start, language)? This run also supplies the failures the goal buckets need: in distribution LingBot-VA failed
2 of 58 episodes, and bucket inference needs >= 60 failures.

Setup. Branch `corr2`, `scripts/cluster/corr2_capture.sbatch` with `--variants` (commit 6625964; the job installs
LIBERO-Plus at its pinned revision, its 6.4 GB assets and ImageMagick in job scratch). The 49 LIBERO-Plus variants of
the LIBERO-10 tasks that Fast-WAM failed under some seeds and solved under others
(`experiment_results/fastwam_e7_rescue/variants.txt`: 10 background, 10 camera, 10 light, 8 robot start, 5 sensor
noise, 4 layout, 2 language). 5 starts per variant (inits 0-4, seed 42), trajectory only (no branches): 245 episodes.
Imagined and executed frames are saved at every replan, as in distribution. The instruction is the variant's
`task.language`, as in `evaluate_libero_plus` and Jiwon's runs.

Rule (pre-registered 2026-12-06, before any data). Primary: C1 on the OOD episodes with the frozen `conf.py`: nearest-
state lookup error minus imagined hand-path error (px at 128), cluster bootstrap over variants (starts nested),
lookups drawn from other runs of the same base task. CI > 0: the imagined plan beats the lookup out of distribution;
CI < 0: it does worse; otherwise inconclusive. Prediction: > 0 (in distribution +1.86 [1.08, 2.63] px). Secondary,
descriptive: success rate and C1 per factor; the OOD minus ID difference in C1; the number of failures (bucket
inference runs only if >= 60).

Step 0, smoke (one job): variant 207 (background), init 0. Pass: the preflight tests pass,
`check/libero_plus_t207_i00_s42.json` has `projection.summary.pass` true and `align.summary.gate_rt_pass` true, and
the episode json has suite `libero_plus` and category `Background Textures`. Otherwise stop and report.

```
sbatch -J corr2 -t 1:30:00 --mem=110G scripts/cluster/corr2_capture.sbatch ood-smoke-v207 --variants 207 --inits 0 \
  --seed 42 --branch-every 0 --video-seeds 4 --action-seeds 2
```

Step 1, 49 jobs, one per variant (5 episodes each: ~20 min setup, 10-15 min per success, up to ~37 min per failure at
796 steps; sensor-noise variants render slower). Expect ~70-100 GPU-h in total.

```
for v in $(cat experiment_results/fastwam_e7_rescue/variants.txt); do
  sbatch -J corr2 -t 4:00:00 --mem=110G scripts/cluster/corr2_capture.sbatch ood-v$v --variants $v --inits 0 1 2 3 4 \
    --seed 42 --branch-every 0 --video-seeds 4 --action-seeds 2
done
```

Step 2, measures (L4 or any GPU with >= 24 GB; one job per start, ~49 episodes, ~2.5 h each), then the read:

```
for i in 0 1 2 3 4; do
  mkdir -p ood_eps_i$i && ln -s ~/kv_results/corr2/ood-v*/episodes/libero_plus_t*_i0${i}_s42.* ood_eps_i$i/
  EPISODES=$PWD/ood_eps_i$i OUT_NAME=corr2/an-ood-i$i sbatch -t 4:00:00 scripts/cluster/corr2.sbatch
done
mkdir -p ood_eps ood_measures
ln -s ~/kv_results/corr2/ood-v*/episodes/* ood_eps/ && ln -s ~/kv_results/corr2/an-ood-i?-*/measures/* ood_measures/
export PYTHONPATH=scripts:scripts/corr2_confirm
python scripts/corr2_confirm/conf.py ood_eps ood_measures > ood_conf.json
python scripts/corr2_confirm/sens.py ood_eps ood_measures > ood_sens.json
```

Send back: the two jsons, every `check/*.json` and `episodes/*.json`, job ids, GPU type, commit. Keep the npz files
(~1-3 MB each): the goal buckets are labeled from them later.

Not verified yet: the LIBERO-Plus env and the ImageMagick install have not run on a GPU node (the step 0 smoke and the
job's preflight check them first); on x86_64 nodes the ImageMagick install uses the same pins, untested. Memory is
estimated (~85-90 GB peak), hence `--mem=110G`.

## 3. DEPTH1: does a sharper imagined video get followed more closely? (ready)

Question. Faster-WAM normally acts on a one-pass, blurry imagined future: its action expert reads the video cache at
the first denoising timestep. With k = 3 or 9 of the model's own video denoising steps first, does the sampled video
decide more of where the hand goes?

Setup. Branch `corr2`, `scripts/corr2_capture.py --video-denoise-steps k` (commit 1fcb14f; 0 = native, byte-identical
to before). LIBERO-10, tasks 0-9 x inits 3-4, seed 42, branch every 2nd chunk, 4 video x 2 action seeds, k = 0, 3, 9
(k = 0 repeats our confirmatory Faster-WAM run on your GPU, so every comparison is on one GPU type).

Rule (pre-registered 2026-12-06, before any data). Per episode, d = var_video - var_action of the executed branch
endpoints (px^2 at 224 px, `varcomp.py` decomposition). Primary, per k in {3, 9}: mean over the 20 episodes of
d[k] - d[0], paired by (task, init), 95% t-interval (`depth.py`), Holm over the two k. CI > 0: the video decides more;
CI < 0: less; CI inside +-0.05 px^2: no meaningful change; otherwise inconclusive. Prediction: > 0 at k = 9.
Guard: success rate per k is reported; if it drops by more than 4/20 vs k = 0, the action expert is off its training
distribution and the read is flagged as such. Secondary (exploratory): `share_video` difference; C2 image test per k
(`conf.py`, needs the measure job). Sharper frames are also easier to track, so tracked hand-path errors across k are
not evidence of closer following.

Step 0, reproduction check: the k = 0 run must give 18-20/20 successes and a `varcomp.py` interval for
var_video - var_action that overlaps ours, -0.049 [-0.132, +0.034] px^2 (sd video / action / resid 0.26 / 0.35 /
0.11 px). Otherwise stop and report.

Six jobs (10 episodes each; ~1 h at k = 0 on GB10, expect up to ~2 h at k = 9; ~9 GPU-h in total):

```
for k in 0 3 9; do
  sbatch -J dep1 scripts/cluster/corr2_capture_fw.sbatch dep1-k$k-a --tasks 0 1 2 3 4 --inits 3 4 --seed 42 \
    --branch-every 2 --video-seeds 4 --action-seeds 2 --video-denoise-steps $k
  sbatch -J dep1 scripts/cluster/corr2_capture_fw.sbatch dep1-k$k-b --tasks 5 6 7 8 9 --inits 3 4 --seed 42 \
    --branch-every 2 --video-seeds 4 --action-seeds 2 --video-denoise-steps $k
done
```

Read (CPU, seconds):

```
export PYTHONPATH=scripts:scripts/corr2_confirm
for k in 0 3 9; do mkdir -p dep1-k$k && ln -s ~/kv_results/corr2/dep1-k$k-?/episodes/*.npz dep1-k$k/; done
python scripts/corr2_confirm/varcomp.py dep1-k0 > varc_k0.json                      # step 0
python scripts/corr2_confirm/depth.py dep1-k0 dep1-k3 > depth_k3.json
python scripts/corr2_confirm/depth.py dep1-k0 dep1-k9 > depth_k9.json
```

Send back: the three jsons, each run's `check/*.json` and `episodes/*.json` (small; not the npz unless asked), job
ids, GPU type, commit.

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
36bebe6df34e4590, c1_checks.py f831e0665790468f, tci.py fc9c50f0565236f0, clab.py f31169888aaa57ba,
depth.py 9460d166d115e27b.
