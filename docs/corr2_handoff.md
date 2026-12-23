# Handoff: world-action model correspondence experiments

For Dun Li Chan and his agent, from Praneeth (2026-12-06, revised ~09:25). Question behind both runs: does the robot do
what its model's imagined video shows, and when it fails, did the imagined video already show the failure? Run the
sections in order. Each lists the question, the rule fixed before any data, exact commands, cost, outputs and what to
send back.

Rules for the agent:
- Do not edit the analysis code or the rules. If something must change (cluster headers, a crash), change only that,
  and write down what and why.
- Record every job id, GPU type and the commit you ran.
- A result that misses the rule is reported as a miss, not re-run until it passes.
- Ask Praneeth before running anything not in this file.

Running on our side, do not repeat: the LingBot-VA branch confirmation (CONF2-LB, LIBERO-10 inits 5-6) and every
Fast-WAM IDM run (in and out of distribution).

Cut after a review (2026-12-06), do not run: F1R (video vs language at other replan rates) and DEPTH1 (video denoising
depth). Their code stays on the branch.

For a standalone x86-64 Linux GPU, see the [cloud setup and migration commands](corr2_cloud.md).

The 11–12 December A100 run completed all 49 LIBERO-Plus and 20 LIBERO-10 episodes. The write-up records the results, validation, and remaining labeling work. [Run summary and JSON results](../experiment_results/lingbot_corr2_cloud/README.md)

## Code and environment

Branch `corr2` on `psamin/wam_interp`: CORR2 capture, measure and analysis code, readers (`scripts/corr2_confirm`) and
this file. Run everything from the branch head.

Commits, oldest first: abe6b05 measure and analysis code; a2a2026 readers; 525b0ba LingBot-VA capture; 03c7a04
Faster-WAM capture; 1fcb14f, 9eb2ff7 DEPTH1 (cut); 6625964 LIBERO-Plus variants; 3cd2c28 Fast-WAM IDM capture; 9591c58
the capture keeps the imagined frames of the chunk in which the episode ends (`fin_imag_jpg`, `fin_imag_t`; every other
array unchanged); 65e077b the LIBERO / LIBERO-Plus setup moved into `scripts/cluster/libero_env.sh`, shared by the
capture jobs; 074411d the capture also keeps the executed frame of the last step (`fin_real_jpg`); 4562bed the LIBERO-Plus
env installs headless OpenCV (robosuite's opencv-python loads the node's GLib, after which wand cannot load
ImageMagick). 7baef2c, 53e43fb, d46b8e0 and cef583f are our Fast-WAM IDM, SEM1 and OOD reader changes; nothing here
uses them.

- Jobs are Slurm scripts. Their `#SBATCH` headers (partition `general`, `--gres=gpu:gb10:1` for capture,
  `--gres=gpu:l4:1` for analysis) are for our cluster (Futurama): change
  them for yours. The `/nethome` to `/nethome-instruction` rewrite inside the scripts is a no-op elsewhere.
- Everything else is self-contained: each job builds its env with uv, pins LIBERO to `8f1084e` (LIBERO-Plus to the
  revision in `src/evaluations/LIBERO_PLUS/config.py`, its assets to dataset revision `dd2bd61`, ImageMagick from
  conda-forge in job scratch), downloads LingBot-VA `robbyant/lingbot-va-posttrain-libero-long@0e89d1e`, runs its
  tests first and writes to `$HOME/kv_results/corr2/<run>`. Submit every job from the repo root: jobs copy
  `$SLURM_SUBMIT_DIR`.
- One GPU per job. Our numbers come from GB10 (capture) and L4 (measure). Another GPU type is not bit-identical; the
  rules below compare against our in-distribution numbers only through the reported interval.

Our smoke of this commit on GB10 (LingBot-VA, variant 207): see the status line at the end of this file.

## 1. LingBot-VA out of distribution: LIBERO-Plus screen (ready)

Question. Does the robot still do what it imagined in unfamiliar scenes (camera, light, background, noise, layout,
robot start, language)? The failures also feed the goal buckets (imagined goal x success).

Setup. `scripts/cluster/corr2_capture.sbatch` with `--variants`. The 49 LIBERO-Plus variants of the LIBERO-10 tasks
that Fast-WAM failed under some seeds and solved under others (`experiment_results/fastwam_e7_rescue/variants.txt`: 10
background, 10 camera, 10 light, 8 robot start, 5 sensor noise, 4 layout, 2 language), one episode each (init 0, seed
42), no branches. Imagined and executed frames are saved at every replan. The instruction is the variant's
`task.language`, as in `evaluate_libero_plus`.

Rule (pre-registered 2026-12-06, before any data). Primary: C1 with the frozen `conf.py`: nearest-state lookup error
minus imagined hand-path error (px at 128), cluster bootstrap over variants, lookups from other runs of the same base
task. CI > 0: the imagined plan beats the lookup out of distribution; CI < 0: it does worse; otherwise inconclusive.
Prediction: > 0 (in distribution +1.86 [1.08, 2.63] px). Secondary, descriptive: success rate, C1 and failures per
factor. We compute the out-of-distribution minus in-distribution difference on our side.

The loop makes 10 jobs of 5 variants (ood-1: 10 26 58 67 75, ..., ood-10: 2433 2456 2458 2459); ~20 min setup,
10-15 min per success, up to ~37 min per failure at 796 steps; ~20-25 GPU-h in total.

```
sub() {  # job number, variants
  sbatch -J corr2 -t 4:00:00 --mem=110G scripts/cluster/corr2_capture.sbatch ood-$1 --variants $2 --inits 0 \
    --seed 42 --branch-every 0 --video-seeds 4 --action-seeds 2
}
xargs -n 5 < experiment_results/fastwam_e7_rescue/variants.txt | nl -nln > ood_jobs.txt
head -1 ood_jobs.txt | while read -r j v; do sub $j "$v"; done                 # step 0
tail -n +2 ood_jobs.txt | while read -r j v; do sub $j "$v"; done              # step 1
```

Step 0, one job. After its first episode, check: the preflight tests passed, `check/<stem>.json` has
`align.summary.gate_rt_pass` true and, in `projection.steps`, `in_box` true at every step with `mask_px` >= 300, the
episode json has suite `libero_plus` and a category from the list above. Otherwise stop and report.
`projection.summary.pass` also counts steps where the gripper is mostly hidden (`mask_px` < 300, near the end of placing
tasks); those can miss without a projection error (2 of our 21 in-distribution episodes, and our smoke below). Step 1,
the other nine jobs.

Send back: section 3's outputs for these episodes, every `check/*.json` and `episodes/*.json`, job ids, GPU type,
commit. Keep the npz files (a few MB each): the goal buckets are labeled from them.

Memory is estimated (~85-90 GB peak), hence `--mem=110G`. On x86_64 nodes the ImageMagick install uses the same pins,
untested; the job's preflight checks it first.

## 2. LingBot-VA in distribution, for the goal buckets (ready)

Question. When the robot succeeds in familiar scenes, did its imagined video show the goal reached? Our earlier
in-distribution captures cannot answer this: the episode ends at the success step, and they dropped the imagined
frames of that last chunk. Commits 9591c58 and 074411d keep them and the final executed frame.

Setup. LIBERO-10 tasks 0-9 x inits 7-8, seed 42, no branches, 20 episodes in two jobs. No primary rule: the output is
descriptive bucket counts by task, labeled on our side.

```
sbatch -J corr2 -t 4:00:00 scripts/cluster/corr2_capture.sbatch idb-a --tasks 0 1 2 3 4 --inits 7 8 --seed 42 \
  --branch-every 0 --video-seeds 4 --action-seeds 2
sbatch -J corr2 -t 4:00:00 scripts/cluster/corr2_capture.sbatch idb-b --tasks 5 6 7 8 9 --inits 7 8 --seed 42 \
  --branch-every 0 --video-seeds 4 --action-seeds 2
```

Cost ~5 GPU-h. Send back: section 3's outputs, the `check/*.json`, `episodes/*.json` and npz files, job ids, GPU type,
commit.

## 3. Measure and read (both sections)

Measure (L4 or any GPU with >= 24 GB; ~30 min per 10 episodes), then the read:

```
mkdir -p ood_eps idb_eps
ln -s ~/kv_results/corr2/ood-*/episodes/* ood_eps/ && ln -s ~/kv_results/corr2/idb-?/episodes/* idb_eps/
EPISODES=$PWD/ood_eps OUT_NAME=corr2/an-ood sbatch -t 8:00:00 scripts/cluster/corr2.sbatch
EPISODES=$PWD/idb_eps OUT_NAME=corr2/an-idb sbatch -t 4:00:00 scripts/cluster/corr2.sbatch
export PYTHONPATH=scripts:scripts/corr2_confirm
python scripts/corr2_confirm/conf.py ood_eps ~/kv_results/corr2/an-ood-*/measures > ood_conf.json
python scripts/corr2_confirm/sens.py ood_eps ~/kv_results/corr2/an-ood-*/measures > ood_sens.json
```

Send back the two jsons and the `an-ood-*` and `an-idb-*` result folders.

Frozen sha256 prefixes: posthoc.py cd245e276f268a4b, conf.py 8ad7e504595d4109, sens.py a4f41ca37addc6d4, varcomp.py
36bebe6df34e4590, c1_checks.py f831e0665790468f, tci.py fc9c50f0565236f0, clab.py f31169888aaa57ba.

Our smoke status (2026-12-06, GB10, 4562bed, job 25979): LingBot-VA variant 207 init 0 seed 47 passed. Preflight 36
passed, success in 275 steps, `gate_rt_pass` true, suite `libero_plus`, category Background Textures, the last chunk's
imagined frames and the final frame saved. All 16 steps with `mask_px` >= 300 in the box; the 3 misses are the last 3
checked steps (`mask_px` 146-279), so `projection.summary.pass` is false (see step 0).
