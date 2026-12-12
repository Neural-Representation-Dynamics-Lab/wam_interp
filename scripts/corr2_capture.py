"""CORR2 capture: closed-loop LIBERO-10 with imagined and executed frames at every replan.

Format and timing rules are in tasks/corr2.md ("Capture format", A2, A4) and the corr_capture module docstring.
Writes OUT/episodes/<stem>.npz|json, and OUT/check/<stem>.json (G-align, EEF projection, V3, timing, size) with three
overlay PNGs. Seed offsets for branches: video range(V), action range(V, V + A), above BRANCH_SEED. With
--verify-branching each episode first runs without branches and must match the branched run bit for bit.

    python scripts/corr2_capture.py --model lingbot_va --checkpoint checkpoints/lingbot_va/libero_long \\
        --tasks 0 --inits 0 --seed 42 --output-dir results/corr2/smoke \\
        --branch-every 1 --video-seeds 4 --action-seeds 2 --verify-branching

Fast-WAM IDM: --model fastwam_idm --checkpoint <dir with libero_optional_idm_2cam224.pt and its dataset stats JSON>.
Faster-WAM: --model fasterwam --checkpoint <dir with step_021700.pt and dataset_stats.json> (hustvl/FasterWAM libero/).
DEPTH1: --video-denoise-steps k runs k of Faster-WAM's own video denoising steps before the action expert reads it.

OOD: --variants <LIBERO-Plus libero_10 variant ids> instead of --tasks, run in the LIBERO-Plus checkout. Variant id,
BDDL file, initial states and factor resolve as evaluate_libero_plus does. The json gets suite "libero_plus", task_id =
the variant id, the variant's bddl_file and instruction, and category = its factor (task_classification.json).
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from wam_interp.evaluations.LIBERO import LiberoEvalConfig
from wam_interp.evaluations.LIBERO.environment import create_libero_environment, initial_states_for_task
from wam_interp.evaluations.LIBERO.runner import _get_suite
from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig
from wam_interp.evaluations.LIBERO_PLUS.environment import identify_benchmark, initial_states_for_variant
from wam_interp.evaluations.LIBERO_PLUS.runner import select_variants
from wam_interp.evaluations._libero_rollout import _episode_seed, run_libero_episode
from wam_interp.experiments.corr_capture import (
    Capture, FasterwamImagery, LingbotImagery, align, jpg, mae, overlays, projection, unjpg,
)

SUITE = "libero_10"
PLUS = "libero_plus"  # json suite of LIBERO-Plus libero_10 variants (OOD)
PROTOCOL = {
    "longwam_idm": {"num_steps_wait": 30, "max_steps": 700, "camera_resolution": 256, "replan_steps": 10,
                    "action_horizon": 32, "inference_options": {"condition": "idm", "num_inference_steps": 10}},
    "openwam": {"num_steps_wait": 30, "max_steps": 700, "camera_resolution": 256, "replan_steps": 10,
                "action_horizon": 32, "inference_options": {"condition": "joint", "num_video_frames": 9,
                                                            "num_inference_steps": 10, "rand_device": "cpu"}},
    "lingbot_va": {"num_steps_wait": 5, "max_steps": 796, "camera_resolution": 128, "replan_steps": 16,  # README
                   "action_horizon": 16, "inference_options": {"condition": "video", "num_inference_steps": 20}},
    # DREAM3 (tasks/scripts/submit_dream3.sh): fasterwam_kv_sweep.py defaults, --prefix-steps 16, libero_10 max 700
    "fasterwam": {"num_steps_wait": 30, "max_steps": 700, "camera_resolution": 256, "replan_steps": 16,
                  "action_horizon": 32, "inference_options": {"condition": "one_pass_future_cache",
                                                              "num_inference_steps": 10, "num_video_frames": 9}},
    # Jiwon's E7 (experiment_results/fastwam_e7_normal id/normal report: config and per-call metadata): condition idm,
    # 10 inference steps, 9 video frames, horizon 32, replan 10, 30 warm-up steps, 256 px, max_steps null = 700 for
    # libero_10 (_max_steps). sigma_shift 1.0 comes from the checkpoint config through adapter.inference_defaults().
    "fastwam_idm": {"num_steps_wait": 30, "max_steps": 700, "camera_resolution": 256, "replan_steps": 10,
                    "action_horizon": 32, "inference_options": {"condition": "idm", "num_inference_steps": 10,
                                                                "num_video_frames": 9}},
}


def load(model, checkpoint, depth):
    if model != "fasterwam" and depth:
        raise ValueError("--video-denoise-steps is Faster-WAM only")
    if model == "longwam_idm":
        from wam_interp.experiments.corr_capture_extra import LongwamImagery
        from wam_interp.models.longwam.libero_adapter import LongWAMLiberoAdapter
        from wam_interp.models.longwam.loader import load_longwam

        net = load_longwam(checkpoint / "config.yaml", checkpoint / "model.pt")
        adapter = LongWAMLiberoAdapter(net, dataset_stats=checkpoint / "dataset_stats.json")
        return adapter, LongwamImagery(adapter)
    if model == "openwam":
        from wam_interp.experiments.corr_capture_extra import OpenwamImagery
        from wam_interp.models.openwam.libero_adapter import OpenWAMLiberoAdapter
        from wam_interp.models.openwam.loader import load_openwam

        class SeededOpenWAM(OpenWAMLiberoAdapter):
            def inference_defaults(self):
                # Use the same episode + replan rule as the other captures instead of a constant 42.
                options = super().inference_defaults()
                options.pop("seed", None)
                return options

        adapter = SeededOpenWAM(load_openwam(checkpoint, decode_video=True))
        return adapter, OpenwamImagery(adapter)
    if model == "lingbot_va":
        from wam_interp.models.lingbot_va.libero_adapter import LingBotVALiberoAdapter
        from wam_interp.models.lingbot_va.loader import load_lingbot_va

        adapter = LingBotVALiberoAdapter(load_lingbot_va(checkpoint_dir=checkpoint))
        return adapter, LingbotImagery(adapter.model)
    if model == "fastwam_idm":
        from omegaconf import OmegaConf
        from wam_interp.experiments.corr_capture_fastwam import FastwamImagery
        from wam_interp.models.fastwam.libero_adapter import FastWAMLiberoAdapter
        from wam_interp.models.fastwam.loader import compose_fastwam_config, load_fastwam

        # E7's task config; Wan T5 / VAE as the original .pth files from HF (E7 used ModelScope's converted copies,
        # ~0.3 MB/s on Futurama; same weights, and SEM1's reproduction check compares against E7)
        cfg = compose_fastwam_config("libero_optional_idm_2cam224_1e-4", overrides=["model.redirect_common_files=false"])
        adapter = FastWAMLiberoAdapter(load_fastwam(cfg, checkpoint / "libero_optional_idm_2cam224.pt"),
                                       data_config=OmegaConf.to_container(cfg.data.train, resolve=True),
                                       dataset_stats=checkpoint / "libero_optional_idm_2cam224_dataset_stats.json")
        return adapter, FastwamImagery(adapter, PROTOCOL[model]["replan_steps"])
    from omegaconf import OmegaConf
    from wam_interp.experiments.fasterwam_future import FutureRunner
    from wam_interp.models.fasterwam.libero_adapter import FasterWAMLiberoAdapter
    from wam_interp.models.fasterwam.loader import compose_fasterwam_config, load_fasterwam

    cfg = compose_fasterwam_config(overrides=["model.redirect_common_files=false"])  # Wan T5 / VAE from HF (--wan-hf)
    adapter = FasterWAMLiberoAdapter(load_fasterwam(cfg, checkpoint / "step_021700.pt"),
                                     data_config=OmegaConf.to_container(cfg.data.train, resolve=True),
                                     dataset_stats=checkpoint / "dataset_stats.json")
    p = PROTOCOL[model]
    runner = FutureRunner(adapter.model, action_horizon=p["action_horizon"],
                          num_video_frames=p["inference_options"]["num_video_frames"],
                          num_inference_steps=p["inference_options"]["num_inference_steps"])
    return adapter, FasterwamImagery(adapter, runner, depth)


def tasks(config):
    """[(suite, task_id, task, initial states, category)] for config.task_ids: libero_10 tasks in ordinary LIBERO, or
    with a LiberoPlusEvalConfig, LIBERO-Plus libero_10 variants resolved as evaluate_libero_plus does."""
    if not isinstance(config, LiberoPlusEvalConfig):
        suite = _get_suite(SUITE)
        if int(suite.n_tasks) != 10:
            raise RuntimeError("--tasks runs ordinary LIBERO-10, but the imported libero is LIBERO-Plus")
        return [(SUITE, t, suite.get_task(t), initial_states_for_task(suite, t), "id") for t in config.task_ids]
    suite, records, _, _ = identify_benchmark(config)
    return [(PLUS, v["task_id"], suite.get_task(v["task_id"]), initial_states_for_variant(suite, v["task_id"]),
             v["category"]) for v in select_variants(suite, records, config)]


def episode(adapter, imagine, task, task_id, init, state, seed, branch, config):
    """branch = (every, video seed offsets, action seed offsets); every == 0 runs no branches."""
    ep_seed = _episode_seed(seed, task_id, init)
    env = create_libero_environment(task, config.camera_resolution, ep_seed)
    cap = Capture(adapter, imagine, env, *branch)
    start = perf_counter()
    result = run_libero_episode(model=cap, env=env, task=task, task_id=task_id, trial_index=init,
                                initial_state_index=init, initial_state=state, config=config, seed=ep_seed,
                                max_steps=config.max_steps, reset_fn=cap.reset, step_fn=cap.step)
    if result.policy_steps != len(cap.rows) - 1:
        raise RuntimeError("Recorded steps differ from the episode's policy steps")
    cap.finish()
    return cap, result, perf_counter() - start, [env]


def main_differs(a, b):
    """Keys of the main rollout (not br_*) that are not bit-identical between two captures."""
    x, y = a.arrays(), b.arrays()
    bad = [k for k in x if not k.startswith("br_") and (
        x[k].shape != y[k].shape or (list(x[k]) != list(y[k]) if x[k].dtype == object
                                     else x[k].tobytes() != y[k].tobytes()))]
    if len(a.rows) != len(b.rows) or any(not np.array_equal(r["frame"], s["frame"]) for r, s in zip(a.rows, b.rows)):
        bad.append("frames")
    return bad


def gripper_sign(arrays):
    """Is action[6] > 0 closing? Finger opening (qpos[0] - qpos[1]) change over the next step, by command sign."""
    width = arrays["gripper_qpos"][:, 0] - arrays["gripper_qpos"][:, 1]  # [T]
    cmd, d = arrays["action"][:-1, 6], np.diff(width)  # [T - 1]
    moving = np.abs(d) > 1e-4
    agree = np.sign(d[moving]) == -np.sign(cmd[moving])  # closing narrows the opening
    return {"steps_moving": int(moving.sum()), "close_if_positive_frac": float(agree.mean()) if moving.any() else None,
            "mean_dwidth_cmd_pos": float(d[cmd > 0].mean()) if (cmd > 0).any() else None,
            "mean_dwidth_cmd_neg": float(d[cmd < 0].mean()) if (cmd < 0).any() else None}


def checks(cap, arrays, env, wall, files):
    jpg_at = dict(zip(arrays["imag_t"].ravel().tolist(), arrays["real_jpg"]))
    chunks = cap.chunks
    t0 = [c["t0"] for c in chunks]
    return {
        "v3": {"asserted": cap.imagine.v3,
               "saved_jpeg_vs_model_input_max_mae": max(mae(unjpg(jpg_at[t]), cap.rows[t]["frame"])
                                                        for t in t0 if t in jpg_at)},
        "frame0_vs_rt_max_mae": max((mae(cap.chunks[i]["frames"][0], cap.imagine.recon[cap.chunks[i]["t0"]])
                                     for i in cap.saved()), default=None),
        "align": align(cap),
        "projection": projection(env, cap, sorted({*t0, len(cap.rows) - 1})),
        "timing": {"episode_s": wall, "chunks": len(chunks),
                   "predict_s_mean": float(np.mean([c["predict_s"] for c in chunks])),
                   "decode_s_mean": float(np.mean([c["decode_s"] for c in chunks])),
                   "branch_s_mean": float(np.mean([c["branch_s"] for c in chunks]))},
        "gripper_sign": gripper_sign(arrays),
        "branches": len(cap.branches),
        "mb": sum(f.stat().st_size for f in files) / 2 ** 20,
    }


def terminal_control(cap, path):
    """Post-episode diagnostic only. Never add padded frames to the measured rollout."""
    stop = len(cap.rows) - 1
    im = cap.imagine
    if not isinstance(im, LingbotImagery):
        raise ValueError("Terminal reconstruction requires LingBot-VA")
    missing = stop + 1 - len(im.recon)
    pad = 0
    if missing:
        pending = cap.adapter._frames
        if missing != len(pending) or missing <= 0 or len(im.recon) != cap.chunks[-1]["t0"] + 1:
            raise ValueError("Terminal observations do not continue the reconstruction stream")
        # A Wan temporal latent covers four consecutive steps. Repeat the final
        # observation only to complete its latent and disclose this separately.
        pad = (-missing) % 4
        im.flush([*pending, *([pending[-1]] * pad)])
    if len(im.recon) != stop + 1 + pad:
        raise ValueError("Terminal reconstruction has the wrong length")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(jpg(im.recon[stop]))
    return {"step": stop, "post_episode_frames": missing, "repeated_final_frames": pad}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=tuple(PROTOCOL), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--tasks", type=int, nargs="+", help="libero_10 task ids (ID, ordinary LIBERO)")
    which.add_argument("--variants", type=int, nargs="+", help="LIBERO-Plus libero_10 variant ids (OOD)")
    parser.add_argument("--inits", type=int, nargs="+", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--branch-every", type=int, required=True, help="0 runs no branches")
    parser.add_argument("--video-seeds", type=int, required=True)
    parser.add_argument("--action-seeds", type=int, required=True)
    parser.add_argument("--verify-branching", action="store_true")
    parser.add_argument("--terminal-control", action="store_true", help="LingBot only, separate post-run control JPEG")
    parser.add_argument("--video-denoise-steps", type=int, default=0, help="Faster-WAM only (DEPTH1); 0 = native")
    args = parser.parse_args()
    if args.model in ("longwam_idm", "openwam") and (args.branch_every or args.verify_branching):
        parser.error("Long-WAM and OpenWAM support main rollouts only")
    if args.terminal_control and args.model != "lingbot_va":
        parser.error("--terminal-control requires lingbot_va")
    if args.branch_every and not (args.video_seeds and args.action_seeds):
        parser.error("branches need at least one video and one action seed")
    branch = (args.branch_every, list(range(args.video_seeds)),
              list(range(args.video_seeds, args.video_seeds + args.action_seeds)))

    cls = LiberoEvalConfig if args.tasks else LiberoPlusEvalConfig
    config = cls(task_suite_name=SUITE, task_ids=tuple(args.tasks or args.variants), seed=args.seed,
                 **PROTOCOL[args.model])
    config.validate()
    adapter, imagine = load(args.model, args.checkpoint, args.video_denoise_steps)
    for name, task_id, task, states, category in tasks(config):
        for init in args.inits:
            stem = f"{name}_t{task_id:02d}_i{init:02d}_s{args.seed}"
            run = lambda b: episode(adapter, imagine, task, task_id, init, states[init], args.seed, b, config)
            identical = None
            if args.verify_branching:
                ref, _, _, envs = run((0, [], []))
                for e in envs:
                    e.close()
            cap, result, wall, envs = run(branch)
            if args.verify_branching:
                bad = main_differs(ref, cap)
                if bad:
                    raise RuntimeError(f"{stem}: branching changed the main rollout in {bad}")
                identical = True
            meta = {"model": args.model, "suite": name, "task_id": task_id, "bddl_file": task.bddl_file,
                    "instruction": task.language, "init_id": init, "seed": args.seed,
                    "replan_steps": config.replan_steps, "action_horizon": config.action_horizon,
                    "success": bool(result.success), "n_steps": len(cap.rows), "category": category}
            if args.video_denoise_steps:
                meta["video_denoise_steps"] = args.video_denoise_steps
            path = args.output_dir / "episodes" / stem
            cap.write(path, meta)
            arrays = cap.arrays()
            report = {**checks(cap, arrays, envs[0], wall, [path.with_suffix(".npz"), path.with_suffix(".json")]),
                      "branching_bit_identical": identical,
                      "overlays": overlays(arrays, cap.cam, args.output_dir / "check", stem)}
            if args.terminal_control:
                report["terminal_control"] = terminal_control(cap, args.output_dir / "terminal_rt" / f"{stem}.jpg")
            (args.output_dir / "check" / f"{stem}.json").write_text(json.dumps(report, indent=1))
            for e in envs:
                e.close()
            a, p, t = report["align"]["summary"], report["projection"]["summary"], report["timing"]
            print(f"EPISODE {stem} success={meta['success']} steps={meta['n_steps']} chunks={t['chunks']} "
                  f"branches={report['branches']} s/chunk={t['predict_s_mean'] + t['decode_s_mean']:.2f} "
                  f"branch_s/chunk={t['branch_s_mean']:.2f} episode_s={wall:.0f} MB={report['mb']:.2f} "
                  f"rt_offset0={a['rt_offset0_frac']} imag_offset0={a['imag_offset0_frac']} "
                  f"high_motion={a['high_motion_chunks']} f0_closer={a['f0_closer_frac']} "
                  f"proj_in_box={p['in_box_frac']} proj_median_px={p['median_dist_px']:.2f} "
                  f"other_flip_in_box={p['other_flip_in_box_frac']} identical={identical} "
                  f"close_if_positive={report['gripper_sign']['close_if_positive_frac']}", flush=True)


if __name__ == "__main__":
    main()
