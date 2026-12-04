"""Faster-WAM future K/V interventions on LIBERO observations.

Experiments (open-loop: one observation -> one normalized action chunk):
  layer_sweep       swap one condition layer's fused video K/V (K, V, or both) with
                    a donor cache from the same observation at another video seed
  alpha_sweep       interpolate recipient -> donor K/V by alpha per layer/component
  all               layer_sweep + alpha_sweep (they share captures)
  instruction_swap  future/first-frame K/V from the same scene under another
                    task instruction, same seed (Bryce Grant's counterfactual swap)
  necessity         hide video-token regions from action attention; token-mean ablation
  shift_patch       clean <-> photometric-shifted K/V patching by token region
  ood               reduced layer_sweep repeated under photometric camera shifts
  none              no open-loop runs (closed-loop only)
Several may be combined. Optional closed-loop LIBERO evaluation applies one
intervention per inference call.

See docs/fasterwam_kv_experiments.md for methodology and outputs.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

DEFAULT_PERTURBATIONS = ("brightness:1", "brightness:2", "brightness:3", "contrast:2", "contrast:3",
                         "color_temperature:2", "color_temperature:3", "noise:2", "noise:3")
EXPERIMENTS = ("layer_sweep", "alpha_sweep", "all", "instruction_swap", "necessity", "shift_patch", "ood", "none")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", nargs="+", choices=EXPERIMENTS, default=["all"])
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/fasterwam/libero/step_021700.pt"))
    p.add_argument("--model-overrides", nargs="*", default=[],
                   help="Hydra overrides for the model config, e.g. model.redirect_common_files=false")
    p.add_argument("--dataset-stats", type=Path, default=Path("checkpoints/fasterwam/libero/dataset_stats.json"))
    p.add_argument("--checkpoint-revision", default=None, help="Hugging Face revision the checkpoint came from")
    p.add_argument("--suites", nargs="+", default=["libero_spatial"])
    p.add_argument("--task-ids", type=int, nargs="+", default=[0])
    p.add_argument("--init-states", type=int, nargs="+", default=[0])
    p.add_argument("--raw-observations", type=Path, help="Directory of saved raw observation NPZ files to reuse")
    p.add_argument("--action-seeds", type=int, nargs="+", default=[0],
                   help="Action-noise seeds; each is also the recipient's video seed, as in native inference")
    p.add_argument("--donor-seed-offset", type=int, default=1000, help="Donor video seed = action seed + offset")
    p.add_argument("--resample-seed-offset", type=int, default=500,
                   help="Reference: action seed + offset with the recipient cache held fixed")
    p.add_argument("--layers", type=int, nargs="+", help="Condition layers to sweep (default: model's own)")
    p.add_argument("--alpha-layers", type=int, nargs="+", help="Single layers for the alpha sweep (default: --layers)")
    p.add_argument("--focus-layers", type=int, nargs="+",
                   help="Single layers for region, instruction, necessity and patch runs (default: all)")
    p.add_argument("--interp-modes", nargs="+", choices=("linear", "norm"), default=["linear"])
    p.add_argument("--instruction-donors", type=int, default=3,
                   help="Other-task instructions from the same suite per observation (instruction_swap)")
    p.add_argument("--no-floor", action="store_true", help="Skip the alpha=0.01 numerical-floor control")
    p.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.1, 0.25, 0.5, 0.75, 1.0])
    p.add_argument("--components", nargs="+", choices=("k", "v", "kv"), default=["k", "v", "kv"])
    p.add_argument("--cross-observation", action="store_true",
                   help="Also use the next observation's cache (same seed) as a donor, split by token region")
    p.add_argument("--perturbations", nargs="+", default=list(DEFAULT_PERTURBATIONS),
                   help="kind:severity pairs for --experiment ood")
    p.add_argument("--closed-loop-trials", type=int, default=0, help="LIBERO episodes per closed-loop condition")
    p.add_argument("--closed-loop-conditions", nargs="+",
                   default=["none", "knockout:future", "knockout:first_frame", "meanablate:future"],
                   help="[switch@<steps>:]<intervention>[|prompt=<task id>][|shift=<kind>:<sev>][|move=<x|y|z>:<cm>]"
                        "[=><after>][#<trials>]; "
                        "intervention = none | joint | knockout:<region>[@L<l>] | meanablate:<region> | "
                        "swap:L<layer|all>/<k|v|kv>/<region>@<seed|xobs|task|clean>[:alpha] | denoise:<k> | "
                        "avgseed:<n> | stale:<n> | eyes:<frozen|delayed|dream> | scale:<region>/<k|v>/<factor>. "
                        "'{shift}' is replaced by each calibrated shift")
    p.add_argument("--closed-loop-max-steps", type=int, default=None)
    p.add_argument("--closed-loop-first-trial", type=int, default=0,
                   help="First trial index (initial state and seed follow the index)")
    p.add_argument("--score-prompt-task", action="store_true",
                   help="With '|prompt=<task>' or '@task<id>', also score that task's goal each step and stop when it is met "
                        "(tasks must share one scene, e.g. LIBERO-Goal)")
    p.add_argument("--record", action="store_true",
                   help="Log imagined futures and EEF trajectories under <condition>/traj (needs 'denoise:0')")
    p.add_argument("--record-swap", action="store_true",
                   help="With --record: also record the chunk with future K/V from the next task's instruction")
    p.add_argument("--closed-loop-tasks", nargs="+",
                   help="suite:task pairs for closed loop (default: every --suites x --task-ids)")
    p.add_argument("--told", nargs="+", default=[],
                   help="suite:task=other_task pairs; '{told}' in a condition becomes other_task for that task")
    p.add_argument("--calibrate-shifts", nargs="+", default=[],
                   help="kind:severity candidates; each runs 'none|shift=...' and the worst are kept for {shift}")
    p.add_argument("--calibrate-trials", type=int, default=10)
    p.add_argument("--calibrate-keep", type=int, default=2)
    p.add_argument("--output", type=Path, default=Path("results/kv_sweep"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    p.add_argument("--steps", type=int, default=10, help="Action denoising steps")
    p.add_argument("--num-video-frames", type=int, default=9)
    p.add_argument("--action-horizon", type=int, default=32)
    p.add_argument("--prefix-steps", type=int, default=10, help="Executed prefix (LIBERO replan interval)")
    p.add_argument("--num-steps-wait", type=int, default=30)
    p.add_argument("--camera-resolution", type=int, default=256)
    p.add_argument("--dry-run", action="store_true", help="Print the plan and inference count; load nothing")
    p.add_argument("--smoke-test", action="store_true",
                   help="Tiny random-weight model and synthetic observations on CPU; no scientific meaning")
    return p.parse_args(argv)


def plan_from_args(args):
    from wam_interp.experiments.fasterwam_kv import KVPlan

    e = set(args.experiment)
    ood = e == {"ood"}
    tup = lambda v: tuple(v) if v else None  # noqa: E731
    return KVPlan(layer_sweep=bool(e & {"layer_sweep", "all", "ood"}), alpha_sweep=bool(e & {"alpha_sweep", "all"}),
                  components=tuple(args.components), layers=tup(args.layers), alpha_layers=tup(args.alpha_layers),
                  alphas=tuple(args.alphas), interp_modes=tuple(args.interp_modes),
                  cross_observation=args.cross_observation, focus_layers=tup(args.focus_layers), reduced=ood,
                  floor=not args.no_floor, necessity="necessity" in e)


def inferences_per_unit(plan, n_layers: int, n_alpha_layers: int, n_focus: int, n_donors: int) -> int:
    n = 6 + int(plan.floor)  # baseline, repeat, self replay, donor native, resample, unchanged check, nudge
    if plan.reduced:
        n += n_layers + len(plan.components)
    elif plan.layer_sweep:
        n += len(plan.components) * (n_layers + 1)
    if plan.alpha_sweep and not plan.reduced:
        n += len(plan.interp_modes) * len(plan.components) * (n_alpha_layers + 1) * len(plan.alphas)
    if plan.cross_observation:
        n += 1 + 3 * (1 if plan.reduced else n_focus + 1)
        if plan.alpha_sweep and not plan.reduced:
            n += 3 * len(plan.alphas)
    n += n_donors * (2 + 3 * (n_focus + 1))
    if plan.necessity:
        n += 2 * (n_focus + 1) + 2 + 2
    return n


# ---------------------------------------------------------------------------
# Observations


def save_raw_observation(path: Path, obs) -> None:
    np.savez_compressed(path, agentview=obs.cameras["agentview"], wrist=obs.cameras["wrist"],
                        eef_position=np.asarray(obs.state["eef_position"]),
                        eef_quaternion=np.asarray(obs.state["eef_quaternion"]),
                        gripper_position=np.asarray(obs.state["gripper_position"]),
                        instruction=np.asarray(obs.instruction), metadata=np.asarray(json.dumps(obs.metadata)))


def load_raw_observation(path: Path):
    from wam_interp.types import EnvironmentObservation

    with np.load(path, allow_pickle=False) as d:
        return EnvironmentObservation(
            cameras={"agentview": d["agentview"], "wrist": d["wrist"]},
            state={"eef_position": d["eef_position"], "eef_quaternion": d["eef_quaternion"],
                   "gripper_position": d["gripper_position"]},
            instruction=str(d["instruction"]), metadata=json.loads(str(d["metadata"])))


def suite_instructions(suites) -> dict:
    from wam_interp.evaluations.LIBERO.runner import _get_suite

    result = {}
    for name in suites:
        suite = _get_suite(name)
        count = suite.n_tasks if not callable(getattr(suite, "n_tasks", None)) else suite.n_tasks()
        result[name] = [str(suite.get_task(i).language) for i in range(int(count))]
    return result


def collect_libero_observations(args, out_dir: Path):
    """First policy observation after LIBERO's no-op warm-up, per task and fixed initial state."""
    from wam_interp.evaluations.LIBERO.environment import (
        LIBERO_DUMMY_ACTION, create_libero_environment, initial_states_for_task, reset_to_initial_state, step_libero)
    from wam_interp.evaluations.LIBERO.runner import _get_suite

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "suite_instructions.json").write_text(json.dumps(suite_instructions(args.suites), indent=2))
    observations = []
    for suite_name in args.suites:
        suite = _get_suite(suite_name)
        for task_id in args.task_ids:
            task = suite.get_task(task_id)
            states = initial_states_for_task(suite, task_id)
            env = create_libero_environment(task, args.camera_resolution, 0)
            try:
                for state_index in args.init_states:
                    meta = {"suite": suite_name, "task_id": task_id, "init_state": state_index,
                            "task_name": str(task.name), "warmup_steps": args.num_steps_wait}
                    obs = reset_to_initial_state(env, states[state_index], instruction=str(task.language), metadata=meta)
                    for _ in range(args.num_steps_wait):
                        obs = step_libero(env, LIBERO_DUMMY_ACTION, instruction=str(task.language), metadata=meta).observation
                    obs_id = f"{suite_name}-t{task_id}-s{state_index}"
                    save_raw_observation(out_dir / f"{obs_id}.npz", obs)
                    observations.append((obs_id, obs))
            finally:
                env.close()
    return observations


def synthetic_observations(n: int):
    from wam_interp.types import EnvironmentObservation

    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        cams = {name: rng.integers(0, 256, (64, 64, 3), dtype=np.uint8) for name in ("agentview", "wrist")}
        state = {"eef_position": rng.normal(size=3) * 0.1, "eef_quaternion": np.array([0, 0, 0, 1.0]),
                 "gripper_position": rng.uniform(0, 0.04, size=2)}
        meta = {"suite": "synthetic", "task_id": i, "init_state": 0, "task_name": f"synthetic_{i}"}
        out.append((f"synthetic-t{i}-s0", EnvironmentObservation(cams, state, f"synthetic task {i}", meta)))
    return out


# ---------------------------------------------------------------------------
# Model


def load_adapter(args):
    from omegaconf import OmegaConf

    from wam_interp.models.fasterwam.libero_adapter import FasterWAMLiberoAdapter
    from wam_interp.models.fasterwam.loader import compose_fasterwam_config, load_fasterwam

    cfg = compose_fasterwam_config(overrides=args.model_overrides)
    data_config = OmegaConf.to_container(cfg.data.train, resolve=True)
    if args.smoke_test:
        from wam_interp.experiments.fasterwam_kv import build_tiny_fasterwam

        model = build_tiny_fasterwam(seed=0, condition_layers=(0, 2, 4), num_layers=5)
        data_config["video_size"] = [32, 64]
        for meta in data_config["shape_meta"]["images"]:
            meta["shape"] = [3, 32, 32]
        stats = {kind: {"default": {"global_min": [-1.0] * n, "global_max": [1.0] * n}}
                 for kind, n in (("state", 8), ("action", 7))}
        return FasterWAMLiberoAdapter(model, data_config=data_config, dataset_stats=stats), cfg
    model = load_fasterwam(cfg, args.checkpoint, device=args.device, dtype=args.dtype)
    return FasterWAMLiberoAdapter(model, data_config=data_config, dataset_stats=args.dataset_stats), cfg


def provenance(args, adapter, cfg) -> dict:
    import torch

    from wam_interp.evaluations.provenance import file_hash, package_versions

    root = Path(__file__).resolve().parents[2]

    def git(*cmd):
        try:
            return subprocess.run(["git", "-C", str(root), *cmd], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    model = adapter.model
    info = {
        "argv": sys.argv, "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "git_revision": git("rev-parse", "HEAD"), "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty_files": (git("status", "--porcelain") or "").splitlines(),
        "python": sys.version, "platform": platform.platform(), "packages": package_versions(),
        "torch_cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "condition_layers": [int(i) for i in model.mot.condition_layers],
        "video_kv_fusion": getattr(model.mot, "video_kv_fusion", None),
        "fusion_weights": {int(layer): torch.softmax(logits.detach().float(), 0).cpu().tolist()
                           for layer, logits in zip(model.mot.condition_layers, model.mot.video_kv_fusion_logits)},
        "video_attention_mask_mode": getattr(model.video_expert, "video_attention_mask_mode", None),
        "tensor_boundary": "SparseMoT.prefill_video_cache return value: fused post-RoPE K and V per condition layer, "
                           "consumed by forward_action_with_video_cache at every action denoising step",
        "action_space": "normalized model actions (min/max to [-1,1] with released stats); decoded LIBERO "
                        "commands reported separately over the executed prefix",
        "smoke_test": bool(args.smoke_test),
    }
    if not args.smoke_test:
        info["checkpoint"] = {"path": str(args.checkpoint.resolve()), "sha256": file_hash(args.checkpoint),
                              "revision": args.checkpoint_revision}
        info["dataset_stats"] = {"path": str(args.dataset_stats.resolve()), "sha256": file_hash(args.dataset_stats)}
    return info


# ---------------------------------------------------------------------------
# Closed loop


FUTURE_CONTROL = {"denoise": "denoise_steps", "avgseed": "average_n", "stale": "stale_every"}


def parse_closed_loop_condition(text: str, condition_layers):
    """Parse '<intervention>[|prompt=<task id>][|shift=<kind>:<sev>][|move=<x|y|z>:<cm>]' into adapter keyword
    arguments.

    Returns ClosedLoopKVAdapter kwargs, plus ``recipient_task``, ``observation_shift``, ``object_shift`` (world xyz,
    m), ``future_control`` (FutureControlAdapter kwargs) or ``joint`` when present.
    """
    from wam_interp.models.fasterwam.kv_cache import KVIntervention

    body, *overrides = text.split("|")
    kwargs: dict = {}
    for override in overrides:
        key, _, value = override.partition("=")
        if key == "prompt":
            kwargs["recipient_task"] = int(value)
        elif key == "shift":
            kind, _, severity = value.partition(":")
            kwargs["observation_shift"] = (kind, int(severity))
        elif key == "move":
            axis, _, cm = value.partition(":")
            offset = [0.0, 0.0, 0.0]
            offset[{"x": 0, "y": 1, "z": 2}[axis]] = float(cm) / 100
            kwargs["object_shift"] = tuple(offset)
        else:
            raise ValueError(f"unknown override {override!r}")
    if body == "none":
        return kwargs
    if body == "joint":
        kwargs["joint"] = True
        return kwargs
    kind, _, rest = body.partition(":")
    if kind == "knockout":
        region, _, layer = rest.partition("@")
        kwargs["knockout_region"] = region
        if layer and layer != "Lall":
            kwargs["knockout_layers"] = (int(layer[1:]),)
    elif kind == "meanablate":
        kwargs["ablate_region"] = rest
    elif kind == "swap":
        rest, _, alpha = rest.partition(":")
        target, _, donor = rest.partition("@")
        layer, comp, region = target.split("/")
        layers = tuple(condition_layers) if layer == "Lall" else (int(layer[1:]),)
        kwargs["spec"] = KVIntervention(layers, comp, float(alpha or 1.0), region)
        named = re.fullmatch(r"task(\d+)", donor)            # @task<id>: donor cache from that task's instruction
        if named:
            kwargs["donor"], kwargs["donor_task"] = "prompt", int(named.group(1))
        else:
            kwargs["donor"] = {"seed": "seed", "xobs": "observation", "task": "prompt", "clean": "clean"}[donor or "seed"]
    elif kind == "scale":
        region, component, factor = rest.split("/")
        kwargs["scale"] = (region, component, float(factor))
    elif kind == "eyes":
        kwargs["future_control"] = {"eyes": rest}
    elif kind in FUTURE_CONTROL:
        kwargs["future_control"] = {FUTURE_CONTROL[kind]: int(rest)}
    else:
        raise ValueError(f"unknown closed-loop condition {text!r}")
    return kwargs


def split_condition(text: str):
    """'[switch@<k>:]<before>[=><after>][#<trials>]' -> (switch step or None, before, after or None, trials or None)."""
    body, _, trials = text.partition("#")
    switch = None
    if body.startswith("switch@"):
        head, _, body = body.partition(":")
        switch = int(head[len("switch@"):])
    before, _, after = body.partition("=>")
    if switch is not None and not after:
        raise ValueError(f"{text!r}: switch needs '<before>=><after>'")
    if after and switch is None:
        raise ValueError(f"{text!r}: '=>' needs a switch@<steps>: prefix")
    return switch, before, (after or None), (int(trials) if trials else None)


def build_closed_loop_adapter(text: str, adapter, runner, *, cond_layers, instructions, suite_name, task_id,
                              donor_prepared, args):
    """Adapter for one condition string, and metadata describing it (None if it cannot run here)."""
    from wam_interp.experiments.fasterwam_kv import ClosedLoopKVAdapter, FutureControlAdapter

    kwargs = parse_closed_loop_condition(text, cond_layers)
    meta = {"condition_part": text, "object_shift": kwargs.pop("object_shift", None)}
    recipient_task = kwargs.pop("recipient_task", None)
    if recipient_task is not None:
        kwargs["recipient_prompt"] = instructions[suite_name][recipient_task]
    joint = kwargs.pop("joint", False)
    future = kwargs.pop("future_control", None)
    if future is not None and "eyes" in future:
        stride, rem = divmod(args.action_horizon, args.num_video_frames - 1)
        if rem or args.prefix_steps % stride or args.prefix_steps > args.action_horizon:
            raise SystemExit("eyes: needs --prefix-steps on the video frame grid and at most --action-horizon")
        future = {**future, "eyes_frame": args.prefix_steps // stride}
    if future is not None:
        wrapped = FutureControlAdapter(adapter, runner, recipient_prompt=kwargs.get("recipient_prompt"),
                                       observation_shift=kwargs.get("observation_shift"), **future)
    else:
        if kwargs.get("donor") == "observation":
            if donor_prepared is None:
                return None, None, None
            kwargs["donor_observation"] = donor_prepared
        if kwargs.get("donor") == "prompt":
            kwargs["donor_prompt"] = instructions[suite_name][kwargs.pop("donor_task", task_id)]
        wrapped = ClosedLoopKVAdapter(adapter, donor_seed_offset=args.donor_seed_offset,
                                      num_video_frames=args.num_video_frames, **kwargs)
    meta.update(recipient_prompt=kwargs.get("recipient_prompt"), donor_prompt=kwargs.get("donor_prompt"),
                observation_shift=kwargs.get("observation_shift"), future_control=future, joint=joint)
    return wrapped, meta, ("joint_rollout" if joint else "one_pass_future_cache")


def closed_loop_tasks(args):
    if args.closed_loop_tasks:
        return [(s, int(t)) for s, t in (pair.split(":") for pair in args.closed_loop_tasks)]
    return [(s, t) for s in args.suites for t in args.task_ids]


def attach_recorder(args, wrapped, switch, adapter, runner, out_dir: Path, swap_prompt):
    """Hook a TrajRecorder into the native future-control adapter, optionally camera-shifted.

    Recorded frames are always the clean camera images (the probe is trained on clean frames); under a shift the
    recorder also runs each replan on the clean image.
    """
    from fasterwam_future_sweep import model_rgb
    from wam_interp.experiments.fasterwam_kv import FutureControlAdapter
    from wam_interp.experiments.traj import TrajRecorder

    native = isinstance(wrapped, FutureControlAdapter) and switch is None \
        and wrapped.recipient_prompt is None and (wrapped.denoise_steps, wrapped.average_n, wrapped.stale_every) == (0, 1, 1) \
        and wrapped.eyes == "camera"
    if not native:
        raise SystemExit("--record needs the native condition 'denoise:0' (optionally '|shift=<kind>:<sev>')")
    stride, rem = divmod(args.action_horizon, args.num_video_frames - 1)
    if rem or args.prefix_steps % stride:
        raise SystemExit(f"--record needs --prefix-steps to be a multiple of the {stride}-step video stride")
    wrapped.recorder = TrajRecorder(
        runner, lambda o: model_rgb(adapter, o), lambda a: adapter.postprocess_actions(a, environment="libero"),
        out_dir / "traj", stride=stride, sib_offset=args.donor_seed_offset, alt_offset=args.resample_seed_offset,
        swap_prompt=swap_prompt)
    return wrapped.recorder


def run_closed_loop(args, adapter, observations, out_dir: Path):
    from wam_interp.evaluations.LIBERO import LiberoEvalConfig, evaluate_libero
    from wam_interp.experiments.fasterwam_future import FutureRunner
    from wam_interp.experiments.fasterwam_kv import SwitchingAdapter

    cond_layers = [int(i) for i in adapter.model.mot.condition_layers]
    tasks = closed_loop_tasks(args)
    instructions = suite_instructions(sorted({s for s, _ in tasks}))
    runner = FutureRunner(adapter.model, action_horizon=args.action_horizon, num_video_frames=args.num_video_frames,
                          num_inference_steps=args.steps)
    summaries, calibration = [], []

    def evaluate(text, suite_name, task_id, donor_raw, donor_prepared, trials_default):
        switch, before, after, trials = split_condition(text)
        common = dict(cond_layers=cond_layers, instructions=instructions, suite_name=suite_name, task_id=task_id,
                      donor_prepared=donor_prepared, args=args)
        first, meta, condition = build_closed_loop_adapter(before, adapter, runner, **common)
        if first is None:
            print(f"skip {text}: no other-scene observation available", flush=True)
            return None
        object_shift = meta["object_shift"]
        if switch is not None:
            second, meta_after, condition_after = build_closed_loop_adapter(after, adapter, runner, **common)
            if second is None or condition_after != condition:
                print(f"skip {text}: unsupported switch", flush=True)
                return None
            wrapped, meta = SwitchingAdapter(first, second, switch), {"before": meta, "after": meta_after,
                                                                       "switch_step": switch}
        else:
            wrapped = first
        name = "".join(c if c.isalnum() else "_" for c in text)
        tasks_here = instructions[suite_name]
        swap_prompt = tasks_here[(task_id + 1) % len(tasks_here)] if args.record_swap else None
        recorder = attach_recorder(args, first, switch, adapter, runner,
                                   out_dir / f"{suite_name}-t{task_id}" / name, swap_prompt) if args.record else None
        rivals = tuple(sorted({int(t) for t in re.findall(r"(?:prompt=|@task)(\d+)", text)})) \
            if args.score_prompt_task else ()
        result = evaluate_libero(wrapped, LiberoEvalConfig(
            task_suite_name=suite_name, task_ids=(task_id,), num_trials=trials or trials_default,
            first_trial=args.closed_loop_first_trial, rival_tasks=rivals, object_shift=object_shift,
            seed=0, max_steps=args.closed_loop_max_steps, num_steps_wait=args.num_steps_wait,
            replan_steps=args.prefix_steps, action_horizon=args.action_horizon,
            camera_resolution=args.camera_resolution, output_dir=out_dir / f"{suite_name}-t{task_id}" / name,
            inference_options={"condition": condition, "num_inference_steps": args.steps,
                               "num_video_frames": args.num_video_frames},
            run_metadata={"kv_condition": text, **meta,
                          "donor_observation": None if donor_raw is None else donor_raw.metadata}))
        if recorder is not None:
            recorder.flush()
        episodes = [ep for task in result.tasks for ep in task.episodes]
        successes = [ep.success for ep in episodes]
        record = {"suite": suite_name, "task_id": task_id, "env_instruction": instructions[suite_name][task_id],
                  "condition": text, "object_shift": object_shift,
                  "recipient_prompt": (meta.get("after", meta) or {}).get("recipient_prompt"),
                  "trials": len(successes), "successes": int(sum(successes)), "rival_tasks": list(rivals),
                  "rival_successes": int(sum(ep.rival_task is not None for ep in episodes)),
                  "rival_true_at_start": int(sum(bool(ep.rival_true_at_start) for ep in episodes)),
                  "success_rate": float(np.mean(successes)),
                  "mean_policy_steps": float(np.mean([ep.policy_steps for ep in episodes])),
                  "result_path": result.output_path}
        print(json.dumps(record), flush=True)
        return record

    for suite_name, task_id in tasks:
        donor_raw = next((o for i, o in observations if not i.startswith(f"{suite_name}-t{task_id}-")), None)
        donor_prepared = adapter.prepare_observation(donor_raw) if donor_raw is not None else None
        texts = list(args.closed_loop_conditions)
        if args.calibrate_shifts:
            ranked = []
            for shift in args.calibrate_shifts:
                record = evaluate(f"none|shift={shift}", suite_name, task_id, None, None, args.calibrate_trials)
                record["calibration"] = True
                calibration.append(record)
                ranked.append((record["success_rate"], len(ranked), shift))
                (out_dir / "closed_loop_calibration.json").write_text(json.dumps(calibration, indent=2))
            keep = [shift for _, _, shift in sorted(ranked)[:args.calibrate_keep]]
            print(json.dumps({"suite": suite_name, "task_id": task_id, "selected_shifts": keep}), flush=True)
            texts = [expanded for t in texts
                     for expanded in ([t.replace("{shift}", s) for s in keep] if "{shift}" in t else [t])]
        told = dict(item.split("=") for item in args.told).get(f"{suite_name}:{task_id}")
        texts = [t.replace("{told}", told) if told is not None else t for t in texts]
        if any("{shift}" in t or "{told}" in t for t in texts):
            raise ValueError(f"unresolved placeholder for {suite_name}:{task_id}: need --calibrate-shifts / --told")
        for text in texts:
            record = evaluate(text, suite_name, task_id, donor_raw, donor_prepared, args.closed_loop_trials)
            if record is not None:
                summaries.append(record)
                (out_dir / "closed_loop_summary.json").write_text(json.dumps(summaries, indent=2))
    return summaries


# ---------------------------------------------------------------------------


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    return str(value)


def main(argv=None):
    args = parse_args(argv)
    if args.smoke_test:
        args.device, args.dtype = "cpu", "float32"
    plan = plan_from_args(args)
    experiments = set(args.experiment)
    n_obs = len(args.suites) * len(args.task_ids) * len(args.init_states)
    n_layers = len(args.layers) if args.layers else 8
    n_focus = len(args.focus_layers) if args.focus_layers else 8
    n_alpha = len(args.alpha_layers) if args.alpha_layers else n_layers
    n_donors = args.instruction_donors if "instruction_swap" in experiments else 0
    standard = bool(experiments - {"shift_patch", "none"})
    n_units = n_obs * len(args.action_seeds) * (1 + (len(args.perturbations) if "ood" in experiments else 0)) * standard
    per_unit = inferences_per_unit(plan, n_layers, n_alpha, n_focus, n_donors)
    n_shift = n_obs * len(args.action_seeds) * len(args.perturbations) if "shift_patch" in experiments else 0
    per_shift = 7 + 3 * (n_focus + 1) + 3
    print(json.dumps({"plan": asdict(plan), "observations": n_obs, "units": n_units, "inferences_per_unit": per_unit,
                      "shift_units": n_shift, "inferences_per_shift_unit": per_shift,
                      "total_inferences": per_unit * n_units + per_shift * n_shift}, indent=2), flush=True)
    if args.dry_run:
        return

    import torch

    from dataclasses import replace as dc_replace

    from wam_interp.experiments.fasterwam_kv import (
        KVSession, KVSettings, alpha_response_shapes, run_shift_patch, run_unit, summarize)
    from wam_interp.experiments.photometric import perturb_observation

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / "actions").mkdir(exist_ok=True)

    started = time.time()
    adapter, cfg = load_adapter(args)
    print(f"model loaded in {time.time() - started:.1f}s", flush=True)
    info = provenance(args, adapter, cfg)
    (out / "run_config.json").write_text(json.dumps(info, indent=2, default=_json_default))

    if args.smoke_test:
        observations = synthetic_observations(max(n_obs, 2))
        instructions = {"synthetic": [obs.instruction for _, obs in observations]}
    elif args.raw_observations:
        observations = [(p.stem, load_raw_observation(p)) for p in sorted(args.raw_observations.glob("*.npz"))]
        path = args.raw_observations / "suite_instructions.json"
        instructions = json.loads(path.read_text()) if path.exists() else {}
    else:
        observations = collect_libero_observations(args, out / "observations")
        instructions = json.loads((out / "observations" / "suite_instructions.json").read_text())
    print(f"{len(observations)} observations: {[i for i, _ in observations]}", flush=True)

    def donor_prompts(raw):
        pool = instructions.get(raw.metadata.get("suite"), [])
        if "instruction_swap" not in experiments or not pool:
            return ()
        task = int(raw.metadata.get("task_id", 0))
        picks = [pool[(task + k) % len(pool)] for k in range(1, len(pool))]
        return tuple(p for p in picks if p != raw.instruction)[:args.instruction_donors]

    if args.closed_loop_trials and not args.smoke_test:
        run_closed_loop(args, adapter, observations, out / "closed_loop")

    conditions = [("none", 0)]
    if "ood" in experiments:
        conditions += [(k, int(v)) for k, v in (p.split(":") for p in args.perturbations)]
    shifts = [(k, int(v)) for k, v in (p.split(":") for p in args.perturbations)] if "shift_patch" in experiments else []

    settings = KVSettings(action_horizon=args.action_horizon, num_video_frames=args.num_video_frames,
                          num_inference_steps=args.steps, prefix_steps=args.prefix_steps)
    session = KVSession(adapter, settings)
    rows_path, cache_path = out / "rows.jsonl", out / "cache_diff.jsonl"
    rows_path.write_text("")
    cache_path.write_text("")
    all_rows, all_checks = [], {}

    def save(unit_id, result, t0, calls0):
        with rows_path.open("a") as f:
            for row in result.rows:
                f.write(json.dumps(row, default=_json_default) + "\n")
        with cache_path.open("a") as f:
            for row in result.cache_rows:
                f.write(json.dumps(row, default=_json_default) + "\n")
        np.savez_compressed(out / "actions" / (unit_id.replace("/", "__") + ".npz"), **{
            k.split("/", 3)[-1].replace("/", "__"): v for k, v in result.actions.items()})
        all_rows.extend(result.rows)
        all_checks[unit_id] = result.checks
        calls, elapsed = session.calls - calls0, time.time() - t0
        print(f"[{unit_id}] {calls} inferences in {elapsed:.1f}s ({elapsed / max(calls, 1):.3f}s each) "
              f"checks={result.checks}", flush=True)
        (out / "checks.json").write_text(json.dumps(all_checks, indent=2))

    for index, (obs_id, raw) in enumerate(observations):
        other_id, other_raw = observations[(index + 1) % len(observations)]
        base_unit = {"obs_id": obs_id, "suite": raw.metadata.get("suite"), "task_id": raw.metadata.get("task_id"),
                     "init_state": raw.metadata.get("init_state"), "instruction": raw.instruction}
        unit_plan = dc_replace(plan, instruction_donors=donor_prompts(raw))
        for kind, severity in conditions if standard else []:
            shifted = raw if kind == "none" else perturb_observation(raw, kind, severity, seed=index)
            prepared = adapter.prepare_observation(shifted)
            cross = None
            if plan.cross_observation:
                other = other_raw if kind == "none" else perturb_observation(other_raw, kind, severity, seed=index + 1)
                cross = adapter.prepare_observation(other)
            for seed in args.action_seeds:
                unit_id = f"{obs_id}/{kind}{severity}/a{seed}"
                unit = {"unit_id": unit_id, **base_unit, "perturbation": kind, "severity": severity,
                        "cross_donor_obs_id": other_id if plan.cross_observation else None}
                t0, calls0 = time.time(), session.calls
                result = run_unit(session, prepared, unit=unit, action_seed=seed,
                                  donor_seed=seed + args.donor_seed_offset,
                                  resample_seed=seed + args.resample_seed_offset,
                                  plan=unit_plan if kind == "none" else dc_replace(unit_plan, instruction_donors=()),
                                  cross_donor_prepared=cross)
                save(unit_id, result, t0, calls0)
        if shifts:
            clean = adapter.prepare_observation(raw)
            for kind, severity in shifts:
                shifted = adapter.prepare_observation(perturb_observation(raw, kind, severity, seed=index))
                for seed in args.action_seeds:
                    unit_id = f"{obs_id}/patch-{kind}{severity}/a{seed}"
                    unit = {"unit_id": unit_id, **base_unit, "perturbation": kind, "severity": severity}
                    t0, calls0 = time.time(), session.calls
                    result = run_shift_patch(session, clean, shifted, unit=unit, action_seed=seed,
                                             donor_seed=seed + args.donor_seed_offset,
                                             resample_seed=seed + args.resample_seed_offset,
                                             focus_layers=plan.focus_layers)
                    save(unit_id, result, t0, calls0)

    failed = {u: [k for k, v in c.items() if not v] for u, c in all_checks.items() if not all(c.values())}
    keys = ["experiment", "condition", "donor_kind", "layer", "component", "alpha", "token_region",
            "perturbation", "severity"]
    summary = {"checks_failed": failed, "units": len(all_checks), "inference_calls": session.calls,
               "wall_seconds": time.time() - started}
    for metric in ("mean_step_l2", "first_step_l2", "prefix_mean_step_l2", "rms", "chunk_cosine"):
        summary[metric] = summarize(all_rows, keys, metric)
    summary["alpha_response_shapes"] = alpha_response_shapes(all_rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default))
    write_csv(out / "rows.csv", all_rows)
    print(json.dumps({"checks_failed": failed, "units": len(all_checks), "inference_calls": session.calls,
                      "wall_seconds": round(summary["wall_seconds"], 1)}, indent=2), flush=True)


def write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
