"""CL1 (tasks/corr2.md): does a future that runs ahead of the robot change Fast-WAM's task success over many chunks?

Closed loop on the ten original libero_10 tasks, initial states 0-4, with E7's protocol (LIBERO-Plus install, 30
warm-up steps, 32-action chunks, 700 policy steps). Two arms:

--arm source   Fast-WAM Optional IDM as is, recording each episode's actions and simulator states; its successful
               episodes are the sources.
--arm timed    e7_fastwam_rescue.py's future at every call: the current state is matched to the nearest state of the
               start's source episode, and the source states at the clip's frame offsets are rendered as the future.
               --timing normal shows offsets 0, 4, ..., 32 (the rescue's clip); early shows TM2's early clip, offsets
               0, 8, ..., 32 then 32 held, the same path in half the time. --replan-steps sets how many of the 32
               actions run before the next call (10 as E7; 32 runs the whole chunk, where TM2 saw Fast-WAM stop
               when the early clip stops). --future native builds the same clips but keeps the generated future,
               so with the source run's seed it must reproduce the source episodes exactly.
--arm own      CL2: the model's own generated future at every call, decoded to its nine frames, re-timed to the clip's
               offsets (normal keeps every frame, early shows frames 0, 2, 4, 6, 8, 8, 8, 8, 8) and encoded again.
               Each future starts at the robot's current view, so only its timing differs between the arms.
               CL3 adds late (frames 0, 0, 0, 0, 0, 2, 4, 6, 8: held, then the path at double speed) and slow
               (frames 0, 0, 1, 1, 2, 2, 3, 3, 4: half the path at half speed).

    python scripts/cl_timing.py --arm timed --timing early --replan-steps 32 --seed 47 --tasks 0 1 2 3 4 \\
        --sources-dir results/cl1/src --output-dir results/cl1/e32 \\
        --checkpoint checkpoints/fastwam/libero_optional_idm_2cam224.pt \\
        --dataset-stats checkpoints/fastwam/libero_optional_idm_2cam224_dataset_stats.json
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sem1_scripted_edits import timing

FRAME_STEPS = tuple(range(0, 33, 4))  # e7_fastwam_rescue.FRAME_STEPS: nine video frames over a 32-step chunk
TIMINGS = {"normal": "", "early": "_early", "late": "_late", "slow": None}  # sem1_scripted_edits.timing's clips
STATES = 5  # initial states per task, as E7's ID arm
# Reset render check: pixels per camera (of 256 x 256) the copy may differ by after taking the live body_pos.
# cl_reset_diag.py on tasks 0, 3, 5-9 x trials 0-4: 0 everywhere but task 8 trial 1 wrist, 2; without the fix 1389+.
RESET_PIXELS = 16


def offsets(name):
    """Source steps after the matched state shown at each of the nine video frames. slow (CL3): half the path at half
    speed, each video frame shown twice (0, 0, 4, 4, ..., 16), so no latent holds a still clip."""
    if name == "slow":
        return tuple(FRAME_STEPS[k // 2] for k in range(len(FRAME_STEPS)))
    return tuple(timing(list(FRAME_STEPS))[TIMINGS[name]])


def frames(start, steps, count):
    """Source state indices for a clip from source state `start`, clamped at the source's last state."""
    return [min(start + step, count - 1) for step in steps]


def source_report(directory):
    """The one completed report of a source run."""
    reports = sorted(directory.glob("libero_10_original*.json"))
    if len(reports) != 1:
        raise RuntimeError(f"Expected one source report in {directory}, found {len(reports)}")
    report = json.loads(reports[0].read_text())
    if not report["completed"]:
        raise RuntimeError(f"{reports[0]} did not complete")
    return report


def sources(directories):
    """(task_id, initial state) -> rollout file of each successful source episode, over the source runs."""
    out = {}
    for directory in directories:
        report = source_report(directory)
        seed = report["config"]["seed"]
        for trial in report["trials"]:
            key = (trial["task_id"], trial["initial_state_index"])
            if key in out:
                raise RuntimeError(f"Start {key} is in two source runs")
            if trial["success"]:
                path = directory / "rollouts" / f"seed{seed}_{key[0]}_{trial['trial_index']}.npz"
                if not path.is_file():
                    raise FileNotFoundError(path)
                out[key] = path
    return out


def timed_policy_class(rescue, tasks, steps):
    """RescuePolicy for the original tasks, with sources per start and the clip offsets `steps`."""
    from wam_interp.evaluations._libero_rollout import _episode_seed

    class TimedSource(rescue.Source):
        def frames(self, start):
            return frames(start, steps, len(self.states))

    class TimedPolicy(rescue.RescuePolicy):
        def start(self, env, task_id, trial_index):
            self.finish()
            seeds = (_episode_seed(self.base_seed, task_id, 0), _episode_seed(self.base_seed, task_id, trial_index))
            scene = rescue.SceneCopy(env, tasks[task_id][0], self.resolution, *seeds)
            self.episode = SimpleNamespace(live=env, scene=scene, source=None, calls=0,
                                           path=self.sources[(task_id, trial_index)])

        def check_reset(self, initial_state, observation):
            """env.reset() places fixed bodies (task 3's cabinet) in model.body_pos, which the flattened state does
            not hold, so a live env reused across trials and a fresh copy differ by up to 1.5 cm (cl_reset_diag.py).
            The copy takes the live placement before the source is matched and rendered."""
            live, copy = self.episode.live.env.sim.model, self.episode.scene.env.env.sim.model
            copy.body_pos[:] = live.body_pos
            if not np.array_equal(copy.body_pos, live.body_pos):
                raise RuntimeError("Scene copy body positions were not updated")
            self.episode.source = TimedSource(self.episode.path, self.episode.scene, self.warmup)
            (agentview, wrist), = self.episode.scene.render([initial_state])
            pixels = {cam: int((img != observation.cameras[cam]).any(-1).sum())
                      for cam, img in (("agentview", agentview), ("wrist", wrist))}
            print(f"RESET {self.episode.path.name}: pixels differing from the live reset {pixels}", flush=True)
            if max(pixels.values()) > RESET_PIXELS:
                raise RuntimeError(f"The scene copy renders the reset state differently: {pixels}")

    return TimedPolicy


def frame_index(steps):
    """Video frame of the generated clip shown at each frame of a clip with offsets `steps`."""
    if any(step % FRAME_STEPS[1] for step in steps):
        raise ValueError(f"Offsets {steps} fall between video frames")
    return [step // FRAME_STEPS[1] for step in steps]


class OwnPolicy:
    """Fast-WAM with each call's generated future decoded, re-timed to `steps` and encoded again."""

    def __init__(self, adapter, steps):
        self.adapter, self.index = adapter, frame_index(steps)

    def __getattr__(self, name):
        if name == "adapter":  # not set yet, e.g. while copying
            raise AttributeError(name)
        return getattr(self.adapter, name)

    def retime(self, latents, image):
        """latents [1, C, 3, h, w] -> the same clip with video frames self.index; frame 0 is the observation."""
        import torch

        vae = self.adapter.model.vae
        with torch.inference_mode():
            video = vae.model.decode(latents, vae.scale).clamp(-1, 1)  # [1, 3, 9, H, W]
            if video.shape[2] != len(FRAME_STEPS) or video[:, :, 0].shape != image.shape:
                raise RuntimeError(f"Decoded clip {tuple(video.shape)} does not fit observation {tuple(image.shape)}")
            video[:, :, 0] = image
            return vae.model.encode(video[:, :, self.index], vae.scale)

    def predict_action(self, request, source=None):
        """`source` (MECH1): re-time these generated latents [1, C, 3, h, w] instead of this pass's own."""
        import torch
        from wam_interp.experiments.futures import capture_future

        made = {}

        def retime(latents):
            made["future"] = self.retime(latents if source is None else source.to(latents.device, latents.dtype),
                                         request.observation.image)
            return made["future"]

        with capture_future(self.adapter.model, retime) as captured:
            result = self.adapter.predict_action(request)
        used, generated = captured["used"][:, :, 1:], captured["original"][:, :, 1:]
        if not torch.equal(used, made["future"][:, :, 1:].to(used.dtype).cpu()):
            raise RuntimeError("The future the action expert read is not the re-timed one")
        result.metadata["own"] = {"frames": self.index,
                                  "future_abs_diff": float((used.float() - generated.float()).abs().mean())}
        self.latents = captured["original"]
        return result


class MixPolicy:
    """MECH1/MECH2: two passes per call; the second re-times the first pass's generated video, so both read the same
    video, re-timed to `steps` and to `other_steps`. The robot runs the first chunk, except the steps `rows` of the
    dimensions `dims`, which come from the second (MECH1: the gripper; MECH2: the arm over one half of the chunk)."""

    ARM, GRIP = tuple(range(6)), (6,)  # dimensions of the [T, 7] chunk; denormalization is per dimension
    ENV = "libero_plus"  # the environment e7_future_ablation.evaluate_original decodes actions for

    def __init__(self, adapter, steps, other_steps, rows, dims):
        self.adapter, self.rows, self.dims = adapter, rows, list(dims)
        self.first, self.other = OwnPolicy(adapter, steps), OwnPolicy(adapter, other_steps)

    def __getattr__(self, name):
        if name == "adapter":
            raise AttributeError(name)
        return getattr(self.adapter, name)

    def predict_action(self, request):
        from wam_interp.types import InferenceResult

        first = self.first.predict_action(request)
        other = self.other.predict_action(request, source=self.first.latents)
        if first.actions.shape != (FRAME_STEPS[-1], 7) or other.actions.shape != first.actions.shape:
            raise RuntimeError(f"Chunks {tuple(first.actions.shape)} and {tuple(other.actions.shape)} are not [32, 7]")
        actions = first.actions.clone()  # [32, 7]
        actions[self.rows, self.dims] = other.actions[self.rows, self.dims]
        executed = [self.adapter.postprocess_actions(a, environment=self.ENV)[:, self.GRIP[0]]
                    for a in (first.actions, other.actions)]  # [T] each, LIBERO's -1 open / +1 close
        metadata = {**first.metadata, "grip_own": other.metadata["own"],
                    "mix": {"regenerated_video_max_diff": float((self.first.latents.float() -
                                                                 self.other.latents.float()).abs().max()),
                            "grip_steps_differ": int((executed[0] != executed[1]).sum())}}
        return InferenceResult(actions=actions, metadata=metadata, trace=[])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=("source", "timed", "own"), required=True)
    parser.add_argument("--timing", choices=tuple(TIMINGS))
    parser.add_argument("--future", choices=("rollout", "native"), default="rollout")
    parser.add_argument("--grip-timing", choices=tuple(TIMINGS), help="MECH1: gripper from this clip (arm own)")
    parser.add_argument("--half-timing", choices=tuple(TIMINGS), help="MECH2: the arm over --half from this clip")
    parser.add_argument("--half", type=int, choices=(1, 2), help="MECH2: chunk half (steps 0-15 or 16-31)")
    parser.add_argument("--replan-steps", type=int, required=True)
    parser.add_argument("--sources-dir", type=Path, nargs="+", help="source run output folders (timed arm)")
    parser.add_argument("--tasks", type=int, nargs="+", required=True)
    parser.add_argument("--states", type=int, nargs="+", default=list(range(STATES)))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if (args.arm == "source") != (args.timing is None) or (args.arm == "timed") != (args.sources_dir is not None):
        parser.error("--timing goes with --arm timed or own, --sources-dir with timed, and only with them")
    if args.arm != "timed" and args.future != "rollout":
        parser.error("--future goes with --arm timed")
    if args.grip_timing is not None and (args.arm != "own" or args.grip_timing == args.timing):
        parser.error("--grip-timing goes with --arm own and differs from --timing")
    if (args.half_timing is None) != (args.half is None) or args.half_timing is not None and (
            args.arm != "own" or args.half_timing == args.timing or args.grip_timing is not None):
        parser.error("--half-timing and --half go together, with --arm own, a --timing that differs, no --grip-timing")
    starts = {(task, state) for task in args.tasks for state in args.states}
    found = sources(args.sources_dir) if args.arm == "timed" else {}
    if args.arm == "timed":
        missing = sorted(starts - set(found))
        if missing:
            print(f"no successful source episode for {missing}; skipped", flush=True)
        starts &= set(found)

    import e7_fastwam_rescue as rescue
    import e7_future_ablation as e7
    from e7_fastwam_normal import TASK, RolloutRecorder, load_adapter
    from wam_interp.evaluations.LIBERO import LiberoEvalConfig
    from wam_interp.evaluations.provenance import file_hash

    # Wan T5 / VAE as the original .pth files, which the job stages from HF (fastwam_idm.sh), as TM2 / SEM1 load them.
    adapter = load_adapter(args.checkpoint, args.dataset_stats, ["model.redirect_common_files=false"])
    metadata = {"experiment": "CL2/CL3 own-future timing" if args.arm == "own" else "CL1 closed-loop timing", "arm": args.arm, "timing": args.timing,
                "future": args.future if args.arm == "timed" else None, "condition": "idm", "fastwam_task": TASK,
                "checkpoint": str(args.checkpoint), "checkpoint_sha256": file_hash(args.checkpoint),
                "dataset_stats_sha256": file_hash(args.dataset_stats), "starts": sorted(starts)}
    output_dir = args.output_dir
    if args.arm == "source":
        policy, recorder = adapter, RolloutRecorder(output_dir / "rollouts", args.seed)
    elif args.arm == "own":
        steps = offsets(args.timing)
        metadata["frame_offsets"] = steps
        policy = OwnPolicy(adapter, steps)
        if args.grip_timing is not None:
            metadata |= {"experiment": "MECH1 arm x gripper mix", "grip_timing": args.grip_timing,
                         "grip_frame_offsets": offsets(args.grip_timing)}
            policy = MixPolicy(adapter, steps, offsets(args.grip_timing), slice(None), MixPolicy.GRIP)
        if args.half is not None:
            metadata |= {"experiment": "MECH2 arm half mix", "half_timing": args.half_timing, "half": args.half,
                         "half_frame_offsets": offsets(args.half_timing)}
            half = FRAME_STEPS[-1] // 2  # 16 of the 32-action chunk
            rows = slice(0, half) if args.half == 1 else slice(half, 2 * half)
            policy = MixPolicy(adapter, steps, offsets(args.half_timing), rows, MixPolicy.ARM)
        recorder = RolloutRecorder(output_dir / "rollouts", args.seed)
    else:
        steps = offsets(args.timing)
        metadata |= {"frame_offsets": steps, "sources": {f"{t}_{s}": {"path": str(found[t, s]),
                                                                      "sha256": file_hash(found[t, s])}
                                                         for t, s in sorted(starts)}}
        cls = timed_policy_class(rescue, e7.original_tasks(), steps)
        policy = cls(adapter, found, replace_future=args.future == "rollout", base_seed=args.seed, suite=None,
                     resolution=e7.PROTOCOL["camera_resolution"], warmup=e7.PROTOCOL["num_steps_wait"])
        recorder = rescue.RescueRecorder(output_dir / "rollouts", args.seed, policy)
    # evaluate_original looks the reset and step functions up in e7_future_ablation's namespace.
    e7.reset_to_initial_state, e7.step_libero = recorder.reset, recorder.step
    protocol = {**e7.PROTOCOL, "replan_steps": args.replan_steps}
    config = LiberoEvalConfig(task_suite_name="libero_10", seed=args.seed, output_dir=output_dir,
                              inference_options={"condition": "idm"}, run_metadata=metadata, **protocol)
    report = e7.evaluate_original(policy, config, STATES, starts)
    recorder.save()
    if args.arm == "timed":
        policy.finish()
    successes = sum(trial["success"] for trial in report["trials"])
    print(f"RESULT {args.arm} {args.timing} grip {args.grip_timing} half {args.half_timing} {args.half} replan {args.replan_steps} {successes}/{len(report['trials'])} "
          f"{report['output_path']}", flush=True)


if __name__ == "__main__":
    main()
