"""Roadmap E7 arm B with scripted motion: give Fast-WAM the render of a scripted pick and place.

Closed loop on LIBERO-Plus variants as in e7_fastwam_rescue.py --future branch, with a script in place of the
source rollout. At every call the scene copy takes the live simulator state and e7_pick_place.PickPlace drives it
for 32 steps. Its states at Fast-WAM's frame offsets are rendered with the variant's sensor noise, frame zero is
set to the current observation, and the clip's VAE latents replace the generated future before the action
expert reads it.

--future correct scripts the object Fast-WAM itself places first in the task. --future wrong scripts an object
the task does not use, put in the same region. --future native builds the correct clip but keeps the generated
future, so its episodes must equal the normal run's. Once the scripted object is in its region and let go in the
live episode, the remaining calls keep the generated future. In the moka pot tasks the calls before what Fast-WAM
does first (e7_pick_place.AFTER) also keep it.

--rim-grasp chooses the side and depth at which the script takes a mug (e7_pick_place.RIM_GRASPS). With --until
lifted the calls keep the generated future from the first one at which the live arm has the scripted object off
the table, so the script shows how to pick it up and Fast-WAM's own future the rest.

The two runs of a replaced call, the checks on the clip and the handling of the GL context and numpy state are
those of e7_fastwam_rescue.py.

    python scripts/e7_fastwam_scripted.py --future correct --seed 52 --task-ids 142 311 \\
        --output-dir results/e7_scripted \\
        --checkpoint checkpoints/fastwam/libero_optional_idm_2cam224.pt \\
        --dataset-stats checkpoints/fastwam/libero_optional_idm_2cam224_dataset_stats.json
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import e7_future_ablation as e7
import wam_interp.evaluations.LIBERO_PLUS.runner as plus_runner
from e7_fastwam_normal import TASK, load_adapter
from e7_fastwam_rescue import FRAME_STEPS, RescuePolicy, RescueRecorder, SceneCopy, encode
from e7_pick_place import RIM_GRASPS, PickPlace, scripted_after, scripted_goal, scripted_objects
from wam_interp.evaluations._libero_rollout import _episode_seed
from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig, evaluate_libero_plus
from wam_interp.evaluations.LIBERO_PLUS.environment import identify_benchmark
from wam_interp.evaluations.provenance import file_hash
from wam_interp.experiments.futures import capture_future
from wam_interp.experiments.simulator_video import encode_reference_video, paired_camera_clip


class ScriptedPolicy(RescuePolicy):
    """Evaluation adapter that replaces each call's generated future with the script's next 32 steps."""

    def __init__(self, adapter, *, future, base_seed, suite, resolution, executed_steps, rim_grasp="beside_deep",
                 until="placed"):
        super().__init__(adapter, {}, future=future, offset=0, base_seed=base_seed, suite=suite, originals={},
                         resolution=resolution, warmup=0, executed_steps=executed_steps)
        self.rim_grasp, self.until = rim_grasp, until

    def start(self, env, task_id, trial_index):
        self.finish()
        seeds = (_episode_seed(self.base_seed, task_id, 0), _episode_seed(self.base_seed, task_id, trial_index))
        task = self.suite.get_task(task_id)
        after = scripted_after(task.name)
        self.episode = SimpleNamespace(live=env, scene=SceneCopy(env, task, self.resolution, *seeds),
                                       goal=scripted_goal(env, task.name, self.future == "wrong"), placed=False,
                                       lifted=False, after=after, started=after is None, calls=0)

    def predict_action(self, request):
        episode, model = self.episode, self.adapter.model
        with capture_future(model) as own:
            normal = self.adapter.predict_action(request)
        generated = own["original"]
        live = PickPlace(episode.live, episode.goal, self.rim_grasp)
        episode.started = episode.started or bool(episode.live.env._eval_predicate(list(episode.after)))
        episode.placed = episode.placed or live.placed()
        episode.lifted = episode.lifted or (self.until == "lifted" and live.lifted(live.obj))
        if episode.placed or episode.lifted or not episode.started:
            normal.metadata["scripted"] = {"replaced": False, **({} if episode.started else {"waiting": True}),
                                           **({"lifted": True} if episode.lifted else {})}
            return normal

        script = PickPlace(episode.scene.env, episode.goal, self.rim_grasp)
        before = live.distance()
        states = episode.scene.drive(lambda step, eef: script.action())
        episode.scene.env.env.sim.forward()
        shown = {"to_region_m": [before, script.distance()], "carried": bool(script.carried(script.obj)),
                 "placed": script.placed()}
        cameras = self.observation.cameras
        rendered = episode.scene.render(states, request.seed % 2**32)
        clip = paired_camera_clip(np.stack([cameras["agentview"]] + [a for a, _ in rendered]),
                                  np.stack([cameras["wrist"]] + [w for _, w in rendered]))
        image = torch.as_tensor(clip[0].copy(), device=model.device).permute(2, 0, 1).unsqueeze(0)
        if not torch.equal(image.to(model.torch_dtype) * (2.0 / 255.0) - 1.0, request.observation.image):
            raise RuntimeError("Clip frame zero differs from the policy's observation")
        donor = encode(model, clip)
        if episode.calls == 0:
            reference, _ = encode_reference_video(model, clip, clip[0], donor.float().cpu().numpy())
            if not np.array_equal(reference["future"][:, :, 1:], donor[:, :, 1:].float().cpu().numpy()):
                raise RuntimeError("Clip latents differ from encode_reference_video")

        if self.future == "native":
            result, captured, expected = normal, own, generated
        else:
            with capture_future(model, donor) as captured:
                result = self.adapter.predict_action(request)
            if not torch.equal(captured["original"], generated):
                raise RuntimeError("The two runs of this call generated different futures")
            expected = donor.cpu()
        if not torch.equal(captured["used"][:, :, 1:], expected[:, :, 1:]):
            raise RuntimeError("The future the action expert read is not the intended one")
        replacement, generated = donor.float().cpu(), generated.float()
        moved = (result.actions - normal.actions).abs().float()
        result.metadata["scripted"] = {
            "replaced": self.future != "native", "shown": shown,
            "anchor_error": float((replacement[:, :, :1] - generated[:, :, :1]).abs().max()),
            "future_abs_diff": float((replacement[:, :, 1:] - generated[:, :, 1:]).abs().mean()),
            "action_abs_diff": {"executed": float(moved[:self.executed_steps].mean()), "chunk": float(moved.mean())}}
        episode.calls += 1
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--future", choices=("correct", "wrong", "native"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--task-ids", type=int, nargs="+", required=True)
    parser.add_argument("--rim-grasp", choices=RIM_GRASPS, default="beside_deep")
    parser.add_argument("--until", choices=("placed", "lifted"), default="placed",
                        help="when the script's future stops replacing the generated one")
    args = parser.parse_args()

    suite = identify_benchmark(LiberoPlusEvalConfig(task_suite_name="libero_10"))[0]
    try:
        objects = {str(v): scripted_objects(suite.get_task(v).name)[1 if args.future == "wrong" else 0]
                   for v in args.task_ids}
    except ValueError as error:
        parser.error(str(error))
    if None in objects.values():
        parser.error("--future wrong needs an unused object in every task")

    adapter = load_adapter(args.checkpoint, args.dataset_stats)
    policy = ScriptedPolicy(adapter, future=args.future, base_seed=args.seed, suite=suite,
                            resolution=e7.PROTOCOL["camera_resolution"], executed_steps=e7.PROTOCOL["replan_steps"],
                            rim_grasp=args.rim_grasp, until=args.until)
    metadata = {"experiment": "E7 Fast-WAM scripted future", "future": args.future, "condition": "idm",
                "fastwam_task": TASK, "checkpoint": str(args.checkpoint),
                "checkpoint_sha256": file_hash(args.checkpoint),
                "dataset_stats_sha256": file_hash(args.dataset_stats), "frame_steps": FRAME_STEPS,
                "scripted_objects": objects, "rim_grasp": args.rim_grasp, "until": args.until,
                "script_sha256": file_hash(Path(__file__).with_name("e7_pick_place.py"))}
    output_dir = args.output_dir / "ood" / args.future
    recorder = RescueRecorder(output_dir / "rollouts", args.seed, policy)
    plus_runner.reset_to_initial_state, plus_runner.step_libero = recorder.reset, recorder.step
    config = LiberoPlusEvalConfig(task_suite_name="libero_10", task_ids=tuple(args.task_ids), num_trials=1,
                                  seed=args.seed, output_dir=output_dir, inference_options={"condition": "idm"},
                                  run_metadata=metadata, **e7.PROTOCOL)
    report = evaluate_libero_plus(policy, config)
    recorder.save()
    policy.finish()
    successes = sum(trial["success"] for trial in report["trials"])
    print(f"RESULT ood {args.future} {successes}/{len(report['trials'])} {report['output_path']}", flush=True)


if __name__ == "__main__":
    main()
