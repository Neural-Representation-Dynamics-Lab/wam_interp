"""Roadmap E7 intervention validity: how Fast-WAM acts on futures that reach it by other paths than its own.

At every call the model first runs with its own generated future (native). The same call, with the same state
and seed, is then run with two replacements:
- roundtrip: the generated future decoded to uint8 frames, frame zero set to the current observation, and
  encoded again;
- render: a copy of the live simulator executes the native chunk for 32 steps, and the states at Fast-WAM's
  frame steps are rendered as the observations are (the variant's scene and sensor noise), frame zero being the
  current observation. The future shows the trajectory the model's own actions produce.
--execute picks the chunk the episode executes. With native the episode is the normal run and the replacements
are measured open loop; the rendered frames at steps 4 and 8 can then be compared with the observations the
live episode reaches, which the next call records.

Per call and replacement the script records the action difference from the native chunk, per-channel mean and
standard deviation of the future latents and their distance from the generated ones, the frame error against the
decoded native future, the VAE reconstruction error of the clip, and the differences between consecutive frames.
Episodes are the ten original libero_10 tasks with five initial states (--arm id) or LIBERO-Plus variants
(--arm ood --task-ids); actions and states are saved as in e7_fastwam_normal.py.

    python scripts/e7_fastwam_validity.py --arm id --execute native --seed 42 --output-dir results/e7_validity \\
        --checkpoint checkpoints/fastwam/libero_optional_idm_2cam224.pt \\
        --dataset-stats checkpoints/fastwam/libero_optional_idm_2cam224_dataset_stats.json
"""

import argparse
from pathlib import Path

import numpy as np
import torch

import e7_future_ablation as e7
import wam_interp.evaluations.LIBERO_PLUS.runner as plus_runner
from e7_fastwam_normal import TASK, load_adapter
from e7_fastwam_rescue import FRAME_STEPS, RescueRecorder, SceneCopy, decode, encode, live_frame
from wam_interp.evaluations._libero_rollout import _episode_seed, _to_numpy
from wam_interp.evaluations.LIBERO import LiberoEvalConfig
from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig, evaluate_libero_plus
from wam_interp.evaluations.LIBERO_PLUS.environment import identify_benchmark
from wam_interp.evaluations.provenance import file_hash
from wam_interp.experiments.futures import capture_future
from wam_interp.experiments.simulator_video import paired_camera_clip

CHECKED_STEPS = FRAME_STEPS[1:3]  # rendered frames the live episode reaches within the 10 executed steps


def frame_error(clip, reference):
    """Mean absolute difference of frames 1 to 8, per frame, in uint8 units."""
    return np.abs(clip[1:].astype(np.int16) - reference[1:]).mean(axis=(1, 2, 3)).tolist()


def frame_steps(clip):
    """Mean absolute difference between consecutive frames, from frame 0 to 1 through 7 to 8."""
    return np.abs(np.diff(clip.astype(np.int16), axis=0)).mean(axis=(1, 2, 3)).tolist()


def latent_stats(latents):
    """Per-channel mean and standard deviation of the two future latent frames."""
    future = latents[:, :, 1:].float()
    return {"mean": future.mean(dim=(0, 2, 3, 4)).tolist(), "std": future.std(dim=(0, 2, 3, 4)).tolist()}


class Episode:
    """The scene copy of one episode, and the rendered frames the live episode should reach next."""

    def __init__(self, scene):
        self.scene = scene
        self.expected, self.steps, self.checked = None, 0, None

    def expect(self, frames):
        self.expected, self.steps, self.checked = frames, 0, None

    def observe(self, observation):
        """At steps 4 and 8 after a call, the mean and largest pixel difference of each camera from its render."""
        self.steps += 1
        if self.expected is None or self.steps not in CHECKED_STEPS:
            return
        rendered = dict(zip(("agentview", "wrist"), self.expected[CHECKED_STEPS.index(self.steps)]))
        diff = {}
        for camera, image in rendered.items():
            error = np.abs(image.astype(np.int16) - observation.cameras[camera])
            diff[camera] = {"mean": float(error.mean()), "max": int(error.max())}
        self.checked = (self.checked or []) + [diff]


class ValidityPolicy:
    """Evaluation adapter that runs every call with its own future and with both replacements."""

    def __init__(self, adapter, task_of, *, execute, base_seed, resolution, executed_steps):
        self.adapter, self.task_of, self.execute = adapter, task_of, execute
        self.base_seed, self.resolution, self.executed_steps = base_seed, resolution, executed_steps
        self.episode = self.observation = None

    def __getattr__(self, name):
        if name == "adapter":  # not set yet, e.g. while copying
            raise AttributeError(name)
        return getattr(self.adapter, name)

    def start(self, env, task_id, trial_index):
        self.finish()
        seeds = (_episode_seed(self.base_seed, task_id, 0), _episode_seed(self.base_seed, task_id, trial_index))
        self.episode = Episode(SceneCopy(env, self.task_of(task_id), self.resolution, *seeds))

    def check_reset(self, initial_state, observation):
        """Give the scene copy the live reset's placement of the fixed bodies, which an environment reused across
        initial states samples anew and keeps outside the simulator state, then require the copy to render the
        reset state exactly as the live simulator did."""
        scene = self.episode.scene
        live, copy = scene.live.env.sim.model, scene.env.env.sim.model
        copy.body_pos[:], copy.body_quat[:] = live.body_pos, live.body_quat
        (agentview, wrist), = scene.render([initial_state])
        if not (np.array_equal(agentview, observation.cameras["agentview"])
                and np.array_equal(wrist, observation.cameras["wrist"])):
            raise RuntimeError("The scene copy renders the reset state differently")

    def finish(self):
        if self.episode is not None:
            self.episode.scene.close()
            self.episode = None

    def prepare_observation(self, observation):
        self.observation = observation
        return self.adapter.prepare_observation(observation)

    def observe_step(self, observation, action):
        self.episode.observe(observation)
        observe = getattr(self.adapter, "observe_step", None)
        if callable(observe):
            observe(observation, action)

    def predict_action(self, request):
        episode, model, cameras = self.episode, self.adapter.model, self.observation.cameras
        with capture_future(model) as own:
            normal = self.adapter.predict_action(request)
        generated = own["original"]
        decoded = decode(model, generated)

        roundtrip = decoded.copy()
        roundtrip[0] = live_frame(cameras)
        chunk = _to_numpy(self.adapter.postprocess_actions(normal.actions, environment="libero_plus")).reshape(-1, 7)
        states = episode.scene.drive(lambda step, eef: chunk[step])
        rendered = episode.scene.render(states, request.seed % 2**32)
        render = paired_camera_clip(np.stack([cameras["agentview"]] + [a for a, _ in rendered]),
                                    np.stack([cameras["wrist"]] + [w for _, w in rendered]))
        image = torch.as_tensor(render[0].copy(), device=model.device).permute(2, 0, 1).unsqueeze(0)
        if not torch.equal(image.to(model.torch_dtype) * (2.0 / 255.0) - 1.0, request.observation.image):
            raise RuntimeError("Clip frame zero differs from the policy's observation")

        record = {"native": {"latent": latent_stats(generated), "frame_steps": frame_steps(decoded)},
                  "render_vs_live_previous_call": episode.checked}
        results = {"native": normal}
        for name, clip in (("roundtrip", roundtrip), ("render", render)):
            donor = encode(model, clip)
            with capture_future(model, donor) as captured:
                result = self.adapter.predict_action(request)
            if not torch.equal(captured["original"], generated):
                raise RuntimeError("The runs of this call generated different futures")
            if not torch.equal(captured["used"][:, :, 1:], donor[:, :, 1:].cpu()):
                raise RuntimeError("The future the action expert read is not the intended one")
            moved = (result.actions - normal.actions).abs().float()
            replacement = donor.float().cpu()
            record[name] = {
                "action_abs_diff": {"executed": float(moved[:self.executed_steps].mean()), "chunk": float(moved.mean())},
                "future_abs_diff": float((replacement[:, :, 1:] - generated.float()[:, :, 1:]).abs().mean()),
                "anchor_error": float((replacement[:, :, :1] - generated.float()[:, :, :1]).abs().max()),
                "latent": latent_stats(donor), "frames_vs_native": frame_error(clip, decoded),
                "reconstruction": frame_error(decode(model, donor), clip), "frame_steps": frame_steps(clip)}
            results[name] = result
        episode.expect(rendered[:len(CHECKED_STEPS)] if self.execute == "native" else None)
        result = results[self.execute]
        result.metadata["validity"] = record
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=("id", "ood"), required=True)
    parser.add_argument("--execute", choices=("native", "roundtrip", "render"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--id-states", type=int, default=5, help="initial states per original task")
    parser.add_argument("--task-ids", type=int, nargs="+", help="OOD: LIBERO-Plus variants")
    args = parser.parse_args()
    if (args.arm == "ood") != bool(args.task_ids):
        parser.error("--task-ids is required for --arm ood and only applies there")

    if args.arm == "id":
        originals = [task for task, _ in e7.original_tasks()]
        task_of = originals.__getitem__
    else:
        task_of = identify_benchmark(LiberoPlusEvalConfig(task_suite_name="libero_10"))[0].get_task
    adapter = load_adapter(args.checkpoint, args.dataset_stats)
    policy = ValidityPolicy(adapter, task_of, execute=args.execute, base_seed=args.seed,
                            resolution=e7.PROTOCOL["camera_resolution"], executed_steps=e7.PROTOCOL["replan_steps"])
    metadata = {"experiment": "E7 Fast-WAM intervention validity", "arm": args.arm, "execute": args.execute,
                "condition": "idm", "fastwam_task": TASK, "checkpoint": str(args.checkpoint),
                "checkpoint_sha256": file_hash(args.checkpoint), "dataset_stats_sha256": file_hash(args.dataset_stats),
                "frame_steps": FRAME_STEPS, "id_states": args.id_states if args.arm == "id" else None}
    output_dir = args.output_dir / args.arm / args.execute
    recorder = RescueRecorder(output_dir / "rollouts", args.seed, policy)
    for module in (e7, plus_runner):
        module.reset_to_initial_state, module.step_libero = recorder.reset, recorder.step
    shared = {"seed": args.seed, "output_dir": output_dir, "inference_options": {"condition": "idm"},
              "run_metadata": metadata, **e7.PROTOCOL}
    if args.arm == "id":
        report = e7.evaluate_original(policy, LiberoEvalConfig(task_suite_name="libero_10", **shared), args.id_states)
    else:
        report = evaluate_libero_plus(policy, LiberoPlusEvalConfig(task_suite_name="libero_10",
                                                                   task_ids=tuple(args.task_ids), num_trials=1, **shared))
    recorder.save()
    policy.finish()
    successes = sum(trial["success"] for trial in report["trials"])
    print(f"RESULT {args.arm} {args.execute} {successes}/{len(report['trials'])} {report['output_path']}", flush=True)


if __name__ == "__main__":
    main()
