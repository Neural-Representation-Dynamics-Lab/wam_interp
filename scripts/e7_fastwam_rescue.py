"""Roadmap E7 rescue arm: give Fast-WAM the future of a successful rollout of the same variant.

Closed loop on LIBERO-Plus variants as in e7_fastwam_normal.py. Each variant has one source, a rollout of the
same variant that succeeded under another seed (--sources maps variant to rollout file). At every call the
current simulator state is matched to the nearest source state after warm-up, by end-effector, gripper joint
and object positions. The source states at Fast-WAM's nine frame offsets from there (0 to 32 steps, clamped
at its last state) are rendered in a second copy of the scene with the variant's sensor noise, frame zero is
set to the current observation, and the clip's VAE latents replace the generated future before the action
expert reads it.

--future unperturbed renders the same source states in the original libero_10 scene the variant was made
from, without sensor noise, so the future carries no shift while frame zero still does. It applies to texture,
lighting and sensor-noise variants, whose scenes differ from the original only in appearance.

--future branch starts the future where the arm actually is: at every call the scene copy takes the live
simulator state and is driven for 32 steps by the source actions from the matched state on, each re-aimed at
the end-effector position the source had at that step, so the arm joins the source path. The frames come from
those 32 steps, rendered as for rollout.

--offset shifts the source future by that many steps, for an alignment dose-response. --future roundtrip
replaces the generated future with itself decoded to uint8 frames, frame zero set to the current
observation, and encoded again, the path the source frames take. --future native builds the source clips
but keeps the generated future, so its episodes must equal the normal run's.

When the future is replaced, every call first runs once with the generated future and records how far the
executed chunk is from that one. The second run must generate the same future. The scene copy renders in
its own GL context and draws its noise from its own numpy state; the live episode's context and numpy state
are restored after every use.

    python scripts/e7_fastwam_rescue.py --future rollout --seed 47 --task-ids 9 23 \\
        --sources results/e7_rescue/sources.json --output-dir results/e7_rescue \\
        --checkpoint checkpoints/fastwam/libero_optional_idm_2cam224.pt \\
        --dataset-stats checkpoints/fastwam/libero_optional_idm_2cam224_dataset_stats.json
"""

import argparse
import json
import re
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

import e7_future_ablation as e7
import wam_interp.evaluations.LIBERO_PLUS.runner as plus_runner
from e7_fastwam_normal import TASK, RolloutRecorder, load_adapter
from wam_interp.evaluations._libero_rollout import _episode_seed
from wam_interp.evaluations.LIBERO.environment import create_libero_environment
from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig, evaluate_libero_plus
from wam_interp.evaluations.LIBERO_PLUS.environment import identify_benchmark
from wam_interp.evaluations.provenance import file_hash
from wam_interp.experiments.futures import capture_future
from wam_interp.experiments.simulator_video import encode_reference_video, paired_camera_clip

FRAME_STEPS = tuple(range(0, 33, 4))  # Fast-WAM's nine video frames over a 32-step chunk
POSITION_SCALE = 0.05  # metres per unit of the OSC_POSE position action
# Texture, lighting and sensor-noise variants: the original scene with a changed appearance.
APPEARANCE_SUFFIX = re.compile(r"_(table|tb|light)_\d+$|_view_0_0_100_0_0_initstate_0_noise_\d+$")


@contextmanager
def own_numpy_state():
    """LIBERO-Plus seeds and draws its sensor noise from the global numpy state."""
    state = np.random.get_state()
    try:
        yield
    finally:
        np.random.set_state(state)


def positions(env):
    """End-effector, gripper joint and object positions in the current simulator data, in metres."""
    inner = env.env
    data, robot = inner.sim.data, inner.robots[0]
    parts = [data.site_xpos[robot.eef_site_id], data.qpos[robot._ref_gripper_joint_pos_indexes]]
    parts += [data.body_xpos[inner.obj_body_id[name]] for name in inner.objects_dict]
    return np.concatenate(parts)


def sensor_noise(env, image):
    """The wrapper's own step() perturbation, run on one agentview image."""
    if not env.noise:
        return image
    frame = SimpleNamespace(step=lambda action: ({"agentview_image": image},))
    return type(env).step(SimpleNamespace(noise=env.noise, env=frame), None)[0]["agentview_image"]


def unperturbed_task(task, originals):
    """The original libero_10 task an appearance variant was made from."""
    match = APPEARANCE_SUFFIX.search(task.name)
    if match is None:
        raise ValueError(f"{task.name} has no unperturbed scene")
    return originals[task.name[:match.start()]]


def gl_context(env):
    return env.env.sim._render_context_offscreen.gl_ctx


def copy_values(source, target):
    """Every array and scalar attribute of a robosuite object, which is where it keeps its state."""
    for name, value in vars(source).items():
        if isinstance(value, np.ndarray):
            setattr(target, name, value.copy())
        elif isinstance(value, (bool, int, float)):
            setattr(target, name, value)


def copy_episode_state(live, env):
    """Put env where the live episode is: MuJoCo's integration state, the step count, and what the controller and
    gripper keep outside the simulator (goal, last update, gripper command)."""
    source, target = live.env.sim, env.env.sim
    kind = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(source.model._model, kind))
    mujoco.mj_getState(source.model._model, source.data._data, state, kind)
    mujoco.mj_setState(target.model._model, target.data._data, state, kind)
    target.forward()
    here, there = live.env.robots[0], env.env.robots[0]
    copy_values(here.controller, there.controller)
    copy_values(here.gripper, there.gripper)
    env.env.timestep, env.env.done = live.env.timestep, False


class SceneCopy:
    """A second simulator of the live variant, or of its unperturbed original, created and reset as the runner does."""

    def __init__(self, live, task, resolution, env_seed, episode_seed):
        self.live = live
        with own_numpy_state():
            self.env = create_libero_environment(task, resolution, env_seed)
            self.env.seed(episode_seed)
            self.env.reset()
        gl_context(self.live).make_current()

    def features(self, state):
        sim = self.env.env.sim
        sim.set_state_from_flattened(state)
        sim.forward()
        return positions(self.env)

    def render(self, states, noise_seed=None):
        """Agentview and wrist images of each state; with noise_seed the agentview gets the variant's sensor noise."""
        gl_context(self.env).make_current()
        try:
            with own_numpy_state():
                if noise_seed is not None:
                    np.random.seed(noise_seed)
                frames = []
                for state in states:
                    obs = self.env.regenerate_obs_from_state(state)
                    agentview = obs["agentview_image"].copy()
                    if noise_seed is not None:
                        agentview = sensor_noise(self.env, agentview)
                    frames.append((agentview, obs["robot0_eye_in_hand_image"].copy()))
                return frames
        finally:
            gl_context(self.live).make_current()

    def drive(self, command, steps=FRAME_STEPS[-1], keep=FRAME_STEPS):
        """From the live state, the copy's states after the steps in keep, frame steps 4 to 32 unless given;
        command(step, end-effector position) gives each of the actions, 32 unless steps says otherwise."""
        copy_episode_state(self.live, self.env)
        gl_context(self.env).make_current()
        try:
            states = []
            with own_numpy_state():
                for step in range(steps):
                    self.env.env.sim.forward()
                    self.env.step(command(step, positions(self.env)[:3]))
                    if step + 1 in keep:
                        states.append(self.env.get_sim_state())
            return np.stack(states)
        finally:
            gl_context(self.live).make_current()

    def close(self):
        self.env.close()


class Source:
    """A successful rollout of the variant and its positions, computed in the scene copy."""

    def __init__(self, path, scene, warmup):
        rollout = np.load(path)
        self.states, self.actions = rollout["states"], rollout["actions"]
        self.positions = np.stack([scene.features(state) for state in self.states])
        self.warmup = warmup

    def match(self, here):
        distance = np.linalg.norm(self.positions[self.warmup:] - here, axis=1)
        index = int(np.argmin(distance))
        return self.warmup + index, float(distance[index])

    def frames(self, start, offset=0):
        return [min(max(start + offset + step, 0), len(self.states) - 1) for step in FRAME_STEPS]

    def command(self, index, eef):
        """The source action at index, its position part re-aimed from eef at the source's end-effector goal there.
        Past the last action the arm holds the final position with the last gripper command."""
        if index < len(self.actions):
            action = self.actions[index].copy()
        else:
            index, action = len(self.actions), np.r_[np.zeros(6), self.actions[-1, -1]]
        action[:3] += (self.positions[index, :3] - eef) / POSITION_SCALE
        return action


def encode(model, clip):
    """Fast-WAM's VAE latents of a nine-frame clip, with the transform of encode_reference_video."""
    tensor = torch.as_tensor(clip.copy(), device=model.device).permute(3, 0, 1, 2).unsqueeze(0).to(model.torch_dtype)
    with torch.inference_mode():
        return model.vae.model.encode(tensor * (2.0 / 255.0) - 1.0, model.vae.scale)


def decode(model, latents):
    """The nine uint8 frames of Fast-WAM's VAE decode, inverting encode's transform."""
    with torch.inference_mode():
        video = model.vae.model.decode(latents.to(model.device, model.torch_dtype), model.vae.scale).clamp(-1, 1)
    rgb = ((video.float() + 1.0) * 127.5).round().to(torch.uint8)
    return rgb[0].permute(1, 2, 3, 0).cpu().numpy()


def live_frame(cameras):
    """The current observation as one frame of a paired-camera clip."""
    return paired_camera_clip(*(np.repeat(cameras[c][None], 9, axis=0) for c in ("agentview", "wrist")))[0]


class RescuePolicy:
    """Evaluation adapter that replaces each call's generated future, or only builds the source clip."""

    def __init__(self, adapter, sources, *, future, offset, base_seed, suite, originals, resolution, warmup,
                 executed_steps):
        self.adapter, self.sources, self.future, self.offset = adapter, sources, future, offset
        self.base_seed, self.suite, self.originals = base_seed, suite, originals
        self.resolution, self.warmup, self.executed_steps = resolution, warmup, executed_steps
        self.episode = self.observation = None

    def __getattr__(self, name):
        if name == "adapter":  # not set yet, e.g. while copying
            raise AttributeError(name)
        return getattr(self.adapter, name)

    def start(self, env, task_id, trial_index):
        self.finish()
        seeds = (_episode_seed(self.base_seed, task_id, 0), _episode_seed(self.base_seed, task_id, trial_index))
        task = self.suite.get_task(task_id)
        if self.future == "unperturbed":
            task = unperturbed_task(task, self.originals)
        scene = SceneCopy(env, task, self.resolution, *seeds)
        self.episode = SimpleNamespace(live=env, scene=scene, source=Source(self.sources[task_id], scene, self.warmup),
                                       calls=0)

    def check_reset(self, initial_state, observation):
        """The scene copy must render the reset state exactly as the live simulator did. The unperturbed scene
        renders it differently by design, so there the arm and objects must be in the same place."""
        if self.future == "unperturbed":
            if not np.array_equal(self.episode.scene.features(initial_state), positions(self.episode.live)):
                raise RuntimeError("The unperturbed scene places the reset state differently")
            return
        (agentview, wrist), = self.episode.scene.render([initial_state])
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

    def predict_action(self, request):
        episode, model = self.episode, self.adapter.model
        start, distance = episode.source.match(episode.scene.features(episode.live.get_sim_state()))
        with capture_future(model) as own:
            normal = self.adapter.predict_action(request)
        generated = own["original"]

        cameras, indices, apart = self.observation.cameras, None, None
        if self.future == "roundtrip":
            clip = decode(model, generated)
            clip[0] = live_frame(cameras)
        else:
            indices = episode.source.frames(start, self.offset)
            states = episode.source.states[indices[1:]]
            if self.future == "branch":
                states = episode.scene.drive(lambda step, eef: episode.source.command(start + step, eef))
                apart = [float(np.linalg.norm(episode.scene.features(state) - episode.source.positions[index]))
                         for state, index in zip(states, indices[1:])]
            noise_seed = None if self.future == "unperturbed" else request.seed % 2**32
            rendered = episode.scene.render(states, noise_seed)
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
        result.metadata["rescue"] = {
            "source_index": start, "distance_m": distance, "source_frames": indices, "branch_apart_m": apart,
            "anchor_error": float((replacement[:, :, :1] - generated[:, :, :1]).abs().max()),
            "future_abs_diff": float((replacement[:, :, 1:] - generated[:, :, 1:]).abs().mean()),
            "action_abs_diff": {"executed": float(moved[:self.executed_steps].mean()), "chunk": float(moved.mean())}}
        episode.calls += 1
        return result


class RescueRecorder(RolloutRecorder):
    """Also hands each episode's simulator to the policy and checks the scene copy at the reset."""

    def __init__(self, directory, seed, policy):
        super().__init__(directory, seed)
        self.policy = policy

    def reset(self, env, initial_state, *, instruction, metadata):
        self.policy.start(env, metadata["task_id"], metadata["trial_index"])
        observation = super().reset(env, initial_state, instruction=instruction, metadata=metadata)
        self.policy.check_reset(initial_state, observation)
        return observation


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--future", choices=("rollout", "branch", "unperturbed", "roundtrip", "native"), required=True)
    parser.add_argument("--offset", type=int, default=0, help="steps to shift the source future by (rollout only)")
    parser.add_argument("--sources", type=Path, required=True, help="JSON mapping variant to source rollout")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--task-ids", type=int, nargs="+", required=True)
    args = parser.parse_args()
    sources = {int(variant): Path(path) for variant, path in json.loads(args.sources.read_text()).items()}
    missing = [variant for variant in args.task_ids if variant not in sources or not sources[variant].is_file()]
    if missing:
        parser.error(f"no source rollout for {missing}")
    if args.offset and args.future != "rollout":
        parser.error("--offset only applies to --future rollout")

    suite = identify_benchmark(LiberoPlusEvalConfig(task_suite_name="libero_10"))[0]
    originals = {task.name: task for task, _ in e7.original_tasks()}
    scenes = {}
    if args.future == "unperturbed":
        try:
            scenes = {str(v): unperturbed_task(suite.get_task(v), originals).name for v in args.task_ids}
        except ValueError as error:
            parser.error(str(error))

    adapter = load_adapter(args.checkpoint, args.dataset_stats)
    policy = RescuePolicy(adapter, sources, future=args.future, offset=args.offset, base_seed=args.seed,
                          suite=suite, originals=originals, resolution=e7.PROTOCOL["camera_resolution"],
                          warmup=e7.PROTOCOL["num_steps_wait"], executed_steps=e7.PROTOCOL["replan_steps"])
    metadata = {"experiment": "E7 Fast-WAM rescue", "future": args.future, "condition": "idm", "fastwam_task": TASK,
                "checkpoint": str(args.checkpoint), "checkpoint_sha256": file_hash(args.checkpoint),
                "dataset_stats_sha256": file_hash(args.dataset_stats), "frame_steps": FRAME_STEPS,
                "offset_steps": args.offset, "unperturbed_scenes": scenes,
                "sources": {str(v): {"path": str(sources[v]), "sha256": file_hash(sources[v])} for v in args.task_ids},
                "match": "nearest source state after warm-up by end-effector, gripper joint and object positions"}
    arm = f"{args.future}{args.offset:+d}" if args.offset else args.future
    output_dir = args.output_dir / "ood" / arm
    recorder = RescueRecorder(output_dir / "rollouts", args.seed, policy)
    plus_runner.reset_to_initial_state, plus_runner.step_libero = recorder.reset, recorder.step
    config = LiberoPlusEvalConfig(task_suite_name="libero_10", task_ids=tuple(args.task_ids), num_trials=1,
                                  seed=args.seed, output_dir=output_dir, inference_options={"condition": "idm"},
                                  run_metadata=metadata, **e7.PROTOCOL)
    report = evaluate_libero_plus(policy, config)
    recorder.save()
    policy.finish()
    successes = sum(trial["success"] for trial in report["trials"])
    print(f"RESULT ood {arm} {successes}/{len(report['trials'])} {report['output_path']}", flush=True)


if __name__ == "__main__":
    main()
