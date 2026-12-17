"""Roadmap E7 intervention validity on LingBot-VA: how it acts on futures that reach it by other paths than its own.

Per chunk LingBot-VA denoises four latent video frames, passes them through the transformer once more at
timestep zero to write their keys and values into its cache, and denoises the chunk's 16 actions against that
cache. In training that place holds the latents of the frames that followed. A chunk's video is the frame after
each of its actions, four per latent frame; an episode's first chunk starts at the observation and has 12.

At every call the model first runs with its own video (native). The same call, from the same cache state and
seed, is then run with other latents written in its place:
- replay: the generated latents themselves, which must give the native chunk;
- roundtrip: the generated latents decoded to uint8 frames and encoded again;
- render: a copy of the live simulator executes the native chunk, and the state after each step is rendered as
  the observations are (the variant's scene and sensor noise) and encoded. The future shows the trajectory the
  model's own actions produce, the frames it observes next when the native chunk is executed.
--replacements picks which of them run (roundtrip and render by default) and --execute the chunk the episode
executes. With native the episode is the normal run and the replacements are measured open loop; the rendered
frames are then compared with the observations the episode reaches, which the next call records.

Per call and replacement the script records the action difference from the native chunk in the model's
normalized action space, per-channel mean and standard deviation of the video latents and their distance from the
generated ones, the frame error against the decoded native video, the VAE reconstruction error of the frames, and
the differences between consecutive frames.
Episodes are the ten original libero_10 tasks with five initial states (--arm id) or LIBERO-Plus variants
(--arm ood --task-ids); actions and states are saved as in e7_fastwam_normal.py.

    python scripts/e7_lingbot_validity.py --arm id --execute native --seed 42 --output-dir results/e7_lingbot \\
        --checkpoint checkpoints/lingbot_va/libero_long
"""

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d, unpatchify

import e7_future_ablation as e7
import wam_interp.evaluations.LIBERO_PLUS.runner as plus_runner
from e7_fastwam_rescue import RescueRecorder
from e7_fastwam_validity import ValidityPolicy
from wam_interp.evaluations._libero_rollout import _to_numpy
from wam_interp.evaluations.LIBERO import LiberoEvalConfig
from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig, evaluate_libero_plus
from wam_interp.evaluations.LIBERO_PLUS.environment import identify_benchmark
from wam_interp.models.lingbot_va.libero_plus_adapter import LingBotVALiberoPlusAdapter
from wam_interp.models.lingbot_va.loader import load_lingbot_va

# LingBot-VA's LIBERO episode settings, as in src/models/lingbot_va/README.md.
PROTOCOL = {"action_horizon": 16, "replan_steps": 16, "num_steps_wait": 5, "max_steps": 796, "camera_resolution": 128}
REPLACEMENTS = ("replay", "roundtrip", "render")


def upright(agentview, wrist):
    """One step's camera images the way the adapter turns them: [cameras, height, width, 3]."""
    return np.stack([agentview[::-1], wrist[::-1]])


def tensors(frames):
    """uint8 frames [time, cameras, height, width, 3] as the encoder's input, scaled as the observations are."""
    return list(torch.from_numpy(frames).float().permute(0, 1, 4, 2, 3) / 255.0 * 2.0 - 1.0)


def encode(model, frames):
    """Latents of the uint8 frames as the next ones after the observed history."""
    return encode_prepared(model, tensors(frames))


def encode_prepared(model, frames):
    """encode for frames prepared as the observations are. The streaming encoder stays where it was."""
    vae = model.streaming_vae
    state = list(vae.feat_cache)
    try:
        with torch.no_grad():
            return model.encode_frames(frames)
    finally:
        vae.feat_cache = state


class Decoder:
    """Streaming decode of LingBot-VA's video latents, the counterpart of its streaming encoder: the decoder's
    causal state follows the latents of the frames observed so far, and a chunk is decoded from there."""

    def __init__(self, model):
        self.vae, self.cameras = model.vae, len(model.config.obs_cam_keys)
        self.state = [None] * sum(isinstance(module, WanCausalConv3d) for module in self.vae.decoder.modules())
        self.started = False

    @torch.no_grad()
    def decode(self, latents, keep=False):
        """uint8 frames [time, cameras, height, width, 3] of latents [1, 48, frames, height / 16, cameras * width / 16]:
        one frame for an episode's first latent frame and four for every other. With keep the state moves past
        them, as it does for observed frames."""
        config = self.vae.config
        mean = torch.tensor(config.latents_mean, device=latents.device).view(1, -1, 1, 1, 1)
        std = torch.tensor(config.latents_std, device=latents.device).view(1, -1, 1, 1, 1)
        views = torch.cat(latents.chunk(self.cameras, dim=-1))
        hidden = self.vae.post_quant_conv((views.float() * std + mean).to(latents.dtype))
        state = self.state if keep else list(self.state)
        video = torch.cat([self.vae.decoder(hidden[:, :, i:i + 1], feat_cache=state, feat_idx=[0],
                                            first_chunk=i == 0 and not self.started)
                           for i in range(hidden.shape[2])], dim=2)
        self.started = self.started or keep
        video = unpatchify(video, config.patch_size).clamp(-1, 1)
        return ((video.float() + 1.0) * 127.5).round().to(torch.uint8).permute(2, 0, 3, 4, 1).cpu().numpy()


@contextmanager
def capture_future(model, donor=None):
    """Keeps the video latents LingBot-VA is about to write into its cache; with donor, those are written instead."""
    kept = {}

    def hook(latents):
        kept["original"] = latents.clone()
        return latents if donor is None else donor.to(latents)

    model.future_hook = hook
    try:
        yield kept
    finally:
        model.future_hook = None


def executed(model, result, skip):
    """The executed actions of a chunk in the model's normalized space: [7, latent frames, 4]."""
    return result.actions[0][model.config.used_action_channel_ids][:, skip:, :, 0].float()


def frame_error(frames, reference):
    """Mean absolute difference per frame, in uint8 units."""
    return np.abs(frames.astype(np.int16) - reference).mean(axis=(1, 2, 3, 4)).tolist()


def frame_steps(live, frames):
    """Mean absolute difference between consecutive frames, from the observation to the first frame onwards."""
    clip = np.concatenate([live[None], frames]).astype(np.int16)
    return np.abs(np.diff(clip, axis=0)).mean(axis=(1, 2, 3, 4)).tolist()


def latent_stats(latents):
    latents = latents.float()
    return {"mean": latents.mean(dim=(0, 2, 3, 4)).tolist(), "std": latents.std(dim=(0, 2, 3, 4)).tolist()}


class LingBotValidityPolicy(ValidityPolicy):
    """Evaluation adapter that runs every call with LingBot-VA's own video and with each chosen replacement. The
    scene copy and its reset check are those of the Fast-WAM study."""

    def begin_episode(self, observation):
        self.adapter.begin_episode(observation)
        self.decoder, self.observed, self.expected = Decoder(self.adapter.model), [], None

    def observe_step(self, observation, action):
        self.observed.append(upright(observation.cameras["agentview"], observation.cameras["wrist"]))
        self.adapter.observe_step(observation, action)

    def catch_up(self):
        """Move the decoder past the frames observed since the last call, before the adapter writes them into the
        cache, and compare them with the frames rendered for the chunk that was executed."""
        model, observed = self.adapter.model, np.stack(self.observed)
        checked = None
        if self.expected is not None:
            error = np.abs(observed.astype(np.int16) - self.expected)
            checked = {camera: {"mean": float(error[:, i].mean()), "max": int(error[:, i].max())}
                       for i, camera in enumerate(self.adapter.camera_order)}
        history = encode(model, observed)
        if model.frame_st_id == 0:
            history = torch.cat([model.init_latent, history], dim=2)
        self.decoder.decode(history, keep=True)
        self.observed, self.expected = [], None
        return checked

    def predict_action(self, request):
        model, cameras = self.adapter.model, self.observation.cameras
        live = upright(cameras["agentview"], cameras["wrist"])
        if not torch.equal(tensors(live[None])[0], request.observation.image):
            raise RuntimeError("Frames are not prepared as the policy's observation is")
        checked = self.catch_up() if self.observed else None
        with capture_future(model) as own:
            normal = self.adapter.predict_action(request)
        generated = own["original"]
        skip = int(model.frame_st_id == 0)  # an episode's first chunk starts with the observation's latent frame
        chunk = _to_numpy(self.adapter.postprocess_actions(normal.actions, environment="libero_plus"))
        decoded = self.decoder.decode(generated)[-len(chunk):]
        scene = self.episode.scene
        states = scene.drive(lambda step, eef: chunk[step], steps=len(chunk), keep=range(1, len(chunk) + 1))
        rendered = np.stack([upright(*pair) for pair in scene.render(states, request.seed % 2**32)])
        clips = {"roundtrip": decoded, "render": rendered}

        record = {"native": {"latent": latent_stats(generated[:, :, skip:]), "frame_steps": frame_steps(live, decoded)},
                  "render_vs_observed_previous_call": checked}
        results = {"native": normal}
        for name in self.replacements:
            donor = generated
            if name != "replay":
                donor = encode(model, clips[name])
                if skip:
                    donor = torch.cat([model.init_latent.to(donor), donor], dim=2)
            with capture_future(model, donor) as captured:
                result = self.adapter.predict_action(request)
            if not torch.equal(captured["original"], generated):
                raise RuntimeError("The runs of this call generated different videos")
            record[name] = {"action_abs_diff": float((executed(model, result, skip)
                                                      - executed(model, normal, skip)).abs().mean())}
            if name == "replay" and record[name]["action_abs_diff"]:
                raise RuntimeError("Writing the generated video back changed the action")
            if name != "replay":
                frames = clips[name]
                record[name].update({
                    "future_abs_diff": float((donor.float() - generated.float())[:, :, skip:].abs().mean()),
                    "latent": latent_stats(donor[:, :, skip:]), "frames_vs_native": frame_error(frames, decoded),
                    "reconstruction": frame_error(self.decoder.decode(donor)[-len(frames):], frames),
                    "frame_steps": frame_steps(live, frames)})
            results[name] = result
        if self.execute == "native":
            self.expected = rendered
        result = results[self.execute]
        result.metadata["validity"] = record
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=("id", "ood"), required=True)
    parser.add_argument("--replacements", nargs="+", choices=REPLACEMENTS, default=["roundtrip", "render"])
    parser.add_argument("--execute", choices=("native", *REPLACEMENTS), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="directory of the released checkpoint")
    parser.add_argument("--checkpoint-revision", default="0e89d1e753019988aba484e8da2dc0810e264d9f",
                        help="Hugging Face revision of the checkpoint, recorded with the results")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--id-states", type=int, default=5, help="initial states per original task")
    parser.add_argument("--task-ids", type=int, nargs="+", help="OOD: LIBERO-Plus variants")
    args = parser.parse_args()
    if (args.arm == "ood") != bool(args.task_ids):
        parser.error("--task-ids is required for --arm ood and only applies there")
    if args.execute != "native" and args.execute not in args.replacements:
        parser.error("--execute must be native or one of --replacements")
    replacements = tuple(name for name in REPLACEMENTS if name in args.replacements)

    if args.arm == "id":
        originals = [task for task, _ in e7.original_tasks()]
        task_of = originals.__getitem__
    else:
        task_of = identify_benchmark(LiberoPlusEvalConfig(task_suite_name="libero_10"))[0].get_task
    adapter = LingBotVALiberoPlusAdapter(load_lingbot_va(checkpoint_dir=args.checkpoint, config_name="libero_plus"))
    policy = LingBotValidityPolicy(adapter, task_of, replacements=replacements, execute=args.execute,
                                   base_seed=args.seed, resolution=PROTOCOL["camera_resolution"],
                                   executed_steps=PROTOCOL["replan_steps"])
    metadata = {"experiment": "E7 LingBot-VA intervention validity", "arm": args.arm, "execute": args.execute,
                "condition": "video", "checkpoint": str(args.checkpoint),
                "checkpoint_revision": args.checkpoint_revision, "replacements": replacements,
                "id_states": args.id_states if args.arm == "id" else None}
    output_dir = args.output_dir / args.arm / args.execute
    recorder = RescueRecorder(output_dir / "rollouts", args.seed, policy)
    for module in (e7, plus_runner):
        module.reset_to_initial_state, module.step_libero = recorder.reset, recorder.step
    shared = {"seed": args.seed, "output_dir": output_dir, "inference_options": {"condition": "video"},
              "run_metadata": metadata, **PROTOCOL}
    if args.arm == "id":
        report = e7.evaluate_original(policy, LiberoEvalConfig(task_suite_name="libero_10", **shared), args.id_states)
    else:
        report = evaluate_libero_plus(policy, LiberoPlusEvalConfig(
            task_suite_name="libero_10", task_ids=tuple(args.task_ids), num_trials=1, **shared))
    recorder.save()
    policy.finish()
    successes = sum(trial["success"] for trial in report["trials"])
    print(f"RESULT {args.arm} {args.execute} {successes}/{len(report['trials'])} {report['output_path']}", flush=True)


if __name__ == "__main__":
    main()
