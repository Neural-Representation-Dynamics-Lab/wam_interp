"""Roadmap E7 intervention validity on Long-WAM: how it acts on futures that reach it by other paths than its own.

Long-WAM's action expert never reads a clean future. Per call the model encodes its observation history into
four clean latent frames, denoises two future latent frames from noise in four steps, stopping at sigma 0.9, and
denoises the 32 actions against the history and that noisy future. In training the same place holds the latents
of the eight frames that followed (every fourth step), mixed with noise at that sigma: 0.1 of the video and 0.9
of the noise.

A replacement is therefore a clean future and a noise draw. The call's draw is the noise its future was denoised
from, and its own video is the clean future the generated latents hold with that draw, (latents - 0.9 noise) /
0.1. At every call the model first runs with its own future (native). The same call, with the same history and
seed, is then run with other latents in its place:
- replay: the generated latents themselves, which must give the native chunk;
- rebuilt: its own video mixed with the call's noise again, the generated latents up to rounding;
- renoise: its own video mixed with another draw, which shows what the draw alone does;
- roundtrip: its own video decoded to uint8 frames after the history and encoded again, with the call's noise;
- render: a copy of the live simulator executes the native chunk for 32 steps, and the states at the eight frame
  steps are rendered as the observations are (the variant's scene and sensor noise) and encoded after the
  observed history, with the call's noise. The future shows the trajectory the model's own actions produce.
--replacements picks which of them run (roundtrip and render by default) and --execute the chunk the episode
executes. With native the episode is the normal run and the replacements are measured open loop; the rendered
frames at steps 4 and 8 are then compared with the observations the episode reaches, which the next call records.

Per call and replacement the script records the action difference from the native chunk in the model's
normalized action space and the difference of the latents the action expert read; for roundtrip and render also
the difference of the clean latents from the model's own video, the frame error against its decoded video, the
VAE reconstruction error of the frames, and the differences between consecutive frames.
Episodes are the ten original libero_10 tasks with five initial states (--arm id) or LIBERO-Plus variants
(--arm ood --task-ids); actions and states are saved as in e7_fastwam_normal.py.

    python scripts/e7_longwam_validity.py --arm id --execute native --seed 42 --output-dir results/e7_longwam \\
        --bundle checkpoints/longwam/libero_idm
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

import e7_future_ablation as e7
import wam_interp.evaluations.LIBERO_PLUS.runner as plus_runner
from e7_fastwam_rescue import FRAME_STEPS, RescueRecorder, decode, live_frame
from e7_fastwam_validity import CHECKED_STEPS, ValidityPolicy, frame_error, frame_steps
from wam_interp.evaluations._libero_rollout import _to_numpy
from wam_interp.evaluations.LIBERO import LiberoEvalConfig
from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig, evaluate_libero_plus
from wam_interp.evaluations.LIBERO_PLUS.environment import identify_benchmark
from wam_interp.evaluations.provenance import file_hash
from wam_interp.experiments.future_adapter import FutureAdapter
from wam_interp.models.longwam.libero_plus_adapter import LongWAMLiberoPlusAdapter
from wam_interp.models.longwam.loader import load_longwam
from wam_interp.models.longwam.transforms import build_observation_window

# Replacements that mix the model's own video with a noise draw, and what each adds to the call's seed for it.
DRAWS = {"rebuilt": 0, "renoise": 100_000}
REPLACEMENTS = ("replay", *DRAWS, "roundtrip", "render")
FUTURE = len(FRAME_STEPS) - 1  # video frames after the current one


def start_noise(latents, seed):
    """The noise infer_joint_ar denoises a call's future from."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(latents.shape, generator=generator, dtype=torch.float32).to(latents.dtype)


def noised(model, video, noise):
    """Clean future latents as the action expert reads them, mixed with noise as in training. On the CPU."""
    timestep = torch.as_tensor(model.imagine_timestep, device=model.device)
    return model.train_video_scheduler.add_noise(video.to(model.device), noise.to(model.device), timestep).cpu()


def own_video(model, latents, noise):
    """The clean future latents that noised() turns into latents with this noise. add_noise rounds sigma to the
    latents' precision, so the same value is used here."""
    sigma = torch.as_tensor(model.imagine_timestep) / model.train_video_scheduler.num_train_timesteps
    sigma = sigma.to(latents.dtype).float()
    return ((latents.float() - sigma * noise.float()) / (1 - sigma)).to(latents.dtype)


def encode_future(model, history, clip):
    """Clean latents of a clip's future frames, encoded after the observed history as in training."""
    frames = torch.as_tensor(clip[1:].copy(), device=model.device).permute(3, 0, 1, 2).unsqueeze(0)
    frames = frames.to(model.torch_dtype) * (2.0 / 255.0) - 1.0
    with torch.inference_mode():
        return model._encode_video_latents(torch.cat((history, frames), dim=2))[:, :, model.num_clean_frames:]


def decode_future(model, past, latents):
    """The uint8 frames of future latents, decoded after the history's latents."""
    return decode(model, torch.cat((past, latents.to(past)), dim=2))[-FUTURE:]


class LongWAMValidityPolicy(ValidityPolicy):
    """Evaluation adapter that runs every call with Long-WAM's own future and with each chosen replacement. The
    scene copy, its reset check and the comparison with the next observations are those of the Fast-WAM study."""

    def __init__(self, adapter, task_of, **options):
        super().__init__(adapter, task_of, **options)
        self.futures = FutureAdapter(adapter)

    def predict_action(self, request):
        episode, adapter, model = self.episode, self.adapter, self.adapter.model
        normal, own = self.futures.capture(request)
        generated, = own.parts
        noise = start_noise(generated, request.seed)
        video = own_video(model, generated, noise)
        history = build_observation_window(list(adapter._frames), adapter.past_obs_size, adapter.sample_stride)
        with torch.inference_mode():
            past = model._encode_video_latents(history)

        live = live_frame(self.observation.cameras)
        chunk = _to_numpy(adapter.postprocess_actions(normal.actions, environment="libero_plus"))
        rendered = episode.scene.render(episode.scene.drive(lambda step, eef: chunk[step]), request.seed % 2**32)
        clips = {"roundtrip": np.concatenate([live[None], decode_future(model, past, video)]),
                 "render": self.clip(rendered)}

        rounding = (noised(model, video, noise).float() - generated.float()).abs().max()
        record = {"native": {"rebuilt_error": float(rounding), "frame_steps": frame_steps(clips["roundtrip"])},
                  "render_vs_live_previous_call": episode.checked}
        results = {"native": normal}
        for name in self.replacements:
            entry = {}
            if name == "replay":
                donor = own
            elif name in DRAWS:
                draw = start_noise(generated, request.seed + DRAWS[name])
                donor = replace(own, parts=(noised(model, video, draw),))
            else:
                clip = clips[name]
                donor = self.futures.from_clip(request, clip, noise_seed=request.seed)
                clean = encode_future(model, history, clip)
                if not torch.equal(donor.parts[0], noised(model, clean, noise)):
                    raise RuntimeError("The shared adapter's clip latents are not the clip with the call's noise")
                decoded = np.concatenate([clip[:1], decode_future(model, past, clean)])
                entry = {"video_abs_diff": float((clean.cpu().float() - video.float()).abs().mean()),
                         "frames_vs_native": frame_error(clip, clips["roundtrip"]),
                         "reconstruction": frame_error(decoded, clip), "frame_steps": frame_steps(clip)}
            result, again = self.futures.capture(request, donor=donor)
            if not torch.equal(again.parts[0], generated):
                raise RuntimeError("The runs of this call generated different futures")
            moved = (result.actions - normal.actions).abs().float()
            entry["action_abs_diff"] = {"executed": float(moved[:self.executed_steps].mean()),
                                        "chunk": float(moved.mean())}
            entry["future_abs_diff"] = float((donor.parts[0].float() - generated.float()).abs().mean())
            if name == "replay" and entry["action_abs_diff"]["chunk"]:
                raise RuntimeError("Writing the generated future back changed the action")
            record[name], results[name] = entry, result
        episode.expect(rendered[:len(CHECKED_STEPS)] if self.execute == "native" else None)
        result = results[self.execute]
        result.metadata["validity"] = record
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=("id", "ood"), required=True)
    parser.add_argument("--replacements", nargs="+", choices=REPLACEMENTS, default=["roundtrip", "render"])
    parser.add_argument("--execute", choices=("native", *REPLACEMENTS), required=True)
    parser.add_argument("--bundle", type=Path, required=True,
                        help="directory of the released bundle: config.yaml, model.pt and dataset_stats.json")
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
    checkpoint, stats = args.bundle / "model.pt", args.bundle / "dataset_stats.json"
    model = load_longwam(args.bundle / "config.yaml", checkpoint)
    adapter = LongWAMLiberoPlusAdapter(model, dataset_stats=stats)
    policy = LongWAMValidityPolicy(adapter, task_of, replacements=replacements, execute=args.execute,
                                   base_seed=args.seed, resolution=e7.PROTOCOL["camera_resolution"],
                                   executed_steps=e7.PROTOCOL["replan_steps"])
    metadata = {"experiment": "E7 Long-WAM intervention validity", "arm": args.arm, "execute": args.execute,
                "condition": "idm", "bundle": str(args.bundle), "checkpoint_sha256": file_hash(checkpoint),
                "dataset_stats_sha256": file_hash(stats), "frame_steps": FRAME_STEPS,
                "sigma": model.imagine_timestep / model.train_video_scheduler.num_train_timesteps,
                "replacements": replacements,
                "draw_seed_offsets": {name: DRAWS[name] for name in replacements if name in DRAWS},
                "id_states": args.id_states if args.arm == "id" else None}
    output_dir = args.output_dir / args.arm / args.execute
    recorder = RescueRecorder(output_dir / "rollouts", args.seed, policy)
    for module in (e7, plus_runner):
        module.reset_to_initial_state, module.step_libero = recorder.reset, recorder.step
    shared = {"seed": args.seed, "output_dir": output_dir, "inference_options": {"condition": "idm"},
              "run_metadata": metadata, **e7.PROTOCOL}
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
