"""Roadmap E7: give Long-WAM and LingBot-VA the scripted futures that rescued Fast-WAM.

Closed loop on LIBERO-Plus variants as in e7_fastwam_scripted.py, whose script, stop rule and scene copy are used.
At every call the scene copy takes the live simulator state and e7_pick_place.PickPlace drives it for as long as
the recipient's future lasts. The states at the recipient's video frames are rendered with the variant's sensor
noise and take the place of its generated future, on the paths of e7_longwam_validity.py and
e7_lingbot_validity.py:
- longwam: the eight frames of the next 32 steps, encoded after the observed history and mixed with the call's
  noise. The episode executes ten steps per call.
- lingbot_va: the frame after each of the chunk's 16 steps, 12 in an episode's first chunk, encoded after the
  observed history and written into the cache as the chunk's video. The episode executes the whole chunk.

--future correct scripts the object the task needs first, opposite the same object taken by the rim away from its
handle (mug tasks only), wrong an object the task does not use. --future native builds the correct future and
keeps the model's own, so its episodes must equal those of e7_future_mask.py run --condition normal, whose models
and episode settings are used. Once the scripted object is in its region and let go in the live episode, or before
the step that comes first in the moka pot tasks, the calls keep the model's own future.

A replaced call runs twice, first with the model's own future, and both runs must generate the same one. Native
episodes also save the model's own futures as latents, with the latents of what it had observed, which the
decoders of the two validity scripts need to turn them into frames: futures/seed<seed>_<variant>_<trial>.pt.

    python scripts/e7_scripted_transplant.py --model longwam --future correct --seed 52 --task-ids 142 311 \\
        --checkpoint checkpoints/longwam/libero_idm --output-dir results/e7_transplant/longwam
"""

import argparse
from pathlib import Path

import numpy as np
import torch

import e7_lingbot_validity as lingbot
import e7_longwam_validity as longwam
import wam_interp.evaluations.LIBERO_PLUS.runner as plus_runner
from e7_fastwam_rescue import FRAME_STEPS, RescueRecorder
from e7_fastwam_scripted import ScriptedPolicy
from e7_future_mask import MODELS
from e7_pick_place import PickPlace, scripted_objects
from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig, evaluate_libero_plus
from wam_interp.evaluations.LIBERO_PLUS.environment import identify_benchmark
from wam_interp.evaluations.provenance import file_hash
from wam_interp.experiments.future_adapter import FutureAdapter
from wam_interp.experiments.simulator_video import paired_camera_clip
from wam_interp.models.longwam.transforms import build_observation_window

FUTURES = ("native", "correct", "opposite", "wrong")


class LongWAMRecipient:
    """Long-WAM's calls with its own or a given future. Futures are latents as the action expert reads them."""

    def __init__(self, adapter):
        self.adapter, self.model, self.futures = adapter, adapter.model, FutureAdapter(adapter)

    def observed(self):
        """Latents of the observed history, which the call's future follows."""
        adapter = self.adapter
        history = build_observation_window(list(adapter._frames), adapter.past_obs_size, adapter.sample_stride)
        with torch.inference_mode():
            return self.model._encode_video_latents(history)

    def predict(self, request, donor=None):
        """The call's result and the future it generated; with donor the action expert reads that one."""
        result, own = self.futures.capture(request, donor=donor)
        return result, own.parts[0]

    def frame_steps(self):
        return FRAME_STEPS[1:]

    def donor(self, request, cameras, rendered):
        clip = paired_camera_clip(np.stack([cameras["agentview"]] + [a for a, _ in rendered]),
                                  np.stack([cameras["wrist"]] + [w for _, w in rendered]))
        return self.futures.from_clip(request, clip, noise_seed=request.seed)  # also checks frame zero

    def latents(self, donor):
        return donor.parts[0]

    def video(self, request, generated):
        """The clean video the generated latents hold with the call's noise."""
        return longwam.own_video(self.model, generated, longwam.start_noise(generated, request.seed))


class LingBotRecipient:
    """LingBot-VA's calls with its own or a given future. Futures are the latents written into its cache. Its first
    run of a call moves the model on to that call's chunk, so frame_steps and donor come after it."""

    def __init__(self, adapter):
        self.adapter, self.model = adapter, adapter.model

    def first_chunk(self):
        return self.model.frame_st_id == 0

    def observed(self):
        """Latents of the frames observed since the last call, before the call writes them into the cache. None at
        an episode's first call, whose future starts with the observation's own latent frame."""
        if not self.adapter._frames:
            return None
        latents = lingbot.encode_prepared(self.model, self.adapter._frames)
        return torch.cat([self.model.init_latent, latents], dim=2) if self.first_chunk() else latents

    def predict(self, request, donor=None):
        with lingbot.capture_future(self.model, donor) as kept:
            result = self.adapter.predict_action(request)
        return result, kept["original"]

    def frame_steps(self):
        config = self.model.config
        return range(1, config.action_per_frame * (config.frame_chunk_size - int(self.first_chunk())) + 1)

    def donor(self, request, cameras, rendered):
        live = lingbot.upright(cameras["agentview"], cameras["wrist"])
        if not torch.equal(lingbot.tensors(live[None])[0], request.observation.image):
            raise RuntimeError("Frames are not prepared as the policy's observation is")
        donor = lingbot.encode(self.model, np.stack([lingbot.upright(*pair) for pair in rendered]))
        return torch.cat([self.model.init_latent.to(donor), donor], dim=2) if self.first_chunk() else donor

    def latents(self, donor):
        return donor

    def video(self, request, generated):
        return generated


RECIPIENTS = {"longwam": LongWAMRecipient, "lingbot_va": LingBotRecipient}


class TransplantPolicy(ScriptedPolicy):
    """Evaluation adapter that shows the recipient the script's next steps in place of its own future. The scene
    copy, its reset check and the window in which the script applies are those of the Fast-WAM arm."""

    def __init__(self, spec, recipient, *, directory, **options):
        super().__init__(spec.adapter, executed_steps=None, **options)
        self.spec, self.recipient, self.directory = spec, recipient, directory
        self.rim_grasp = "opposite" if self.future == "opposite" else "beside"

    def start(self, env, task_id, trial_index):
        super().start(env, task_id, trial_index)
        self.episode.name, self.episode.futures = f"seed{self.base_seed}_{task_id}_{trial_index}", []

    def finish(self):
        if self.episode is not None and getattr(self.episode, "futures", None):
            self.directory.mkdir(parents=True, exist_ok=True)
            torch.save(self.episode.futures, self.directory / f"{self.episode.name}.pt")
        super().finish()

    def predict_action(self, request):
        episode, recipient = self.episode, self.recipient
        observed = recipient.observed() if self.future == "native" else None
        normal, generated = recipient.predict(request)
        if self.future == "native":
            episode.futures.append({"video": recipient.video(request, generated).cpu(),
                                    "observed": None if observed is None else observed.cpu()})

        live = PickPlace(episode.live, episode.goal, self.rim_grasp)
        episode.started = episode.started or bool(episode.live.env._eval_predicate(list(episode.after)))
        episode.placed = episode.placed or live.placed()
        if episode.placed or not episode.started:
            normal.metadata["scripted"] = {"replaced": False, **({} if episode.started else {"waiting": True})}
            return normal

        script, keep = PickPlace(episode.scene.env, episode.goal, self.rim_grasp), recipient.frame_steps()
        before = live.distance()
        states = episode.scene.drive(lambda step, eef: script.action(), steps=keep[-1], keep=keep)
        episode.scene.env.env.sim.forward()
        shown = {"steps": keep[-1], "to_region_m": [before, script.distance()],
                 "carried": bool(script.carried(script.obj)), "placed": script.placed()}
        rendered = episode.scene.render(states, request.seed % 2**32)
        donor = recipient.donor(request, self.observation.cameras, rendered)
        latents = recipient.latents(donor)
        if latents.shape != generated.shape:
            raise RuntimeError(f"The scripted future is {tuple(latents.shape)}, the model's {tuple(generated.shape)}")
        record = {"replaced": self.future != "native", "shown": shown,
                  "future_abs_diff": float((latents.float().cpu() - generated.float().cpu()).abs().mean())}
        result = normal
        if self.future != "native":
            result, again = recipient.predict(request, donor)
            if not torch.equal(again, generated):
                raise RuntimeError("The two runs of this call generated different futures")
            moved = self.spec.executed(result.actions) - self.spec.executed(normal.actions)
            record["action_abs_diff"] = float(moved.abs().mean())
        result.metadata["scripted"] = record
        episode.calls += 1
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=tuple(RECIPIENTS), required=True)
    parser.add_argument("--future", choices=FUTURES, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="the model's released directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--task-ids", type=int, nargs="+", required=True)
    args = parser.parse_args()

    suite = identify_benchmark(LiberoPlusEvalConfig(task_suite_name="libero_10"))[0]
    try:
        objects = {str(v): scripted_objects(suite.get_task(v).name)[1 if args.future == "wrong" else 0]
                   for v in args.task_ids}
    except ValueError as error:
        parser.error(str(error))
    if None in objects.values():
        parser.error("--future wrong needs an unused object in every task")
    if args.future == "opposite" and any("mug" not in name for name in objects.values()):
        parser.error("--future opposite only applies to the mug tasks")

    spec = MODELS[args.model](args.checkpoint)
    output_dir = args.output_dir / "ood" / args.future
    policy = TransplantPolicy(spec, RECIPIENTS[args.model](spec.adapter), directory=output_dir / "futures",
                              future=args.future, base_seed=args.seed, suite=suite,
                              resolution=spec.protocol["camera_resolution"])
    metadata = {"experiment": "E7 scripted future transplant", "model": args.model, "future": args.future,
                "condition": spec.condition, "checkpoint": str(args.checkpoint), **spec.provenance,
                "scripted_objects": objects, "rim_grasp": policy.rim_grasp,
                "script_sha256": file_hash(Path(__file__).with_name("e7_pick_place.py"))}
    recorder = RescueRecorder(output_dir / "rollouts", args.seed, policy)
    plus_runner.reset_to_initial_state, plus_runner.step_libero = recorder.reset, recorder.step
    config = LiberoPlusEvalConfig(task_suite_name="libero_10", task_ids=tuple(args.task_ids), num_trials=1,
                                  seed=args.seed, output_dir=output_dir,
                                  inference_options={"condition": spec.condition}, run_metadata=metadata,
                                  **spec.protocol)
    report = evaluate_libero_plus(policy, config)
    recorder.save()
    policy.finish()
    successes = sum(trial["success"] for trial in report["trials"])
    print(f"RESULT {args.model} ood {args.future} {successes}/{len(report['trials'])} {report['output_path']}",
          flush=True)


if __name__ == "__main__":
    main()
