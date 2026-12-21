"""Roadmap E7: the future mask and its controls on Long-WAM, LingBot-VA and OpenWAM, as on Fast-WAM's first_frame path.

Does acting without the generated future cost more on OOD than on ID, and more than an action change of that size
would? No model here has a trained path without its future, so the generated frames are hidden from the action
tokens at inference (future_mask). Two controls: past_mask hides as many tokens of the frames observed last, and
the injected change of e7_fastwam_action_change.py. OpenWAM observes one frame and has no past, so it has
current_mask instead, which hides that frame. <mask>_<percent> hides only that share of each of those frames, for
when the full mask leaves no successes to compare. Episodes and seeds are those of e7_fastwam_normal.py, run with
each model's own episode settings.

run     rollouts under one condition: normal, future_mask or the model's other mask, the masks also with a share.
record  normal rollouts that also store, at every call, the change the mask in --condition (default future_mask)
        makes to the executed steps from the same state and call seed (normalized actions). The extra call changes
        nothing, so the episodes are the normal ones.
inject  normal rollouts where every call adds one recorded change to its executed steps, drawn independently from
        the bank's changes of that shape (LingBot-VA executes 12 steps in an episode's first chunk and 16 after).
        Draws depend only on the episode's first call seed and the call index, so reruns are identical.

    python scripts/e7_future_mask.py run --model longwam --condition future_mask --arm ood \\
        --checkpoint checkpoints/longwam/libero_idm --output-dir results/e7_future_mask/longwam
    python scripts/e7_future_mask.py record --model lingbot_va --arm ood \\
        --checkpoint checkpoints/lingbot_va/libero_long --output-dir results/e7_future_mask/lingbot_va
    python scripts/e7_future_mask.py inject --model lingbot_va --arm id --name inject_oodbank \\
        --bank results/e7_future_mask/lingbot_va/ood/record/*.json \\
        --checkpoint checkpoints/lingbot_va/libero_long --output-dir results/e7_future_mask/lingbot_va
    python scripts/e7_future_mask.py run --model openwam --condition current_mask_50 --arm id \\
        --checkpoint checkpoints/openwam/libero --output-dir results/e7_future_mask/openwam

OpenWAM runs in its own environment (src/models/openwam/README.md), with the libero_plus extra for the simulator.
"""

import argparse
import json
import random
from pathlib import Path

import torch

import e7_future_ablation as e7
import wam_interp.evaluations.LIBERO_PLUS.runner as plus_runner
from e7_fastwam_action_change import Wrapper
from e7_fastwam_normal import RolloutRecorder
from wam_interp.evaluations.LIBERO import LiberoEvalConfig
from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig, evaluate_libero_plus
from wam_interp.evaluations.provenance import file_hash
from wam_interp.interventions.future_conditioning import (
    LingBotVAFutureAblation, LongWAMFutureAblation, OpenWAMFutureAblation, split_share,
)


class LongWAM:
    """Long-WAM-LIBERO-IDM, from the released bundle directory. 32 actions per call, the first ten executed."""

    protocol, condition, masks = e7.PROTOCOL, "idm", ("future_mask", "past_mask")

    def __init__(self, checkpoint):
        from wam_interp.models.longwam.libero_plus_adapter import LongWAMLiberoPlusAdapter
        from wam_interp.models.longwam.loader import load_longwam

        weights, stats = checkpoint / "model.pt", checkpoint / "dataset_stats.json"
        model = load_longwam(checkpoint / "config.yaml", weights)
        self.adapter = LongWAMLiberoPlusAdapter(model, dataset_stats=stats)
        self.ablation = LongWAMFutureAblation(model)
        self.provenance = {"checkpoint_sha256": file_hash(weights), "dataset_stats_sha256": file_hash(stats)}

    def executed(self, actions):
        return actions[:self.protocol["replan_steps"]].float()

    def add(self, actions, change):
        actions = actions.clone()
        actions[:len(change)] += change.to(actions)
        return actions


class LingBotVA:
    """lingbot-va-posttrain-libero-long, from the released checkpoint directory. 16 actions per chunk, all
    executed; an episode's first chunk starts at the observation and executes 12."""

    # Episode settings and checkpoint revision as in e7_lingbot_validity.py.
    protocol = {"action_horizon": 16, "replan_steps": 16, "num_steps_wait": 5, "max_steps": 796,
                "camera_resolution": 128}
    condition, masks = "video", ("future_mask", "past_mask")

    def __init__(self, checkpoint):
        from wam_interp.models.lingbot_va.libero_plus_adapter import LingBotVALiberoPlusAdapter
        from wam_interp.models.lingbot_va.loader import load_lingbot_va

        model = load_lingbot_va(checkpoint_dir=checkpoint, config_name="libero_plus")
        self.adapter = LingBotVALiberoPlusAdapter(model)
        self.ablation = LingBotVAFutureAblation(model)
        self.channels = list(model.config.used_action_channel_ids)
        self.provenance = {"checkpoint_revision": "0e89d1e753019988aba484e8da2dc0810e264d9f"}

    def steps(self, actions):
        """View of a chunk's executed steps, [channels, latent frames, 4]."""
        return actions[0, :, int(self.adapter.model.frame_st_id == 0):, :, 0]

    def executed(self, actions):
        return self.steps(actions)[self.channels].float()

    def add(self, actions, change):
        actions = actions.clone()
        steps = self.steps(actions)
        steps[self.channels] = (steps[self.channels].float() + change.to(actions.device)).to(actions.dtype)
        return actions


class OpenWAM:
    """OpenWAM-Alpha-Sim-LIBERO, from the released checkpoint directory. 32 actions per call, the first ten executed."""

    protocol, condition, masks = e7.PROTOCOL, "joint", OpenWAMFutureAblation.masks

    def __init__(self, checkpoint):
        from wam_interp.models.openwam.libero_plus_adapter import OpenWAMLiberoPlusAdapter
        from wam_interp.models.openwam.loader import load_openwam, resolve_checkpoint_file

        class SeededOpenWAM(OpenWAMLiberoPlusAdapter):
            def inference_defaults(self):
                """Without upstream's constant seed 42, so every call gets its episode's seed as on the other models."""
                return {name: value for name, value in super().inference_defaults().items() if name != "seed"}

        self.adapter = SeededOpenWAM(load_openwam(checkpoint))
        self.ablation = OpenWAMFutureAblation(self.adapter)
        # The slots of the 80-D action vector that LIBERO's actions use; the model leaves the others at zero.
        self.channels = self.adapter.architecture.normalizer._dst_index
        self.provenance = {"checkpoint_sha256": file_hash(resolve_checkpoint_file(checkpoint)),
                           "dataset_stats_sha256": file_hash(checkpoint / "normalization_stats.npy")}

    def executed(self, actions):
        return torch.from_numpy(actions[:self.protocol["replan_steps"], self.channels])

    def add(self, actions, change):
        actions = actions.copy()
        actions[:len(change), self.channels] += change.numpy()
        return actions


MODELS = {"longwam": LongWAM, "lingbot_va": LingBotVA, "openwam": OpenWAM}


class ChangeRecorder(Wrapper):
    def __init__(self, spec, mask="future_mask"):
        super().__init__(spec.adapter)
        self.spec, self.mask = spec, mask

    def predict_action(self, request, recorder=None):
        result = self.adapter.predict_action(request, recorder)
        self.spec.ablation.condition = self.mask
        try:
            masked = self.adapter.predict_action(request).actions
        finally:
            self.spec.ablation.condition = "normal"
        change = self.spec.executed(masked) - self.spec.executed(result.actions)
        result.metadata["future_mask_change"] = change.tolist()
        return result


def load_bank(paths):
    """The recorded changes, stacked by shape. Ordered by seed, task, trial and call, so the draws do not depend
    on the order of the files."""
    episodes = {}
    for path in paths:
        report = json.loads(Path(path).read_text())
        for trial in report["trials"]:
            key = report["config"]["seed"], trial["task_id"], trial["trial_index"]
            episodes[key] = [torch.tensor(call["future_mask_change"]) for call in trial["inference_metadata"]]
    pools = {}
    for key in sorted(episodes):
        for change in episodes[key]:
            pools.setdefault(tuple(change.shape), []).append(change)
    return {shape: torch.stack(changes) for shape, changes in pools.items()}


class ChangeInjection(Wrapper):
    def __init__(self, spec, pools):
        super().__init__(spec.adapter)
        self.spec, self.pools, self.calls, self.episode_seed = spec, pools, 0, None

    def begin_episode(self, observation):
        self.calls = 0
        begin = getattr(self.adapter, "begin_episode", None)
        if callable(begin):  # OpenWAM keeps nothing between calls
            begin(observation)

    def predict_action(self, request, recorder=None):
        if self.calls == 0:
            self.episode_seed = request.seed
        result = self.adapter.predict_action(request, recorder)
        shape = tuple(self.spec.executed(result.actions).shape)
        index = random.Random(f"{self.episode_seed}:{self.calls}").randrange(len(self.pools[shape]))
        self.calls += 1
        result.actions = self.spec.add(result.actions, self.pools[shape][index])
        result.metadata["injected_change"] = {"bank_index": index, "shape": list(shape)}
        return result


def evaluate(spec, policy, parser, args, name, **extra):
    """Run the arm's episodes under ``policy`` into <output-dir>/<arm>/<name>, with their rollouts."""
    cells = task_ids = None
    if args.arm == "ood":
        cells = e7.sample_variants(args)
        sampled = sorted(i for ids in cells.values() for i in ids)
        if args.task_ids and not set(args.task_ids) <= set(sampled):
            parser.error("--task-ids must come from the sampled variants")
        task_ids = tuple(args.task_ids or sampled)
    elif args.task_ids:
        parser.error("--task-ids only applies to --arm ood")

    metadata = {"experiment": f"E7 future mask, {args.step}", "model": args.model, "arm": args.arm, "condition": name,
                "checkpoint": str(args.checkpoint), **spec.provenance,
                "id_states": args.id_states if args.arm == "id" else None, "ood_cells": cells,
                "sample_seed": args.sample_seed if cells else None, **extra}
    output_dir = args.output_dir / args.arm / name
    shared = {"seed": args.seed, "output_dir": output_dir, "inference_options": {"condition": spec.condition},
              "run_metadata": metadata, **spec.protocol}
    # The runners take no reset or step hook, so the recorder replaces the functions they look up.
    recorder = RolloutRecorder(output_dir / "rollouts", args.seed)
    for module in (e7, plus_runner):
        module.reset_to_initial_state, module.step_libero = recorder.reset, recorder.step
    if args.arm == "id":
        report = e7.evaluate_original(policy, LiberoEvalConfig(task_suite_name="libero_10", **shared), args.id_states)
    else:
        report = evaluate_libero_plus(policy, LiberoPlusEvalConfig(task_suite_name="libero_10", task_ids=task_ids,
                                                                   num_trials=1, **shared))
    recorder.save()
    successes = sum(trial["success"] for trial in report["trials"])
    print(f"RESULT {args.model} {args.arm} {name} {successes}/{len(report['trials'])} {report['output_path']}",
          flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("run", "record", "inject"))
    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--arm", choices=("id", "ood"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="the model's released directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--condition",
                        help="run: normal (default), future_mask, past_mask or, for OpenWAM, current_mask, with "
                             "_<percent> to hide a share of each frame; record: the mask whose change is stored")
    parser.add_argument("--bank", type=Path, nargs="+", help="inject: report JSONs of the record step")
    parser.add_argument("--name", help="inject: condition folder, e.g. inject_oodbank")
    parser.add_argument("--id-states", type=int, default=5, help="initial states per original task")
    parser.add_argument("--levels", type=lambda text: tuple(int(x) for x in text.split(",")), default=(2, 4))
    parser.add_argument("--variants-per-cell", type=int, default=10)
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task-ids", type=int, nargs="+", help="OOD: only these sampled variants")
    args = parser.parse_args()
    if args.step == "inject" and not (args.bank and args.name):
        parser.error("inject needs --bank and --name")
    if args.step != "inject" and (args.bank or args.name):
        parser.error("--bank and --name only apply to inject")
    if args.step == "inject" and args.condition:
        parser.error("--condition only applies to run and record")
    if args.step == "record" and args.condition == "normal":
        parser.error("record needs a mask")
    if args.condition not in (None, "normal"):
        try:
            split_share(args.condition, args.model, MODELS[args.model].masks)
        except ValueError as error:
            parser.error(str(error))

    spec = MODELS[args.model](args.checkpoint)
    if args.step == "run":
        condition = args.condition or "normal"
        spec.ablation.condition = condition
        evaluate(spec, spec.adapter, parser, args, condition, subset_seed=spec.ablation.subset_seed)
    elif args.step == "record":
        mask = args.condition or "future_mask"
        evaluate(spec, ChangeRecorder(spec, mask), parser, args,
                 "record" if mask == "future_mask" else f"record_{mask}", mask=mask,
                 subset_seed=spec.ablation.subset_seed)
    else:
        pools = load_bank(args.bank)
        changes = torch.cat([pool.flatten() for pool in pools.values()])
        evaluate(spec, ChangeInjection(spec, pools), parser, args, args.name, bank=[str(p) for p in args.bank],
                 bank_calls={"x".join(map(str, shape)): len(pool) for shape, pool in pools.items()},
                 bank_mean_abs=float(changes.abs().mean()))


if __name__ == "__main__":
    main()
