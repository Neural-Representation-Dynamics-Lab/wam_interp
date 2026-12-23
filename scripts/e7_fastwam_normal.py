"""Roadmap E7: Fast-WAM Optional IDM closed loop on the E7 episodes, with no intervention.

The episodes match the Faster-WAM pilot in e7_future_ablation.py: the ten original libero_10 tasks with
five initial states each for ID, the sampled LIBERO-Plus variants for OOD, both in the LIBERO-Plus
install, with the same protocol and default seed. By default every call takes the IDM path, which generates the future
video the content arms replace, so the failures here are the starting set for the OOD rescue. With --condition
first_frame every call takes the model's other trained path instead, where the action expert sees only the current
frame and no future is generated; those episodes go to <arm>/first_frame. With --mask the IDM path runs with the
action tokens masked from a share of one latent frame's keys, as in the Faster-WAM pilot, and the episodes go to
<arm>/<mask>.

Each episode is also saved as rollouts/seed<seed>_<task_id>_<trial>.npz in the output folder: the executed
actions (warm-up included) and the flattened simulator state after the reset and after every step, so a
successful rollout can be replayed and rendered as a future later.

    python scripts/e7_fastwam_normal.py --arm ood --output-dir results/e7_fastwam \\
        --checkpoint checkpoints/fastwam/libero_optional_idm_2cam224.pt \\
        --dataset-stats checkpoints/fastwam/libero_optional_idm_2cam224_dataset_stats.json
"""

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

import e7_future_ablation as e7
import wam_interp.evaluations.LIBERO_PLUS.runner as plus_runner
from wam_interp.evaluations.LIBERO import LiberoEvalConfig
from wam_interp.evaluations.LIBERO.environment import reset_to_initial_state, step_libero
from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig, evaluate_libero_plus
from wam_interp.evaluations.provenance import file_hash
from wam_interp.interventions.future_conditioning import MASKS, FastWAMFutureAblation, FutureAblationPolicy
from wam_interp.models.fastwam.libero_plus_adapter import FastWAMLiberoPlusAdapter
from wam_interp.models.fastwam.loader import compose_fastwam_config, load_fastwam

TASK = "libero_optional_idm_2cam224_1e-4"


class RolloutRecorder:
    """Stands in for the runners' reset and step calls and keeps each episode's actions and states."""

    def __init__(self, directory, seed):
        self.directory, self.seed = directory, seed
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = None

    def reset(self, env, initial_state, *, instruction, metadata):
        self.save()
        path = self.directory / f"seed{self.seed}_{metadata['task_id']}_{metadata['trial_index']}.npz"
        if path.exists():
            raise FileExistsError(f"{path} is from an earlier run")
        observation = reset_to_initial_state(env, initial_state, instruction=instruction, metadata=metadata)
        self.path, self.actions, self.states = path, [], [env.get_sim_state()]
        return observation

    def step(self, env, action, *, instruction, metadata):
        result = step_libero(env, action, instruction=instruction, metadata=metadata)
        self.actions.append(np.asarray(action, dtype=np.float64))
        self.states.append(env.get_sim_state())
        return result

    def save(self):
        if self.path is not None:
            np.savez_compressed(self.path, actions=np.stack(self.actions), states=np.stack(self.states))
            self.path = None


def load_adapter(checkpoint, dataset_stats, overrides=None):
    cfg = compose_fastwam_config(TASK, overrides=overrides, benchmark="libero_plus")
    model = load_fastwam(cfg, checkpoint, device="cuda", dtype="bfloat16")
    return FastWAMLiberoPlusAdapter(model, data_config=OmegaConf.to_container(cfg.data.train, resolve=True),
                                    dataset_stats=dataset_stats)


def add_episode_arguments(parser):
    parser.add_argument("--arm", choices=("id", "ood"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--id-states", type=int, default=5, help="initial states per original task")
    parser.add_argument("--levels", type=lambda text: tuple(int(x) for x in text.split(",")), default=(2, 4))
    parser.add_argument("--variants-per-cell", type=int, default=10)
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task-ids", type=int, nargs="+", help="OOD: only these sampled variants")


def evaluate(policy, parser, args, name, condition="idm", **extra):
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

    metadata = {"experiment": "E7 Fast-WAM normal", "arm": args.arm, "condition": condition, "fastwam_task": TASK,
                "checkpoint": str(args.checkpoint), "checkpoint_sha256": file_hash(args.checkpoint),
                "dataset_stats_sha256": file_hash(args.dataset_stats),
                "id_states": args.id_states if args.arm == "id" else None, "ood_cells": cells,
                "sample_seed": args.sample_seed if cells else None, **extra}
    output_dir = args.output_dir / args.arm / name
    shared = {"seed": args.seed, "output_dir": output_dir,
              "inference_options": {"condition": condition}, "run_metadata": metadata, **e7.PROTOCOL}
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
    print(f"RESULT {args.arm} {name} {successes}/{len(report['trials'])} {report['output_path']}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_episode_arguments(parser)
    parser.add_argument("--condition", choices=("idm", "first_frame"), default="idm")
    parser.add_argument("--mask", choices=MASKS, help="IDM path only: keys hidden from the action tokens")
    args = parser.parse_args()
    if args.mask and args.condition != "idm":
        parser.error("--mask needs --condition idm")
    adapter = load_adapter(args.checkpoint, args.dataset_stats)
    if args.mask:
        policy = FutureAblationPolicy(adapter, FastWAMFutureAblation(adapter.model), args.mask)
        evaluate(policy, parser, args, args.mask, mask=args.mask, mask_span=e7.MASK_SPANS[args.mask])
    else:
        evaluate(adapter, parser, args, "normal" if args.condition == "idm" else args.condition, args.condition)


if __name__ == "__main__":
    main()
