"""Roadmap E7: action-change control for Fast-WAM's first_frame path, as for Faster-WAM's partial mask.

Is the drop without the future what any action change of that size would cost? Two steps, both on the IDM path
with the generated future kept, on the episodes of e7_fastwam_normal.py:

record  normal rollouts that also store, at every call, the change first_frame would make to the executed steps
        from the same observation and call seed (normalized actions, steps x 7). The extra call changes nothing,
        so the episodes are the normal ones.
inject  normal rollouts where every call adds one recorded change to the executed steps of its chunk. Each call
        draws its change independently from the bank; with --sequence an episode replays, in call order, the
        changes of one bank episode that the normal run solved, cycling if it runs longer. Draws depend only on
        the episode's first call seed and the call index, so reruns are identical. The bank comes from other
        states, so a change keeps the size, per-dimension profile and timing of first_frame's effect but not its
        link to the scene.

    python scripts/e7_fastwam_action_change.py record --arm ood --output-dir results/e7_fastwam_change ...
    python scripts/e7_fastwam_action_change.py inject --arm ood --name inject_oodbank \\
        --bank results/e7_fastwam_change/ood/record/*.json --output-dir results/e7_fastwam_change ...
"""

import argparse
import json
import random
from dataclasses import replace
from pathlib import Path

import torch

import e7_fastwam_normal as normal
import e7_future_ablation as e7

STEPS = e7.PROTOCOL["replan_steps"]


class Wrapper:
    """Hands everything it does not define to the adapter."""

    def __init__(self, adapter):
        self.adapter = adapter

    def __getattr__(self, name):
        if name == "adapter":  # not set yet, e.g. while copying
            raise AttributeError(name)
        return getattr(self.adapter, name)


class ChangeRecorder(Wrapper):
    def predict_action(self, request, recorder=None):
        result = self.adapter.predict_action(request, recorder)
        other = self.adapter.predict_action(replace(request, condition="first_frame")).actions
        result.metadata["first_frame_change"] = (other[:STEPS].float() - result.actions[:STEPS].float()).tolist()
        return result


def load_bank(paths):
    """Per bank episode with at least one call: whether the normal run solved it, and its changes, calls x steps x 7.

    Ordered by seed, task and trial, so the draws do not depend on the order of the files.
    """
    episodes = {}
    for path in paths:
        report = json.loads(Path(path).read_text())
        for trial in report["trials"]:
            calls = [call["first_frame_change"] for call in trial["inference_metadata"]]
            if calls:
                key = report["config"]["seed"], trial["task_id"], trial["trial_index"]
                episodes[key] = trial["success"], torch.tensor(calls)
    return [episodes[key] for key in sorted(episodes)]


class ChangeInjection(Wrapper):
    def __init__(self, adapter, episodes, sequence=False):
        super().__init__(adapter)
        self.flat = torch.cat([changes for _, changes in episodes])
        self.solved = [changes for solved, changes in episodes if solved]
        self.sequence, self.calls, self.episode_seed, self.source = sequence, 0, None, None

    def begin_episode(self, observation):
        self.calls = 0
        begin = getattr(self.adapter, "begin_episode", None)
        if callable(begin):
            begin(observation)

    def predict_action(self, request, recorder=None):
        if self.calls == 0:
            self.episode_seed = request.seed
            self.source = random.Random(f"{self.episode_seed}").randrange(len(self.solved))
        if self.sequence:
            changes = self.solved[self.source]
            draw = {"bank_episode": self.source, "bank_call": self.calls % len(changes)}
            change = changes[draw["bank_call"]]
        else:
            draw = {"bank_index": random.Random(f"{self.episode_seed}:{self.calls}").randrange(len(self.flat))}
            change = self.flat[draw["bank_index"]]
        self.calls += 1
        result = self.adapter.predict_action(request, recorder)
        result.actions = result.actions.clone()
        result.actions[:len(change)] += change.to(result.actions)
        result.metadata["injected_change"] = draw
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("record", "inject"))
    normal.add_episode_arguments(parser)
    parser.add_argument("--bank", type=Path, nargs="+", help="inject: report JSONs of the record step")
    parser.add_argument("--name", help="inject: condition folder, e.g. inject_idbank")
    parser.add_argument("--sequence", action="store_true", help="inject: replay one solved bank episode in call order")
    args = parser.parse_args()
    if args.step == "inject" and not (args.bank and args.name):
        parser.error("inject needs --bank and --name")
    if args.step == "record" and (args.bank or args.name or args.sequence):
        parser.error("--bank, --name and --sequence only apply to inject")

    adapter = normal.load_adapter(args.checkpoint, args.dataset_stats)
    if args.step == "record":
        normal.evaluate(ChangeRecorder(adapter), parser, args, "record", experiment="E7 Fast-WAM action change, record")
        return
    policy = ChangeInjection(adapter, load_bank(args.bank), sequence=args.sequence)
    used = torch.cat(policy.solved) if args.sequence else policy.flat
    normal.evaluate(policy, parser, args, args.name, experiment="E7 Fast-WAM action change, inject",
                    draw="sequence" if args.sequence else "independent", bank=[str(p) for p in args.bank],
                    bank_calls=len(used), bank_mean_abs=float(used.abs().mean()))


if __name__ == "__main__":
    main()
