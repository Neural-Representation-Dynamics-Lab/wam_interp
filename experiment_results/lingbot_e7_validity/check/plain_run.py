"""LingBot-VA episodes with nothing replaced, through the plain adapter, recorded as the E7 runners record theirs.

The smoke compares the validity runner's native episode with these.
"""

import argparse
from pathlib import Path

import wam_interp.evaluations.LIBERO_PLUS.runner as plus_runner
from e7_fastwam_normal import RolloutRecorder
from e7_lingbot_validity import PROTOCOL
from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig, evaluate_libero_plus
from wam_interp.models.lingbot_va.libero_plus_adapter import LingBotVALiberoPlusAdapter
from wam_interp.models.lingbot_va.loader import load_lingbot_va


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--task-ids", type=int, nargs="+", required=True)
    args = parser.parse_args()

    adapter = LingBotVALiberoPlusAdapter(load_lingbot_va(checkpoint_dir=args.checkpoint, config_name="libero_plus"))
    recorder = RolloutRecorder(args.output_dir / "rollouts", args.seed)
    plus_runner.reset_to_initial_state, plus_runner.step_libero = recorder.reset, recorder.step
    report = evaluate_libero_plus(adapter, LiberoPlusEvalConfig(
        task_suite_name="libero_10", task_ids=tuple(args.task_ids), num_trials=1, seed=args.seed,
        output_dir=args.output_dir, inference_options={"condition": "video"}, **PROTOCOL))
    recorder.save()
    successes = sum(trial["success"] for trial in report["trials"])
    print(f"RESULT plain {successes}/{len(report['trials'])} {report['output_path']}", flush=True)


if __name__ == "__main__":
    main()
