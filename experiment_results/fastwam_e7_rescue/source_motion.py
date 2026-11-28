"""How far the source rollouts move in one Fast-WAM frame interval, in the rescue match metric.

For every source in sources.json, computes the match features of its states after warm-up in a fresh copy
of the variant's scene and the distance between states one frame interval (4 steps) apart. Uses only the
source rollouts, none of the rescue or evaluation episodes. Writes source_motion.json. Run from the
repository root with the LIBERO-Plus environment.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import e7_future_ablation as e7  # noqa: E402
from e7_fastwam_rescue import FRAME_STEPS, positions  # noqa: E402
from wam_interp.evaluations.LIBERO.environment import create_libero_environment  # noqa: E402
from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig  # noqa: E402
from wam_interp.evaluations.LIBERO_PLUS.environment import identify_benchmark  # noqa: E402


def quantiles(values):
    q = np.quantile(values, [0.1, 0.25, 0.5, 0.75, 0.9])
    return dict(zip(("p10", "p25", "median", "p75", "p90"), map(float, q)))


def main():
    sources = json.loads((HERE / "sources.json").read_text())
    suite = identify_benchmark(LiberoPlusEvalConfig(task_suite_name="libero_10"))[0]
    warmup, interval = e7.PROTOCOL["num_steps_wait"], FRAME_STEPS[1]
    per_source, pooled = {}, []
    for variant, path in sources.items():
        env = create_libero_environment(suite.get_task(int(variant)), e7.PROTOCOL["camera_resolution"], 0)
        env.seed(0)
        env.reset()
        sim, features = env.env.sim, []
        for state in np.load(REPO / path)["states"][warmup:]:
            sim.set_state_from_flattened(state)
            sim.forward()
            features.append(positions(env))
        env.close()
        features = np.stack(features)
        moved = np.linalg.norm(features[interval:] - features[:-interval], axis=1)
        per_source[variant] = {"states": len(features), "dims": features.shape[1], **quantiles(moved)}
        pooled.append(moved)
        print(variant, per_source[variant], flush=True)
    pooled = np.concatenate(pooled)
    summary = {"interval_steps": interval, "warmup": warmup, "pooled": {"n": len(pooled), **quantiles(pooled)},
               "per_source": per_source}
    (HERE / "source_motion.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("pooled", summary["pooled"])


if __name__ == "__main__":
    main()
