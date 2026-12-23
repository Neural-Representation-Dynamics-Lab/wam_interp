import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gr3 import baselines  # noqa: E402


def row(at, before, policy="p"):
    return {"policy": policy, "at": {"score": float(at), "complete": at}, "before": {"score": float(before), "complete": before}}


def test_summary_counts_both_correct_and_early():
    s = baselines.summarize([row(True, False), row(True, True), row(False, False), row(False, True)])
    assert s["complete"] == {"n": 4, "both_correct": 1, "complete_at_success": 2, "complete_one_before": 2,
                             "adjacent_ba": 0.5}


def test_auroc_ties_count_half():
    assert baselines.auroc([1, 1], [1, 0]) == 0.75


def test_clips_end_at_s_and_s_minus_1():
    class R:
        steps = np.array([0, 5, 9, 10, 20])
        y_all = np.zeros((21, 1), bool)
        success = True
        def image(self, i):
            return np.full((2, 2, 3), i, np.uint8)
    r = R()
    r.y_all[10:] = True
    (_, at, before), = baselines.clips([r])
    assert at[:, 0, 0, 0].tolist() == [0, 1, 2, 3] and before[:, 0, 0, 0].tolist() == [0, 1, 2]
