"""Run the portable E6 reader and aggregate checks without local project data."""

import importlib.util
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "relative",
    [
        "scripts/e6_geometry/selfcheck.py",
        "experiment_results/e6_geometry/verify.py",
        "experiment_results/e6_geometry/tables.py",
    ],
)
def test_physical_goal_reader_offline(tmp_path, relative):
    extra = ["--check"] if relative.endswith("/tables.py") else []
    subprocess.run([sys.executable, "-B", str(ROOT / relative), *extra], check=True, cwd=tmp_path)
    assert not list(tmp_path.iterdir())


def load_bounds():
    spec = importlib.util.spec_from_file_location(
        "e6_cutoff_bounds", ROOT / "experiment_results/e6_geometry/cutoff_bounds.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cutoff_bounds():
    bounds = load_bounds()
    # A strict call cannot separate both touching intervals, or a flat/falling pair.
    assert bounds.ceiling([0, 1, 1, 3], [1, 2, 1, 2]) == {
        "rising": 2,
        "ceiling": 1,
        "chain_lengths": {"2": 1},
    }
    assert bounds.ceiling([], [])["ceiling"] == 0
    for a, b in [([0], [0, 1]), ([float("nan")], [0]), ([[0]], [[1]])]:
        with pytest.raises(ValueError, match="Invalid pair"):
            bounds.ceiling(a, b)
    # Compare all ordered pairs of toy transitions with exhaustive fixed cutoffs.
    grid = [-1, 0, 1]
    for a, b, c, d in itertools.product(grid, repeat=4):
        result = bounds.bound(np.array([a, c]), np.array([b, d]), np.array([0, 1]))
        assert result["ceiling"] == max(int(a <= x < b) + int(c <= x < d) for x in grid)
        assert result["per_task_ceiling"] == result["rising"] == int(a < b) + int(c < d)


def test_cutoff_first_alarm_requires_silence():
    bounds = load_bounds()
    # The first attempt is positive before T-1. The second is a timeout.
    key = np.array([[i, 0, j, 0, -1, 2 - j] for i in range(2) for j in range(3)])
    y = np.array([[0, -1], [0, -1], [1, -1], [0, -1], [0, -1], [0, -1]])
    raw = np.array([[v, 99.0] for v in [3, -2, 2, -1, -1, -1]])
    arms = dict.fromkeys(("rgb", "both", "history", "combined", "hardq"), raw)
    original = {
        "zero": {"successes": 1, "pair": [[0] * 3, [0, 0, 1], [0] * 3], "first_at_T": 0},
        "rank": {"higher": 1},
    }
    summary = {"attempts": 2, "methods": dict.fromkeys(arms, original)}
    result = bounds.audit(key, y, arms, summary)["readers"]["combined"]
    assert result["adjacent"]["ceiling"] == 1
    assert result["first"]["ceiling"] == 0
    key[1, 2] = 0
    with pytest.raises(ValueError, match="not adjacent"):
        bounds.audit(key, y, arms, summary)


def load_verifier():
    spec = importlib.util.spec_from_file_location(
        "e6_geometry_check", ROOT / "experiment_results/e6_geometry/verify.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_view_verifier_rejects_mixed_clocks_or_unpaired_denominators():
    check = load_verifier()
    actual = check.read(check.DATA / "appearance.json")
    kit = check.read(check.DATA / "kit.json")["original_rows_kit_columns"]["prospective"]
    paired = check.read(check.DATA / "views.json")
    # A flip in the direct verification clock cannot become a replacement label.
    paired["audit"]["direct_predicate_flips"] += 1
    with pytest.raises(ValueError, match="native partitions"):
        check.check_views(paired, actual, kit)
    paired["audit"]["direct_predicate_flips"] -= 1
    # Keeping all headline totals but changing one bootstrap block must fail.
    series = paired["readers"]["combined"]["idb"]["all"]
    block = next(y for batch in series["blocks"] for y in batch if y[0])
    block[1] += 1 if block[1] < block[0] else -1
    with pytest.raises(ValueError, match="net changes"):
        check.check_views(paired, actual, kit)
