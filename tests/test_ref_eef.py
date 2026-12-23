"""REF1: known answers for the scripted runs' shift and shown share."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ref_eef as R  # noqa: E402


def test_axis_shift_projects_tabletop_motion_from_step_0():
    eef = np.array([[1.0, 2.0, 0.5], [1.0, 2.3, 0.9], [1.4, 2.0, 0.1]])
    assert np.allclose(R.axis_shifts(eef, np.array([0.0, 1.0])), [0.0, 0.3, 0.0])  # height ignored
    assert np.allclose(R.axis_shifts(eef, np.array([1.0, 0.0])), [0.0, 0.0, 0.4])


def test_shown_is_the_separation_ratio():
    t = np.arange(33.0)
    shift = {"A": -0.01 * t, "B": 0.03 * t}  # linear: separation 0.04 t
    assert np.isclose(R.shown(shift, 6, 12), 0.5) and np.isclose(R.shown(shift, 16, 32), 0.5)
    shift = {"A": np.zeros(33), "B": np.minimum(t, 16) / 16}  # arrives at step 16 and holds
    assert np.isclose(R.shown(shift, 16, 32), 1.0) and np.isclose(R.shown(shift, 6, 12), 0.5)
