"""SEM1 clip edits and read: known answers planted on E7's real ID rows."""
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sem1_read as R  # noqa: E402
import sem1_scripted_edits as S  # noqa: E402

E7_ROWS = ROOT / "experiment_results/fastwam_e7_scripted_future/id/rows.json"


def test_dim_halves_every_frame_but_the_observation():
    clip = np.full((9, 4, 8, 3), 201, np.uint8)
    out = S.dim(clip)
    assert (out[0] == 201).all() and (out[1:] == 100).all() and out.dtype == np.uint8 and (clip == 201).all()


def test_slow_clip_shows_the_same_run_at_half_speed():
    pytest.importorskip("torch")
    steps = np.arange(33, dtype=np.uint8)[:, None, None, None]  # frame value = control step
    arrays = {"agentview": np.broadcast_to(steps, (33, 256, 256, 3)).copy(),
              "wrist": np.broadcast_to(steps + 100, (33, 256, 256, 3)).copy()}
    from wam_interp.experiments.simulator_video import paired_camera_clip

    frame_steps = list(range(0, 33, 4))
    ref = SimpleNamespace(clip=paired_camera_clip(arrays["agentview"][frame_steps], arrays["wrist"][frame_steps]),
                          arrays=arrays)
    out = S.clips({"soup": ref}, frame_steps)
    assert set(out) == {"soup", "soup_slow", "soup_dim"}
    assert out["soup_slow"][:, 0, 0, 0].tolist() == list(range(0, 17, 2))  # agentview half: steps 0, 2, ..., 16
    assert out["soup_slow"][:, 0, -1, 0].tolist() == [100 + s for s in range(0, 17, 2)]  # wrist half
    assert np.array_equal(out["soup_slow"][0], out["soup"][0]) and np.array_equal(out["soup_dim"][0], out["soup"][0])


def e7_rows():
    return json.loads(E7_ROWS.read_text())["rows"]


def planted(slow, dim_b=0.0, dim_both=0.0, noise=0.0):
    """E7's rows with the edited clips added: shift(X_slow) = slow * shift(X); shift(B_dim) += dim_b * separation;
    every dimmed endpoint moved dim_both m sideways (shared by A and B, so toward is unchanged)."""
    rng = np.random.default_rng(1)
    rows = copy.deepcopy(e7_rows())
    for row in rows:
        if "rejected" in row:
            continue
        a, b = row["labels"]
        sep = row["approach"][a]["target_xy_separation_m"]
        for seed in row["seeds"].values():
            x = seed["axis_shift_m"]
            ends = {n: [v, 0.0, 0.9] for n, v in x.items()}
            for lab in (a, b):
                x[lab + "_slow"] = slow * x[lab]
                x[lab + "_dim"] = x[lab] + (dim_b * sep if lab == b else 0.0) + noise * sep * rng.standard_normal()
                ends[lab + "_slow"] = [x[lab + "_slow"], 0.0, 0.9]
                ends[lab + "_dim"] = [x[lab + "_dim"], dim_both, 0.9]
            seed["endpoint_m"] = ends
    return {"rows": rows}


def read(tmp_path, capsys, rows):
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    R.main(tmp_path / "rows.json", E7_ROWS)
    return json.loads(capsys.readouterr().out)


def test_timing_read_and_lighting_ignored(tmp_path, capsys):
    out = read(tmp_path, capsys, planted(slow=0.5, noise=0.005))
    assert out["repro"]["pass"] and out["starts"] == 32
    assert out["T"] == "timing read" and abs(out["dT"][0] - out["context"]["toward"][0] / 2) < 1e-9
    assert out["L"] == "invariant"


def test_timing_ignored_and_lighting_followed(tmp_path, capsys):
    out = read(tmp_path, capsys, planted(slow=1.0, dim_b=0.2))
    assert out["T"] == "timing not read" and out["dT"][0] == 0
    assert out["L"] == "sensitive" and abs(out["dL"][0] - 0.2) < 1e-9


def test_a_shared_displacement_leaves_toward_but_shows_in_the_endpoints(tmp_path, capsys):
    """Dimming that moves A and B alike (generic, not toward either object) is invariant on dL, and the descriptive
    endpoint distance reports it: 3 cm against the seed floor."""
    out = read(tmp_path, capsys, planted(slow=0.5, dim_both=0.03))
    assert out["L"] == "invariant" and abs(out["dL"][0]) < 1e-12
    assert abs(out["context"]["dim_endpoint_cm"][0] - 3.0) < 1e-9


def test_repro_fails_on_other_starts(tmp_path, capsys):
    rows = planted(slow=0.5)
    first = next(r for r in rows["rows"] if "rejected" not in r)
    first["rejected"] = "planted"
    out = read(tmp_path, capsys, rows)
    assert not out["repro"]["same_starts"] and not out["repro"]["pass"] and "dT" not in out
