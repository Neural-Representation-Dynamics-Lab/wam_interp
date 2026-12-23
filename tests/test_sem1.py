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
    assert set(S.clips({"soup": ref}, frame_steps, False)) == {"soup", "soup_dim"}  # SEM2a
    out = S.clips({"soup": ref}, frame_steps, True)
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


# SEM2a: present x future lighting (scripts/sem2a_read.py)
import sem2a_read as R2  # noqa: E402


def test_dim_observation_is_the_policy_transform_of_the_halved_image():
    torch = pytest.importorskip("torch")
    rgb = np.random.default_rng(0).integers(0, 256, (224, 448, 3), dtype=np.uint8)
    model = SimpleNamespace(device="cpu", torch_dtype=torch.float32)
    out = S.model_image(model, S.half(rgb))
    assert out.shape == (1, 3, 224, 448)
    assert torch.equal(out[0, :, 5, 7], torch.as_tensor(np.round(rgb[5, 7] * 0.5), dtype=torch.float32) * (2 / 255) - 1)
    assert np.array_equal(S.dim(np.stack([rgb] * 9))[1], S.half(rgb))


def planted2(tmp_path, cells, ratio=0.86):
    """E7's rows with the SEM2a cells: shift(B + suffix) = shift(B) + cells[suffix] * separation (A unchanged), and
    encoded futures with z(B_dim) - z(A_dim) = ratio * (z(B) - z(A)) on latent frames 1+."""
    rng = np.random.default_rng(2)
    rows = copy.deepcopy(e7_rows())
    for row in rows:
        if "rejected" in row:
            continue
        a, b = row["labels"]
        sep = row["approach"][a]["target_xy_separation_m"]
        (tmp_path / row["unit"]).mkdir()
        for k, seed in row["seeds"].items():
            x = seed["axis_shift_m"]
            for s, d in cells.items():
                x[a + s], x[b + s] = x[a], x[b] + d * sep
            seed["endpoint_m"] = {n: [v, 0.0, 0.9] for n, v in x.items()}
            za, diff = rng.standard_normal((1, 4, 3, 2, 2)), rng.standard_normal((1, 4, 3, 2, 2))
            z = {"": (za, za + diff)}
            for s in ("_dim", "_odim_dim"):
                zs = rng.standard_normal((1, 4, 3, 2, 2))
                z[s] = (zs, zs + ratio * diff)
            np.savez(tmp_path / row["unit"] / f"seed_{k}.npz",
                     **{f"{lab}{s}_future": pair[i] for s, pair in z.items() for i, lab in enumerate((a, b))})
    (tmp_path / "rows.json").write_text(json.dumps({"rows": rows}))
    return {"rows": rows}


def read2(tmp_path, capsys, cells, sem1_dim):
    planted2(tmp_path, cells)
    sem1 = tmp_path / "sem1.json"
    sem1.write_text(json.dumps(planted(slow=0.5, dim_b=sem1_dim)))
    R2.main(tmp_path, E7_ROWS, sem1)
    return json.loads(capsys.readouterr().out)


def test_mismatch_followed_less_and_consistent_lighting_ignored(tmp_path, capsys):
    out = read2(tmp_path, capsys, {"_dim": -0.1, "_odim": -0.1, "_odim_dim": 0.0}, -0.1)
    assert out["repro"]["pass"] and out["starts"] == 32
    assert out["L"] == "ignores consistent lighting" and abs(out["Lc"][0]) < 1e-12
    assert out["mismatch"] == "followed less" and abs(out["M"][0] + 0.1) < 1e-9
    assert abs(out["context"]["vae_ratio_F1"][0] - 0.86) < 1e-9


def test_consistent_lighting_followed_less_and_no_mismatch(tmp_path, capsys):
    out = read2(tmp_path, capsys, {"_dim": -0.1, "_odim": -0.1, "_odim_dim": -0.2}, -0.1)
    assert out["L"] == "sensitive" and abs(out["Lc"][0] + 0.2) < 1e-9
    assert out["mismatch"] == "no mismatch effect" and abs(out["M"][0]) < 1e-9


def test_sem2a_repro_fails_when_the_dimmed_future_differs_from_sem1(tmp_path, capsys):
    out = read2(tmp_path, capsys, {"_dim": -0.1, "_odim": -0.1, "_odim_dim": 0.0}, -0.2)
    assert not out["repro"]["pass"] and "Lc" not in out
