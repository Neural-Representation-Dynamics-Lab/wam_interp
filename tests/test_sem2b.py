"""SEM2b edits, render gates and read: known answers on synthetic inputs."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sem2b_render_check as C  # noqa: E402
from wam_interp.experiments.simulator_edits import dilate, mirror, patch, reach, restore, tint  # noqa: E402


def test_tint_changes_only_the_mask():
    rgb = np.full((4, 6, 3), 201, np.uint8)
    mask = np.zeros((4, 6), bool)
    mask[1, 2] = True
    out = tint(rgb, mask, (1.0, 0.6, 0.6))
    assert out[1, 2].tolist() == [201, 121, 121]  # 120.6 rounds up
    assert (out[~mask] == 201).all() and (rgb == 201).all()


def test_patch_is_equal_area_mirrored_and_in_the_scene():
    arm = np.zeros((10, 20), bool)
    arm[2:5, 1:4] = True  # 9 px, centroid (3, 2) -> mirror (3, 17)
    scene = ~arm
    scene[:, 10] = False  # a seam the patch must not use
    center = mirror(arm)
    assert center == (3.0, 17.0)
    out = patch(scene, arm, center)
    assert out.sum() == 9 and not (out & ~scene).any()
    ys, xs = np.nonzero(out)
    assert abs(ys.mean() - 3) < 0.5 and abs(xs.mean() - 17) < 0.5
    assert patch(scene, np.zeros_like(arm), center).sum() == 0


def test_dilate_grows_by_one_pixel_including_diagonals():
    m = np.zeros((2, 5, 5), bool)
    m[1, 2, 2] = True
    d = dilate(m)
    assert not d[0].any() and d[1].sum() == 9 and d[1, 1:4, 1:4].all()


def test_reach_is_the_chebyshev_distance_of_the_farthest_change():
    mask = np.zeros((9, 9), bool)
    mask[4, 4] = True
    changed = np.zeros((2, 9, 9), bool)
    assert reach(changed, mask) == 0
    changed[1, 4, 6] = True  # 2 px right
    assert reach(changed, mask) == 2
    changed[0, 0, 0] = True  # 4 px diagonal
    assert reach(changed, mask) == 4 and reach(changed, mask, limit=3) == 4


def test_restore_keeps_object_and_edge_changes_and_undoes_far_robot_changes():
    native = np.zeros((2, 8, 8, 3), np.uint8)
    obj = np.zeros((2, 8, 8), bool)
    obj[1, 2, 2] = True  # the object in frame 1 only; its 1-px edge is rows / cols 1-3
    robot = np.zeros((2, 8, 8), bool)
    robot[:, 3, 3] = robot[:, 6, 6] = True
    removed = native.copy()
    removed[1, 2, 2] = removed[:, 3, 3] = removed[0, 6, 6] = 9
    out, restored = restore(native, removed, robot, obj)
    assert out[1, 2, 2, 0] == 9 and (out[:, 3, 3] == 9).all()  # the object and its robot edge change
    assert (out[0, 6, 6] == 0).all() and restored.sum() == 1 and restored[0, 6, 6]


def test_patch_stays_put_when_the_arm_moves():
    arm0, arm1 = np.zeros((10, 20), bool), np.zeros((10, 20), bool)
    arm0[2:5, 1:4] = True
    arm1[2:5, 5:8] = True  # moved right by 4 px, same area
    center = mirror(arm0)
    p0, p1 = patch(~arm0, arm0, center), patch(~arm1, arm1, center)
    assert np.array_equal(p0, p1)


def edits(object_px0=50, robot_changed=0, ctrl_offset=0, overlap=0):
    cam = {"object_px": {"a": [object_px0] + [40] * 32, "b": [60] * 33},
           "removed_changed_px": {"a": [55] * 33, "b": [70] * 33},
           "robot_changed_outside_object": {"a": robot_changed + 5, "b": 0},  # edge pixels: not gated
           "robot_changed_outside_object_1px": {"a": 2, "b": 0},  # raw render leak: restored, not gated
           "robot_changed_max_dist_px": {"a": 8, "b": 1},
           "robot_restored_px": {"a": 2, "b": 0}, "robot_restored_max_abs": {"a": 3, "b": 0},
           "robot_changed_after_restore_1px": {"a": robot_changed, "b": 0},
           "arm_px": [500] * 33, "ctrl_px": [500 - ctrl_offset] + [500] * 32, "ctrl_overlap": overlap}
    return {"a": {"agentview": cam, "wrist": cam}, "b": {"agentview": cam, "wrist": cam}}


def write(tmp, rows):
    for i, r in enumerate(rows):
        (tmp / f"u{i}").mkdir()
        (tmp / f"u{i}" / "edits.json").write_text(json.dumps(r))


def test_gates_pass_on_clean_edits(tmp_path):
    write(tmp_path, [edits() for _ in range(10)])
    g = C.gates(tmp_path)
    assert g["pass"] and g["starts"] == 10 and g["object_visible_frac"] == 1.0 and g["ctrl_equal_frac"] == 1.0


def test_gates_fail_on_each_planted_fault(tmp_path):
    cases = {"hidden": [edits(object_px0=10)] * 2 + [edits()] * 8,  # 2 of 20 objects hidden: 0.9 is the floor
             "robot": [edits(robot_changed=3)] + [edits()] * 9,
             "ctrl": [edits(ctrl_offset=1)] * 10,  # 1 of 33 frames unequal: 0.97 < 0.99
             "overlap": [edits(overlap=1)] + [edits()] * 9}
    results = {}
    for name, rows in cases.items():
        d = tmp_path / name
        d.mkdir()
        write(d, rows)
        results[name] = C.gates(d)
    assert results["hidden"]["object_visible_frac"] == 0.9 and results["hidden"]["pass"]
    for name in ("robot", "ctrl", "overlap"):
        assert not results[name]["pass"], name
    d = tmp_path / "hidden3"
    d.mkdir()
    write(d, [edits(object_px0=10)] * 3 + [edits()] * 7)
    assert not C.gates(d)["pass"]


# Read (scripts/sem2b_read.py), planted on E7's real ID rows
import copy  # noqa: E402

import sem2b_read as R  # noqa: E402

E7_ROWS = ROOT / "experiment_results/fastwam_e7_scripted_future/id/rows.json"
SUFFIXES = [f"_{c}{x}" for x in "TOac" for c in ("O0F1", "O1F0", "O1F1")]


def planted(tmp_path, cells, ratio=0.8, drop=0):
    """E7's rows with every SEM2b cell: shift(B + suffix) = shift(B) + cells.get(suffix, 0) * separation (A unchanged);
    encoded futures with z(B_O0F1x) - z(A_O0F1x) = ratio * (z(B) - z(A)) on latent frames 1+."""
    rng = np.random.default_rng(3)
    rows = [r for r in copy.deepcopy(json.loads(E7_ROWS.read_text())["rows"]) if "rejected" not in r][drop:]
    for row in rows:
        a, b = row["labels"]
        sep = row["approach"][a]["target_xy_separation_m"]
        (tmp_path / row["unit"]).mkdir()
        for k, seed in row["seeds"].items():
            x = seed["axis_shift_m"]
            for s in SUFFIXES:
                x[a + s], x[b + s] = x[a], x[b] + cells.get(s, 0.0) * sep
            seed["endpoint_m"] = {n: [v, 0.0, 0.9] for n, v in x.items()}
            za, diff = rng.standard_normal((1, 4, 3, 2, 2)), rng.standard_normal((1, 4, 3, 2, 2))
            z = {"": (za, za + diff)}
            for s in SUFFIXES:
                zs = rng.standard_normal((1, 4, 3, 2, 2))
                z[s] = (zs, zs + ratio * diff)
            np.savez(tmp_path / row["unit"] / f"seed_{k}.npz",
                     **{f"{lab}{s}_future": pair[i] for s, pair in z.items() for i, lab in enumerate((a, b))})
    (tmp_path / "rows.json").write_text(json.dumps({"rows": rows}))


def read(tmp_path, capsys, cells, drop=0):
    planted(tmp_path, cells, drop=drop)
    R.main(tmp_path, E7_ROWS)
    return json.loads(capsys.readouterr().out)


def test_needs_the_target_when_absent_from_present_and_future(tmp_path, capsys):
    out = read(tmp_path, capsys, {"_O1F1T": -0.3})
    assert out["repro"]["pass"] and out["starts"] == 32
    assert out["N1"]["C_verdict"] == "needs the target" and abs(out["N1"]["C"][0] + 0.3) < 1e-9
    assert out["N1"]["M_verdict"] == "followed more" and abs(out["N1"]["M"][0] - 0.15) < 1e-9
    assert out["N2"]["C_verdict"] == "ignores arm colour" and out["N2"]["M_verdict"] == "no mismatch effect"
    assert abs(out["context"]["vae_ratio_O0F1a"][0] - 0.8) < 1e-9


def test_arm_colour_mismatch_is_followed_less_net_of_the_control(tmp_path, capsys):
    cells = {"_O0F1a": -0.15, "_O1F0a": -0.15, "_O0F1c": -0.05, "_O1F0c": -0.05}
    out = read(tmp_path, capsys, cells)
    assert out["N2"]["M_verdict"] == "followed less" and abs(out["N2"]["M"][0] + 0.1) < 1e-9
    assert out["N2"]["C_verdict"] == "ignores arm colour" and abs(out["N2"]["C"][0]) < 1e-12
    assert out["N1"]["C_verdict"] == "follows without the target"
    assert abs(out["context"]["dF_a"][0] + 0.15) < 1e-9


def test_repro_fails_on_other_starts(tmp_path, capsys):
    out = read(tmp_path, capsys, {}, drop=1)
    assert not out["repro"]["pass"] and "N1" not in out
