"""LB1 clip variants and read: known answers planted on E7's real ID rows."""
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import lb_read as R  # noqa: E402
import lb_scripted as L  # noqa: E402

E7_ROWS = ROOT / "experiment_results/fastwam_e7_scripted_future/id/rows.json"


def test_clip_variants():
    steps = np.arange(13, dtype=np.uint8)[:, None, None, None] * 10 + 1  # frame value = 10 * control step + 1
    rgb = {"agentview": np.broadcast_to(steps, (13, 4, 4, 3)).copy(), "wrist": np.broadcast_to(steps, (13, 2, 2, 3)).copy()}
    before = copy.deepcopy(rgb)
    v = {s: L.frames(rgb, s)["agentview"][:, 0, 0, 0].tolist() for s in L.CLIPS}
    native = [10 * s + 1 for s in range(13)]
    assert v[""] == native
    assert v["_slow"] == [10 * (s // 2) + 1 for s in range(13)]
    assert v["_dim"] == [1] + [round(x / 2) for x in native[1:]]
    assert v["_odim"] == [round(0.5)] + native[1:]
    assert v["_odim_dim"] == [round(x / 2) for x in native]
    assert all(np.array_equal(rgb[c], before[c]) for c in rgb)


def planted(follow, slow=None, mismatch=0.0, light=0.0, tiny=()):
    """E7's used rows as LB1 rows: scripted runs 0.5 of the separation apart along the axis; each cell's executed
    shift = follow (+ edits) of that, split between A and B; per-start noise keeps the intervals finite."""
    rng = np.random.default_rng(1)
    rows = copy.deepcopy(json.loads(E7_ROWS.read_text())["rows"])
    for row in rows:
        if "rejected" in row:
            continue
        a, b = row["labels"]
        sep = row["approach"][a]["target_xy_separation_m"]
        share = 0.1 if row["unit"] in tiny else 0.5
        row["scripted_shift_m"] = {a: -share * sep / 2, b: share * sep / 2}
        f = {"": follow, "_slow": follow if slow is None else slow, "_dim": follow + mismatch,
             "_odim": follow + mismatch + light, "_odim_dim": follow + light}
        for seed in row["seeds"].values():
            e = rng.normal(0, 0.01)
            x = {"native": 0.0, "native_odim": 0.0}
            for s, v in f.items():
                x[a + s], x[b + s] = -(v + e) * share * sep / 2, (v + e) * share * sep / 2
            seed["axis_shift_m"] = x
            seed["endpoint_m"] = {n: [v, 0.0, 0.9] for n, v in x.items()}
    return {"rows": rows}


def read(tmp_path, capsys, rows):
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    R.main(tmp_path)
    return json.loads(capsys.readouterr().out)


def test_follows_with_mismatch_and_slow_effects(tmp_path, capsys):
    out = read(tmp_path, capsys, planted(0.6, slow=0.3, mismatch=-0.2))
    assert out["starts"] == 32 and not out["excluded_small_scripted"]
    assert out["gate"] == "follows the scripted future" and abs(out["P"][0] - 0.6) < 0.01
    assert out["T"] == "slowed video followed less" and abs(out["dT"][0] - 0.3) < 1e-9
    assert out["mismatch"] == "followed less" and abs(out["M"][0] + 0.2) < 1e-9
    assert out["L"] == "ignores consistent lighting" and abs(out["Lc"][0]) < 1e-9
    assert abs(out["context"]["toward_share"][0] - 0.3) < 0.01


def test_lighting_effect(tmp_path, capsys):
    out = read(tmp_path, capsys, planted(0.6, light=-0.2))
    assert out["L"] == "sensitive" and out["mismatch"] == "no mismatch effect" and out["T"] == "speed not read"


def test_no_follow_stops_at_the_gate(tmp_path, capsys):
    out = read(tmp_path, capsys, planted(0.0))
    assert out["gate"] == "does not follow" and "M" not in out and "Lc" not in out


def test_small_scripted_runs_are_excluded(tmp_path, capsys):
    used = [r["unit"] for r in json.loads(E7_ROWS.read_text())["rows"] if "rejected" not in r]
    out = read(tmp_path, capsys, planted(0.6, tiny=used[:2]))
    assert out["excluded_small_scripted"] == used[:2] and out["starts"] == 30
