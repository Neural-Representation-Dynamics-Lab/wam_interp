"""TM1 and TM2: clip timing and reader known answers on planted data."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tm_read as R  # noqa: E402
import sem1_scripted_edits as E  # noqa: E402
import tm_scripted as S  # noqa: E402

T = np.arange(13.0)


def test_timing_clips_share_frame_0_and_the_last_frame():
    clip = {"agentview": np.arange(13)[:, None, None, None] * np.ones((13, 2, 2, 3), np.uint8)}
    got = {s: S.frames(clip, s)["agentview"][:, 0, 0, 0].tolist() for s in S.TIMING}
    assert got[""] == list(range(13))
    assert got["_early"] == [0, 2, 4, 6, 8, 10, 12, 12, 12, 12, 12, 12, 12]
    assert got["_late"] == [0, 0, 0, 0, 0, 0, 0, 2, 4, 6, 8, 10, 12]


def plant(tmp_path, profiles, gain=0.8, tasks=8, per_task=4, h=12):
    """profiles[suffix](t) -> executed share of the scripted separation at step t (before gain); h control steps."""
    rows = []
    rng = np.random.default_rng(0)
    steps = np.arange(h + 1.0)
    for task in range(tasks):
        for i in range(per_task):
            scripted = steps / h * 0.1  # B moves +0.1 by step h, A -0.0
            row = {"unit": f"task{task}_state{i}", "base_task": task, "labels": ["a", "b"],
                   "approach": {"a": {"target_xy_separation_m": 0.2}},
                   "scripted_axis_m": {"a": np.zeros(h + 1).tolist(), "b": scripted.tolist()}, "seeds": {}}
            for seed in ("0", "1"):
                axis = {"native": np.zeros(h + 1).tolist()}
                for s, f in profiles.items():
                    noise = 0.002 * rng.standard_normal(h + 1)
                    axis["a" + s] = np.zeros(h + 1).tolist()
                    axis["b" + s] = (0.1 * gain * np.array([f(t) for t in steps]) + noise).tolist()
                row["seeds"][seed] = {"axis_m": axis}
            rows.append(row)
    rows.append({"unit": "task9_state0", "base_task": 9, "rejected": "planted"})
    (tmp_path / "rows.json").write_text(json.dumps({"rows": rows}))
    return tmp_path


def read(folder, capsys):
    R.main(folder)
    return json.loads(capsys.readouterr().out)


def test_timing_read_when_execution_follows_the_clip_timing(tmp_path, capsys):
    clip = {s: (lambda idx: (lambda t: idx[int(t)] / 12))(S.TIMING[s]) for s in S.TIMING}
    out = read(plant(tmp_path, clip), capsys)
    assert out["gate"] == "follows the scripted future" and out["starts"] == 32 and out["rejected"] == ["task9_state0"]
    assert out["timing"] == "reads timing" and np.isclose(out["tau"][0], 0.8, atol=0.01)  # 0.8 * (1 - 0)
    assert out["early_distance"] == out["late_distance"] == "same distance"


def test_timing_not_read_when_only_the_distance_is_followed(tmp_path, capsys):
    same = {s: (lambda t: t / 12) for s in S.TIMING}
    out = read(plant(tmp_path, same), capsys)
    assert out["timing"] == "timing not read" and abs(out["tau"][0]) < 0.01
    assert out["early_distance"] == out["late_distance"] == "same distance"


def test_distance_difference_and_no_follow_gate(tmp_path, capsys):
    shorter = {"": lambda t: t / 12, "_early": lambda t: t / 12, "_late": lambda t: 0.5 * t / 12}
    out = read(plant(tmp_path, shorter), capsys)
    assert out["late_distance"] == "distance differs" and out["early_distance"] == "same distance"
    (tmp_path / "x").mkdir()
    out = read(plant(tmp_path / "x", {s: (lambda t: 0.0) for s in S.TIMING}), capsys)
    assert out["gate"] == "does not follow" and "tau" not in out


FRAMES = list(range(0, 33, 4))  # Fast-WAM IDM: 9 frames over a 32-step chunk (TM2)


def test_tm2_timing_frames():
    t = E.timing(FRAMES)
    assert t[""] == FRAMES
    assert t["_early"] == [0, 8, 16, 24, 32, 32, 32, 32, 32]
    assert t["_late"] == [0, 0, 0, 0, 0, 8, 16, 24, 32]


def test_tm2_read_on_a_32_step_chunk(tmp_path, capsys):
    clip = {s: (lambda idx: (lambda t: np.interp(t, FRAMES, idx) / 32))(E.timing(FRAMES)[s]) for s in S.TIMING}
    out = read(plant(tmp_path, clip, h=32), capsys)
    assert out["gate"] == "follows the scripted future" and np.isclose(out["G"][0], 0.8, atol=0.01)
    assert out["timing"] == "reads timing" and np.isclose(out["tau"][0], 0.8, atol=0.01)  # at step 16: 1 vs 0
    assert {"sep_early_16", "sep_late_24", "scripted_shown_16"} <= set(out["context"])


def test_tm2_clips_rebuild_the_normal_clip_and_shift_timing():
    from types import SimpleNamespace

    from wam_interp.experiments.simulator_video import paired_camera_clip

    run = (np.arange(33)[:, None, None, None] * np.ones((33, 8, 8, 3))).astype(np.uint8)  # value = control step
    ref = SimpleNamespace(arrays={"agentview": run, "wrist": run})
    ref.clip = paired_camera_clip(run[FRAMES], run[FRAMES])
    out = E.clips({"a": ref}, FRAMES, slow=True, timed=True)
    assert set(out) == {"a", "a_early", "a_late"}
    shown = {k: [int(np.median(f)) for f in v] for k, v in out.items()}
    assert shown["a_early"] == [0, 8, 16, 24, 32, 32, 32, 32, 32] and shown["a_late"] == [0, 0, 0, 0, 0, 8, 16, 24, 32]
    ref.clip = ref.clip[::-1].copy()
    with pytest.raises(RuntimeError, match="normal clip"):
        E.clips({"a": ref}, FRAMES, slow=False, timed=True)
