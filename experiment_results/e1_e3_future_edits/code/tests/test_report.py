"""The smoke report's pass and fail rules, on made-up results, and the frozen lists of the full run."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from e1e3 import common, report

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.delenv("E1E3_TINY", raising=False)
    monkeypatch.setattr(report, "WORK", tmp_path)
    proto = common.protocol()
    known = proto["follow"]["reference_fastwam_executed_separation_m"]
    rng = np.random.default_rng(0)
    for model, score in (("fastwam", 0.77), ("lingbot_va", 0.81), ("openwam", 0.70)):
        for name in proto["follow"]["starts"]:
            row = {"unit": name, "task": int(name[1]), "follow": score + rng.normal(0, 0.02),
                   "separation_m": [known[name]["0"], known[name]["1"]], "seconds": [2.0, 1.0, 1.0],
                   "gpu_memory_gb": 25.0, "checks": {"repeat": [True], "put_back": [True], "anchor_error": [0.0, 0.001]}}
            if model == "lingbot_va" and name == "t0_s0":
                row["two_chunks"] = {"follow": 0.8, "put_back_second": True}
            common.write_json(tmp_path / "results/gate" / model / f"{name}.json", row)
        for name in proto["edits"]["smoke_cells"]:
            common.write_json(tmp_path / "results/smoke_cells" / model / f"{name}.json", {
                "unit": name, "clip_start": {"a": {"error": 0.01, "match": True}, "b": {"error": 2.0, "match": False}},
                "response": {"shown_cm": 3.0, "coherent_cm": 2.0, "target_cm": 0.1, "arm_cm": 1.9,
                             "table_mean_path_cm": 0.2}, "latent_change": {"T1A1": 0.1, "table": 0.2}})
        for i in range(proto["gates"][f"{model}_episodes"]):
            common.write_json(tmp_path / "results/baseline" / model / f"t{i % 10}_s{i // 10}.json", {
                "task": i % 10, "trial": i // 10, "success": i != 3, "seconds": 30.0, "model_seconds": 20.0,
                "steps": 250})
    for name in proto["edits"]["smoke"]:
        common.write_npz(tmp_path / "scenes/smoke" / f"{name}.npz", {"meta": np.array(json.dumps({
            "unit": name, "task": int(name[1]), "valid": True,
            "report": {"problems": [], "end_point_shift_m": {"both": 0.03}}}))})
    return tmp_path


def verdict(folder):
    with pytest.raises(SystemExit) as stop:
        report.main()
    text = (folder / "smoke_report.txt").read_text().strip().splitlines()
    return text[-1], stop.value.code


def change(folder, pattern, edit):
    for path in folder.glob(pattern):
        row = json.loads(path.read_text())
        edit(row)
        path.write_text(json.dumps(row))


def test_pass(work):
    assert verdict(work) == ("SMOKE TEST: PASS", 0)


@pytest.mark.parametrize("pattern, edit, key", [
    ("results/gate/fastwam/*.json", lambda r: r.update(follow=r["follow"] - 0.07), "fastwam_follow"),
    ("results/gate/lingbot_va/*.json", lambda r: r.update(follow=r["follow"] + 0.07), "lingbot_va_follow"),
    ("results/gate/openwam/t1_s1.json", lambda r: r["checks"].update(put_back=[False]), "openwam_exact"),
    ("results/gate/fastwam/t1_s1.json", lambda r: r["checks"].update(repeat=[False]), "fastwam_exact"),
    ("results/gate/lingbot_va/t0_s0.json", lambda r: r["two_chunks"].update(put_back_second=False), "lingbot_va_exact"),
    ("results/gate/fastwam/t1_s1.json", lambda r: r.update(skipped="scripted reach not valid"), "fastwam_follow"),
    ("results/baseline/fastwam/t[0-5]_s0.json", lambda r: r.update(success=False), "fastwam_success"),
    ("results/baseline/lingbot_va/t[0-3]_s0.json", lambda r: r.update(success=False), "lingbot_va_success"),
    ("results/smoke_cells/openwam/t0_s0.json", lambda r: r["clip_start"]["b"].update(error=0.015), "openwam_cells"),
])
def test_fail(work, pattern, edit, key):
    change(work, pattern, edit)
    assert verdict(work) == (f"SMOKE TEST: FAIL ({key})", 1)


def test_openwam_is_dropped_alone(work):
    change(work, "results/gate/openwam/*.json", lambda r: r.update(follow=r["follow"] - 0.3))
    text, code = verdict(work)
    assert text.startswith("SMOKE TEST: PASS, without OpenWAM") and code == 0


def test_unfinished(work):
    (work / "results/gate/openwam/t0_s0.json").unlink()
    assert verdict(work) == ("SMOKE TEST: NOT FINISHED (openwam_follow)", 2)


def test_edit_problems(work):
    path = work / "scenes/smoke/t0_s0.npz"
    with np.load(path) as data:
        meta = json.loads(str(data["meta"]))
    meta["report"]["problems"] = ["tinting the table changes pixels elsewhere"]
    common.write_npz(path, {"meta": np.array(json.dumps(meta))})
    assert verdict(work) == ("SMOKE TEST: FAIL (edits)", 1)


# --- the full run ------------------------------------------------------------------------------------------------------
def test_strengths_reach_the_wanted_size():
    from e1e3.calibrate import choose

    curve = [(0.2, 0.1), (0.4, 0.3), (0.8, 0.5)]
    assert choose(curve, 0.05, 0.8) == pytest.approx(0.1)
    assert choose(curve, 0.2, 0.8) == pytest.approx(0.3)
    assert choose(curve, 0.4, 0.8) == pytest.approx(0.6)
    assert choose(curve, 0.9, 0.8) == 0.8  # out of reach
    assert choose([(0.2, 0.0), (0.4, 0.0), (0.8, 0.4)], 0.2, 0.8) == pytest.approx(0.6)  # nothing shows below 0.4


def test_strengths_of_every_task(tmp_path, monkeypatch):
    """Each task gets the strengths at which a tint or dimming changes the video as much as its own moved target."""
    from e1e3 import calibrate, clips

    monkeypatch.delenv("E1E3_TINY", raising=False)
    monkeypatch.setattr(clips, "WORK", tmp_path)
    proto = common.protocol()
    steps = proto["full"]["calibration_strengths"]
    rows = []
    for name in proto["full"]["calibration"]:
        task = int(name[1])
        size = {f"{key}:{s}": s * gain for key, gain in (("table", 1.0), ("wall", 0.5), ("light", 0.1)) for s in steps}
        rows.append({"task": task, "sizes": {**size, **({} if task in (2, 8) else {"target": 0.1 + 0.02 * task})}})
    out = calibrate.freeze(proto, "fastwam", rows)
    assert sorted(out, key=int) == [str(t) for t in range(10)]
    for task in range(10):
        wanted = np.mean([0.1 + 0.02 * t for t in range(10) if t not in (2, 8)]) if task in (2, 8) else 0.1 + 0.02 * task
        row = out[str(task)]
        assert row["table"]["strength"] == pytest.approx(wanted, abs=1e-3) and row["table"]["ratio"] == pytest.approx(1, abs=0.02)
        assert row["wall"]["strength"] == pytest.approx(2 * wanted, abs=1e-3)
        assert row["light"]["strength"] == 0.8 and row["light"]["ratio"] == pytest.approx(0.08 / wanted, abs=0.01)
    common.write_json(tmp_path / "results/strengths/fastwam.json", out)
    assert clips.strengths_of("fastwam", 0) == {k: out["0"][k]["strength"] for k in ("table", "wall", "light")}
    with pytest.raises(SystemExit):
        calibrate.freeze(proto, "fastwam", [r for r in rows if r["task"] != 5])


def test_frozen_lists():
    """The lists of starts and episodes fit the protocol: calibration and tests never share a start."""
    proto = json.loads((ROOT / "protocol.json").read_text())
    full = {**proto["full"], **json.loads((ROOT / "starts.json").read_text())}
    split = lambda name: tuple(int(x) for x in name[1:].split("_s"))
    assert all(split(n)[1] < 5 for n in full["calibration"]) and {split(n)[0] for n in full["calibration"]} == set(range(10))
    for stage in ("cells", "competence", "grasp"):
        for model, names in full[stage].items():
            assert len(set(names)) == len(names) and set(names) <= set(full["starts"]), (stage, model)
            assert all(split(n)[1] >= 5 and str(split(n)[0]) in proto["targets"] for n in names)
            assert stage == "grasp" or set(names) <= set(full["cells"][model])
    most = {m: max(Counter(split(n)[0] for n in names).values()) for m, names in full["cells"].items()}
    assert most == {"fastwam": 20, "openwam": 20, "lingbot_va": 10}
    assert all("mug" in proto["targets"][str(split(n)[0])] for names in full["grasp"].values() for n in names)
    for model, rows in full["success_episodes"].items():
        assert len({r["name"] for r in rows}) == len(rows) and all(r["side"] in (1, -1) for r in rows)
        assert all(r["trial"] >= 5 for r in rows if "variant" not in r)
        assert all(full["variants"][str(r["variant"])]["task"] == r["task"] for r in rows if "variant" in r)
    counts = Counter(("variant" in r, r["seed"]) for r in full["success_episodes"]["fastwam"])
    assert counts == {(False, 42): 200, (True, 42): 140, (True, 43): 140}
    assert Counter("variant" in r for r in full["success_episodes"]["lingbot_va"]) == {False: 100}
    extra = full["extra"]
    assert sorted(full["cells"]["lingbot_va"] + extra["cells"]["lingbot_va"]) == sorted(full["cells"]["fastwam"])
    for model in ("lingbot_va", "openwam"):
        assert sorted(full["competence"][model] + extra["competence"][model]) == sorted(full["competence"]["fastwam"])
    assert Counter("variant" in r for r in full["success_episodes"]["lingbot_va"] + extra["success_episodes"]["lingbot_va"]) == {
        False: 200}
    side = Counter(r["side"] for r in full["success_episodes"]["fastwam"])
    assert abs(side[1] - side[-1]) < 60  # the arm drifts to both sides about equally often
