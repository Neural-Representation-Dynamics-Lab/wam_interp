"""CORR2 capture format end to end, with a fake adapter, imagery and LIBERO env (no simulator, no model)."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from wam_interp.experiments import corr_capture as cc  # noqa: E402
from wam_interp.types import InferenceResult, PreparedObservation  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import corr2_capture as script  # noqa: E402

BDDL = "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket.bddl"
SIZE, WARM = 16, 5  # WARM = PROTOCOL num_steps_wait; the fake env's clock counts warm-up steps too
F = 17
NPZ = {"eef_pos": np.float32, "gripper_qpos": np.float32, "obj_pos": np.float32, "pred": np.bool_,
       "action": np.float32, "sim_state": np.float64, "t0": np.int64, "imag_t": np.int64, "vseed": np.int64,
       "aseed": np.int64, "imag_jpg": object, "real_jpg": object, "rt_jpg": object, "br_c": np.int64,
       "br_vseed": np.int64, "br_aseed": np.int64, "br_imag_jpg": object, "br_real_jpg": object,
       "br_eef_pos": np.float32, "br_gripper_qpos": np.float32, "br_obj_pos": np.float32, "br_pred": np.bool_,
       "fin_imag_t": np.int64, "fin_imag_jpg": object, "fin_real_jpg": object}
JSON = {"model", "suite", "task_id", "bddl_file", "instruction", "init_id", "seed", "replan_steps", "action_horizon",
        "success", "n_steps", "category", "objects", "predicates", "camera", "imagined", "round_trip",
        "dropped_first_chunk", "dropped_last_chunk", "branch"}


class FakeEnv:
    """State [t, eef(3), gripper(2), obj(2x3), extra]; eef follows action[:3]; frames show t only."""
    obj_of_interest = ["can_1", "basket_1"]

    def __init__(self, knobs):
        self.knobs = knobs
        self.env = self
        self.parsed_problem = {"goal_state": [["in", "can_1", "basket_1_region"], ["late", "basket_1"]]}
        self.object_states_dict = {n: SimpleNamespace(get_geom_state=lambda i=i: {"pos": self._obj(i)})
                                   for i, n in enumerate(self.obj_of_interest)}
        self.ignore_done = False

    def _obj(self, i):
        return self.x[6 + 3 * i: 9 + 3 * i] + self.knobs.get("obj", 0.0)

    def _eval_predicate(self, s):
        if s[0] == "in":
            return bool(self.x[1] > self.knobs.get("in_at", 0.05) + self.knobs.get("pred", 0.0))
        return bool(self.x[0] >= self.knobs.get("late_at", 10 ** 6))

    def check_success(self):
        if self.knobs.get("lie"):
            return False
        return all(self._eval_predicate(s) for s in self.parsed_problem["goal_state"])

    def _raw(self):
        frame = np.full((SIZE, SIZE, 3), (int(self.x[0]) * 7 + self.knobs.get("frame", 0)) % 256, np.uint8)
        return {"agentview_image": frame, "robot0_eye_in_hand_image": frame,
                "robot0_eef_pos": self.x[1:4] + self.knobs.get("eef", 0.0), "robot0_eef_quat": np.zeros(4),
                "robot0_gripper_qpos": self.x[4:6] + self.knobs.get("gripper", 0.0)}

    def seed(self, seed):
        pass

    def reset(self):
        self.x = np.zeros(13)

    def set_init_state(self, state):
        return self.regenerate_obs_from_state(state)

    def regenerate_obs_from_state(self, state):
        self.x = np.array(state, np.float64)
        return self._raw()

    def get_sim_state(self):
        return self.x + np.r_[np.zeros(12), self.knobs.get("sim", 0.0)]

    def step(self, action):
        self.x = self.x.copy()
        self.x[0] += 1
        self.x[1:4] += 0.01 * np.asarray(action[:3])
        self.x[4:6] = [0.01 * action[6], -0.01 * action[6]]
        self.x[6:12] += 0.001
        return self._raw(), 0.0, False, {}

    def close(self):
        pass


class FakeAdapter:
    """LingBot-like protocol: 12 actions in the first chunk, 16 after; actions depend on the action seed."""
    name, action_horizon = "fake", 16

    def __init__(self, knobs):
        self.knobs, self.model, self.first, self.last = knobs, SimpleNamespace(device="cpu"), True, None

    def begin_episode(self, observation):
        self.first, self._frames = True, []

    def observe_step(self, observation, action):
        self.first = False
        self._frames.append(observation.cameras["agentview"])

    def inference_defaults(self):
        return {"condition": "video", "num_inference_steps": 1}

    def prepare_observation(self, observation):
        return PreparedObservation(image=observation.cameras["agentview"].copy(), proprio=None,
                                   prompt=observation.instruction)

    def predict_action(self, request, action_seed=None):
        self.last = (request.seed, request.seed if action_seed is None else action_seed)
        self._frames = []  # the queued frames go into the model's cache
        actions = np.zeros((16, 7))
        actions[:, 0] = 0.5 + 0.1 * (self.last[1] % 3) + self.knobs.get("action", 0.0)
        actions[:, 6] = -1
        return InferenceResult(actions=actions)

    def postprocess_actions(self, actions, *, environment):
        return actions[4:] if self.first else actions


class FakeImagery(cc.LingbotImagery):
    """Imagined frame values depend on the step and the video seed; round trips on the step. Frame 0 is the round
    trip at t0; the anchored first chunk has 13 frames. view, finish and the sidecar text are LingBot-VA's."""
    F, offset, fps_mapping = F, list(range(F)), "fake mapping"

    def __init__(self, adapter, knobs, size):
        self.adapter, self.knobs, self.size = adapter, knobs, size

    def reset(self):
        self.recon = []

    def seen(self, request):
        return self.knobs.get("seen", request.observation.image)

    def _encode(self, n):
        for _ in range(n):
            self.recon.append(np.full((self.size, self.size, 3),
                                      (len(self.recon) * 3 + self.knobs.get("recon", 0)) % 256, np.uint8))

    def chunk(self, t0):
        self._encode(t0 + 1 - len(self.recon))
        steps = t0 + np.arange(13 if t0 == 0 else self.F)
        value = (steps * 5 + self.adapter.last[0] % 11 * 20 + self.knobs.get("imag", 0)) % 256
        frames = np.stack([self.recon[t0]] + [np.full((self.size, self.size, 3), v, np.uint8) for v in value[1:]])
        return frames, steps

    def flush(self, frames):
        self._encode(len(frames))


def shows(data, step):
    """The JPEG is the fake env's frame at this policy step."""
    return abs(cc.unjpg(data).mean() - (step + WARM) * 7 % 256) <= 2


def same(a, b):
    return a.shape == b.shape and (list(a) == list(b) if a.dtype == object else
                                   np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))


def fake_camera(env, size):
    return {"name": "agentview", "K": [[10.0, 0, 7.5], [0, 10.0, 7.5], [0, 0, 1]],
            "world_to_cam": np.diag([1.0, -1.0, -1.0, 1.0]).tolist(), "H": size, "W": size, "flip": "vertical"}


def lingbot(knobs):
    """The fake LingBot-VA-like model: adapter, imagery and env class."""
    adapter = FakeAdapter(knobs)
    return adapter, FakeImagery(adapter, knobs, SIZE), FakeEnv


def fake_sim(monkeypatch, make_env):
    """Fakes for what needs the simulator: env creation, the camera and exact snapshots."""
    monkeypatch.setattr(cc, "camera", fake_camera)
    monkeypatch.setattr(script, "create_libero_environment", lambda task, res, seed: make_env())
    monkeypatch.setattr(cc, "snapshot_state", lambda env: env.x.copy())
    monkeypatch.setattr(cc, "restore_state", lambda env, snap: setattr(env, "x", snap.copy()))


def run(tmp_path, monkeypatch, knobs=None, branch=(0, [], []), max_steps=60, name="ep", model="lingbot_va",
        parts=lingbot):
    """One PROTOCOL[model] episode through the script's own episode(); returns the capture, the npz and the json."""
    knobs = knobs or {}
    adapter, imagine, env = parts(knobs)
    fake_sim(monkeypatch, lambda: env(knobs))
    task = SimpleNamespace(language=knobs.get("instruction", "put the can in the basket"), bddl_file=BDDL)
    config = replace(script.LiberoEvalConfig(task_suite_name="libero_10", seed=42, **script.PROTOCOL[model]),
                     max_steps=max_steps)
    state = np.zeros(13)
    state[7] = knobs.get("init", 0.0)
    cap, result, _, _ = script.episode(adapter, imagine, task, 0, 0, state, 42, branch, config)
    meta = {"model": model, "suite": "libero_10", "task_id": 0, "bddl_file": task.bddl_file,
            "instruction": task.language, "init_id": 0, "seed": 42, "replan_steps": config.replan_steps,
            "action_horizon": config.action_horizon, "success": bool(result.success), "n_steps": len(cap.rows),
            "category": "id"}
    stem = tmp_path / name / "episodes" / "libero_10_t00_i00_s42"
    cap.write(stem, meta)
    with np.load(stem.with_suffix(".npz"), allow_pickle=True) as z:
        arrays = {k: z[k] for k in z.files}
    return cap, arrays, json.loads(stem.with_suffix(".json").read_text())


def test_format_end_to_end(tmp_path, monkeypatch):
    cap, z, side = run(tmp_path, monkeypatch)
    assert {k: z[k].dtype for k in z} == {k: np.dtype(v) for k, v in NPZ.items()}
    assert set(side) == JSON and side["branch"] is None and side["category"] == "id"
    T, C, K, P = side["n_steps"], len(z["t0"]), 2, 2
    assert T == 61 and not side["success"] and side["imagined"]["frames_per_chunk"] == F
    assert side["dropped_first_chunk"] and not side["dropped_last_chunk"]
    shapes = {"eef_pos": (T, 3), "gripper_qpos": (T, 2), "obj_pos": (T, K, 3), "pred": (T, P), "action": (T, 7),
              "sim_state": (T, 13), "t0": (C,), "imag_t": (C, F), "vseed": (C,), "aseed": (C,), "imag_jpg": (C * F,),
              "real_jpg": (C * F,), "rt_jpg": (C * F,), "br_c": (0,), "br_vseed": (0,), "br_aseed": (0,),
              "br_imag_jpg": (0,), "br_real_jpg": (0,), "br_eef_pos": (0, F, 3), "br_gripper_qpos": (0, F, 2),
              "br_obj_pos": (0, F, K, 3), "br_pred": (0, F, P), "fin_imag_t": (0,), "fin_imag_jpg": (0,), "fin_real_jpg": (1,)}
    assert {k: z[k].shape for k in z} == shapes
    # chunks at 0 (12 actions, not saved), 12, 28, 44; the last runs to step 60 = T - 1 and is kept
    assert z["t0"].tolist() == [12, 28, 44] and (z["imag_t"] == z["t0"][:, None] + np.arange(F)).all()
    seeds = [c["seed"] for c in cap.chunks[1:]]
    assert z["vseed"].tolist() == z["aseed"].tolist() == seeds and len(set(seeds)) == 3
    assert np.isnan(z["action"][-1]).all() and np.isfinite(z["action"][:-1]).all()
    assert side["objects"] == FakeEnv.obj_of_interest
    assert side["predicates"] == ["(in can_1 basket_1_region)", "(late basket_1)"]
    frames = [r["frame"] for r in cap.rows]
    for i, s in enumerate(z["imag_t"].ravel()):
        c, k = divmod(i, F)
        assert np.abs(cc.unjpg(z["imag_jpg"][i]).astype(int) - cap.chunks[c + 1]["frames"][k]).max() <= 2
        assert np.abs(cc.unjpg(z["real_jpg"][i]).astype(int) - frames[s]).max() <= 2 and shows(z["real_jpg"][i], s)
        assert np.abs(cc.unjpg(z["rt_jpg"][i]).astype(int) - (s * 3 % 256)).max() <= 2  # the round trip of step s
        if k == 0:  # frame 0 is the decoded context frame at t0
            assert z["imag_jpg"][i] == z["rt_jpg"][i]
    np.testing.assert_allclose(z["eef_pos"][1:, 0] - z["eef_pos"][:-1, 0], 0.01 * z["action"][:-1, 0], atol=1e-6)


VARIANT = ("LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate"
           "_table_25")
VARIANT_TEXT = "put the white mug on the left plate and put the yellow and white mug on the right plate table 25"


def run_main(tmp_path, monkeypatch, *args, suite_size=10):
    """script.main() on the fakes, 60 steps; ordinary libero_10 has suite_size tasks, LIBERO-Plus has variant 207
    (Background Textures, as in its pinned task_classification.json)."""
    monkeypatch.setitem(script.PROTOCOL, "lingbot_va", {**script.PROTOCOL["lingbot_va"], "max_steps": 60})
    adapter = FakeAdapter({})
    monkeypatch.setattr(script, "load", lambda model, checkpoint, depth: (adapter, FakeImagery(adapter, {}, SIZE)))
    task = SimpleNamespace(language="put the can in the basket", bddl_file=BDDL)
    monkeypatch.setattr(script, "_get_suite", lambda name: SimpleNamespace(n_tasks=suite_size, get_task=lambda i: task))
    state = np.r_[np.zeros(3), -1.0, np.zeros(9)]  # EEF 1 m in front of the fake camera
    monkeypatch.setattr(script, "initial_states_for_task", lambda suite, i: [state])
    variant = SimpleNamespace(name=VARIANT, language=VARIANT_TEXT, bddl_file=VARIANT + ".bddl")
    plus = SimpleNamespace(n_tasks=2519, get_task={207: variant}.__getitem__)
    records = [{"id": 208, "name": VARIANT, "category": "Background Textures", "difficulty_level": 2}]
    monkeypatch.setattr(script, "identify_benchmark", lambda config: (plus, records, None, None))
    monkeypatch.setattr(script, "initial_states_for_variant", lambda suite, i: [state])
    fake_sim(monkeypatch, lambda: FakeEnv({}))
    monkeypatch.setattr(script, "projection", lambda env, cap, steps: {"summary": {  # re-renders in MuJoCo
        "in_box_frac": 1.0, "median_dist_px": 0.0, "other_flip_in_box_frac": 0.0}})
    monkeypatch.setattr(sys, "argv", ["corr2_capture.py", "--model", "lingbot_va", "--checkpoint", "-", "--inits", "0",
                                      "--seed", "42", "--output-dir", str(tmp_path), "--branch-every", "0",
                                      "--video-seeds", "0", "--action-seeds", "0", *args])
    script.main()
    return {p.name: p for p in (tmp_path / "episodes").iterdir()}


def test_ood_variant_writes_its_suite_id_bddl_and_factor(tmp_path, monkeypatch):
    files = run_main(tmp_path / "ood", monkeypatch, "--variants", "207")
    assert sorted(files) == ["libero_plus_t207_i00_s42.json", "libero_plus_t207_i00_s42.npz"]
    side = json.loads(files["libero_plus_t207_i00_s42.json"].read_text())
    assert set(side) == JSON
    assert {k: side[k] for k in ("suite", "task_id", "bddl_file", "instruction", "init_id", "seed", "category")} == {
        "suite": "libero_plus", "task_id": 207, "bddl_file": VARIANT + ".bddl", "instruction": VARIANT_TEXT,
        "init_id": 0, "seed": 42, "category": "Background Textures"}
    side_id = json.loads(run_main(tmp_path / "id", monkeypatch, "--tasks", "0")["libero_10_t00_i00_s42.json"]
                         .read_text())
    assert {k: side_id[k] for k in ("suite", "task_id", "bddl_file", "category")} == {
        "suite": "libero_10", "task_id": 0, "bddl_file": BDDL, "category": "id"}
    with pytest.raises(RuntimeError, match="LIBERO-Plus"):  # libero_10 of a LIBERO-Plus install is its variants
        run_main(tmp_path / "wrong", monkeypatch, "--tasks", "0", suite_size=2519)


def test_last_chunk_past_the_end_is_dropped(tmp_path, monkeypatch):
    _, z, side = run(tmp_path, monkeypatch, max_steps=50)
    assert side["n_steps"] == 51 and side["dropped_last_chunk"] and z["t0"].tolist() == [12, 28]


SOURCES = {  # knob -> npz keys (and json keys) it must change, and nothing else
    "eef": ({"eef_pos"}, set()),
    "gripper": ({"gripper_qpos"}, set()),
    "obj": ({"obj_pos"}, set()),
    "pred": ({"pred"}, set()),
    "sim": ({"sim_state"}, set()),
    "frame": ({"real_jpg", "fin_real_jpg"}, set()),
    "imag": ({"imag_jpg"}, set()),
    "recon": ({"rt_jpg", "imag_jpg"}, set()),  # imagined frame 0 is the decoded context frame
    "action": ({"action", "eef_pos", "sim_state", "pred"}, set()),
    "init": ({"obj_pos", "sim_state"}, set()),
    "instruction": (set(), {"instruction"}),
    "late_at": ({"pred", "t0", "imag_t", "vseed", "aseed", "imag_jpg", "real_jpg", "rt_jpg", "eef_pos",
                 "gripper_qpos", "obj_pos", "action", "sim_state", "fin_imag_t", "fin_imag_jpg", "fin_real_jpg"},
                {"success", "n_steps", "dropped_last_chunk"}),
}
VALUES = {"eef": 0.1, "gripper": 0.01, "obj": 0.2, "pred": 0.5, "sim": 1.0, "frame": 40, "imag": 40, "recon": 40,
          "action": 0.2, "init": 0.3, "instruction": "put the can in the box", "late_at": 36 + WARM}


@pytest.mark.parametrize("knob", sorted(SOURCES))
def test_every_field_follows_its_source(tmp_path, monkeypatch, knob):
    _, base, base_side = run(tmp_path, monkeypatch, name="base")
    _, z, side = run(tmp_path, monkeypatch, {knob: VALUES[knob]}, name="changed")
    changed = {k for k in NPZ if not same(base[k], z[k])}
    changed_json = {k for k in JSON if base_side[k] != side[k]}
    assert (changed, changed_json) == SOURCES[knob]


def test_success_mid_chunk_drops_that_chunk(tmp_path, monkeypatch):
    _, z, side = run(tmp_path, monkeypatch, {"late_at": 36 + WARM}, max_steps=200)
    assert side["success"] and side["n_steps"] == 37 and z["pred"][-1].all() and not z["pred"][:-1].all(1).any()
    assert side["dropped_last_chunk"] and z["t0"].tolist() == [12]


def test_success_at_a_chunk_end_keeps_it_with_its_round_trip(tmp_path, monkeypatch):
    cap, z, side = run(tmp_path, monkeypatch, {"late_at": 28 + WARM}, max_steps=200)
    assert side["success"] and side["n_steps"] == 29 and not side["dropped_last_chunk"]
    assert z["t0"].tolist() == [12] and len(cap.imagine.recon) == 29


def test_model_input_must_be_the_recorded_frame(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="not the recorded frame"):
        run(tmp_path, monkeypatch, {"seen": np.zeros((SIZE, SIZE, 3), np.uint8)})


def test_success_must_match_the_goal_conjuncts(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="disagrees"):
        run(tmp_path, monkeypatch, {"late_at": 20 + WARM, "lie": True}, max_steps=200)


def test_branches_are_recorded_and_leave_the_main_rollout_unchanged(tmp_path, monkeypatch):
    ref, base, _ = run(tmp_path, monkeypatch, name="plain")
    cap, z, side = run(tmp_path, monkeypatch, branch=(2, [0, 1], [2, 3]), name="branched")
    assert script.main_differs(ref, cap) == []
    assert all(same(base[k], z[k]) for k in NPZ if not k.startswith("br_"))
    B, K, P = 2 * 2 * 2, 2, 2  # saved chunks 0 and 2, two video x two action seeds
    assert side["branch"]["every"] == 2 and z["br_c"].tolist() == [0] * 4 + [2] * 4
    seed = cc.BRANCH_SEED + z["vseed"]  # [C]
    assert z["br_vseed"][:4].tolist() == [seed[0], seed[0], seed[0] + 1, seed[0] + 1]
    assert z["br_aseed"][:4].tolist() == [seed[0] + 2, seed[0] + 3, seed[0] + 2, seed[0] + 3]
    assert z["br_vseed"][4] == seed[2]
    shapes = {"br_imag_jpg": (B * F,), "br_real_jpg": (B * F,), "br_eef_pos": (B, F, 3),
              "br_gripper_qpos": (B, F, 2), "br_obj_pos": (B, F, K, 3), "br_pred": (B, F, P)}
    assert {k: z[k].shape for k in shapes} == shapes


def test_branch_rows_start_at_the_main_state_and_follow_their_actions(tmp_path, monkeypatch):
    cap, z, _ = run(tmp_path, monkeypatch, branch=(1, [0], [1, 2]))
    assert z["br_c"].tolist() == [0, 0, 1, 1, 2, 2]
    for b, c in enumerate(z["br_c"]):
        t0 = z["t0"][c]
        assert np.array_equal(z["br_eef_pos"][b, 0], z["eef_pos"][t0])
        np.testing.assert_allclose(np.diff(z["br_eef_pos"][b, :, 0]), 0.01 * cap.branches[b]["actions"][:, 0],
                                   atol=1e-6)
        for k, s in enumerate(z["imag_t"][c]):
            assert shows(z["br_real_jpg"][b * F + k], s)
        assert z["br_imag_jpg"][b * F] == z["imag_jpg"][c * F]  # the shared context frame at t0
    assert not np.array_equal(z["br_eef_pos"][0], z["br_eef_pos"][1])  # the action seed matters
    assert z["br_imag_jpg"][F + 1] == z["br_imag_jpg"][1]  # the video seed alone sets the imagined frames


def test_projection_convention():
    cam = {"K": [[100.0, 0, 63.5], [0, 100.0, 63.5], [0, 0, 1]], "world_to_cam": np.eye(4).tolist(), "H": 128,
           "W": 128, "flip": "none"}
    up = np.array([[0.0, -0.1, 1.0]])  # camera y points down, so this point is above the optical axis
    np.testing.assert_allclose(cc.project(cam, np.array([[0.0, 0, 1]])), [[63.5, 63.5]])
    np.testing.assert_allclose(cc.project(cam, up), [[63.5, 53.5]])
    np.testing.assert_allclose(cc.project({**cam, "flip": "vertical"}, up), [[63.5, 73.5]])


def tiny_vae():
    from diffusers import AutoencoderKLWan

    torch.manual_seed(0)
    return AutoencoderKLWan(base_dim=8, decoder_base_dim=8, z_dim=4, dim_mult=[1, 2, 2, 2], num_res_blocks=1,
                            temperal_downsample=[False, True, True], is_residual=True, in_channels=12,
                            out_channels=12, patch_size=2, latents_mean=[0.1, 0.2, 0.3, 0.4],
                            latents_std=[1.0, 2.0, 0.5, 1.5], scale_factor_spatial=16).eval()


class TinyRuntime:
    """encode_frames returns fixed latents per call; infer_chunk returns a prediction whose latent 0 is the anchor."""

    def __init__(self, vae, real):
        self.vae, self.device, self.frame_st_id = vae, torch.device("cpu"), 0
        self.config = SimpleNamespace(obs_cam_keys=["a", "b"])
        self.real, self.anchor = real, real[0]

    def encode_frames(self, frames):
        return self.real[len(frames) // 4]  # 1 frame -> anchor, 12 -> 3 latents, 16 -> 4

    def infer_chunk(self, init_frames=None, generator=None, num_inference_steps=None, action_generator=None):
        if self.frame_st_id == 0:
            self.encode_frames(init_frames)
        pred = torch.randn(1, 4, 4, 2, 4, generator=generator)
        if self.frame_st_id == 0:
            pred[:, :, :1] = self.anchor
        return None, pred


def test_streaming_decode_matches_the_full_causal_decode_and_maps_steps():
    pytest.importorskip("diffusers")
    vae = tiny_vae()
    g = torch.Generator().manual_seed(1)
    real = {0: torch.randn(1, 4, 1, 2, 4, generator=g), 3: torch.randn(1, 4, 3, 2, 4, generator=g),
            4: torch.randn(1, 4, 4, 2, 4, generator=g)}
    rt = TinyRuntime(vae, real)
    im = cc.LingbotImagery(rt)
    im.reset()
    preds = []
    for t0, encode in ((0, None), (12, 12), (28, 16)):
        if encode:
            rt.encode_frames([None] * encode)
            rt.frame_st_id += 1
        for seed in (5, 6):  # a repeat prediction at the same state, as branches make
            _, pred = rt.infer_chunk([None], generator=torch.Generator().manual_seed(seed))
            frames, steps = im.chunk(t0)
        preds.append(pred)
        assert steps.tolist() == list(range(t0, t0 + (13 if t0 == 0 else 17)))
        assert len(im.recon) == t0 + 1
        # Known answer: the same latents decoded in one causal pass by diffusers; frame 0 is the context at t0.
        history = [real[0]] + ([real[3]] if t0 >= 12 else []) + ([real[4]] if t0 >= 28 else [])
        rgb = full_decode(vae, history + [pred if t0 else pred[:, :, 1:]])
        assert np.abs(frames.astype(int) - rgb[steps].astype(int)).max() <= 1
        assert np.abs(np.stack(im.recon).astype(int) - rgb[:t0 + 1].astype(int)).max() <= 1
    im.flush([None] * 16)  # the last chunk's executed frames, encoded after the episode
    rgb = full_decode(vae, [real[0], real[3], real[4], real[4]])
    assert len(im.recon) == 45 and np.abs(np.stack(im.recon).astype(int) - rgb.astype(int)).max() <= 1


def full_decode(vae, latents):
    """Normalized latents [1, 4, n, 2, 4] -> agentview frames [1 + 4 (n - 1), 32, 32, 3] in env orientation."""
    z = torch.cat(latents, 2)[..., :2] * torch.tensor([1.0, 2.0, 0.5, 1.5]).view(1, 4, 1, 1, 1) + torch.tensor(
        [0.1, 0.2, 0.3, 0.4]).view(1, 4, 1, 1, 1)
    with torch.no_grad():
        video = vae.decode(z).sample[0]  # [3, frames, 32, 32]
    return ((video.float() + 1) * 127.5).round().byte().permute(1, 2, 3, 0).flip(1).numpy()


@pytest.mark.parametrize("stop", [28, 29, 30, 31, 32, 43])
def test_separate_terminal_control(tmp_path, monkeypatch, stop):
    cap, before, _ = run(tmp_path, monkeypatch, {"late_at": stop + WARM})
    path = tmp_path / "terminal_rt" / "ep.jpg"
    info = script.terminal_control(cap, path)
    assert info == {"step": stop, "post_episode_frames": stop - 28, "repeated_final_frames": (-stop) % 4}
    assert abs(cc.unjpg(path.read_bytes()).mean() - stop * 3) <= 2
    assert all(same(a, before[key]) for key, a in cap.arrays().items())


def test_the_final_chunk_keeps_its_imagined_frames(tmp_path, monkeypatch):
    """The chunk cut off by the episode's end (where a success ends it) is not a saved chunk, but its imagined frames
    are kept with their steps, past T - 1."""
    cap, z, side = run(tmp_path, monkeypatch, {"late_at": VALUES["late_at"]})
    last = cap.chunks[-1]
    assert side["success"] and side["dropped_last_chunk"] and last["steps"][-1] > side["n_steps"] - 1
    assert z["fin_imag_t"].tolist() == list(last["steps"]) and len(z["fin_imag_jpg"]) == F
    assert list(z["fin_imag_jpg"]) == [cc.jpg(f) for f in last["frames"]]
    assert z["fin_imag_t"][0] > z["t0"][-1]  # not a saved chunk
    assert list(z["fin_real_jpg"]) == [cc.jpg(cap.rows[-1]["frame"])] and z["pred"][-1].all()  # the success state
