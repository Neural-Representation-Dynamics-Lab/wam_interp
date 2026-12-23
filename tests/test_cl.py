"""CL1: clip offsets, source lookup, the timed policy's wiring and the reader's known answers on planted runs."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cl_read as R  # noqa: E402
import cl_timing as C  # noqa: E402


def test_offsets_match_the_rescue_clip_and_tm2_early():
    assert C.offsets("normal") == (0, 4, 8, 12, 16, 20, 24, 28, 32)
    assert C.offsets("early") == (0, 8, 16, 24, 32, 32, 32, 32, 32)
    assert C.frames(100, C.offsets("early"), 120) == [100, 108, 116, 119, 119, 119, 119, 119, 119]


def report(d, seed, trials, completed=True, **config):
    d.mkdir(parents=True, exist_ok=True)
    (d / "libero_10_original_20261216T000000000000Z.json").write_text(json.dumps(
        {"completed": completed, "config": {"seed": seed, **config}, "trials": trials}))


def trial(task, state, success, steps=300, seed=None):
    return {"task_id": task, "trial_index": state, "initial_state_index": state, "success": success,
            "policy_steps": steps if success else 700, "seed": seed if seed is not None else 1000 * task + state}


def test_sources_keep_successful_episodes_only(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    report(a, 43, [trial(0, 0, True), trial(0, 1, False)])
    report(b, 43, [trial(5, 2, True)])
    for d, name in ((a, "seed43_0_0.npz"), (b, "seed43_5_2.npz")):
        (d / "rollouts").mkdir()
        np.savez(d / "rollouts" / name, states=np.zeros(3))
    assert C.sources([a, b]) == {(0, 0): a / "rollouts" / "seed43_0_0.npz", (5, 2): b / "rollouts" / "seed43_5_2.npz"}
    with pytest.raises(RuntimeError, match="two source runs"):
        C.sources([a, a])
    (b / "rollouts" / "seed43_5_2.npz").unlink()
    with pytest.raises(FileNotFoundError):
        C.sources([b])
    report(tmp_path / "c", 43, [], completed=False)
    with pytest.raises(RuntimeError, match="did not complete"):
        C.sources([tmp_path / "c"])


def sim(body_pos):
    return SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(body_pos=body_pos)))


def test_timed_policy_uses_the_start_source_the_live_placement_and_the_timed_offsets():
    made = {}

    class Source:
        def __init__(self, path, scene, warmup):
            self.states = np.zeros((50, 2))
            made["source"] = (path, warmup, scene.env.env.sim.model.body_pos.copy())  # placement seen when matching
            self.path = path

    class SceneCopy:
        def __init__(self, live, task, resolution, env_seed, episode_seed):
            made["scene"] = (live, task, resolution, env_seed, episode_seed)
            self.env = SimpleNamespace(env=sim(np.zeros((4, 3))))

        def render(self, states):  # the image shows the fixed body's placement
            made["checked"] = self.env.env.sim.model.body_pos.copy()
            img = np.full((8, 8, 3), int(10 * self.env.env.sim.model.body_pos.sum()), dtype=np.uint8)
            return [(img, img)]

    class RescuePolicy:
        def __init__(self, adapter, sources, *, replace_future, base_seed, suite, resolution, warmup):
            self.sources, self.base_seed, self.resolution, self.warmup = sources, base_seed, resolution, warmup
            self.episode = None

        def finish(self):
            made["finished"] = True


    rescue = SimpleNamespace(Source=Source, SceneCopy=SceneCopy, RescuePolicy=RescuePolicy)
    tasks = [(f"task{i}", None) for i in range(10)]
    cls = C.timed_policy_class(rescue, tasks, C.offsets("early"))
    policy = cls(None, {(3, 2): Path("s32.npz")}, replace_future=True, base_seed=47, suite=None, resolution=256, warmup=30)
    live = SimpleNamespace(env=sim(np.full((4, 3), 0.5)))
    policy.start(live, 3, 2)
    from wam_interp.evaluations._libero_rollout import _episode_seed
    assert made["scene"] == (live, "task3", 256, _episode_seed(47, 3, 0), _episode_seed(47, 3, 2))
    assert made["finished"] and "source" not in made  # the source waits for the live reset
    live.env.sim.model.body_pos[1] = 0.7  # the live reset moves a fixed body
    shown = np.full((8, 8, 3), int(10 * live.env.sim.model.body_pos.sum()), dtype=np.uint8)
    policy.check_reset(None, SimpleNamespace(cameras={"agentview": shown, "wrist": shown}))
    assert made["source"][0] == Path("s32.npz") and made["source"][1] == 30
    assert np.array_equal(made["source"][2], live.env.sim.model.body_pos)
    assert np.array_equal(made["checked"], live.env.sim.model.body_pos)
    assert policy.episode.source.frames(40) == [40, 48, 49, 49, 49, 49, 49, 49, 49]
    shown[:5, :4] += 1  # 20 pixels differ: more than RESET_PIXELS
    with pytest.raises(RuntimeError, match="renders the reset state differently"):
        policy.check_reset(None, SimpleNamespace(cameras={"agentview": shown, "wrist": shown}))
    with pytest.raises(KeyError):
        policy.start(live, 3, 3)


def test_cli_rejects_timing_without_the_timed_arm(monkeypatch):
    base = ["cl_timing.py", "--replan-steps", "10", "--tasks", "0", "--seed", "47", "--checkpoint", "c",
            "--dataset-stats", "d", "--output-dir", "o"]
    for extra in (["--arm", "timed"], ["--arm", "source", "--timing", "early"],
                  ["--arm", "timed", "--timing", "early"], ["--arm", "source", "--sources-dir", "s"],
                  ["--arm", "own"], ["--arm", "own", "--timing", "early", "--sources-dir", "s"],
                  ["--arm", "own", "--timing", "early", "--future", "native"],
                  ["--arm", "own", "--timing", "early", "--grip-timing", "early"],
                  ["--arm", "source", "--grip-timing", "early"],
                  ["--arm", "own", "--timing", "normal", "--half-timing", "early"],
                  ["--arm", "own", "--timing", "normal", "--half", "2"],
                  ["--arm", "own", "--timing", "early", "--half-timing", "early", "--half", "2"],
                  ["--arm", "own", "--timing", "normal", "--half-timing", "early", "--half", "2",
                   "--grip-timing", "early"]):
        monkeypatch.setattr(sys, "argv", base + extra)
        with pytest.raises(SystemExit):
            C.main()


def test_cli_keeps_lingbot_to_source_and_own_whole_chunk_timing(monkeypatch):
    base = ["cl_timing.py", "--model", "lingbot_va", "--replan-steps", "16", "--tasks", "0", "--seed", "48",
            "--checkpoint", "c", "--output-dir", "o"]
    for extra in (["--arm", "timed", "--timing", "early", "--sources-dir", "s"], ["--arm", "own", "--timing", "slow"],
                  ["--arm", "own", "--timing", "early", "--dataset-stats", "d"],
                  ["--arm", "own", "--timing", "normal", "--grip-timing", "early"],
                  ["--arm", "own", "--timing", "normal", "--half-timing", "early", "--half", "1"]):
        monkeypatch.setattr(sys, "argv", base + extra)
        with pytest.raises(SystemExit):
            C.main()
    monkeypatch.setattr(sys, "argv", ["cl_timing.py", "--arm", "own", "--timing", "early", "--replan-steps", "32",
                                      "--tasks", "0", "--seed", "48", "--checkpoint", "c", "--output-dir", "o"])
    with pytest.raises(SystemExit):  # Fast-WAM still needs its dataset stats
        C.main()


def plant(tmp_path, outcomes, seed=47, own=False):
    """outcomes: arm -> function (task, state) -> (success, steps); 10 tasks x 5 states, each arm in two runs."""
    dirs = {}
    for arm, (timing, replan) in R.ARMS.items():
        dirs[arm] = []
        for half, tasks in (("a", range(5)), ("b", range(5, 10))):
            trials = []
            for t in tasks:
                for s in range(5):
                    ok, steps = outcomes[arm](t, s)
                    meta = [{"own": {"future_abs_diff": 0.1 * (timing == "early")}} if own else
                            {"rescue": {"source_index": 30 + k * replan, "distance_m": 0.01 + 0.03 * (k % 4 == 0)}}
                            for k in range(steps // replan)]  # keeps the source's pace; every 4th call far
                    trials.append({**trial(t, s, ok), "policy_steps": steps, "inference_metadata": meta})
            d = tmp_path / f"{arm}{half}"
            report(d, seed, trials, replan_steps=replan,
                   run_metadata={"arm": "own", "timing": timing, "future": None} if own else
                   {"arm": "timed", "timing": timing, "future": "rollout"})
            dirs[arm].append(d)
    return {a: R.load_arm(a, ds, own) for a, ds in dirs.items()}


def test_read_finds_a_cost_of_the_stop_at_replan_32_only(tmp_path):
    ok = lambda t, s: (True, 300)  # noqa: E731
    slow = lambda t, s: (False, 700) if s < 2 else (True, 500)  # noqa: E731 - 40% fail, the rest take 5/3 as long
    out = R.read(plant(tmp_path, {"N10": ok, "E10": ok, "N32": ok, "E32": slow}), False, R.SPEC)
    assert out["starts"] == 50 and out["dropped"] == []
    assert out["gate32"] == out["gate10"] == "passed"
    assert np.isclose(out["dS32"][0], -0.4) and out["success32"] == "lower" and out["pace32"] == "slower"
    assert out["both_solved32"] == 30 and np.isclose(out["r32"][0], 5 / 3)  # pace only where both arms succeed
    assert out["mcnemar32"]["normal_only"] == 20 and out["mcnemar32"]["early_only"] == 0
    assert out["mcnemar32"]["p"] < 1e-5 and out["mcnemar10"]["p"] == 1.0
    c = out["calls"]["N10"]
    assert c["progress_median"] == 1.0 and np.isclose(c["match_median_m"], 0.01) and np.isclose(c["far_share"], 8 / 30)  # calls 0, 4, ..., 28 of 30
    assert out["dS10"] == [0.0, 0.0, 0.0] and out["success10"] == "same" and out["pace10"] == "same"
    assert np.isclose(out["r10"][0], 1.0)


def test_read_faster_pace_and_failed_gate(tmp_path):
    fast = lambda t, s: (True, 200)  # noqa: E731
    out = R.read(plant(tmp_path, {"N10": lambda t, s: (True, 300), "E10": fast,
                                  "N32": lambda t, s: (s == 0, 300), "E32": fast}), False, R.SPEC)
    assert out["pace10"] == "faster" and out["success10"] == "same" and np.isclose(out["r10"][0], 2 / 3)
    assert out["gate32"].startswith("failed") and "success32" not in out and "pace32" not in out


def test_read_rejects_mixed_seeds_wrong_arms_and_unpaired_episode_seeds(tmp_path):
    ok = lambda t, s: (True, 300)  # noqa: E731
    arms = plant(tmp_path / "x", dict.fromkeys(R.ARMS, ok))
    arms["E32"][0, 0] = {**arms["E32"][0, 0], "seed": -1}
    with pytest.raises(RuntimeError, match="episode seeds"):
        R.read(arms, False, R.SPEC)
    report(tmp_path / "y", 48, [trial(7, 0, True)], replan_steps=32,
           run_metadata={"arm": "timed", "timing": "early", "future": "rollout"})
    with pytest.raises(RuntimeError, match="seeds"):
        R.load_arm("E32", [tmp_path / "x" / "E32a", tmp_path / "y"], False)
    with pytest.raises(RuntimeError, match="not arm"):
        R.load_arm("N32", [tmp_path / "x" / "E32a"], False)


def test_read_drops_starts_missing_from_an_arm(tmp_path):
    ok = lambda t, s: (True, 300)  # noqa: E731
    arms = plant(tmp_path, dict.fromkeys(R.ARMS, ok))
    del arms["N10"][9, 4]
    out = R.read(arms, False, R.SPEC)
    assert out["starts"] == 49 and out["dropped"] == [(9, 4)]


def test_check_native(tmp_path):
    for d in ("check", "src"):
        (tmp_path / d / "rollouts").mkdir(parents=True)
        np.savez(tmp_path / d / "rollouts" / "seed43_0_0.npz", actions=np.ones((3, 7)), states=np.zeros((4, 5)))
    assert R.check_native(tmp_path / "check", tmp_path / "src") == 1
    np.savez(tmp_path / "check" / "rollouts" / "seed43_0_0.npz", actions=np.ones((3, 7)), states=np.ones((4, 5)))
    with pytest.raises(RuntimeError, match="states differ"):
        R.check_native(tmp_path / "check", tmp_path / "src")


def test_mcnemar_and_native_arm(tmp_path):
    assert R.mcnemar(0, 0) == 1.0 and np.isclose(R.mcnemar(0, 5), 2 / 32) and np.isclose(R.mcnemar(3, 3), 1.0)
    ok = lambda t, s: (True, 300)  # noqa: E731
    arms = plant(tmp_path, dict.fromkeys(R.ARMS, ok))
    report(tmp_path / "nat", 47, [trial(t, s, s != 0) for t in range(10) for s in range(5)], replan_steps=32,
           run_metadata={"arm": "source", "timing": None, "future": None})
    arms["NAT32"] = R.load_arm("NAT32", [tmp_path / "nat"], False)
    assert R.read(arms, False, R.SPEC)["native32_success"] == [40, 50]
    with pytest.raises(RuntimeError, match="not arm"):
        R.load_arm("NAT32", [tmp_path / "N32a"], False)


def test_model_loads_the_staged_wan_files(monkeypatch):
    """The jobs stage the original Wan .pth files, so the config must not redirect to the converted HF repo."""
    from wam_interp.models.fastwam.loader import compose_fastwam_config

    seen = {}

    def load_adapter(checkpoint, dataset_stats, overrides):
        cfg = compose_fastwam_config("libero_optional_idm_2cam224_1e-4", overrides=overrides, benchmark="libero_plus")
        seen["redirect"] = cfg.model.redirect_common_files
        raise StopIteration

    for name in ("e7_fastwam_rescue", "e7_future_ablation"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    monkeypatch.setitem(sys.modules, "e7_fastwam_normal",
                        SimpleNamespace(TASK="t", RolloutRecorder=None, load_adapter=load_adapter))
    monkeypatch.setattr(sys, "argv", ["cl_timing.py", "--arm", "source", "--replan-steps", "10", "--tasks", "0",
                                      "--seed", "43", "--checkpoint", "c", "--dataset-stats", "d", "--output-dir", "o"])
    with pytest.raises(StopIteration):
        C.main()
    assert seen["redirect"] is False


def test_a_timed_out_run_needs_a_tail_run(tmp_path):
    meta = {"arm": "timed", "timing": "early", "future": "rollout", "starts": [[0, s] for s in range(5)]}
    report(tmp_path / "cut", 47, [trial(0, 0, True), trial(0, 1, True)], completed=False, replan_steps=10,
           run_metadata=meta)
    with pytest.raises(RuntimeError, match="in no other run"):
        R.load_arm("E10", [tmp_path / "cut"], False)
    report(tmp_path / "tail", 47, [trial(0, s, True) for s in (2, 3)], replan_steps=10,
           run_metadata={**meta, "starts": [[0, 2], [0, 3]]})
    with pytest.raises(RuntimeError, match=r"\[\(0, 4\)\]"):
        R.load_arm("E10", [tmp_path / "cut", tmp_path / "tail"], False)
    report(tmp_path / "tail2", 47, [trial(0, s, True) for s in (2, 3, 4)], replan_steps=10,
           run_metadata={**meta, "starts": [[0, 2], [0, 3], [0, 4]]})
    assert sorted(R.load_arm("E10", [tmp_path / "cut", tmp_path / "tail2"], False)) == [(0, s) for s in range(5)]


def own_stub(future_dtype):
    """Adapter whose VAE decodes any latents to frames 0, 0.1, ..., 0.8 and encodes frame 0 and the means of frames
    1-4 and 5-8 (Wan's 4x temporal groups)."""
    import torch
    from wam_interp.experiments.futures import BOUNDARY, apply_future_hook

    def decode(z, scale):  # [1, C, 3, h, w] -> [1, 3, 9, H, W]: frame 0 from latent 0, frames 1-4 / 5-8 from 1 / 2
        assert scale == "s"
        frames = torch.arange(9.).reshape(1, 1, 9, 1, 1) / 10  # frame k shows k / 10, inside the decoder's clamp
        return frames.expand(1, 3, 9, 4, 4).clone().to(future_dtype)

    def encode(video, scale):  # [1, 3, 9, H, W] -> [1, 2, 3, 2, 2]: frame 0, mean of 1-4, mean of 5-8
        groups = [video[:, :, :1], video[:, :, 1:5], video[:, :, 5:]]
        means = torch.stack([g.float().mean((1, 2, 3, 4)) for g in groups], 1)  # [1, 3]
        return means.reshape(1, 1, 3, 1, 1).expand(1, 2, 3, 2, 2).to(future_dtype)

    model = SimpleNamespace(research_future_boundary=BOUNDARY,
                            vae=SimpleNamespace(scale="s", model=SimpleNamespace(decode=decode, encode=encode)))

    def predict_action(request):
        generated = torch.full((1, 2, 3, 2, 2), 0.7, dtype=future_dtype)
        generated[:, :, 0] = -1.  # observed anchor latent
        model.used = apply_future_hook(model, generated)
        return SimpleNamespace(metadata={})

    return SimpleNamespace(model=model, predict_action=predict_action)


@pytest.mark.parametrize("timing,future", [("normal", (0.25, 0.65)), ("early", (0.5, 0.8)), ("late", (-0.5, 0.5)),
                                           ("slow", (-0.025, 0.3))])  # frame 0 is the observation, -0.5
def test_own_policy_retimes_the_generated_future(timing, future):
    import torch

    adapter = own_stub(torch.float32)
    policy = C.OwnPolicy(adapter, C.offsets(timing))
    image = torch.full((1, 3, 4, 4), -0.5)
    result = policy.predict_action(SimpleNamespace(observation=SimpleNamespace(image=image)))
    used = adapter.model.used  # [1, C, 3, h, w]
    assert used[0, 0, 0, 0, 0] == -1.  # the anchor is never replaced
    assert used[0, 0, 1:, 0, 0].tolist() == pytest.approx(future)
    assert result.metadata["own"]["frames"] == {"normal": [0, 1, 2, 3, 4, 5, 6, 7, 8],
                                                "early": [0, 2, 4, 6, 8, 8, 8, 8, 8],
                                                "late": [0, 0, 0, 0, 0, 2, 4, 6, 8],
                                                "slow": [0, 0, 1, 1, 2, 2, 3, 3, 4]}[timing]
    assert result.metadata["own"]["future_abs_diff"] == pytest.approx(np.mean([abs(f - 0.7) for f in future]))


def mix_stub():
    """own_stub whose chunk [32, 7] shows the used first future latent in the arm dims and closes the gripper (0) on
    steps 1-2 iff it is > 0.4; its second pass generates a different video, which a mix must not read."""
    import torch
    from wam_interp.experiments.futures import apply_future_hook

    adapter = own_stub(torch.float32)
    decode, decoded, calls = adapter.model.vae.model.decode, [], []
    adapter.model.vae.model.decode = lambda z, scale: decoded.append(float(z[0, 0, 1, 0, 0])) or decode(z, scale)

    def predict_action(request):
        generated = torch.full((1, 2, 3, 2, 2), 0.7 + 0.2 * len(calls))
        generated[:, :, 0] = -1.
        calls.append(1)
        adapter.model.used = apply_future_hook(adapter.model, generated)
        first = float(adapter.model.used[0, 0, 1, 0, 0])
        actions = torch.full((32, 7), first)
        actions[:, 6] = 1.
        if first > 0.4:
            actions[1:3, 6] = 0.
        return SimpleNamespace(actions=actions, metadata={})

    def postprocess(a, environment):  # gripper 0 close / 1 open -> +1 / -1; the run's adapter is LIBERO-Plus's
        if environment != "libero_plus":
            raise ValueError("Expected environment='libero_plus'")
        return 1 - 2 * a.numpy()

    adapter.predict_action, adapter.postprocess_actions, adapter.decoded = predict_action, postprocess, decoded
    return adapter


@pytest.mark.parametrize("mix", ["grip", "half1", "half2"])
def test_mix_policy_takes_dims_and_steps_from_a_second_retiming_of_one_video(mix):
    import torch

    adapter = mix_stub()
    rows, dims = {"grip": (slice(None), C.MixPolicy.GRIP), "half1": (slice(0, 16), C.MixPolicy.ARM),
                  "half2": (slice(16, 32), C.MixPolicy.ARM)}[mix]
    policy = C.MixPolicy(adapter, C.offsets("normal"), C.offsets("early"), rows, dims)
    image = torch.full((1, 3, 4, 4), -0.5)
    result = policy.predict_action(SimpleNamespace(observation=SimpleNamespace(image=image)))
    assert adapter.decoded == pytest.approx([0.7, 0.7])  # both re-timings decode the first pass's video
    arm = result.actions[:, :6]  # normal's first future latent is 0.25, early's 0.5
    early = {"grip": [], "half1": range(16), "half2": range(16, 32)}[mix]
    assert np.allclose(arm.numpy(), [[0.5 if t in early else 0.25] * 6 for t in range(32)])
    closed = [t for t in range(32) if result.actions[t, 6] == 0]
    assert closed == ([1, 2] if mix == "grip" else [])  # the gripper is early's in MECH1 only
    assert result.metadata["own"]["frames"] == [0, 1, 2, 3, 4, 5, 6, 7, 8]
    assert result.metadata["grip_own"]["frames"] == [0, 2, 4, 6, 8, 8, 8, 8, 8]
    assert result.metadata["mix"] == {"regenerated_video_max_diff": pytest.approx(0.2), "grip_steps_differ": 2}


def test_frame_index_rejects_offsets_between_frames():
    with pytest.raises(ValueError):
        C.frame_index([0, 2, 4])


def test_own_arms_read_like_cl1_with_the_latent_change(tmp_path):
    ok = lambda t, s: (True, 300)  # noqa: E731
    slow = lambda t, s: (True, 450)  # noqa: E731 - every start solved, 1.5x the steps
    arms = plant(tmp_path, {"N10": ok, "E10": ok, "N32": ok, "E32": slow}, own=True)
    out = R.read(arms, True, R.SPEC)
    assert (out["success32"], out["pace32"], out["success10"], out["pace10"]) == ("same", "slower", "same", "same")
    assert out["r32"][0] == pytest.approx(1.5)
    assert out["calls"]["E32"] == {"future_abs_diff_median": 0.1, "calls": 50 * 14}
    assert out["calls"]["N10"]["future_abs_diff_median"] == 0
    with pytest.raises(RuntimeError, match="not arm"):
        R.load_arm("E32", [tmp_path / "E32a"], False)


def test_cl3_reads_late_and_slow_against_normal(tmp_path):
    ok = lambda t, s: (True, 300)  # noqa: E731
    half = lambda t, s: (s < 3, 300)  # noqa: E731 - 2 of 5 starts per task fail
    dirs = {}
    for arm, (timing, replan) in R.ARMS3.items():
        trials = [{**trial(t, s, half(t, s)[0] if arm == "L32" else True), "policy_steps": 300,
                   "inference_metadata": [{"own": {"future_abs_diff": 0.1}}] * 10}
                  for t in range(10) for s in range(5)]
        report(tmp_path / arm, 47, trials, replan_steps=replan,
               run_metadata={"arm": "own", "timing": timing, "future": None})
        dirs[arm] = R.load_arm(arm, [tmp_path / arm], True)
    out = R.read(dirs, True, R.SPEC3)
    assert (out["success32"], out["successL32"], out["successS32"]) == ("same", "lower", "same")
    assert out["dSL32"][0] == pytest.approx(-0.4)
    assert out["mcnemarL32"] == {"late_only": 0, "normal_only": 20, "p": R.mcnemar(0, 20)}
    assert set(out["mcnemarS32"]) == {"slow_only", "normal_only", "p"} and "gate10" not in out


def test_cl3r_reads_early_against_late_first(tmp_path):
    arms = {}
    for arm, (timing, replan) in R.ARMS3R.items():
        fails = {"N32": 0, "E32": 3, "L32": 1}[arm]  # per task, of 5 starts
        trials = [{**trial(t, s, s >= fails), "policy_steps": 300 if s >= fails else 700,
                   "inference_metadata": [{"own": {"future_abs_diff": 0.1}}] * 10} for t in range(10) for s in range(5)]
        report(tmp_path / arm, 48, trials, replan_steps=replan,
               run_metadata={"arm": "own", "timing": timing, "future": None})
        arms[arm] = R.load_arm(arm, [tmp_path / arm], True)
    out = R.read(arms, True, R.SPEC3R)
    assert list(out).index("gateEL32") < list(out).index("gate32")
    assert out["dSEL32"][0] == pytest.approx(-0.4) and out["successEL32"] == "lower"
    assert out["mcnemarEL32"] == {"early_only": 0, "late_only": 20, "p": R.mcnemar(0, 20)}
    assert out["successL32"] == "lower" and out["mcnemar32"]["normal_only"] == 30


def test_mech_reads_the_mixes_and_checks_the_gripper_timing(tmp_path):
    arms = {}
    for arm, (timing, replan) in R.ARMSM.items():
        fails = {"N32": 0, "E32": 3, "NaEg": 2, "EaNg": 0}[arm]  # per task, of 5 starts
        trials = [{**trial(t, s, s >= fails), "policy_steps": 300 if s >= fails else 700,
                   "inference_metadata": [{"own": {"future_abs_diff": 0.1}}] * 10} for t in range(10) for s in range(5)]
        meta = {"arm": "own", "timing": timing, "future": None} | (
            R.MIX[arm] if arm in R.MIX else {})
        report(tmp_path / arm, 48, trials, replan_steps=replan, run_metadata=meta)
        arms[arm] = R.load_arm(arm, [tmp_path / arm], True)
    out = R.read(arms, True, R.SPECM)
    assert list(out).index("gateG") < list(out).index("gateA") < list(out).index("gateE")
    assert out["dSG"][0] == pytest.approx(-0.4) and out["successG"] == "lower"
    assert out["mcnemarG"] == {"NaEg_only": 0, "N32_only": 20, "p": R.mcnemar(0, 20)}  # both arms' arm is normal
    assert out["successA"] == "same" and out["mcnemarE"]["early_only"] == 0
    assert out["interaction"][0] == pytest.approx(-0.2)  # E -0.6 vs G -0.4 + A 0
    with pytest.raises(RuntimeError, match="not arm EaNg"):  # a run without the gripper mix is not a mix arm
        R.load_arm("EaNg", [tmp_path / "E32"], True)
    with pytest.raises(RuntimeError, match="not arm E32"):
        R.load_arm("E32", [tmp_path / "EaNg"], True)


def test_check_mix_compares_the_first_chunk_with_both_references(tmp_path):
    rng = np.random.default_rng(0)
    arm, grip = rng.normal(size=(100, 7)), rng.normal(size=(100, 7))
    mix = arm.copy()
    mix[:, 6] = grip[:, 6]
    mix[62:] = 9.  # later chunks diverge freely
    for name, a in (("mix", mix), ("arm", arm), ("grip", grip)):
        (tmp_path / name / "rollouts").mkdir(parents=True)
        np.savez(tmp_path / name / "rollouts" / "seed48_0_0.npz", actions=a)
    assert R.check_mix(tmp_path / "mix", tmp_path / "arm", tmp_path / "grip") == 1
    with pytest.raises(RuntimeError, match="first chunk differs"):
        R.check_mix(tmp_path / "mix", tmp_path / "grip", tmp_path / "arm")


def test_check_mix_reads_an_arm_half(tmp_path):
    rng = np.random.default_rng(1)
    normal, early = rng.normal(size=(100, 7)), rng.normal(size=(100, 7))
    mix = normal.copy()
    mix[46:62, :6] = early[46:62, :6]  # steps 16-31 of the first chunk after 30 warm-up steps
    for name, a in (("mix", mix), ("n", normal), ("e", early)):
        (tmp_path / name / "rollouts").mkdir(parents=True)
        np.savez(tmp_path / name / "rollouts" / "seed48_0_0.npz", actions=a)
    assert R.check_mix(tmp_path / "mix", tmp_path / "n", tmp_path / "e", "2") == 1
    for half, refs in (("1", ("n", "e")), (None, ("n", "e")), ("2", ("e", "n"))):
        with pytest.raises(RuntimeError, match="first chunk differs"):
            R.check_mix(tmp_path / "mix", tmp_path / refs[0], tmp_path / refs[1], half)


def test_mech2_reads_the_held_half_first(tmp_path):
    arms = {}
    for arm, (timing, replan) in R.ARMSM2.items():
        fails = {"N32": 0, "EaNg": 3, "H1": 0, "H2": 3}[arm]
        trials = [{**trial(t, s, s >= fails), "policy_steps": 300 if s >= fails else 700,
                   "inference_metadata": [{"own": {"future_abs_diff": 0.1}}] * 10} for t in range(10) for s in range(5)]
        report(tmp_path / arm, 48, trials, replan_steps=replan,
               run_metadata={"arm": "own", "timing": timing, "future": None} | R.MIX.get(arm, {}))
        arms[arm] = R.load_arm(arm, [tmp_path / arm], True)
    out = R.read(arms, True, R.SPECM2)
    assert list(out).index("gateH2") < list(out).index("gateH1") < list(out).index("gateA")
    assert out["successH2"] == "lower" and out["successH1"] == "same" and "interaction" not in out
    assert out["mcnemarH2"] == {"H2_only": 0, "N32_only": 30, "p": R.mcnemar(0, 30)}
    with pytest.raises(RuntimeError, match="not arm H1"):
        R.load_arm("H1", [tmp_path / "H2"], True)


def test_mech3_reads_replan_16_against_its_normal_and_against_e32(tmp_path):
    arms = {}
    for arm, (timing, replan) in R.ARMSM3.items():
        fails = {"N16": 0, "E16": 1, "N32": 0, "E32": 3}[arm]
        trials = [{**trial(t, s, s >= fails), "policy_steps": 300 if s >= fails else 700,
                   "inference_metadata": [{"own": {"future_abs_diff": 0.1}}] * 10} for t in range(10) for s in range(5)]
        report(tmp_path / arm, 48, trials, replan_steps=replan,
               run_metadata={"arm": "own", "timing": timing, "future": None})
        arms[arm] = R.load_arm(arm, [tmp_path / arm], True)
    out = R.read(arms, True, R.SPECM3)
    assert list(out).index("gate16") < list(out).index("gateHE") < list(out).index("gate32")
    assert out["dS16"][0] == pytest.approx(-0.2) and out["successHE"] == "lower"
    assert out["mcnemarHE"] == {"E32_only": 0, "E16_only": 20, "p": R.mcnemar(0, 20)}  # same timing: arm names
    with pytest.raises(RuntimeError, match="not arm N16"):
        R.load_arm("N16", [tmp_path / "N32"], True)
