"""Small deterministic checks independent of all private data and simulator packages."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from cohorts import save, verify, POLICIES
from decision import assess, calls, calibrate, calibrate_questions, confusion, conjunction, selective
from learn import augment, batch_targets, draws, objective
from outcomes import clusters, endpoints, paired, scheduled
from panel import Panel
from reader import Visual, ARMS, channels, constraint_mask, restore
from targets import signed_values, project_box
from boundaries import group, violated
from capture import plan, ORDER, seed_for
from persistence import pooled, shifts
from auxiliary import centers, physical, totals


def synthetic():
    """All policies and both suites observed twice per task. A quarter are timeouts."""
    rows = []
    key = []
    y = []
    for task in range(10):
        for slot in range(2):
            for model in POLICIES:
                for suite in ("idb", "ood"):
                    k = len(rows)
                    rows.append(
                        dict(
                            task=task,
                            model=model,
                            suite=suite,
                            setting=suite,
                            split="dev",
                            start=f"state{task}-{slot}",
                            slot=slot,
                        )
                    )
                    for t, s, c, d in [(8, 0, 0, -1), (8, 1, 0, -1), (8, 2, 0, -1)] + [
                        (q, 0, -1, 20 - q) for q in range(16, 21)
                    ]:
                        key.append([k, task, t, s, c, d])
                        y.append([int(t == 20 and k % 4 != 0), 1 if task != 5 else -1])
    return Panel(rows, "dev", np.array(key), np.array(y, np.int8))


class DataChecks(unittest.TestCase):
    def test_blind_panel_interfaces(self):
        from blind_panel import read_predictions, score
        import json

        key, rows = {}, []
        for i in range(2):
            for d in range(5):
                tag = str(10 * i + d)
                hit = int(i == d == 0)
                key[tag] = [i, 5, d, "test", "policy", "idb", [hit]]
                rows.append(json.dumps(dict(id=tag, margins=[hit - 0.5])))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scores.jsonl"
            path.write_text("\n".join(reversed(rows)))
            values = score(key, read_predictions(path, key))["test"]["all"]
            self.assertEqual(values["pair"], [[0, 1], [0, 0]])
            self.assertEqual(values["terminal"], [[1, 0], [0, 1]])
            self.assertEqual(values["questions"], [[9, 0], [0, 1]])
            self.assertEqual(values["correct_first"], 1)
            for cases in (rows[:-1], [*rows, rows[0]], [*rows[:-1], '{"id":"14","margins":[null]}']):
                path.write_text("\n".join(cases))
                with self.assertRaises(ValueError):
                    read_predictions(path, key)

    def test_same_terminal_images(self):
        from qwen_repeats import positions, summarize

        panel = synthetic()
        index = positions(panel)
        self.assertEqual(index.shape, (200, 5))
        truth = np.where(panel.y == 1, 1.0, -1.0)
        truth[panel.grid[0]] = 1.0
        scores = dict.fromkeys(("rgb", "both", "combined", "hardq"), truth)
        runs = dict(base=-truth, q0=truth, q1=truth, q2=-truth)
        result = summarize(panel, scores, runs)
        mean = result["methods"]["qmean"]
        self.assertEqual(mean["zero"]["first_at_T"], 150)
        self.assertEqual(mean["zero"]["early"], 0)
        self.assertEqual(mean["yes"]["success"], [0, 0, 0, 0, 150])
        self.assertEqual(mean["yes"]["timeout"], [0] * 5)
        self.assertEqual(result["seed0_batch_check"]["changed_frames"], 0)
        self.assertEqual(result["paired"]["contrasts"]["qmean-base"]["exact"]["change"], 150)
        self.assertEqual(result["paired"]["contrasts"]["both-qmean"]["exact"]["change"], 0)
        self.assertEqual(panel.early.sum(), 1000)

    def test_reader_api_checks(self):
        from predict import upright
        from check_serving import reference

        self.assertEqual(upright(np.zeros((84, 224, 3), np.uint8)).shape, (128, 128, 3))
        with self.assertRaises(ValueError):
            upright(np.zeros((128, 128), np.uint8))
        lock = dict(questions={"combined": {"10": None}}, calibration={"combined": {"reject": [-1, 1]}})
        call = reference(5, np.array([0.1, -0.9]), lock, "combined")
        self.assertEqual(call["question_ids"], [10])
        self.assertEqual(call["raw_completion"], "yes")
        self.assertEqual(call["transition_screen"], "defer")
        self.assertEqual(call["scheduled_screen"], "defer")
        self.assertFalse(call["validated_imagined_label"])

    def test_design(self):
        original = []
        variants = []
        for panel, (n, repeats) in ORDER.items():
            pairs = zip(plan(panel, "idb"), plan(panel, "ood"), strict=True)
            for left, right in pairs:
                self.assertEqual(left["init"], right["init"])
                original.append((left["base"], left["init"]))
                variants.append(right["task_index"])
            for rep in repeats:
                seeds = {seed_for(rep, t, s) for t in range(10) for s in range(n)}
                self.assertEqual(len(seeds), n * 10)
        self.assertEqual(len(set(variants)), 150)
        self.assertEqual(set(original), {(t, i) for t in range(10) for i in range(35, 50)})

    def test_constraint_strata_and_projection_error(self):
        m = np.full((2, 9), np.nan)
        m[0, [5, 7]] = 0.0
        self.assertFalse(violated(m).any())
        for channel, x, kind in [
            (8, -1, "contact"),
            (6, 0, "joint_or_switch"),
            (1, -1.5, "spatial_up_to_2mm"),
            (1, -9, "spatial_2_to_10mm"),
            (0, -25, "spatial_over_10mm"),
        ]:
            m[1, channel] = x
            self.assertEqual(group(m), kind)
            m[1, channel] = np.nan
        m[1, [8, 0]] = -1.0
        self.assertEqual(group(m), "mixed")
        self.assertTrue(np.isnan(centers(np.array([[0.0, 0.0, 0.0, 0.5]]))).all())
        x = np.zeros((1, 2, 13))
        x[:, :, 4:] = physical(np.zeros((1, 2, 9)))
        y = x.copy()
        y[0, 0, 0] = 0.5
        y[0, 1, -1] = 1.0
        r = totals(x, y)
        self.assertEqual(r["object"], {"n": 4, "absolute_sum": 64.0})
        self.assertEqual(r["contact"], {"n": 2, "absolute_sum": 1.0})

    def test_split_leak(self):
        entry = dict(start="a", panel="development", case="A", task=1, slot=0, init=4, split="train")
        self.assertEqual(verify([entry])["train"]["starts"], 1)
        with self.assertRaises(ValueError):
            verify([entry, dict(entry, case="B", split="dev")])
        with self.assertRaises(ValueError):
            verify([entry, dict(entry, case="B", start="b")])

    def test_receipt_is_immutable(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "receipt.json"
            save(path, {"n": 1})
            save(path, {"n": 1})
            with self.assertRaises(ValueError):
                save(path, {"n": 2})

    def test_geometry(self):
        rows = [
            ("item 1 radius", 14.0, "<", 30.0),
            ("item 2 radius", 32.0, "<", 30.0),
            ("item 1 contact", 1.0, ">", 0.0),
            ("item 2 contact", 0.0, ">", 0.0),
            ("item 3 switch", 500.0, ">=", 500.0),
        ]
        a = signed_values(rows, [[0, 1], [2]])
        self.assertEqual(a[0, 4], -2.0)
        self.assertEqual(a[0, 8], -1.0)
        self.assertEqual(a[1, 7], 0.0)
        self.assertTrue(np.isnan(a[0, 7]))
        camera = dict(world_to_cam=np.eye(4), K=np.eye(3), W=10, H=10)
        xy = project_box(np.array([[-1, 0, 1], [15, 12, 2]]), camera)
        np.testing.assert_allclose(xy, [0.0, 0.05, 0.8, 0.65])
        with self.assertRaises(ValueError):
            project_box(np.array([[1.0, 1.0, 0.0]]), camera)

    def test_thresholds_and_ties(self):
        np.testing.assert_array_equal(calls(np.arange(4), [1, 2]), [0, 0, -1, 1])
        self.assertIsNone(selective([], np.ones(10), 0.0))
        self.assertEqual(assess([[0, 49, 1], [0, 0, 20]])["screen"], "pass")
        self.assertEqual(assess([[0, 48, 1], [0, 0, 20]])["screen"], "insufficient")
        self.assertEqual(assess([[0, 48, 2], [0, 0, 20]])["screen"], "fail")
        self.assertEqual(assess([[0, 50, 0], [6, 0, 20]])["screen"], "fail")
        self.assertEqual(assess([[0, 0, 0], [0, 0, 0]])["ba"], None)
        with self.assertRaises(ValueError):
            calls(np.array([float("nan")]), (0.0, 0.0))
        with self.assertRaises(ValueError):
            calls(np.array([0.0]), (1.0, 0.0))
        a = np.array([1] * 200 + [0] * 500, np.int8)
        self.assertEqual(confusion(a, a), [[0, 500, 0], [0, 0, 200]])
        pred = np.array([[-1, 0], [1, -1], [1, 1]])
        active = np.array([[1, 1], [1, 0], [1, 1]], bool)
        np.testing.assert_array_equal(conjunction(pred, active), [-1, 1, 1])

    def test_endings_and_sampling(self):
        panel = synthetic()
        y = np.where(panel.y == 1, 2.0, -2.0)
        frozen = calibrate(panel, y)
        out = endpoints(panel, y, frozen)
        self.assertEqual(out["zero"]["all"]["pair"][1][2], 150)
        self.assertEqual(out["zero"]["all"]["first_at_T"], 150)
        # Earlier spurious alarm loses first-at-T, but not the adjacent pair.
        y[panel.grid[0][1], 0] = 2.0
        out = endpoints(panel, y, frozen)
        self.assertEqual(out["zero"]["all"]["pair"][1][2], 150)
        self.assertEqual(out["zero"]["all"]["first_at_T"], 149)
        self.assertEqual(out["zero"]["all"]["early_regular"], 1)
        sc = scheduled(panel, y, calibrate_questions(panel, y))
        prior = panel.y[panel.grid[0]].copy()
        prior[0, 0] = 1 - prior[0, 0]
        work = shifts(panel, y, prior, pooled(panel, y))
        self.assertEqual(work["copy"]["changed"][0][2], 1)
        self.assertEqual(sum(sc["zero"]["gate"]["counts"].values()), 190)
        self.assertEqual(sc["zero"]["all"]["real"]["complete"][0][2], 1)
        self.assertEqual(sc["zero"]["all"]["forecast"]["complete"][0][2], 0)
        blocks = clusters(panel, {"calibrated": y, "always": np.ones_like(y)})
        contrast = paired(blocks, [("calibrated", "always")], 500)["calibrated-always"]
        self.assertEqual(contrast["exact"]["ci95"], [1.0, 1.0])
        for schedule in (True, False):
            ids = draws(panel, 7, 4, 32, schedule)
            self.assertEqual(ids.shape, (4, 32))
            count = 32 // (8 if schedule else 4)
            np.testing.assert_array_equal(
                panel.key[ids[:, :count], 0], panel.key[ids[:, count : 2 * count], 0]
            )
        panel.split = "test"
        with self.assertRaises(ValueError):
            calibrate(panel, y)
        with self.assertRaises(ValueError):
            calibrate_questions(panel, y)
        with self.assertRaises(ValueError):
            pooled(panel, y)


class ModelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        torch.set_num_threads(2)

    def test_constant_geometry_and_ignored_history(self):
        p = synthetic()
        p.heads = p.heads[:8].copy()
        p.y = p.y[:8].copy()
        p.margin = np.zeros((8, 2, 9), np.float32)
        mask = constraint_mask().numpy()[p.heads]
        p.margin[~mask] = np.nan
        p.boxes = np.tile(np.array([0.1, 0.2, 0.3, 0.4], np.float32), (8, 2, 2, 1))
        p.pixels = np.random.default_rng(328).integers(0, 256, (8, 2, 128, 128, 3), np.uint8)
        data = batch_targets(p, "cpu")
        for arm, spec in ARMS.items():
            net = Visual(spec)
            x = channels(data.pix, spec.history)
            aug, a = augment(x, 2)
            out = net(aug, data.head)
            loss = objective(out, data, torch.arange(8), spec, a, 0.5, 0.12)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            self.assertTrue(
                all(torch.isfinite(v.grad).all() for v in net.parameters() if v.grad is not None)
            )
            if arm.startswith("direct"):
                g = out["geometry"].masked_fill(~constraint_mask()[data.head], torch.inf)
                torch.testing.assert_close(out["score"], 8 * g.amin(-1))
            if not spec.history:
                new = data.pix.clone()
                new[:, 0].zero_()
                torch.testing.assert_close(x, channels(new, False))
            net.eval()
            with TemporaryDirectory() as folder:
                path = Path(folder) / "w.pt"
                torch.save({"spec": vars(spec), "weights": net.state_dict()}, path)
                other = restore(path)
                with torch.no_grad():
                    torch.testing.assert_close(
                        net(x, data.head)["score"], other(x, data.head)["score"], atol=1e-5, rtol=1e-4
                    )
        p.margin[0, 0, 7] = 1
        with self.assertRaises(ValueError):
            batch_targets(p, "cpu")


if __name__ == "__main__":
    unittest.main()
