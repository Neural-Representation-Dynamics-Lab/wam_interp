"""Checks for the public aggregate verifier. No policy or simulator dependencies."""

from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import json
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent
SPEC = spec_from_file_location("e6_verifier", ROOT / "verify.py")
verify = module_from_spec(SPEC)
SPEC.loader.exec_module(verify)


class AggregateTests(unittest.TestCase):
    def test_release(self):
        self.assertGreater(verify.integrity(ROOT), 0)
        verify.validate(ROOT / "numbers", list(verify.PANELS))

    def test_confusion_thresholds_are_inclusive(self):
        self.assertTrue(verify.pass_test(50, 50, 36, 1))
        self.assertFalse(verify.pass_test(50, 50, 35, 1))
        self.assertFalse(verify.pass_test(50, 50, 50, 2))
        self.assertFalse(verify.pass_test(0, 50, 0, 0))
        self.assertFalse(verify.pass_test(5, 49, 5, 0))

    def test_precision_at_ties(self):
        self.assertAlmostEqual(verify.precision([[2, 3], [3, 6]], 8, 3), (2 * 2 / 3 + 3 / 6) / 3)
        with self.assertRaises(ValueError):
            verify.precision([[2, 1]], 3, 2)
        with self.assertRaises(ValueError):
            verify.precision([[1, 2]], 3, 2)

    def test_mismatched_counts(self):
        d = verify.load(ROOT / "numbers/primary-motion.json")
        broken = deepcopy(d)
        broken["total"]["kept"] += 1
        with self.assertRaises(ValueError):
            verify.motion("primary", broken)
        broken = deepcopy(d)
        broken["cells"]["fastwam_idm"]["ordinary"]["all"]["mean"]["track_gain"] += 0.1
        with self.assertRaises(ValueError):
            verify.motion("primary", broken)

    def test_pathway_pool(self):
        d = verify.load(ROOT / "numbers/primary-motion.json")
        d["total"]["pathways"]["diagnostic_decode"]["episodes"] -= 1
        with self.assertRaisesRegex(ValueError, "Pathway sample"):
            verify.motion("primary", d)

    def test_swapped_contrast(self):
        d = verify.load(ROOT / "numbers/primary-prediction.json")["transfer"]["finish_eight"]
        verify.contrast(d, True)
        d["before"], d["after"] = d["after"], d["before"]
        with self.assertRaises(ValueError):
            verify.contrast(d, True)

    def test_transition_conservation(self):
        data = verify.load(ROOT / "numbers/primary-readings.json")
        decisions = verify.load(ROOT / "numbers/primary-prediction.json")
        verify.readings(data, decisions)
        data["all"]["all"]["readers"]["imag_committee"]["positive"][1] -= 1
        with self.assertRaises(ValueError):
            verify.readings(data, decisions)

    def test_swapped_external_answers(self):
        comp = verify.load(ROOT / "numbers/external.json")
        note = verify.load(ROOT / "numbers/primary-observer.json")
        total = verify.load(ROOT / "numbers/primary-motion.json")["total"]
        comp["questions"]["policy"]["h8/real"]["all"]["committee"]["corrections"] += 1
        with self.assertRaises(ValueError):
            verify.external(comp, total, note)

    def test_mismatched_group_mean(self):
        data = verify.load(ROOT / "numbers/primary-motion.json")
        data["pooled_means"]["full"]["mean"]["forecast"][2] += 0.5
        with self.assertRaises(ValueError):
            verify.motion("primary", data)

    def test_unparsed_grade_bounds(self):
        data = verify.load(ROOT / "numbers/external.json")
        q = data["grading"]["normal"]
        q["missing_at_stop"] += 1
        with self.assertRaises(ValueError):
            verify.missing_scores(q)

    def test_target_control_requires_both_policies(self):
        d = verify.load(ROOT / "numbers/primary-prediction.json")
        verify.target_roles(d)
        rule = d["transfer"]["roles"]["familiar"]["criteria"]["anonymous"]
        rule["consistent"] = not rule["consistent"]
        with self.assertRaisesRegex(ValueError, "Both policies"):
            verify.target_roles(d)

    def test_support_decomposition(self):
        d = verify.load(ROOT / "numbers/sensitivity.json")["outcome_support"]["primary"]
        report = verify.load(ROOT / "numbers/primary-prediction.json")
        verify.role_support(d, report, "primary")
        part = d["familiar"]["transfer"]["partition"]["complete"]
        part["contribution"]["ordered"] += 0.00001
        with self.assertRaises(ValueError):
            verify.role_support(d, report, "primary")

    def test_same_complete_plans_across_batch_layouts(self):
        d = verify.load(ROOT / "numbers/sensitivity.json")["issued_batches"]["primary"]
        predicted = verify.load(ROOT / "numbers/primary-prediction.json")
        totals = verify.load(ROOT / "numbers/primary-motion.json")["total"]
        verify.batch_consistency(d, predicted, totals)
        d["with_scores"]["threshold_flips"] = 1
        with self.assertRaises(ValueError):
            verify.batch_consistency(d, predicted, totals)
        d["with_scores"]["threshold_flips"] = 0
        d["checked_command_components"] -= 7
        with self.assertRaises(ValueError):
            verify.batch_consistency(d, predicted, totals)

    def test_endpoint_ties_are_not_improvements(self):
        a = {"pos": 256, "neg": 44, "tp": 185, "fp": 0, "hard_pair": {"both_correct": 124}}
        b = deepcopy(a)
        b["fp"] = 1
        self.assertFalse(verify.strict_improvement("joint", a, b))
        self.assertTrue(verify.strict_improvement("terminal", a, b))
        b["hard_pair"]["both_correct"] -= 1
        self.assertTrue(verify.strict_improvement("joint", a, b))
        a["fp"] = 2
        self.assertFalse(verify.strict_improvement("joint", a, b))
        # A gain of 1/3 in sensitivity exactly offsets 2/6 in false alarms.
        a = {"pos": 3, "neg": 6, "tp": 2, "fp": 2}
        b = {"pos": 3, "neg": 6, "tp": 1, "fp": 0}
        self.assertFalse(verify.strict_improvement("terminal", a, b))
        self.assertFalse(verify.strict_improvement("terminal", b, a))

    def test_timing_direction(self):
        d = verify.load(ROOT / "numbers/primary-prediction.json")
        verify.timing_counts(d)
        block = d["all"]["matched_timing"]["8"]["clip"]
        block["early"], block["late"] = block["late"], block["early"]
        with self.assertRaisesRegex(ValueError, "Fixed order"):
            verify.timing_counts(d)

    def test_illegal_control_overlap(self):
        d = verify.load(ROOT / "numbers/primary-observer.json")
        x = verify.load(ROOT / "numbers/primary-readings.json")
        verify.screen_budget("primary", d, x)
        d["screen_budget"]["committee"]["views"]["real"]["shared_errors"][1] = 100000
        with self.assertRaisesRegex(ValueError, "Shared transition errors"):
            verify.screen_budget("primary", d, x)

    def test_missing_figure(self):
        manifest = verify.load(ROOT / "manifest.json")
        manifest.pop("figures/motion.png")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Release inventory"):
                verify.integrity(Path(tmp))

    def test_paired_appearances(self):
        doc = verify.load(ROOT / "numbers/paired_scenes.json")
        panels = list(doc["panels"])
        row = doc["panels"]["primary"]["archive"]["paired"]
        row["counts"]["success_11"] -= 1
        with self.assertRaisesRegex(ValueError, "Physical archive agreement"):
            verify.scene_audit(doc, ROOT / "numbers", panels)

    def test_endpoint_decisions(self):
        table = verify.load(ROOT / "numbers/terminal.json")
        criteria = table["primary"]["criteria"]
        criteria["joint"] = not criteria["joint"]
        with self.assertRaisesRegex(ValueError, "Endpoint criterion"):
            verify.end_of_episode(table, ROOT / "numbers", list(table))

    def test_eol(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "windows.json"
            b = Path(tmp) / "linux.json"
            a.write_bytes(b"{}\r\n")
            b.write_bytes(b"{}\n")
            self.assertEqual(verify.digest(a), verify.digest(b))
            a.write_bytes(b"{ }\r\n")
            self.assertNotEqual(verify.digest(a), verify.digest(b))

    def test_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "data.json"
            p.write_text('{"a":1, "a":2}', encoding="utf-8")
            with self.assertRaises(ValueError):
                verify.load(p)
            p.write_text(json.dumps({"estimate": float("nan")}), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify.load(p)


if __name__ == "__main__":
    unittest.main()
