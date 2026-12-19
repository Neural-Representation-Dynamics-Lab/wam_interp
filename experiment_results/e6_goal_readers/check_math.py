"""Small, offline examples for maintainers. Run with python check_math.py."""
import math
import unittest

from measurement import (
    Counts, complete_pairs, conjunction, from_screen, majority, qualify,
    screen_checks, two_streams,
)
from ordinal import evaluate, expectation, merge, moments
from replay_robojudge import parse


class OrderingTests(unittest.TestCase):
    def test_rank_bounds_include_every_possible_pattern_of_ties(self):
        from fractions import Fraction
        from itertools import product
        from verify_conditional import ap_limits, block_limits

        # Enumerate all binary orders and all partitions into equal-score runs.
        for n, p in ((0, 0), (4, 0), (5, 2), (6, 6)):
            for m in range(1, 7):
                areas = [set() for _ in range(m + 1)]
                for labels in product((0, 1), repeat=m):
                    for cuts in product((0, 1), repeat=m - 1):
                        area = Fraction()
                        extra = hits = 0
                        for i, end in enumerate((*cuts, 1), 1):
                            extra += labels[i - 1]
                            if end:
                                hits += extra
                                area += extra * Fraction(p + hits, n + i)
                                extra = 0
                        areas[hits].add(area)
                for k, possible in enumerate(areas):
                    self.assertEqual(block_limits(n, p, m, k), (min(possible), max(possible)))
        self.assertEqual(ap_limits([{"n": 2, "positives": 0}, {"n": 2, "positives": 2}]),
                         (Fraction(5, 12), Fraction(1, 2)))
        with self.assertRaises(ValueError):
            ap_limits([{"n": 4, "positives": 0}])
        with self.assertRaises(ValueError):
            ap_limits([{"n": 2, "positives": 3}])


class GoalTests(unittest.TestCase):
    def test_unknown(self):
        self.assertEqual(conjunction([1, -1]), -1)
        self.assertEqual(conjunction([0, -1]), 0)
        self.assertEqual(conjunction([1]), 1)
        self.assertEqual(majority([1, -1]), -1)
        self.assertEqual(majority([-1, 1, 1]), 1)
        self.assertEqual(majority([-1, 0, 1]), -1)
        for x in ([], [1, 2], [False, None]):
            with self.assertRaises(ValueError):
                conjunction(x)

    def test_coverage(self):
        q = Counts.from_pairs([(0, -1), (0, 0), (1, 1), (1, -1)])
        r = q.report()
        self.assertEqual(r["accuracy_answered"], 1)
        self.assertEqual(r["accuracy_limits"], [.5, 1.])
        self.assertEqual(r["bounds_ba"], [.5, 1.])
        self.assertIsNone(Counts(0, 0, 4, 12).report()["balanced"])
        self.assertIsNone(Counts(2, 0, 4, 0).report()["precision"])
        with self.assertRaises(ValueError):
            Counts.from_pairs([(-1, 0)])

    def test_gates(self):
        # 1/50 false positive, .72 recall, .98 specificity gives exactly .85.
        edge = Counts(49, 1, 7, 18)
        self.assertTrue(qualify(edge, 4, 3)["pass"])
        self.assertTrue(qualify(edge, 4, 1)["original_pass"])
        self.assertFalse(qualify(edge, 4, 1)["pass"])
        self.assertFalse(qualify(Counts(49, 1, 8, 17), 4, 3)["pass"])
        self.assertFalse(qualify(Counts(48, 2, 0, 25), 4, 3)["pass"])
        self.assertFalse(qualify(Counts(49, 0, 0, 25), 4, 3)["support"])
        self.assertTrue(qualify(Counts(52, 0, 0, 8, 13, 2), 4, 3, True)["pass"])
        self.assertFalse(qualify(Counts(52, 0, 0, 8, 13, 3), 4, 3, True)["pass"])
        self.assertFalse(qualify(Counts(52, 0, 0, 8, 1, 1), 4, 3)["pass"])
        self.assertFalse(two_streams((edge, 4, 2), (edge, 4, 1))["pass"])
        with self.assertRaises(ValueError):
            two_streams((edge, 4, 2), (Counts(48, 1, 7, 18), 4, 2))
        with self.assertRaises(ValueError):
            qualify(edge, 0, 5)

    def test_pairs(self):
        out = complete_pairs([[2, 1, 1], [2, 3, 9], [1, 2, 5]])
        self.assertEqual(out["eligible"], 26)
        self.assertEqual(out["abstained"], 7)
        self.assertEqual(out["correct_both"], 9)
        self.assertEqual(from_screen(4, 1, 2, 0, 1, 1).tp, 1)
        with self.assertRaises(ValueError):
            from_screen(10, 1, 1, 0, 0, 2)
        row = dict(pairs=100, fp=4, unknown_positive=20, unknown_negative=0, both=55)
        self.assertTrue(all(screen_checks(row, dict(row, both=50)).values()))
        self.assertFalse(all(screen_checks(row, dict(row, both=51)).values()))


class Tokenizer:
    @staticmethod
    def decode(chars, **_):
        return "".join(chr(i) for i in chars)


class ReplayTests(unittest.TestCase):
    def test_order_and_counts(self):
        import json
        from replay_check import compare, parse_log
        from replay_robojudge import sequence_hash
        first = {"requested": 16, "responses": {"a": [[0, 12, 4]]},
                 "sequence_checks": {"a": sequence_hash([0, 1])}}
        second = dict(first, sequence_checks={"a": sequence_hash([1, 0])})
        self.assertFalse(compare(first, second)["sequence_match"])
        self.assertEqual(compare(first, second)["max_discrepancy"], 0)
        self.assertEqual(parse_log("progress {}\n" + json.dumps(first) + "\ndone"), first)
        with self.assertRaises(ValueError):
            parse_log(json.dumps(first) + json.dumps(first))

    def test_frozen_subset(self):
        import hashlib
        import json
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from replay_robojudge import PREFIX, prepare
        rows = [dict(item_id=str(i), instruction=str(i), video_url=PREFIX+"v.mp4",
                     instruction_alignment=i, physical_adherence=i) for i in range(800)]
        raw = "\n".join(json.dumps(v) for v in reversed(rows)).encode()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "v.mp4").touch()
            with patch("replay_robojudge.checked", return_value=raw):
                inputs, truth = prepare(root, 16)
        ids = sorted(range(800), key=lambda i: hashlib.sha256(f"bench-{i}".encode()).digest())
        self.assertEqual([int(t) for _, t in inputs], ids[:16])
        self.assertEqual([row["PA"] for row in truth], ids[:16])
        self.assertEqual([row["IA"] for row in truth], ids[:16])

    def test_decline_vs_malformed(self):
        from replay_completion import parse_answer
        self.assertEqual(parse_answer('{"answer":"D"}'), 3)
        self.assertEqual(parse_answer('{"answer":" c "}'), 2)
        self.assertEqual(parse_answer('{"answer":"C D"}'), 4)
        self.assertEqual(parse_answer("not JSON"), 4)


class RatingTests(unittest.TestCase):
    def test_choice(self):
        self.assertEqual(expectation([0] * 5), 3.0)
        self.assertEqual(expectation([10000, 0, -7, 5, 2]), 1.0)
        self.assertAlmostEqual(expectation([0, 0, 0, 0, math.log(2)]), 20 / 6)
        for bad in ([1], [], [1, 2, 3, 4, math.nan], [math.inf] * 5):
            with self.assertRaises(ValueError):
                expectation(bad)

    def test_correlations(self):
        good = [(1, 1, 5), (2, 2, 4), (5, 5, 1)]
        m = moments(good)
        self.assertEqual(merge([moments(good[:1]), moments(good[1:])]), m)
        r = evaluate(m)
        self.assertAlmostEqual(r["greedy"]["pearson"], 1)
        self.assertAlmostEqual(r["expectation"]["pearson"], -1)
        self.assertAlmostEqual(r["difference"], -2)
        self.assertAlmostEqual(r["expectation"]["mse"], 12)
        with self.assertRaises(ValueError):
            evaluate(moments([(1, 1, 1)]))

    def test_token_binding(self):
        def check(text):
            tokens = list(map(ord, text))
            steps = [[1, 0, 0, 0, 0] for _ in tokens]
            if len(tokens) >= 2:
                steps[-2] = [0, 0, 0, 0, 3]
            return parse(Tokenizer(), "score", text, tokens, list(map(ord, "12345")), steps)
        self.assertEqual(check('{"note":"saw 5 things","score":5}'), (5, expectation([0]*4 + [3])))
        self.assertIsNone(check('{"score":5,"score":5}'))
        self.assertIsNone(check('{"score":true}'))
        self.assertIsNone(check('{"score":3.1}'))
        self.assertIsNone(check("5"))
        self.assertIsNone(check("bad json"))


if __name__ == "__main__":
    unittest.main()
