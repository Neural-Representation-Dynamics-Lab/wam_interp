"""Reconcile the aggregate E6 physical-reader release, offline. Requires only NumPy.

Per-frame scores, private rollouts and neural weights are deliberately unnecessary.
This is an arithmetic and provenance check. It cannot independently verify pixels or a trained network.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parents[1] / "scripts" / "e6_geometry"
DATA = ROOT / "numbers"
STREAMS = ("real", "reconstruction", "forecast")
TOTALS = {"dev": (200, 2), "test": (200, 2), "prospective": (300, 3)}
# Published in commit 3355ee3 before scoring either held panel.
COMMITMENT = "95a3341327eaa16798f41fbf1ed1ce8b6cfc07a3e51f17956faf28f2e7396480"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, what):
    if not condition:
        raise ValueError(f"Inconsistent result: {what}")


def hashes():
    seen = set()
    for entry in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, rel = entry.split("  ", 1)
        path = (ROOT / rel).resolve()
        check(path.is_relative_to(ROOT) and path.is_file() and rel not in seen, rel)
        check(sha(path) == expected, rel)
        seen.add(rel)
    files = {
        f.relative_to(ROOT).as_posix()
        for folder in ("numbers", "figures")
        for f in (ROOT / folder).rglob("*")
        if f.is_file()
    }
    check(files == seen, "Missing or extra result file")


def table(matrix, shape=(2, 3)):
    t = np.asarray(matrix)
    check(t.shape == shape and t.dtype.kind in "iu" and np.all(t >= 0), "count matrix")
    return t


def check_ending(x):
    n, s = x["attempts"], x["successes"]
    pair = table(x["pair"], (3, 3))
    e, a = table(x["terminal"]), table(x["adjacent"])
    check(n >= s >= 0 and pair.sum() == s and e.sum() == n and e[1].sum() == s, "sample counts")
    check(
        np.array_equal(pair.sum(1), a[0])
        and np.array_equal(pair.sum(0), a[1])
        and np.array_equal(e[1], a[1]),
        "adjacent and terminal calls",
    )
    check(
        0 <= x["all_observed_correct"] <= x["first_at_T"] <= pair[1, 2] + pair[0, 2], "earlier abstentions"
    )
    check(
        pair[2].sum() <= x["early_success"] <= s and x["early_success"] <= x["early"] <= n, "earlier alarms"
    )
    check(
        0 <= x["early_regular"] <= x["early"] and x["first_at_T"] + x["early_success"] <= s, "clock subsets"
    )


def partitions(groups):
    if len(groups) == 1:
        return
    for prefix, expected in (("task/", 10), ("model/", 5), ("suite/", 2), ("setting/", 4), ("cross", 10)):
        subset = (
            [v for k, v in groups.items() if k.startswith(prefix)]
            if prefix != "cross"
            else [
                v for k, v in groups.items() if k.endswith(("/ood", "/idb")) and not k.startswith("suite/")
            ]
        )
        check(len(subset) == expected, f"missing {prefix} group")
        yield subset


def check_clock(streams, n):
    for domain in STREAMS:
        for key, counts in streams[domain].items():
            m = table(counts)
            check(np.array_equal(m.sum(1), table(streams["real"][key]).sum(1)), "comparison truth")
        check(table(streams[domain]["last_complete"]).sum() == n, "one last +8 per episode")
        for label in ("complete", "questions"):
            final = table(streams[domain]["last_" + label])
            full = table(streams[domain][label])
            check(np.all(final <= full), "last window is a subset")
            if label == "complete":
                np.testing.assert_array_equal(final[1], full[1])
        q = table(streams[domain]["questions"]).sum()
        g = table(streams[domain]["complete"]).sum()
        check(g <= q <= 2 * g, "requirements per view")


def verdict(t):
    deferred_no, correct_no, missed_no = t[0]
    deferred_yes, missed_yes, correct_yes = t[1]
    n, p = correct_no + missed_no, correct_yes + missed_yes
    if n < 50 or p == 0:
        return "insufficient"
    coverage = min(n / (deferred_no + n), p / (deferred_yes + p))
    ba = (correct_no / n + correct_yes / p) / 2
    return "pass" if coverage >= 0.8 and missed_no / n <= 0.02 and ba >= 0.85 - 1e-12 else "fail"


def cell_totals(data):
    from collections import Counter

    cells = data["gate"]
    check(len(cells["tables"]) == 190, "requirements by suite and policy")
    tally = Counter()
    sums = np.zeros((2, 2, 3), int)
    for matrices in cells["tables"].values():
        screens = [verdict(table(m)) for m in matrices]
        status = (
            "pass"
            if all(v == "pass" for v in screens)
            else ("fail" if "fail" in screens else "insufficient")
        )
        tally[status] += 1
        sums += np.asarray(matrices)
    check(dict(tally) == cells["counts"], "cell eligibility")
    for j, s in enumerate(STREAMS[:2]):
        np.testing.assert_array_equal(sums[j], data["all"][s]["questions"])


def check_method(main, document, n, windows, member):
    for rule in ("zero", "tuned", "selective"):
        groups = document["end"][rule]
        all_cases = groups["all"]
        check(main[rule] == all_cases and all_cases["attempts"] == n, "ending summary")
        pair = np.asarray(all_cases["pair"])
        check(
            pair[1, 2] <= main["rank"]["higher"] and pair[2, 1] <= main["rank"]["lower"],
            "threshold crossing direction",
        )
        if rule != "selective":
            check(pair[0].sum() + pair[:, 0].sum() == 0, "unconditional calls cannot defer")
        for counts in groups.values():
            check_ending(counts)
        for subset in partitions(groups):
            for field, v in all_cases.items():
                np.testing.assert_array_equal(sum(np.asarray(row[field]) for row in subset), v)
    check(
        document["end"]["ranking"] == main["rank"]
        and sum(main["rank"].values()) == main["zero"]["successes"],
        "order counts",
    )
    check(("seeds" in document) == member, "member status")
    if member:
        check(set(document["seeds"]) == {"20261220", "20261221", "20261222"}, "seed set")
        for counts in document["seeds"].values():
            check_ending(counts)
            check(
                counts["attempts"] == n and counts["successes"] == main["zero"]["successes"],
                "member support",
            )
    for groups in document["scheduled"].values():
        check(table(groups["all"]["real"]["complete"]).sum() == windows, "scheduled windows")
        if "gate" in groups:
            cell_totals(groups)
        check_clock(groups["all"], n)
        for subset in partitions(groups):
            for s in STREAMS:
                for field, total in groups["all"][s].items():
                    np.testing.assert_array_equal(sum(table(g[s][field]) for g in subset), total)
    temporal = document["persistence"]
    check(np.trace(table(temporal["copy"]["changed"])[:, 1:]) == 0, "carry-forward on changes")
    for rule in ("zero", "pooled"):
        for s in STREAMS:
            group = temporal[rule][s]
            np.testing.assert_array_equal(
                table(group["changed"]) + table(group["unchanged"]), table(group["questions"])
            )
            for field in ("changed", "unchanged", "complete", "questions"):
                np.testing.assert_array_equal(
                    table(group[field]).sum(1), table(temporal["copy"][field]).sum(1)
                )
            if rule == "zero":
                for key in ("questions", "complete"):
                    check(group[key] == document["scheduled"]["zero"]["all"][s][key], "scheduled overlap")
    detail = document["boundaries"]
    check(sum(row["higher"] for row in detail.values()) == main["rank"]["higher"], "order by boundary")
    for row in detail.values():
        check(sum(row["by_task"]) == row["attempts"] == table(row["pair"], (2, 2)).sum(), "boundary cases")
    np.testing.assert_array_equal(
        sum(table(row["pair"], (2, 2)) for row in detail.values()),
        table(main["zero"]["pair"], (3, 3))[1:, 1:],
    )


def check_bootstrap(summary, contrasts, paired, width):
    """Use multiplicities and matrix products independently of the scoring implementation."""
    rows = paired["blocks"]
    check(len(rows) == 10 and all(len(r) == width for r in rows), "task strata")
    check(paired["draws"] == 10000 and paired["seed"] == 20122026, "resample recipe")
    rng = np.random.default_rng(paired["seed"])
    slots = rng.integers(width, size=(paired["draws"], 10, width))
    weights = np.eye(width, dtype=np.int64)[slots].sum(2).reshape(paired["draws"], -1)
    blocks = [z for row in rows for z in row]
    successes = np.array([b["success"] for b in blocks])
    sizes = 10 * np.ones_like(successes)
    counts = np.stack([successes, successes, sizes, successes, sizes - successes], axis=1)
    denominator = weights @ counts
    values = {}
    for name, method in summary["methods"].items():
        raw = method["zero"]
        values[name] = np.asarray([b["readers"][name] for b in blocks])
        np.testing.assert_array_equal(
            values[name].sum(0),
            [
                raw["pair"][1][2],
                raw["first_at_T"],
                raw["early"],
                raw["terminal"][1][2],
                raw["terminal"][0][2],
            ],
        )
        check(successes.sum() == raw["successes"], "paired support")
    check(len(contrasts) == len(paired["contrasts"]), "contrast count")
    for name, control in contrasts:
        entry = paired["contrasts"][name + "-" + control]
        diff = values[name] - values[control]
        numer = weights @ diff
        for j, k in enumerate(("exact", "first_at_T", "early", "sensitivity", "timeout_fpr")):
            r = entry[k]
            use = denominator[:, j] > 0
            check(
                r["usable"] == use.sum()
                and r["support"] == counts[:, j].sum()
                and r["change"] == diff[:, j].sum(),
                "paired numerator or denominator",
            )
            if use.any():
                ci = np.percentile(numer[use, j] / denominator[use, j], [2.5, 97.5])
                np.testing.assert_allclose(r["ci95"], ci, rtol=0.0, atol=1e-12)
            else:
                check(r["ci95"] is None, "empty interval")


def check_auxiliary(aux, legacy, n, successes):
    check(set(aux) == {"grid", "idb", "ood", "crossing"}, "auxiliary views")
    for name, methods in aux.items():
        for method, fields in methods.items():
            for field, totals in fields.items():
                check(
                    totals["n"] >= 0
                    and np.isfinite(totals["absolute_sum"])
                    and totals["absolute_sum"] >= 0,
                    "auxiliary errors",
                )
                check(totals["n"] == methods["question_median"][field]["n"], "different physical support")
                if name == "grid":
                    for k in ("n", "absolute_sum"):
                        np.testing.assert_allclose(
                            totals[k],
                            aux["idb"][method][field][k] + aux["ood"][method][field][k],
                            rtol=1e-10,
                            atol=1e-9,
                        )
    whole = legacy["all"]
    for counts in legacy.values():
        t = table(counts["terminal"])
        m = table(counts["pair"], (2, 2))
        np.testing.assert_array_equal(t[1, 1:], m.sum(0))
        check(
            0 <= counts["higher"] <= m.sum() and t[0, 2] <= counts["any_timeout"] <= t[0].sum(),
            "historical reference",
        )
    check(
        table(whole["terminal"]).sum() == n and table(whole["pair"], (2, 2)).sum() == successes,
        "historical support",
    )
    for rows in partitions(legacy):
        for key, v in whole.items():
            np.testing.assert_array_equal(sum(np.asarray(g[key]) for g in rows), v)


def check_localization(document, auxiliary, summary, width):
    names = document["methods"]
    blocks = np.asarray(document["blocks"])
    check(blocks.shape == (10, width, len(names) + 1), "spatial clusters")
    totals = blocks.sum((0, 1))
    for j, name in enumerate(names):
        row = auxiliary["grid"][name]["object"]
        check(row["n"] == totals[0], "box counts")
        np.testing.assert_allclose(totals[j + 1], row["absolute_sum"], rtol=1e-10)
    slots = np.random.default_rng(20122026).integers(width, size=(10000, 10, width))
    weights = np.eye(width)[slots].sum(2).reshape(len(slots), -1)
    totals = weights @ blocks.reshape(-1, len(names) + 1)
    for key, interval in document["ci95"].items():
        delta = totals[:, 1 + names.index("matched/both")] - totals[:, 1 + names.index(key)]
        np.testing.assert_allclose(np.percentile(delta / totals[:, 0], [2.5, 97.5]), interval, atol=1e-12)
    for name, counts in document["bins"].items():
        key = name.removeprefix("matched/").replace("/", "_")
        ref = summary["methods"][key]["zero"]
        check(all(0 <= ok <= n for ok, n in counts.values()), "invalid center bins")
        np.testing.assert_array_equal(
            np.sum(list(counts.values()), axis=0), [ref["pair"][1][2], ref["successes"]]
        )


def check_upstream(doc, summary, training, support):
    check(doc["revision"] == "65ec3e28aedaf8f0347f5ba6017b25c2ca7c8ea7", "gr3 revision")
    check(doc["sources"]["data.py"] == training["source"]["data.py"], "gr3 questions")
    check(set(doc["methods"]) == set(summary["methods"]), "gr3 readers")
    check(doc["real_images"] == support["queries"], "gr3 real photographs")
    check(0 <= doc["successes_with_T_minus_5"] <= doc["successes"], "gr3 tolerance clock")
    for name, values in doc["methods"].items():
        ref = summary["methods"][name]["zero"]
        pair = table(ref["pair"], (3, 3))
        t = values["transition"]
        check("rows" not in t and t["n"] == doc["successes"] == ref["successes"], "gr3 denominator")
        check(
            t["e6"]
            == {
                "eligible": t["n"],
                "correct_both": pair[1, 2],
                "reversed": pair[2, 1],
                "both_no": pair[1, 1],
                "both_yes": pair[2, 2],
                "abstained": 0,
            },
            "upstream paired counts",
        )
        check(
            t["both_correct"] == pair[1, 2]
            and t["complete_at_success"] == pair[:, 2].sum()
            and t["complete_one_before"] == pair[2, :].sum(),
            "gr3 margins",
        )
        np.testing.assert_allclose(t["adjacent_ba"], 0.5 + (pair[1, 2] - pair[2, 1]) / (2 * t["n"]))
        q = table(values["questions"])
        check(q[:, 0].sum() == 0 and q.sum() == doc["questions"], "gr3 question totals")
        pos, neg = q[1].sum(), q[0].sum()
        np.testing.assert_allclose(values["ba_all"], (q[0, 1] / neg + q[1, 2] / pos) / 2)
        h = values["near_false_yes"]
        check(0 <= h <= min(doc["near_negatives"], q[0, 2]), "gr3 near-change alarms")
        np.testing.assert_allclose(values["near_neg_yes"], h / doc["near_negatives"])
        per = list(values["per_type"].values())
        check(len(per) == 17 and sum(r["n"] for r in per) == doc["questions"], "gr3 question set")
        check(sum(r["n_pos"] for r in per) == pos, "gr3 positives")
        check(sum(r["n_near_neg"] for r in per) == doc["near_negatives"], "gr3 near negatives")
        np.testing.assert_allclose(sum(r["n_near_neg"] * (r["near_neg_yes"] or 0) for r in per), h)
        diff = values["change"]
        t2 = 2 * diff["tp"]
        np.testing.assert_allclose(diff["f1"], t2 / (t2 + diff["fp"] + diff["fn"]))
        tol = values["transition_tol1"]
        check(tol["n"] == t["n"] and 0 <= tol["right_within_1"] <= t["n"], "gr3 sparse tolerance")


def check_requirements(qdata, path, width):
    check(set(qdata) == {"v23", "combined", "rgb", "hardq"}, "question readers")
    heads = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10,), (11, 12), (0, 2), (13, 14), (15, 16))
    for name, rules in qdata.items():
        check(set(rules) == {"zero", "selective"}, "requirement screens")
        doc = read(path / (name + ".json"))
        for rule, rows in rules.items():
            check(set(rows) == {str(i) for i in range(17)}, "17 question wordings")
            group = doc["scheduled"][rule]
            combined = np.zeros((17, 2, 2, 3), dtype=np.int64)
            for cell, value in group["gate"]["tables"].items():
                task, unit = [int(i) for i in cell.split("/")[-2:]]
                combined[heads[task][unit]] += np.asarray(value)
            for head, row in rows.items():
                n = sum(int(head) in t for t in heads)
                check(0 <= row["changed"]["starts"] <= row["all"]["starts"] == width * n, "distinct starts")
                for j, k in enumerate(STREAMS[:2]):
                    np.testing.assert_array_equal(combined[int(head), j], table(row["all"][k]))
            for stream in STREAMS:
                total = np.zeros((2, 3), int)
                changed = np.zeros((2, 3), int)
                for row in rows.values():
                    counts = table(row["all"][stream])
                    events = table(row["changed"][stream])
                    check(
                        np.all(events <= counts) and events.sum() >= row["changed"]["starts"],
                        "changed subset",
                    )
                    total += counts
                    changed += events
                np.testing.assert_array_equal(total, group["all"][stream]["questions"])
                np.testing.assert_array_equal(
                    changed.sum(1), table(doc["persistence"]["copy"]["changed"]).sum(1)
                )
                if rule == "zero":
                    np.testing.assert_array_equal(changed, doc["persistence"]["zero"][stream]["changed"])


def check_repeats(rep, summary, lock, width):
    check(
        rep["commitment"] == summary["commitment"]
        and rep["split"] == summary["split"]
        and rep["panel"] == summary["panel"],
        "repeat panel",
    )
    check(set(rep["scores"]) == {"base", "q0", "q1", "q2"}, "pretrained and trained Qwen")
    check(
        set(rep["methods"]) == {"base", "q0", "q1", "q2", "qmean", "hardq", "rgb", "both", "combined"},
        "endpoint controls",
    )
    controls = lock["qwen_repeats"]
    check(controls["batch"] == 8 and controls["permutation"] == 13383, "batching")
    check(controls["seeds"]["0"]["training"] == lock["hardq"], "main Qwen record")
    seen = set()
    for seed in range(3):
        info = controls["seeds"][str(seed)]["training"]
        seen.add(info["adapter"])
        check(
            info["seed"] == seed
            and all(
                info[k] == lock["hardq"][k]
                for k in (
                    "train_digest",
                    "train_cases",
                    "steps",
                    "questions",
                    "hard",
                    "pools",
                    "lr",
                    "batch",
                    "accumulation",
                    "base",
                )
            ),
            "replication schedule",
        )
        for file in ("data.py", "run.py", "reader.py"):
            check(info["source"][file] == lock["hardq"]["source"][file], "upstream consistency")
    check(len(seen) == 3, "three independent adapters")
    check_bootstrap(rep, controls["comparisons"], rep["paired"], width)
    for name, data in rep["methods"].items():
        row = data["zero"]
        check_ending(row)
        groups = {"all": row, **data["by_group"]}
        for counts in groups.values():
            check_ending(counts)
        for group in partitions(groups):
            for k, v in row.items():
                np.testing.assert_array_equal(sum(np.asarray(a[k]) for a in group), v)
        check(
            row["attempts"] == summary["attempts"]
            and row["successes"] == summary["methods"]["hardq"]["zero"]["successes"],
            "repeat support",
        )
        questions = table(data["questions"])
        check(questions.sum() == width * 950 and questions[:, 0].sum() == 0, "terminal image questions")
        hit, missed = data["yes"]["success"], data["yes"]["timeout"]
        check(
            len(hit) == len(missed) == 5
            and hit[-1] == row["terminal"][1][2]
            and missed[-1] == row["terminal"][0][2]
            and hit[-2] == sum(row["pair"][2]),
            "five-step clock",
        )
        check(
            max(hit[:-1]) <= row["early_success"] <= sum(hit[:-1])
            and max(missed[:-1]) <= row["early"] - row["early_success"] <= sum(missed[:-1]),
            "before T on five-step clock",
        )
        if name in summary["methods"]:
            full = summary["methods"][name]["zero"]
            check(
                row["pair"] == full["pair"]
                and row["terminal"] == full["terminal"]
                and full["early"] >= row["early"]
                and full["first_at_T"] <= row["first_at_T"],
                "repeat clock versus full clock",
            )
    diff = rep["seed0_batch_check"]
    check(
        0 <= diff["changed_frames"] <= width * 500
        and diff["changed_frames"] <= diff["changed_units"] <= width * 950
        and np.isfinite(diff["max_absolute_difference"]),
        "repeat precision",
    )


def check_kit(results, rep, n):
    """Cross-tabs compare the original call on each request to a separate packaged-reader call."""
    check(set(results) == {"combined", "cpu", "hardq"}, "packaged readers")
    for name, result in results.items():
        ref = rep["methods"]["combined" if name == "cpu" else name]
        z = ref["zero"]
        questions = table(ref["questions"])
        totals = {
            "questions": (questions.sum(), questions[:, 2].sum()),
            "calls": (5 * n, sum(sum(x) for x in ref["yes"].values())),
            "exact": (z["successes"], z["pair"][1][2]),
            "positive_at_timeout": (n - z["successes"], z["terminal"][0][2]),
        }
        check(set(totals) == set(result), "package diagnostics")
        for metric, (size, original_positive) in totals.items():
            x = table(result[metric], (2, 2))
            check(x.sum() == size and x[1].sum() == original_positive, "original call count")
        differences = {k: v[0][1] + v[1][0] for k, v in result.items()}
        check(
            differences["questions"]
            >= differences["calls"]
            >= differences["exact"] + differences["positive_at_timeout"],
            "consistency of switched calls",
        )


def check_cutoffs(panel, summary):
    n = panel["successes"]
    check(set(panel["readers"]) == {"rgb", "both", "history", "combined", "hardq"}, "cutoff readers")
    for name, doc in panel["readers"].items():
        original = summary["methods"][name]
        check(n == original["zero"]["successes"], "cutoff support")
        check(set(doc) == {"adjacent", "first"}, "cutoff clocks")
        for kind, result in doc.items():
            zero, tuned = [
                original[rule]["pair"][1][2] if kind == "adjacent" else original[rule]["first_at_T"]
                for rule in ("zero", "tuned")
            ]
            check(result["at_zero"] == zero, "cutoff replay")
            check(
                max(zero, tuned)
                <= result["ceiling"]
                <= result["per_task_ceiling"]
                <= result["rising"]
                <= n,
                "cutoff bound",
            )
            sizes = result["chain_lengths"]
            check(
                all(int(k) > 0 and type(v) is int and v > 0 for k, v in sizes.items())
                and sum(sizes.values()) == result["ceiling"]
                and sum(int(k) * v for k, v in sizes.items()) == result["rising"],
                "chain partition counts",
            )
        check(doc["adjacent"]["rising"] == original["rank"]["higher"], "cutoff ranking")
        for key in ("at_zero", "ceiling", "per_task_ceiling", "rising"):
            check(doc["first"][key] <= doc["adjacent"][key], "alarm restriction")


def check_hosts(hosts):
    check(hosts["checked_attempts"] == 2100, "restored attempts")
    check(hosts["blind_images_max_channel_error"] == {"0": 5000}, "blind image comparison")
    for name in ("linux", "windows"):
        report = hosts[name]
        check(report["checked"] == 93 and report["commitment"] == COMMITMENT, "host support")
        differences = report["differences"]
        check(report["byte_identical"] == 93 - len(differences), "host totals")
        check(name != "linux" or not differences, "original host")
        for key, detail in differences.items():
            if key == "lock.json":
                check(detail == {"one_ulp_training_medians": 1}, "training median")
            else:
                check(key in {s + "/auxiliary.json" for s in TOTALS}, "unexpected host drift")
                check(
                    detail["absolute_sums"] > 0 and 0 < detail["max_relative_difference"] <= 1e-14,
                    "relative difference on physical errors",
                )


def check_appearances(data):
    readers = ["rgb", "both", "history", "combined", "hardq"]
    check(data["post_hoc"] and data["commitment"] == COMMITMENT, "appearance study")
    check(data["order"] == readers and data["draws"] == 10000 and data["seed"] == 20122026, "pairing")
    check(set(data["panels"]) == {"test", "prospective"}, "appearance panels")
    for split, panel in data["panels"].items():
        n, width = TOTALS[split]
        by_policy = panel["by_policy"]
        check(
            set(by_policy) == {"fastwam_idm", "openwam", "longwam_idm", "fasterwam", "lingbot_va"},
            "policies",
        )
        success = table(panel["all"]["success"], (2, 2))
        check(success.sum() == n // 2 and panel["starts"] == 10 * width, "pairs")
        check(
            np.array_equal(success, sum(table(v["success"], (2, 2)) for v in by_policy.values())),
            "outcomes",
        )
        blocks = np.asarray(panel["blocks"])
        check(blocks.shape == (10, width, len(readers) + 1) and blocks.dtype.kind == "i", "matched blocks")
        a = blocks[:, :, 0]
        check(a.sum() == success[1, 1] and (a > 0).sum() == panel["contributing"], "common support")
        check(
            np.all((a >= 0) & (a <= 5)) and np.all(np.abs(blocks[:, :, 1:]) <= a[:, :, None]),
            "possible block changes",
        )
        slots = np.random.default_rng(20122026).integers(width, size=(10000, 10, width))
        totals = np.eye(width, dtype=np.int64)[slots].sum(2).reshape(10000, -1) @ blocks.reshape(
            10 * width, -1
        )
        usable = totals[:, 0] > 0
        check(panel["usable"] == int(usable.sum()) and usable.any(), "resampling support")
        for i, name in enumerate(readers, 1):
            original = read(DATA / split / (name + ".json"))["end"]["zero"]
            exact = table(panel["all"]["exact"][name], (2, 2))
            check(
                np.array_equal(exact, sum(table(x["exact"][name], (2, 2)) for x in by_policy.values())),
                "paired cells",
            )
            check(int(exact[0, 1]) - int(exact[1, 0]) == blocks[:, :, i].sum(), "matched net change")
            for policy, x in by_policy.items():
                trial = table(x["success"], (2, 2))
                pairs = table(x["exact"][name], (2, 2))
                check(pairs.sum() == trial[1, 1] and trial.sum() == 10 * width, "matched count")
                for axis, suite in ((1, "idb"), (0, "ood")):
                    reference = original[policy + "/" + suite]
                    unmatched = reference["successes"] - pairs.sum()
                    check(trial.sum(axis)[1] == reference["successes"], "arm support")
                    check(
                        0 <= reference["pair"][1][2] - pairs.sum(axis)[1] <= unmatched, "arm correct count"
                    )
            ci = np.percentile(totals[usable, i] / totals[usable, 0], [2.5, 97.5])
            check(
                np.allclose(ci, panel["intervals"][name], rtol=0, atol=1e-14), "paired appearance interval"
            )


def check_views(doc, paired, portable):
    """Reconcile the post hoc rendering report with measured clocks and packaged reader scores."""
    check(doc["commitment"] == COMMITMENT and doc["post_hoc"], "view identity")
    check(doc["seed"] == 20122026 and doc["draws"] == 10000, "view bootstrap")
    check(set(doc["sources"]) == {"render.py", "score.py", "DESIGN.md"}, "view sources")
    for file, h in doc["sources"].items():
        check(sha(ROOT / "paired_views" / file) == h, "changed view procedure")
    check(set(doc["readers"]) == {"hardq", "combined"}, "view readers")
    success = table(paired["panels"]["prospective"]["all"]["success"], (2, 2))
    rng = np.random.default_rng(doc["seed"])
    slots = rng.integers(3, size=(doc["draws"], 10, 3))
    weights = np.eye(3, dtype=np.int64)[slots].sum(2).reshape(doc["draws"], -1)
    for name in doc["readers"]:
        reader = doc["readers"][name]
        check(reader["original"]["questions"] == 1140, "device replay support")
        check(0 <= reader["original"]["changed"] <= 1140, "device replay differences")
        n_exact = 0
        for i, suite in enumerate(("idb", "ood")):
            ref = doc["by_source"][suite]
            check(ref["attempts"] == 150 and ref["successes"] == success.sum(1 - i)[1], "rendered sources")
            check(0 <= ref["qualified"] <= min(ref["pixels"], ref["geometry"]) <= 150, "view support")
            stats = reader[suite]
            for k in ("all", "qualified", *stats["styles"]):
                x = stats[k] if k in ("all", "qualified") else stats["styles"][k]
                successes = x["successes"]
                n = x["attempts"]
                check(0 <= successes <= n <= 150, "view totals")
                for key in (
                    "archived_pair",
                    "ordinary_pair",
                    "plus_pair",
                    "exact",
                    "archived_vs_native_exact",
                ):
                    check(table(x[key], (2, 2)).sum() == successes, "view pairs")
                check(table(x["timeout"], (2, 2)).sum() == n - successes, "timeout match")
                check(table(x["archived_vs_native"], (2, 2)).sum() == n * 2, "original clock")
                exact = table(x["exact"], (2, 2))
                check(
                    exact[1].sum() == x["ordinary_pair"][0][1]
                    and exact[:, 1].sum() == x["plus_pair"][0][1],
                    "paired totals",
                )
                native = table(x["archived_vs_native_exact"], (2, 2))
                check(
                    native[1].sum() == x["archived_pair"][0][1]
                    and native[:, 1].sum() == exact.sum(1 - i)[1],
                    "replay consistency",
                )
                if k in ("all", "qualified"):
                    check(n == (150 if k == "all" else ref[k]), "image quality filter")
                    blocks = np.asarray(x["blocks"])
                    check(blocks.shape == (10, 3, 2) and blocks.dtype.kind in "iu", "view blocks")
                    b = blocks.reshape(-1, 2)
                    check(np.all(np.abs(b[:, 1]) <= b[:, 0]) and np.all(b[:, 0] <= 5), "feasible changes")
                    check(
                        b[:, 0].sum() == successes and (b[:, 0] > 0).sum() == x["contributing"],
                        "start support",
                    )
                    check(b[:, 1].sum() == int(exact[0, 1]) - int(exact[1, 0]), "net changes")
                    den, delta = (weights @ b).T
                    idx = den > 0
                    check(idx.sum() == x["usable"], "valid resamples")
                    if idx.any():
                        ci = np.percentile(delta[idx] / den[idx], [2.5, 97.5])
                        check(np.allclose(ci, x["interval"], rtol=0, atol=1e-14), "paired view interval")
                    else:
                        check(x["interval"] is None, "empty subset")
            n_exact += stats["all"]["archived_pair"][0][1]
            check(
                sorted(x["attempts"] for x in stats["styles"].values()) == [45, 45, 60], "appearance groups"
            )
            for key in (
                "archived_pair",
                "ordinary_pair",
                "plus_pair",
                "exact",
                "timeout",
                "archived_vs_native",
                "archived_vs_native_exact",
            ):
                total = table(stats["all"][key], (2, 2))
                check(
                    np.array_equal(total, sum(table(z[key], (2, 2)) for z in stats["styles"].values())),
                    "view totals",
                )
                check(np.all(table(stats["qualified"][key], (2, 2)) <= total), "view subset")
        check(
            abs(n_exact - table(portable[name]["exact"], (2, 2))[:, 1].sum())
            <= reader["original"]["changed"],
            "input agreement",
        )
    metrics = doc["audit"]
    check(metrics["attempts"] == 300 and metrics["successes"] == 260, "native coverage")
    check(
        metrics["predicate_count"] == 1200
        and metrics["position_max_m"] < 1e-6
        and metrics["shown_max_m"] < 1e-6
        and metrics["labels_agree"] == metrics["attempts"]
        and metrics["native_image_mae"]["maximum"] <= 1
        and all(x["qualified"] == x["attempts"] for x in doc["by_source"].values()),
        "fixed-state controls for this panel",
    )
    for key in (
        "attempts",
        "successes",
        "exact_native_images",
        "changed_images",
        "labels_agree",
        "direct_predicate_flips",
        "predicate_count",
    ):
        check(metrics[key] == sum(x[key] for x in doc["by_source"].values()), "native partitions")
    for key in ("direct_pair", "observed_vs_forward"):
        check(
            np.array_equal(
                table(metrics[key], (2, 2)),
                sum(table(x[key], (2, 2)) for x in doc["by_source"].values()),
            ),
            "native timing tables",
        )
    for key in ("native_image_mae", "cross_image_mae", "hand_error_m"):
        subsets = [v[key] for v in doc["by_source"].values()]
        average = sum(x["mean"] * x["count"] for x in subsets) / metrics[key]["count"]
        check(
            np.isclose(average, metrics[key]["mean"], rtol=1e-12, atol=1e-15)
            and max(x["maximum"] for x in subsets) == metrics[key]["maximum"],
            "mean and maximum error",
        )
    for v in [metrics, *doc["by_source"].values()]:
        for key in ("native_image_mae", "cross_image_mae", "hand_error_m"):
            check(
                v[key]["count"] == 4 * v["attempts"] and 0 <= v[key]["mean"] <= v[key]["maximum"],
                "pose diagnostics",
            )
        check(
            0 <= v["exact_native_images"] <= v["attempts"] * 4
            and 0 <= v["changed_images"] <= v["attempts"] * 4,
            "native counts",
        )
        pair = table(v["direct_pair"], (2, 2))
        observed = table(v["observed_vs_forward"], (2, 2))
        check(pair.sum() == v["successes"] and np.array_equal(pair.sum(0), observed[1]), "forward cache")
        check(
            observed.sum() == 2 * v["attempts"]
            and observed[0, 1] + observed[1, 0] <= v["direct_predicate_flips"] <= v["predicate_count"],
            "forward differences",
        )


def check_gr3_sources(folder, lock):
    """Compare local PR 56 source bytes without importing any code from that checkout."""
    base = folder / "scripts/gr3"
    for seed in ("0", "1", "2"):
        record = lock["qwen_repeats"]["seeds"][seed]["training"]["source"]
        for name in ("reader.py", "data.py", "run.py"):
            check(sha(base / name) == record[name], f"PR 56 training seed {seed} file {name}")
    for split in TOTALS:
        source = read(DATA / split / "pr56.json")["sources"]
        for name in ("metrics.py", "data.py"):
            check(sha(base / name) == source[name], f"PR 56 {split} evaluation file {name}")
        measurement = folder / "experiment_results/e6_goal_readers/measurement.py"
        check(sha(measurement) == source["measurement.py"], f"PR 56 {split} measurement")
    print("PR 56 source bytes verified for three fits and three evaluation panels")


def verify(gr3=None):
    hashes()
    check_hosts(read(DATA / "host_check.json"))
    check_appearances(read(DATA / "appearance.json"))
    check(sha(DATA / "lock.json") == COMMITMENT, "pre-evaluation lock")
    lock = read(DATA / "lock.json")
    if gr3 is not None:
        check_gr3_sources(gr3, lock)
    kit = read(DATA / "kit.json")
    cutoffs = read(DATA / "cutoff_bounds.json")
    check(cutoffs["post_hoc"] is True and cutoffs["commitment"] == COMMITMENT, "cutoff identity")
    check(set(cutoffs["panels"]) == set(TOTALS), "cutoff panels")
    check(kit["commitment"] == COMMITMENT, "portable reader lock")
    portable = kit["original_rows_kit_columns"]
    check_views(read(DATA / "views.json"), read(DATA / "appearance.json"), portable["prospective"])
    check(set(portable) == {"test", "prospective"}, "portable split")
    for name, h in lock["analysis"].items():
        check(sha(SRC / name) == h, f"locked source {name}")
    assignment = read(DATA / "cohort.json")
    check(sha(DATA / "cohort.json") == lock["prospective_assignment"], "cohort commitment")
    check(assignment["PROTOCOL.md"] == lock["analysis"]["PROTOCOL.md"], "cohort protocol")
    replay = read(DATA / "replay.json")
    check(
        replay["cases"] == 10
        and len(replay["by_policy"]) == 5
        and all(0 <= v <= 2 for v in replay["by_policy"].values()),
        "replay support",
    )
    check(
        sum(replay["by_policy"].values()) == replay["exact"]["all"]
        and all(replay["exact"]["all"] <= v <= 10 for v in replay["exact"].values()),
        "replay counts",
    )
    check(len(lock["models"]) == 57 and len(lock["members"]) == 19, "training arms")
    check(lock["combine"] == ["both", "ordering", "history"], "committee members")
    repeat = read(DATA / "development_replay.json")
    check(
        set(repeat["delta"]) == set(lock["models"]) | {"v23"}
        and repeat["receipt"] == lock["dev_receipt"]
        and repeat["n"] == 58
        and all(value == 0 for value in repeat["delta"].values()),
        "development replay",
    )
    check(len(lock["questions"]) == 4 and len(lock["readers"]) == 22, "decision panels")
    audit = read(DATA / "full_audit.json")
    exposure = read(DATA / "full_exposure.json")
    for source, record in (("audit", "original_targets"), ("full_audit", "full_targets")):
        raw = read(DATA / (source + ".json"))
        checkdata = read(DATA / (record + ".json"))
        check(
            checkdata["manifest"] == raw["manifest"] and checkdata["original"] == raw["source_hashes"],
            "target replay reference",
        )
        check(
            checkdata["replica"] == [[lock["analysis"]["extract.py"], lock["analysis"]["targets.py"]]],
            "target replay code",
        )
        check(
            checkdata["checked"] == {key: z["episodes"] for key, z in raw["support"].items()}
            and checkdata["instants"] == raw["stats"]["instants"],
            "target replay support",
        )
    check(exposure["manifest"] == audit["manifest"], "overlap panel")
    for panel, values in exposure["splits"].items():
        check(values["unique"]["128"] == audit["coverage"][panel]["unique"], "exposure count")
        check(
            all(sum(counts.values()) == 0 for counts in values["cross_split"].values()), "duplicate input"
        )
        if panel != "train":
            check(values["prior_image_overlap"] == 0, "prior fit image")
    check(all(v == 0 for v in audit["overlaps"].values()), "pixel overlap")
    check(audit["max_position_error_m"] < 1e-6, "alignment")
    check(audit["support"]["train"] == {"episodes": 1400, "starts": 80}, "training panel")
    check(
        all(
            m["train_cases"] == 1400 and m["train_digest"] == lock["hardq"]["train_digest"]
            for m in lock["models"].values()
        ),
        "matched reader training data",
    )
    check(lock["hardq"]["steps"] == 1500 and lock["hardq"]["seed"] == 0, "hardq schedule")
    pools = read(DATA / "question_support.json")
    check(
        sum(sum(a.values()) for a in pools.values()) == lock["hardq"]["questions"]
        and sum(a["hard"] for a in pools.values()) == lock["hardq"]["hard"]
        and sum(all(a.values()) for a in pools.values()) == lock["hardq"]["pools"],
        "hardq pool eligibility",
    )
    for split, (n, width) in TOTALS.items():
        summary = read(DATA / split / "summary.json")
        check_cutoffs(cutoffs["panels"][split], summary)
        check(audit["support"][split] == {"episodes": n, "starts": width * 10}, "held support")
        check(
            summary["commitment"] == sha(DATA / "lock.json") and summary["split"] == split,
            "assignment and lock",
        )
        check(summary["attempts"] == n and sorted(summary["methods"]) == lock["readers"], "reader panel")
        for name, method in summary["methods"].items():
            doc = read(DATA / split / (name + ".json"))
            check_method(method, doc, n, summary["scheduled"], name in lock["members"])
        check_bootstrap(summary, lock["comparisons"], read(DATA / split / "paired.json"), width)
        check_upstream(read(DATA / split / "pr56.json"), summary, lock["hardq"], audit["coverage"][split])
        check_requirements(read(DATA / split / "requirements.json"), DATA / split, width)
        if split != "dev":
            repeats = read(DATA / split / "repeats.json")
            check_repeats(repeats, summary, lock, width)
            check_kit(portable[split], repeats, n)
            serving = read(DATA / split / "serving.json")
            check(
                serving["commitment"] == summary["commitment"]
                and serving["panel"] == summary["panel"]
                and serving["split"] == split,
                "serving identity",
            )
            check(set(serving["results"]) == {"cpu", "cuda", "hardq"}, "serving models")
            for values in serving["results"].values():
                check(set(values) == {"real", "rt", "imag"}, "serving streams")
                for r in values.values():
                    check(r["inputs"] == 100 and r["units"] == 190, "serving support")
                    check(
                        0 <= r["mean_abs"] <= r["max_abs"] and np.isfinite(r["max_abs"]),
                        "serving precision",
                    )
                    check(0 <= r["unit_call_differences"] <= r["units"], "question calls")
                    for k in (
                        "raw_goal_differences",
                        "transition_differences",
                        "scheduled_goal_differences",
                    ):
                        check(0 <= r[k] <= r["inputs"], "whole-task calls")
        check_localization(
            read(DATA / split / "localization.json"), read(DATA / split / "auxiliary.json"), summary, width
        )
        check_auxiliary(
            read(DATA / split / "auxiliary.json"),
            read(DATA / split / "legacy.json"),
            n,
            summary["methods"]["combined"]["zero"]["successes"],
        )
        print(split, n, "attempts,", len(lock["readers"]), "systems verified")
    print("Aggregate release verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gr3", type=Path, help="Also check upstream source in the pinned PR 56 checkout")
    verify(parser.parse_args().gr3)
