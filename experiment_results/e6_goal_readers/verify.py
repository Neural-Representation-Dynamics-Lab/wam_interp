"""Verify the aggregate numerical release. Run from any directory with Python 3.10+.

This offline verifier checks arithmetic and internal consistency. It cannot
certify unshared images, predictions, or a re-training of the neural readers.
"""
from __future__ import annotations

import math

from audit import (
    check, check_fields, check_interval, check_matrix, counts, paired,
    ratio, read, same,
)
from measurement import screen_checks
from ordinal import evaluate, merge


def verify_ordinal():
    report = read("robojudge")
    official = report["official"]
    sums = official["sums"]
    check(official["n"] == 800 and len(sums) == 8, "Expected eight sources, 800 videos")
    result = report["raw_metrics"]
    totals = {a: merge(o[a] for o in sums.values()) for a in ("PA", "IA")}
    totals["pooled"] = merge(totals.values())
    for name, s in totals.items():
        z = evaluate(s)
        n = 1600 if name == "pooled" else 800
        same(z["n"], n)
        same(z["difference"], result[name]["difference"])
        for key in ("greedy", "expectation"):
            rounded = official["matched"][key]["Overall" if name == "pooled" else name]
            observed = result[name][key]
            same(n, observed["n"])
            same(n, rounded["n"])
            for metric in ("pearson", "mse", "mae"):
                same(z[key][metric], observed[metric])
                if metric in rounded:
                    same(observed[metric], rounded[metric], 5.01e-7)
            same(observed["mse"] * n, observed["squared_error"])
            same(observed["exact"] / n, rounded["exact"], 5.01e-7)
        for metric in ("mae", "mse"):
            same(z["expectation"][metric] - z["greedy"][metric], result[name][metric + "_change"])
    for key in ("greedy", "expectation"):
        same(sum(result[q][key]["pearson"] for q in ("IA", "PA")) / 2, result["macro"][key])
    same(result["macro"]["difference"], result["macro"]["expectation"] - result["macro"]["greedy"])
    for drop in sums:
        for j, axis in enumerate(("PA", "IA")):
            subset = evaluate(merge(z[axis] for k, z in sums.items() if k != drop))
            hard = subset["greedy"]
            soft = subset["expectation"]
            metrics = (hard["pearson"], soft["pearson"], subset["difference"],
                       soft["mse"] - hard["mse"], soft["mae"] - hard["mae"])
            for expected, actual in zip(metrics, report["omit_source"][drop][j], strict=True):
                same(expected, actual)
    for k, count in (("task", 558), ("generator", 20), ("source", 8), ("instruction", 547)):
        ci = report[k + "_ci"]
        same(ci["groups"], count)
        same(ci["n"], 10000)
        for values in ci["intervals"].values():
            same(values["usable"], 10000)
            for metric in ("greedy", "expectation", "delta", "mse_change", "mae_change"):
                low, high = values[metric]
                check(low <= high, "Invalid bootstrap interval")
    overlap = report["release_overlap"]
    same(overlap["test_unique_blobs"], 800)
    same(overlap["blobs_equal"], overlap["union"]["same_byte_count"])
    same(report["exclusion"]["n"], 800 - overlap["blobs_equal"])
    for scope in (report, report["exclusion"]):
        for item in scope["completion"].values():
            group = item["within_task"]
            for triple in group["counts_order_tie_reverse"]:
                same(sum(triple), group["crosses"])
            same(group["unweighted_gain"], group["unweighted_expectation"] - group["unweighted_greedy"])
            marginal = item["marginal"]
            same(marginal["delta"], marginal["expectation"] - marginal["greedy"])
    print(f'RoboJudge-Bench  {result["pooled"]["greedy"]["pearson"]:.6f} -> '
          f'{result["pooled"]["expectation"]["pearson"]:.6f}  (1,600 ratings)')


def check_reward(data, n):
    same(data["pairs"], n)
    same(data["available"], data["ordered"] + data["reversed"] + data["ties"])
    check(0 <= data["available"] <= n, "Invalid reward pair count")
    for arm in data["thresholds"].values():
        paired(arm, n)


def rank(group, key):
    d = group[key]
    return -d["both"], d["fp"], d["unknown_negative"] + d["unknown_positive"], key


def verify_screen():
    x = read("screen")
    dev = x["development"]
    dev_scores = dev["summary"]
    check(x["selection_sha256"] == "c31bafe56b44e1918dcab7a781a39e22d59841849d0ffbd1cbd721e3a58c5f83",
          "Selection commitment differs")
    for arm in dev_scores.values():
        paired(arm, 80)
    accepted = {}
    for model in dev["configured"]:
        options = [k for k in dev_scores
                   if k.startswith(model + "-") and dev["top_token_valid"][k] > 0]
        if options:
            accepted[model] = min(options, key=lambda k: rank(dev_scores, k))
    check(accepted == dev["per_model"], "Development selection differs")
    candidates = sorted(accepted.values(), key=lambda k: rank(dev_scores, k))
    check(candidates[:3] == dev["majority"], "Vote membership differs")
    if len(candidates) >= 2:
        candidates.append("majority")
    winner = min(candidates, key=lambda k: rank(dev_scores, k))
    check(x["winner"] == dev["winner"] == winner, "Winner differs")
    outcomes = []
    for view in ("real", "rt"):
        v = x["results"][view]
        for section, n in (("spatial", 100), ("stove", 20), ("forced", 100)):
            for row in v[section].values():
                paired(row, n)
        for part in ("by_task", "by_policy"):
            for k, groups in v[part].items():
                for row in groups.values():
                    paired(row, 20)
                for field, count in v["spatial"][k].items():
                    same(sum(q[field] for q in groups.values()), count)
        scores = v["spatial"]
        ref = min(("committee", "two_of_three"), key=lambda k: rank(scores, k))
        check(v["stronger"] == ref, "Reference differs")
        rule = screen_checks(scores[winner], scores[ref])
        check(v["conditions"] == rule and all(rule.values()) == v["passed"], "Screen verdict differs")
        delta = scores[winner]["both"] - scores[ref]["both"]
        same(v["paired"]["wins"] - v["paired"]["losses"], delta)
        same(v["paired"]["difference_pp"], delta)
        outcomes.append(v["passed"])
        for model in x["reward"].values():
            check_reward(model[view]["spatial"], 100)
            check_reward(model[view]["stove"], 20)
    check(all(outcomes) == x["passed"], "Expected both screens to pass together")
    b = read("transitions")
    same(b["possible"], 456)
    same(sum(row["missing"] for row in b["missing"]) + b["pairs"], b["possible"])
    same(b["pairs"], 430)
    for a in b["readers"].values():
        paired(a["ordinary"], 430)
        paired(a["covered"], 430)
        for part in ("ordinary_by_suite", "ordinary_by_task"):
            for k, total in a["ordinary"].items():
                same(sum(d[k] for d in a[part].values()), total)
        check(0 <= a["both_right"] <= a["flipped"] <= a["both_answered"] <= a["other_questions"] == 406,
              "Invalid other-question counts")
    for r in b["reward"].values():
        check_reward(r, 430)
    print(f'Paired screen    {winner}, passed both streams = {x["passed"]}')


def verify_speed():
    from statistics import median

    r = read("timing")
    for k, test in r.items():
        for b, size in (("12", 860), ("1", 120)):
            group = test[b]
            small, large = group["v01"], group[k]
            same(group["n"], size)
            same(group["blocks"], math.ceil(size / int(b)))
            for member in (small, large):
                secs = member["seconds"]
                check(len(secs) == 3 and min(secs) > 0, "Invalid time")
                t = median(secs)
                same(t, member["median_seconds"])
                same(size / t, member["queries_per_second"])
                same(t * 1000 / size, member["mean_per_query_ms"])
                first = member["first_pass"]
                c = counts(first["per_query"])
                same(c.n, size)
                if size == 860:
                    p = first["pairs"]
                    paired(p, 430)
                    for field in ("tn", "fp", "tp", "fn"):
                        same(p[field], getattr(c, field))
            ratios = [x / y for x, y in zip(large["seconds"], small["seconds"], strict=True)]
            check_fields(group, {"speed_ratio": ratios, "median_ratio": median(ratios)})
            print(f'Speed ratio      {k} / v01  batch {b:>2}  {median(ratios):.2f}x')


def check_grades(report, totals):
    matrix = report["matrix"]
    check(len(matrix) == 3 and all(len(row) == 4 for row in matrix), "Bad completion matrix")
    check([sum(row) for row in matrix] == totals, "Grade totals differ")
    same(report["total"], sum(totals))
    same(report["answered"], sum(totals) - sum(row[3] for row in matrix))
    same(report["correct"], sum(row[i] for i, row in enumerate(matrix)))
    same(report["mae_sum"], sum(
        abs(i-j)*row[j] for i, row in enumerate(matrix) for j in range(3)
    ))
    if min(totals):
        same(report["balanced"], sum(matrix[i][i] / n for i, n in enumerate(totals)) / 3)
    for k, idx in (("full_vs_incomplete", [0, 1, 2]), ("full_vs_zero", [0, 2])):
        remap = [[0] * 3 for _ in range(2)]
        for i in idx:
            for j, n in enumerate(matrix[i]):
                remap[int(i == 2)][[0, 0, 1, 2][j]] += n
        check_fields(report[k], {
            "total": sum(map(sum, remap)), "answered": sum(sum(z[:2]) for z in remap),
            "correct": remap[0][0] + remap[1][1],
        })
        check(remap == report[k]["matrix"], "Binary remapping differs")


def verify_completion():
    grades = read("completion")
    public = read("public-readers")
    totals = public["n_goal"]
    check(totals == [267, 337, 196], "Unknown benchmark composition")
    same(grades["n"], 800)
    matrix = public["human_ia_by_goal"]
    check(totals == list(map(sum, zip(*matrix))), "Human goal counts differ")
    check(public["n_ia"] == list(map(sum, matrix)), "Human rating counts differ")
    for arm in public["methods"].values():
        same(arm["profile"]["calls"], 800)
        if "ordinal" in arm:
            check_grades(arm["ordinal"], totals)
            parts = list(arm["by_dataset"].values())
            for i in range(3):
                for j in range(4):
                    same(arm["ordinal"]["matrix"][i][j],
                         sum(cell["ordinal"]["matrix"][i][j] for cell in parts))
    m = grades["methods"]
    check(m["three_direct"]["exact"] == public["methods"]["judge-external-adapted"]["ordinal"],
          "Different three-image direct answers")
    for x in m.values():
        mat = x["responses"]
        same(x["valid"], x["exact"]["answered"])
        check_grades(x["exact"], totals)
        for full, reduced in zip(mat, x["exact"]["matrix"], strict=True):
            check(len(full) == 5 and full[:3] + [sum(full[3:])] == reduced, "Answer counts differ")
        same(x["undecidable"], sum(r[3] for r in mat))
        same(x["invalid"], sum(r[4] for r in mat))
        same(x["end_correct"], mat[0][0] + mat[2][2])
        same(x["end_coverage"], sum(mat[i][j] for i in (0, 2) for j in (0, 2)))
        same(x["end_n"], sum(totals[::2]))
        same(x["precision_complete"], ratio(mat[2][2], sum(r[2] for r in mat)))
    for key, a, b in [
        ("main", "video_evidence", "three_direct"),
        ("video_fixed_direct", "video_direct", "three_direct"),
        ("video_fixed_description", "video_evidence", "three_evidence"),
        ("description_fixed_video", "video_evidence", "video_direct"),
        ("description_fixed_images", "three_evidence", "three_direct"),
    ]:
        q = grades["contrasts"][key]
        same(q["n"], 463)
        same(q["wins"] + q["both"], m[a]["end_correct"])
        same(q["losses"] + q["both"], m[b]["end_correct"])
        same(q["wins"] + q["losses"] + q["both"] + q["neither"], q["n"])
        same(q["difference_pp"], 100 * (q["wins"] - q["losses"]) / q["n"])
        change, size = map(sum, zip(*q["source_gain_n"].values()))
        same(size, q["n"])
        same(change, q["wins"] - q["losses"])
        check_interval(q["ci"])
    print(f'Completion       {m["three_direct"]["end_correct"]} -> '
          f'{m["video_evidence"]["end_correct"]} / 463 end categories')


def verify_realism():
    r = read("physical-transfer")
    source = r["source"]
    check_fields(source, {"videos": 891, "reference": 130, "starts": 239})
    checks = r["results"]
    primary = checks["regimes"]["primary"]
    check_fields(primary, {"n": 634, "positive": 577})
    for sub in ("regimes", "law"):
        for row in checks[sub].values():
            for v in row["methods"].values():
                c = counts(v["counts"])
                same(c.n, row["n"])
                same(c.pos, row["positive"])
                same(v["accepts"], c.tn+c.fn)
                same(v["violations_accepted"], c.fn)
                same(v["violation_rate_accepted"], ratio(c.fn, c.tn+c.fn))
            pair = row["ordering"]
            if pair["matched"]:
                same(pair["difference"], pair["soft"] - pair["greedy"])
                for members in pair["counts"].values():
                    same(sum(members) + pair["unavailable"], pair["pairs"])
    for stat in ("n", "positive"):
        same(sum(x[stat] for x in checks["generators"].values()), primary[stat])
    q = primary["ordering"]
    same(q["matched"], 28)
    same(q["pairs"], 102)
    print(f'Plausibility     {q["greedy"]:.4f} -> {q["soft"]:.4f}  (28 eligible inputs)')


def verify_preferences():
    x = read("preference-transfer")
    f = x["transfer"]
    check_fields(f, {"inputs": 126, "comparisons": 40455, "instructions": 125,
                     "generators": 26, "clips": 3256})
    same(x["protocol"]["media"]["videos"], f["clips"])
    same(sum(f["input_counts"].values()), f["inputs"])
    all_results = f["all"]
    parts = list(f["categories"].values())
    for key in ("weighted", "majority"):
        overall = all_results[key]
        same(overall["pairs"], f["comparisons"])
        for unit, count in (("equal_input", "inputs"), ("equal_pair", "pairs")):
            for method, mean in overall[unit].items():
                same(sum(a[key][count] * a[key][unit][method] for a in parts) / overall[count], mean)
        q = overall["equal_input"]
        for item, a, b in [("change", "expectation", "greedy"),
                           ("minus_rating_prior", "expectation", "prior_expectation"),
                           ("greedy_minus_prior", "greedy", "prior_greedy")]:
            change = overall[item]
            same(change["delta"], q[a]-q[b])
            same(change["positive"] + change["negative"] + change["tied"], f["inputs"])
            check_interval(change["stratified"])
            check_interval(change["command"])
        c = all_results["agreements"]
        same(c["signed_votes"] + c["annotator_draw"], c["available"])
        same(c["answers"]["n"], c["signed_votes"])
        blocks = ("tie_broken", "unresolved", "turned", "same_sign")
        for field in ("n", "right", "wrong", "ties"):
            same(sum(c[part][field] for part in blocks), c["answers"][field])
    q = all_results["weighted"]["equal_input"]
    print(f'Preference       {q["greedy"]:.4f} -> {q["expectation"]:.4f}  (126 inputs)')


def verify_consensus():
    a = read("concordance")
    original = read("completion")["methods"]
    same(a["groups"], 558)
    for label, arm in a["measures"].items():
        c = counts(arm)
        same(c.n, 800)
        same(c.pos, 196)
        same(sum(arm["fp_by_grade"]), c.fp)
        same(sum(arm["unresolved_by_grade"]), c.unknown_neg + c.unknown_pos)
        same(arm["recall_full"], c.tp / c.pos)
        if label in original:
            mat = original[label]["responses"]
            same(c.tp, mat[2][2])
            same(c.fp, mat[0][2] + mat[1][2])
        if label.startswith("concur"):
            for parent in arm["rules"]:
                values = a["measures"][parent]
                for k in ("tn", "tp", "fn", "fp"):
                    check(arm[k] <= values[k], "Inconsistent unanimity counts")
    for source, z in a["differences"].items():
        high, low = [original[source + "_" + stem] for stem in ("evidence", "direct")]
        same(z["exact_pp"]["delta"], (high["exact"]["correct"] - low["exact"]["correct"]) / 8)
        same(z["mean_recall_pp"]["delta"], 100 * (high["exact"]["balanced"] - low["exact"]["balanced"]))
        for i, name in enumerate(("none", "intermediate", "full")):
            change = high["responses"][i][i] - low["responses"][i][i]
            same(z[name + "_recall_pp"]["delta"], 100 * change / sum(low["responses"][i]))
        for arm in z.values():
            check_interval(arm)
    print("Consistency      Unanimity compared with all five component answers")


def verify_direct():
    from statistics import median

    raw = read("timing-direct")
    for method, records in raw.items():
        for group in ("resident", "end"):
            for b in (12, 48):
                report = records[f"{group}_{b}"]
                same(report["n"], 860)
                same(report["blocks"], math.ceil(860 / b))
                same(report["batch"], b)
                for name in ("v01", method):
                    item = report[name]
                    times = item["seconds"]
                    check(len(times) == 3 and min(times) > 0, "Check paired timings")
                    same(item["median_seconds"], median(times))
                    same(counts(item["first_pass"]["per_query"]).n, 860)
                    paired(item["first_pass"]["pairs"], 430)
                ratios = [x / y for x, y in zip(report[method]["seconds"], report["v01"]["seconds"], strict=True)]
                check_fields(report, {"speed_ratio": ratios, "median_ratio": median(ratios)})
                print(f"Direct ratio     {method} / v01  {group} batch {b}  {median(ratios):.2f}x")


def verify_replay():
    from replay_check import compare
    record = read("replay")
    full = record["original"]["800"]
    small = record["original"]["16"]
    reference = read("robojudge")["raw_metrics"]
    for k in ("PA", "IA", "pooled"):
        for which in ("greedy", "expectation"):
            same(full["ratings"]["scores"][k][which]["pearson"], reference[k][which]["pearson"])
    for arm, m in full["completion"]["responses"].items():
        check(m == read("completion")["methods"][arm]["responses"], "Completion table changed")
    for n, reports in ((800, full), (16, small), (16, record["small_replay"])):
        for r in reports.values():
            same(r["requested"], n)
        same(reports["ratings"]["both_valid"], n)
        for matrix in reports["completion"]["responses"].values():
            check(len(matrix) == 3 and all(len(r) == 5 for r in matrix), "Check matrix")
            same(sum(map(sum, matrix)), n)
    for arm, got in record["small_replay"].items():
        diff = compare(small[arm], got)
        same(diff["sequence_match"], record["difference"]["exact_sequence_checks"][arm])
        if arm == "ratings":
            for key in ("comparisons", "max_discrepancy"):
                same(diff[key], record["difference"][arm][key])
        else:
            for key, m in got["responses"].items():
                from replay_check import distances
                same(sum(distances(small[arm]["responses"][key], m)), record["difference"][arm][key])
        print(f"Public replay    {arm}  16 clips  exact sequence agreement {diff['sequence_match']}")


def verify_matched():
    r = read("matched")
    a = r["ledger"]
    same(a["complete"], a["later"] + a["initial"])
    same(a["later"], a["unpaired"] + 2 * a["matched"])
    same(a["eligible"], a["matched"] - a["inconsistent_vector"] - a["initially_true"])
    z = r["panels"]["all"]
    same(a["eligible"], z["eligible"])
    for item in r["panels"].values():
        d = item["discordant"]
        same(item["eligible"], d + item["both_true"] + item["both_false"])
        same(d, item["base_only"] + item["variant_only"])
        check(0 <= item["distinct"] <= min(60, d), "Distinct starts")
        same(item["diagnostics"]["sum"] * 2, item["original_assign"] - item["exchanged_assign"])
        for section in ("scores", "deltas"):
            for name, result in item[section].items():
                v = result["histogram"]
                n = result["n"]
                check(len(v) == 5 and all(x >= 0 for x in v), "Paired histogram")
                same(sum(v), n)
                same(result["sum"], sum((i - 2) * x / 2 for i, x in enumerate(v)))
                same(result["mean"], ratio(result["sum"], n))
                if section == "scores":
                    same(sum(v[:2]), 0)
                if "other" not in name:
                    same(n, d)
                if section == "deltas":
                    x, y = (item["scores"][part] for part in name.split("__"))
                    if x["n"] == y["n"]:
                        same(result["sum"], x["sum"] - y["sum"])
        same(item["scores"]["always_base"]["sum"], item["base_only"])
        correct = item["scores"]["imag_selected"]
        same(item["diagnostics"]["sum"], 2 * correct["sum"] - d)
    print(f"Matched starts    {a['eligible']} eligible pairs  {z['discordant']} discordant")


def verify_deployment():
    from statistics import median
    data = read("deployment")["profiles"]
    check(set(data) == {"judge_12", "judge_1", "qwen_12", "qwen_1"}, "Expected 4 timing panels")
    for name, panel in data.items():
        b = panel["batch"]
        n = panel["n"]
        same(n, 380 if b == 12 else 120)
        same(panel["success"] + panel["timeout"], 100)
        check(b in (1, 12), "Unknown deployment batch")
        check(len(panel["setup_seconds"]) == 5 and min(panel["setup_seconds"]) > 0, "Setup cost")
        entries = panel["methods"]
        check(set(entries) == {"locked", "graph", "four", "single"}, "Missing cost arm")
        for tag, r in entries.items():
            same(counts(r["answers"]).n, n)
            check(len(r["seconds"]) == 3 and min(r["seconds"]) > 0, "Deployment timing")
            same(median(r["seconds"]), r["median_seconds"])
            if b == 12:
                check_matrix(r["joint_success"], panel["success"])
                check_matrix(r["joint_timeout"], panel["timeout"])
                same(r["both_correct"], r["joint_success"]["correct_both"] + r["joint_timeout"]["both_no"])
            if tag == "locked":
                same(r["differ_eager"], 0)
        for pair, ratio_ in panel["ratios"].items():
            key, ref = pair.split("__")
            for first, second, value in zip(entries[key]["seconds"], entries[ref]["seconds"],
                                           ratio_["per_pass"], strict=True):
                same(first / second, value)
            same(median(ratio_["per_pass"]), ratio_["median"])
        v = panel["ratios"]["four__locked"]["median"]
        print(f"Deployment       {name} four images vs locked  {v:.2f}x")


def verify_confidence():
    q = read("digit-confidence")
    paired_ = q["paired"]
    check(len(paired_["by_source"]) == 8, "Expected eight public sources")
    same(sum(row[0] for row in paired_["by_source"]), 800)
    values = {}
    for j, axis in enumerate(("PA", "IA")):
        v = q["ratings"][axis]
        same(v["n"], 800)
        rep = read("robojudge")["raw_metrics"][axis]["greedy"]
        error = sum(v["point_errors"]) / (4 * v["n"])
        val = sum(sum(v[k]) for k in ("positive", "sum_squares")) - 2 * sum(v["cross"])
        same(error, v["point"])
        same(error, rep["mae"] / 4)
        same(v["distribution"], val / (4 * v["n"]))
        same(v["reduction"], error - v["distribution"])
        same(v["reduction"], sum(row[1+j] for row in paired_["by_source"]) / v["n"])
        check_interval(paired_["ci"][axis])
        values[axis] = v["reduction"]
        parts = v["confidence"]
        same(len(parts), 5)
        for part, lo, hi in zip(parts, (.2, .5, .75, .9, .2), (.5, .75, .9, 1., 1.), strict=True):
            check(0 <= part["hits"] <= part["n"], "Invalid hit count")
            check(part["n"]*lo - 1e-8 <= part["sum_max"] <= part["n"]*hi + 1e-8, "Wrong confidence bucket")
        for key in ("n", "hits", "sum_max"):
            same(sum(b[key] for b in parts[:-1]), parts[-1][key])
        same(parts[-1]["n"], 800)
        same(parts[-1]["hits"], rep["exact"])
    check_interval(paired_["ci"]["pooled"])
    results = q["ratings"]["IA"]["highest"]
    for k in ("high", "all"):
        same(sum(results[k]["goal"]), results[k]["n"])
        check(0 <= results[k]["five"] <= results[k]["n"], "Impossible match count")
    check(all(x <= y for x, y in zip(results["high"]["goal"], results["all"]["goal"], strict=True)),
          "Subset larger than full set")
    count = results["high"]
    print(f"Rating evidence  {count['goal'][2]}/{count['n']} high-confidence top ratings on complete tasks")


def main():
    from calibration import verify_calibration
    from verify_appearance import verify_appearance
    from verify_tables import verify_tables
    from verify_episodic import verify_episodic
    from verify_rewards import verify_rewards
    from verify_change import verify_change
    from verify_margins import verify_margins
    from verify_held import verify_held
    from verify_thresholds import verify_thresholds
    from verify_reader_tables import verify_reader_tables
    from verify_cameras import verify_cameras
    from verify_lag import verify_lag
    from verify_fixtures import verify_fixtures
    from verify_grades import verify_grades
    from verify_comparison import verify_comparison
    from verify_rating_tables import verify_rating_tables
    from verify_groups import verify_groups
    from verify_matchups import verify_matchups
    from verify_history import verify_history
    from reading_bounds import verify_bounds
    from verify_collisions import verify_collisions
    from verify_choice import verify_choice
    from verify_limits import verify_limits
    from verify_stopping import verify_stopping
    from verify_scheduled import verify_scheduled
    from verify_rating_transfer import verify_rating_transfer
    from verify_supervisor import verify_supervisor
    from verify_clock import verify_clock
    from verify_visibility import verify_visibility
    from verify_repeat import verify_repeat
    from verify_factor import verify_factor
    from verify_conditional import verify_conditional
    from verify_controls import verify_provenance, verify_rollup, verify_selection, verify_stress
    from verify_extension import verify_extension, verify_order
    from verify_external import verify_world, verify_native
    from verify_joint import verify_joint
    from verify_onset import calibration, verify_ramp
    from verify_prediction import verify_motion, verify_prediction
    from verify_timeline import verify_timeline

    verify_provenance()
    verify_selection()
    verify_calibration()
    verify_ordinal()
    verify_confidence()

    verify_screen()
    verify_speed()
    verify_completion()
    verify_realism()
    verify_preferences()
    verify_consensus()
    verify_direct()
    verify_replay()
    verify_matched()
    verify_deployment()
    verify_rollup("retrospective", 100)
    verify_rollup("prospective", 600)
    verify_stress()
    verify_world()
    verify_native()
    verify_prediction("previous")
    verify_prediction("new")
    verify_conditional()
    verify_factor()
    verify_repeat()
    verify_visibility()
    verify_clock()
    verify_supervisor()
    verify_rating_transfer()
    verify_scheduled()
    verify_stopping()
    verify_limits()
    verify_choice()
    verify_collisions()
    verify_bounds()
    verify_history()
    verify_matchups()
    verify_groups()
    verify_rating_tables()
    verify_comparison()
    verify_grades()
    verify_fixtures()
    verify_lag()
    verify_cameras()
    verify_reader_tables()
    verify_thresholds()
    verify_held()
    verify_margins()
    verify_change()
    verify_rewards()
    verify_episodic()
    verify_tables()
    verify_appearance()
    verify_motion()
    verify_timeline()
    calibration()
    verify_ramp()
    verify_joint()
    verify_order()
    verify_extension()


if __name__ == "__main__":
    main()
