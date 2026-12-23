"""Audit the E6 aggregate release. Standard library, Python 3.10 or newer.

Checks arithmetic and agreement between independently reduced tables. There
are no images, predictions attached to episodes, or simulator trajectories
here. For pooled motion intervals run uncertainty.py. Model fits and other
intervals require the separate research archive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

POLICIES = ("fastwam_idm", "fasterwam", "longwam_idm", "openwam", "lingbot_va")
PANELS = {"primary": (600, 30), "third": (300, 30), "fresh": (100, 10)}
GROUPS = {"all", "transfer", "idb", "ood", *POLICIES}
BASE = Path(__file__).resolve().parent


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    check(math.isclose(a, b, abs_tol=1e-9, rel_tol=1e-9), f"{a} != {b}")


def unique(items):
    data = dict(items)
    check(len(data) == len(items), "Duplicate object key")
    return data


def load(path):
    data = json.loads(path.read_bytes(), object_pairs_hook=unique)

    def validate(x):
        if isinstance(x, dict):
            for v in x.values():
                validate(v)
        elif isinstance(x, list):
            for v in x:
                validate(v)
        elif isinstance(x, float):
            check(math.isfinite(x), "Nonfinite estimate")

    validate(data)
    return data


def digest(path):
    raw = path.read_bytes()
    if path.suffix in (".md", ".py", ".json"):
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def integrity(folder):
    manifest = load(folder / "manifest.json")
    expected = {"README.md", "METHODS.md", "verify.py", "test_results.py", "figures.py", "uncertainty.py"}
    expected.update(
        "figures/" + name + ".png"
        for name in ("motion", "prediction", "branches", "filter", "readers", "support", "timing")
    )
    expected.update(
        "numbers/" + name + ".json"
        for name in (
            "branch_comparison",
            "design",
            "sensitivity",
            "paired_changes",
            "paired_scenes",
            "external",
            "terminal",
        )
    )
    expected.update(
        f"numbers/{panel}-{name}.json"
        for panel in PANELS
        for name in ("motion", "observer", "readings", "prediction")
    )
    check(isinstance(manifest, dict) and manifest.keys() == expected, "Release inventory")
    for name, sha in manifest.items():
        path = (folder / name).resolve()
        check(path.is_relative_to(folder.resolve()) and path.is_file(), name)
        check(sha == digest(path), f"Content mismatch in {name}")
    for name in ["numbers", "figures"]:
        actual = {p.relative_to(folder).as_posix() for p in (folder / name).rglob("*") if p.is_file()}
        listed = {k for k in manifest if k.startswith(name + "/")}
        check(actual == listed and listed, f"Unexpected or missing {name} files")
    return len(manifest)


def gains(values):
    for key, left, right in [
        ("track_gain", "lookup", "forecast"),
        ("local_gain", "lookup", "local"),
        ("vs_fit", "fitted", "local"),
        ("track_gap", "forecast", "tracked"),
    ]:
        if {left, right, key} <= values.keys():
            close(values[key], values[left] - values[right])


def motion(panel, report):
    expected, starts = PANELS[panel]
    rows, totals = report["cells"], report["total"]
    check(set(rows) == set(POLICIES), "Policy set")
    check(all(set(r) == {"ordinary", "shift"} for r in rows.values()), "Appearance set")
    cells = [c for m in rows.values() for c in m.values()]
    check(sum(c["n"] for c in cells) == totals["episodes"] == expected, "Episode total")
    check(sum(c["success"] for c in cells) == totals["success"], "Success count")
    check(sum(c["all"]["windows"] for c in cells) == totals["windows"], "Window total")
    check(sum(c["kept"]["windows"] for c in cells) == totals["kept"], "Filter total")
    check(totals["physical_starts"] == starts, "Matched starts")
    for c in cells:
        check(c["n"] == expected // 10 and 0 <= c["success"] <= c["n"], "Cell size")
        full, kept, excluded = [c[k] for k in ("all", "kept", "excluded")]
        check(full["tasks"] == 10 and full["starts"] == starts, "Missing task or start")
        check(full["windows"] == kept["windows"] + excluded["windows"], "Filter complement")
        for section in [full, kept, excluded]:
            if section["windows"]:
                gains(section["mean"])
        if kept["windows"]:
            delta = c["selection"]
            close(delta["change"], kept["mean"]["track_gain"] - full["mean"]["track_gain"])
            close(delta["lookup"], kept["mean"]["lookup"] - full["mean"]["lookup"])
            close(delta["track_agreement"], full["mean"]["tracked"] - kept["mean"]["tracked"])
            close(delta["reference_gap"], full["mean"]["track_gap"] - kept["mean"]["track_gap"])
            close(delta["change"], delta["lookup"] + delta["reference_gap"] + delta["track_agreement"])
    for mode in ["all", "kept"]:
        field = mode + "_cells_mean"
        if field not in totals:
            continue
        for key, x in totals[field].items():
            close(x, fmean(c[mode]["mean"][key] for c in cells))
            if mode == "all":
                close(x, totals["weighted"]["mean"][key])
            if key.endswith("_gain") and mode == "all":
                close(
                    totals[key.split("_")[0] + "_positive"], sum(c[mode]["mean"][key] > 0 for c in cells)
                )
    for key, s in (report["paired"] or {}).items():
        close(
            s["shift_minus_ordinary"],
            fmean(
                r["shift"]["all"]["mean"][key] - r["ordinary"]["all"]["mean"][key] for r in rows.values()
            ),
        )
    sweep = totals["thresholds"]
    check([z["limit_px"] for z in sweep] == [1, 2, 3, 4, 6], "Threshold sweep")
    sizes = [z["windows"] for z in sweep]
    check(sizes == sorted(sizes) and sizes[1] == totals["kept"], "Filter nesting")
    summaries = report["pooled_means"]
    for pathway, models in {
        "forecast_decode": (POLICIES[0], *POLICIES[3:]),
        "diagnostic_decode": POLICIES[1:3],
    }.items():
        part = totals["pathways"][pathway]
        members = [r for m in models for r in rows[m].values()]
        check(part["episodes"] == sum(row["n"] for row in members), "Pathway sample")
        check(part["windows"] == sum(row["all"]["windows"] for row in members), "Pathway windows")
        check(
            pathway in summaries and summaries[pathway]["min_trials"] == part["episodes"] // starts,
            "Pooled pathway coverage",
        )
        for k in ("track_gain", "local_gain", "vs_fit", "track_gap"):
            close(part["mean"][k], fmean(row["all"]["mean"][k] for row in members))
    check("full" in summaries and "limit_2" in summaries, "Missing pooled evidence")
    check(("commands" in summaries) == (panel != "fresh"), "Availability of motion plan controls")
    for key, data in summaries.items():
        check(4 <= data["min_trials"] <= data["max_trials"] <= expected // starts, "Pooled trial support")
        if key == "paired":
            stats = {k: v["shift_minus_ordinary"] for k, v in report["paired"].items()}
        elif key == "full":
            stats = totals["weighted"]["mean"]
        elif key in totals["pathways"]:
            stats = totals["pathways"][key]["mean"]
        elif key == "commands":
            stats = totals["motion_given_commands"]["mean"]
        else:
            (record,) = [v for v in sweep if key == "limit_" + str(v["limit_px"])]
            stats = record["mean"]
        check(stats.keys() == data["mean"].keys(), "Pooled estimate inventory")
        for k, means in data["mean"].items():
            check(len(means) == starts, "Pooled start count")
            close(fmean(means), stats[k])
    return totals


def pass_test(pos, neg, tp, fp):
    check(0 <= tp <= pos and 0 <= fp <= neg, "Control confusion counts")
    return pos >= 1 and neg >= 50 and 50 * fp <= neg and 10 * (tp * neg - fp * pos) >= 7 * pos * neg


def observer(stage, report, totals):
    check(report["checked_generated_labels"] == 0, "Unverified generated label")
    check(set(report["groups"]) == GROUPS and report["questions"] == 19, "Goal coverage")
    methods, rows = report["methods"], report["controls"]
    check(len(rows) == (0 if stage == "fresh" else 190), "Anonymous control strata")
    methods0 = ["committee", "two_of_three"]
    check(methods[:2] == methods0, "Common observer set")
    ref = report["groups"]["all"]
    check(ref["terminal"]["success"] == totals["success"], "Terminal confusion support")
    for group, g in report["groups"].items():
        t = g["terminal"]
        check(t["n"] == t["success"] + t["failure"], "Outcome totals")
        check(t["correct"] + t["miss"] == t["success"], "First alarm totals")
        check(0 <= t["failed"] <= t["early"] <= t["n"], "Early alarm counts")
        check(t["boundary"] <= t["adjacent"] <= t["success"], "Pair support")
        if group in POLICIES:
            check(t["n"] == totals["episodes"] // 5, "Policy size")
        for method in methods:
            entry = g[method]
            check(entry["passed"] <= g["supported"] <= g["cells"], "Supported cells")
            if method in methods0:
                check(
                    entry["selected"] == entry["rechecked"] + entry["failed"] + entry["untestable"],
                    "Frozen screen denominator",
                )
            for view in ("real", "rt"):
                v = entry[view]
                check(v["errors"] == v["fp"] + v["fn"], "Label errors")
                check(v["n"] == v["tp"] + v["tn"] + v["errors"], "Control support")
                if group == "all":
                    check(v["n"] == report["decisions"], "Decision total")
                    for k in ("n", "tp", "fp", "fn", "tn"):
                        check(sum(report["groups"][m][method][view][k] for m in POLICIES) == v[k], k)
    if not rows:
        return
    check(len(rows) == ref["cells"], "Number of eligibility tests")
    check(sum(r[2] >= 1 and r[3] >= 50 for r in rows) == ref["supported"], "Eligibility")
    check(sum(r[2] + r[3] for r in rows) == report["decisions"], "Control questions")
    for idx, method in enumerate(methods):
        passed = []
        for r in rows:
            pos, neg = r[2:4]
            tp, fp, rt_tp, rt_fp = r[6 + idx]
            tests = [pass_test(pos, neg, tp, fp), pass_test(pos, neg, rt_tp, rt_fp)]
            passed.append(all(tests))
            if stage == "primary" and idx < 2:
                check((all(tests) and min(r[4:6]) >= 2) == r[-2 + idx], "Initial screen")
        check(sum(passed) == ref[method]["passed"], "Joint control gate")
        if idx < 2:
            selected = [r[-2 + idx] for r in rows]
            check(sum(selected) == ref[method]["selected"], "Fixed screen")
            check(sum(p and s for p, s in zip(passed, selected)) == ref[method]["rechecked"], "Repeat")
        for j, view in enumerate(("real", "rt")):
            for i, k in enumerate(("tp", "fp")):
                check(sum(r[6 + idx][2 * j + i] for r in rows) == ref[method][view][k], k)


def precision(curve, n, positives):
    """Integral of precision at increasing recall, with each tied group added at once."""
    hits = size = 0
    terms = []
    for correct, total in curve:
        check(0 < correct - hits <= total - size and total <= n, "Invalid precision/recall counts")
        terms.append((correct - hits) * correct / total)
        hits, size = correct, total
    check(hits == positives and hits > 0, "Missing positive rank")
    return math.fsum(terms) / hits


def contrast(row, detailed):
    n, pos = row["queries"], row["events"]
    check(0 <= pos <= n, "Event frequency")
    old, new = row["before"], row["after"]
    for obj in (old, new):
        check(obj["tp"] + obj["fn"] == pos and obj["fp"] + obj["tn"] == n - pos, "Alert counts")
        check(0 <= obj["brier"] <= 1, "Brier score")
        if detailed and pos:
            close(precision(obj["pr_counts"], n, pos), obj["ap"])
            close(sum(obj["sse"]) / n, obj["brier"])
    if pos:
        close(row["ap_change"], new["ap"] - old["ap"])
    else:
        check(row["ap_change"] is None, "Undefined average precision")
    close(row["brier_change"], new["brier"] - old["brier"])


def target_roles(report):
    policies = ("transfer", "openwam", "lingbot_va")
    for name, row in report.items():
        check(set(row["roles"]) == {"unknown", "familiar"}, "Two task splits")
        ref = row["change_issued"]
        for group, data in row["roles"].items():
            measured = data["scores"]
            check(set(measured) == {"ordered", "physical", "anonymous", "queried"}, "Target controls")
            check(set(data["difference"]) == measured.keys() - {"ordered"}, "Target comparisons")
            for control, term in data["difference"].items():
                result = dict(
                    queries=ref["queries"],
                    events=ref["events"],
                    before=measured[control],
                    after=measured["ordered"],
                    ap_change=term["ap"],
                    brier_change=term["brier"],
                )
                contrast(result, name == "transfer")
            if name != "transfer":
                continue
            for arm in ("physical", "anonymous"):
                tests = {}
                for m in policies:
                    q = report[m]["roles"][group]["difference"][arm]
                    tests[m] = q["ap"] is not None and q["ap"] > 0 and q["brier"] < 0
                check(
                    data["criteria"][arm] == dict(consistent=all(tests.values()), separate=tests),
                    "Both policies and their combined sample must improve",
                )
            for subset in data["support"].values():
                check(
                    subset["onsets"] + subset["losses"]
                    == subset["changes"]
                    <= subset["n"]
                    <= ref["queries"],
                    "Target subset",
                )
                check(subset["cases"] >= 2, "Pooled observations required")


def timing_counts(report):
    """Check timing ranks against actual completion times, including both bin-order controls."""
    for group, data in report.items():
        windows = data["matched_timing"]
        if "8" in windows:
            check(sum(windows["8"]["bin_counts"]) == data["finish_eight"]["events"], "First 8 commands")
            for row in (data.get("conditional_timing") or {}).values():
                check(windows["8"]["bin_counts"][0] == row["early"], "Early finish count")
        for key, measure in windows.items():
            counts = measure["bin_counts"]
            check(len(counts) == int(key) // 4 and all(n >= 0 for n in counts), "Time bins")
            competitors = sum(counts) * (len(counts) - 1)
            check(competitors > 0, "Eligible clips")
            for method, score in measure["clip"].items():
                won, tied = score["wins"], score["ties"]
                check(won >= 0 and tied >= 0 and won + tied <= competitors, "Rank coverage")
                close((won + tied / 2) / competitors, score["rank"])
                if method in ("early", "late"):
                    weights = range(len(counts))
                    if method == "early":
                        weights = reversed(weights)
                    check(tied == 0 and won == sum(n * i for n, i in zip(counts, weights)), "Fixed order")
            close(measure["clip"]["early"]["rank"] + measure["clip"]["late"]["rank"], 1.0)
            check(0 <= measure["same_start"] <= measure["pairs"], "Plan pair support")
            if measure["pairs"]:
                check(1 <= measure["tasks"] <= measure["cells"] <= measure["pairs"], "Timing pairs")
                check(0 <= measure["estimate"]["value"] <= 1, "Matching score")
                check(0 <= measure["support"]["avg_tasks"] <= measure["tasks"], "Matched task support")
            else:
                check(measure["estimate"] is None, "Missing pair")
    for key, total in report["all"]["matched_timing"].items():
        names = POLICIES if key == "8" else ("fasterwam", "lingbot_va")
        groups = [report[m]["matched_timing"].get(key) for m in names]
        if key == "16":
            check(sum(total["bin_counts"]) == sum(report[m]["successes"] for m in names), "Long plans")
        for comp in (groups, [report[m]["matched_timing"].get(key) for m in ("idb", "ood")]):
            parts = [q for q in comp if q is not None]
            check(total["pairs"] == sum(q["pairs"] for q in parts), "Timing pair totals")
            for j, n in enumerate(total["bin_counts"]):
                check(n == sum(q["bin_counts"][j] for q in parts), "Timing marginal")
            for name, score in total["clip"].items():
                for field in ("wins", "ties"):
                    check(score[field] == sum(q["clip"][name][field] for q in parts), "Clock total")


def predictions(report, observed, totals):
    check(set(report) == GROUPS, "Forecast groups")
    target_roles(report)
    timing_counts(report)
    for group, row in report.items():
        before, after = row["finish_eight"], row["finish_next"]
        check(row["successes"] == after["events"] == before["events"] + row["after_eight"], "Clock")
        check(row["decisions"] == after["queries"] and before["queries"] <= after["queries"], "Censoring")
        for k in ("finish_eight", "finish_next", "change_with_stops", "change_issued", "change_complete"):
            contrast(row[k], group == "transfer")
        if "condition_on_issued" in row:
            check(
                set(row["condition_on_issued"])
                == {s + k for s in ("", "lr_") for k in ("state", "one", "eight", "summary")},
                "Issued plan estimators",
            )
            for x in row["condition_on_issued"].values():
                contrast(x, group == "transfer")
                check(
                    (x["queries"], x["events"]) == (before["queries"], before["events"]),
                    "Same completion questions across proposed command budgets",
                )
        for v in (row.get("conditional_timing") or {}).values():
            check(v["n"] == before["events"], "Conditional timing denominator")
            close(v["gain"], v["endpoint"]["brier"] - v["midpoint"]["brier"])
        if "8" in row["matched_timing"]:
            check(sum(row["matched_timing"]["8"]["bin_counts"]) == before["events"], "Completion bins")
        for field in ("n", "eligible", "changed", "losses", "newly_true"):
            check(row["counts"][field] == sum(p[field] for p in row["periods"].values()), field)
        check(row["counts"]["eligible"] == row["change_with_stops"]["queries"], "Restored observations")
        check(row["counts"]["changed"] == row["change_with_stops"]["events"], "Restored changes")
        check(
            row["counts"]["newly_true"] + row["counts"]["losses"] == row["counts"]["changed"], "Switches"
        )
        check(row["episodes"] == observed["groups"][group]["terminal"]["n"], "Goal sample")
        check(
            row["periods"]["complete"]["n"] == observed["groups"][group]["committee"]["real"]["n"],
            "Complete questions",
        )
    check(report["all"]["episodes"] == totals["episodes"], "Episode coverage")
    check(report["all"]["successes"] == totals["success"], "Task outcome check")
    for name in ("all", "transfer"):
        members = POLICIES if name == "all" else POLICIES[3:]
        for field in ["successes", "decisions", "episodes"]:
            check(report[name][field] == sum(report[m][field] for m in members), field)


def branches(report):
    pairs = report["pairs"]
    check(set(pairs) == {f"{m}/{site}" for m in POLICIES for site in ("initial", "later")}, "Pair design")
    for row in pairs.values():
        n = row["strict"]
        check(row["at_least_one_pixel"] <= n <= row["attempts"] == 60, "Repeat gate")
        for view in ("local", "local_observed"):
            x, y = row[view]["total"], row[view]["summary"]
            check(x["n"] == n and 0 <= x["hits"] <= n, "Pair counts")
            close(x["hits"] / n, y["hit"]["value"])
            close(x["p2"] / n, y["forecast_rms"]["value"] ** 2)
            close(x["y2"] / n, y["executed_rms"]["value"] ** 2)
            close((2 * x["cross"] - x["p2"]) / n, y["raw"]["value"])
            close(x["gain_sum"] / n, y["gain"]["value"])
            close(x["gain_sum"] / x["y2"], y["explained"]["value"])
        estimates = row["sources"]
        if "truth_video_share" in estimates:
            close(
                sum(
                    estimates["truth_" + k + "_share"]["value"]
                    for k in ("video", "action", "interaction")
                ),
                1.0,
            )
    end = report["final_decisions"]
    check(end["split"] <= end["strict"] <= end["sites"] == 300, "Last decision")
    check(end["exact"] <= end["strict"], "Replay")
    z = end["subgoals"]
    check(z["discordant"] == z["rising"] + z["falling"], "Subgoal assignment")


def sensitivity(d, main):
    shifts = d["alternate_render"]
    check(shifts["switches"] == shifts["adds"] + shifts["removes"], "Eligibility switches")
    check(shifts["n"] == main["windows"], "Render denominator")
    for key, r in d["task_sensitivity"].items():
        a = r["by_task"]
        check(len(a) == 10, key)
        close(fmean(a), r["mean"])
        check(r["above"] + r["below"] + r["tied"] == 10, key)
        for v, fitted in zip(a, r["omission_estimates"]):
            close((sum(a) - v) / 9, fitted)
    for key, field in [
        ("tracker_lookup", "track_gain"),
        ("local_lookup", "local_gain"),
        ("local_fitted", "vs_fit"),
    ]:
        close(d["task_sensitivity"][key]["mean"], main["all_cells_mean"][field])


def batch_consistency(data, predictions, totals):
    """Reconcile complete queries before bringing short, issued plans into the comparison."""
    n = totals["windows"]
    check(data["complete_plans"] == n, "Shared plans")
    check(data["checked_command_components"] == n * 8 * 7, "Command prefix size")
    check(data["checked_history_components"] == n * 111, "History features")
    check(data["max_hand_difference"] >= 0, "Displacement check")
    check(
        data["neighbor_checks"] == 2 * totals["episodes"] // totals["physical_starts"], "Batch controls"
    )
    for rule in ["reference", "with_scores"]:
        v = data[rule]
        check(v["queries"] == predictions["all"]["change_complete"]["queries"], "Batch comparison size")
        check(v["max_original_replay_error"] < 1.0e-9 and v["max_original_replay_error"] >= 0, "Replay")
        check(0 <= v["max_fixed_batch_error"] <= 1, "Score drift")
        check(v["threshold_flips"] == 0, "Decisions differ between layouts")


def role_support(data, predictions, panel):
    """Rebuild the nested change counts and the Brier scores from disjoint sums."""
    check(set(data) == {"familiar", "unknown"}, "Task support")
    policies = ("openwam", "lingbot_va")
    groups = ("complete", "observed", "eligible")
    parts = ("complete", "extra", "absorbed")
    methods = ("ordered", "anonymous", "physical")
    bounds, trials = ("omit_task", 10) if panel == "fresh" else ("ci95", 10_000)

    def compare(delta, after, before):
        for key in ("ap", "brier"):
            a, b = after[key], before[key]
            if a is None or b is None:
                check(delta[key] is None and key == "ap", "Unsupported AP")
            else:
                close(delta[key], a - b)
            values = delta[bounds][key]
            if values is None:
                check(key == "ap" and delta["defined"] == 0, "Missing interval")
            else:
                check(len(values) == 2 and -2 <= values[0] <= values[1] <= 2, "Support bounds")
        check(0 <= delta["defined"] <= trials, "Resample count")

    for scheme, cohort in data.items():
        check(set(cohort) == {"transfer", *policies}, "Role policies")
        for name, block in cohort.items():
            forecast = predictions[name]
            issued = forecast["change_issued"]
            ref = forecast["roles"][scheme]["scores"]
            rows = block["partition"]
            effects = block["groups"]
            check(set(rows) == set(parts) and set(effects) == set(groups), "Support sets")
            n = events = 0
            for part, group in zip(parts, groups):
                row = rows[part]
                check(0 <= row["rises"] + row["losses"] == row["changes"] <= row["n"], "Changes")
                check(row["n"] <= forecast["periods"][part]["eligible"], "Issued sample")
                if name == "transfer":
                    for key in ("n", "changes", "rises", "losses"):
                        check(
                            row[key] == sum(cohort[p]["partition"][part][key] for p in policies),
                            "Transfer partition",
                        )
                n += row["n"]
                events += row["changes"]
                current = effects[group]
                check((current["n"], current["events"]) == (n, events), "Nested support")
                scores = current["methods"]
                for model in methods:
                    ap = scores[model]["ap"]
                    check(
                        (events == 0 and ap is None) or (events > 0 and ap is not None and 0 <= ap <= 1),
                        "AP support",
                    )
                    value = row["contribution"][model]
                    check(0 <= value <= row["n"] / issued["queries"] + 1e-12, "Brier contribution")
                    cumulative = sum(
                        rows[k]["contribution"][model] for k in parts[: groups.index(group) + 1]
                    )
                    close(cumulative * issued["queries"] / n, scores[model]["brier"])
                    if group == "eligible":
                        close(scores[model]["brier"], ref[model]["brier"])
                        if events:
                            close(ap, ref[model]["ap"])
                for model in methods[1:]:
                    compare(current["difference"][model], scores["ordered"], scores[model])
            check((n, events) == (issued["queries"], issued["events"]), "All eligible cases")
            for model in methods[1:]:
                compare(
                    block["extension"][model],
                    effects["eligible"]["difference"][model],
                    effects["complete"]["difference"][model],
                )


def screen_budget(stage, observer, readings):
    """Account for support loss without changing the two original decision rules."""
    table = observer["screen_budget"]
    check(set(table) == {"committee", "two_of_three"}, "Screen budget methods")
    for j, method in enumerate(("committee", "two_of_three")):
        ref = observer["groups"]["all"][method]
        info = table[method]
        blocks = info["evidence"]
        check(
            set(blocks) == ({"full", "first", "second"} if stage == "primary" else {"full"}), "Draw set"
        )
        for key, block in blocks.items():
            for subset in ("all", "selected"):
                size = 190 if subset == "all" else ref["selected"]
                row = block[subset]
                cat = row["breakdown"]
                counts = row["counts"]
                check(
                    set(cat) == {"no_positive", "short", "few_negatives", "failed", "passed"},
                    "Control categories",
                )
                check(
                    min(cat.values()) >= 0 and sum(cat.values()) == row["cells"] == size,
                    "Control accounting",
                )
                check(counts["negative"] >= 50 * (cat["passed"] + cat["failed"]), "Negative count")
                if stage == "primary":
                    for label, value in counts.items():
                        close(
                            value if key == "full" else blocks["full"][subset]["counts"][label],
                            sum(blocks[i][subset]["counts"][label] for i in ("first", "second")),
                        )
                if key == "full" and subset == "selected":
                    check(
                        cat["passed"] == ref["rechecked"] and cat["failed"] == ref["failed"],
                        "Frozen selection outcomes",
                    )
                    check(
                        cat["short"] + cat["few_negatives"] + cat["no_positive"] == ref["untestable"],
                        "Untestable controls",
                    )
                if key == "full" and observer["controls"]:
                    original = [r for r in observer["controls"] if subset == "all" or r[j - 2]]
                    check(cat["no_positive"] == sum(r[2] == 0 for r in original), "No positive support")
                    check(
                        cat["short"] == sum(0 < r[2] and sum(r[2:4]) < 51 for r in original),
                        "Short evidence",
                    )
                    close(counts["positive"], sum(r[2] for r in original))
                    close(counts["negative"], sum(r[3] for r in original))
                    for i, v in enumerate(("real_tp", "real_fp", "rt_tp", "rt_fp")):
                        close(counts[v], sum(r[6 + j][i] for r in original))
            c = block["concentration"]
            chosen = block["selected"]["counts"]
            close(c["false_rate"], chosen["real_fp"] / chosen["negative"])
            check(
                c["starts_with_errors"] <= c["episodes_with_errors"] <= chosen["real_fp"],
                "Error clusters",
            )
            check(c["starts_with_errors"] <= c["starts"] <= PANELS[stage][1], "Selected starts")
            check(c["episodes_with_errors"] <= c["episodes"] <= PANELS[stage][0], "Selected episodes")
            check(
                0 <= c["omit_one"][0] <= c["false_rate"] + 1e-12
                and c["false_rate"] <= c["omit_one"][1] + 1e-12 <= 1 + 1e-12,
                "Omission range",
            )
        q = readings["all"]["all"]
        earlier = q["readers"]["imag_" + method]["positive"]
        for key, v in info["views"].items():
            control = ref[key]
            a, b, c, d = v["positive"]
            check(b + d == control["tp"] and a + c == control["fp"], "Reference camera positives")
            for j0, (n, read, seen, common) in enumerate(
                zip(q["transitions"], v["positive"], earlier, v["shared_errors"], strict=True)
            ):
                u, w = (n - read, n - seen) if j0 % 2 else (read, seen)
                check(
                    0 <= read <= n and max(0, u + w - n) <= common <= min(u, w),
                    "Shared transition errors",
                )


def readings(x, campaign):
    check(set(x) == {"all", "committee_main", "two_of_three_main", "intersection"}, "Screens")
    for k, groups in x.items():
        check(set(groups) == (GROUPS if k == "all" else {"all", "transfer"}), "Selection scope")
        for name, row in groups.items():
            n = row["n"]
            expected = campaign[name]["periods"]["complete"]
            if k == "all":
                check(n == expected["n"] and n > 0, "Readout coverage")
            elif k == "intersection":
                check(
                    n <= min(x[g][name]["n"] for g in ("committee_main", "two_of_three_main")),
                    "Screen intersection",
                )
            check(0 <= n <= expected["n"], "Screened sample")
            if not n:
                continue
            a, b, c, d = row["transitions"]
            check(a + b + c + d == n and min(a, b, c, d) >= 0, "Transition order")
            if k == "all":
                check(b == expected["newly_true"] and c == expected["losses"], "Transition counts")
            check(
                set(row["readers"]) == {"current", "f0", "imag_committee", "imag_two_of_three"},
                "Forecast comparisons",
            )
            for r in row["readers"].values():
                w, p, q, t = r["positive"]
                check(0 <= w <= a and 0 <= p <= b and 0 <= q <= c and 0 <= t <= d, "Positive counts")
                correct_changes = p + c - q
                switches = w + d - t
                errors = w + b - p + q + d - t
                check(r["errors"] == errors and r["invented"] == switches, "Unchanged and changed errors")
                check(r["detected"] == correct_changes, "Detected changes")
                close(r["agreement"], 1 - errors / n)
                if b + c:
                    close(r["change_recall"], correct_changes / (b + c))
                if switches + correct_changes:
                    close(r["change_precision"], correct_changes / (switches + correct_changes))
                if "difference" in r:
                    close(
                        r["difference"]["vs_current"]["change"],
                        r["agreement"] - row["readers"]["current"]["agreement"],
                    )
                    close(r["difference"]["vs_oracle"]["change"], (b + c - errors) / n)
    members = [x["all"][m] for m in POLICIES]
    for j in range(4):
        check(
            sum(r["transitions"][j] for r in members) == x["all"]["all"]["transitions"][j],
            "Policy totals",
        )
        for k, v in x["all"]["all"]["readers"].items():
            check(
                sum(r["readers"][k]["positive"][j] for r in members) == v["positive"][j], "Reader totals"
            )


def confusion(x, n, pos):
    check(x["n"] == n and x["pos"] == pos and x["neg"] == n - pos, "Class support")
    check(x["tp"] + x["fn"] == pos and x["fp"] + x["tn"] == n - pos, "Confusion counts")
    check(min(x[k] for k in ("tp", "fp", "fn", "tn")) >= 0, "Negative count")
    close(x["acc"], (x["tp"] + x["tn"]) / n)
    if pos:
        close(x["recall"], x["tp"] / pos)
    if n > pos:
        close(x["fpr"], x["fp"] / (n - pos))
    if 0 < pos < n:
        close(x["ba"], (1 + x["recall"] - x["fpr"]) / 2)
    else:
        check(x["ba"] is None, "Undefined balanced accuracy")
    check(x["passes"] == pass_test(pos, n - pos, x["tp"], x["fp"]), "Binary screen")


def paired_scores(x, n, pos):
    check(x["cases"] == n, "Reader cases")
    for v in x["methods"].values():
        confusion(v, n, pos)
        h = v["hard_pair"]
        check(h["n"] == pos and 0 <= h["both_correct"] <= v["tp"], "Adjacent case count")
        check(h["prefers_stop"] + h["ties"] <= pos and h["already_positive"] <= pos, "Ranking")
        if pos:
            close(v["both"], h["both_correct"] / pos)
            close(v["early"], h["already_positive"] / pos)
            close(v["matched_rank"], (h["prefers_stop"] + h["ties"] / 2) / pos)
    for other, differences in x["paired"].items():
        for k, result in differences.items():
            if result["value"] is not None:
                close(result["value"], x["methods"]["history"][k] - x["methods"][other][k])


def missing_scores(x):
    n, pos = x["n"], x["positives"]
    a, b = x["worst_stop"], x["best_stop"]
    for v in (a, b):
        confusion(v, n, pos)
    close((b["acc"] - a["acc"]) * n, x["missing_at_stop"])
    check(
        n - x["missing_at_stop"] - x["missing_pre"]
        <= x["valid_pairs"]
        <= n - max(x["missing_at_stop"], x["missing_pre"]),
        "Missing grades",
    )
    for field in ("paired_success_count", "premature_count"):
        lo, hi = x[field]
        check(0 <= lo <= hi <= pos, "Answer bounds")


def external(x, main, reference, *, require_r1=False):
    methods = {"robometer", "roboprogress", "roboreward"}
    check(set(x["matched"]) == {"native", "half", "negative98"}, "Operating points")
    for setting, groups in [("usual", x["native_history"]), *x["matched"].items()]:
        check(set(groups) == GROUPS, "Missing reader strata")
        for k, g in groups.items():
            t = reference["groups"][k]["terminal"]
            paired_scores(g, t["n"], t["success"])
            check(methods <= set(g["methods"]), "Missing public reader")
            for m in methods:
                v = g["methods"][m]
                other = x["matched"]["native"][k]["methods"][m]
                if setting == "usual":
                    check(all(v[f] == other[f] for f in ("tp", "fp", "hard_pair")), "Photo match")
    for v in x["grading"].values():
        missing_scores(v)
        check(v["n"] == main["episodes"] and v["positives"] == main["success"], "Rubric sample")
        check(
            sum(v["grades_success"]) + sum(v["grades_fail"]) == v["n"] - v["missing_at_stop"],
            "Missing grade histogram",
        )
    q = x["questions"]
    policy = q["policy"]
    check(policy["h8/real"]["all"]["n"] == reference["decisions"], "Question count")
    check(q["held_demo"]["all"]["n"] == 1256, "Earlier challenge")
    evidence = q["verified_inputs"]
    questions = sum(r["all"]["n"] for k, r in policy.items() if k != "stop/all")
    check(evidence["executions"]["questions"] == questions, "Question total")
    check(evidence["challenge"]["questions"] == q["held_demo"]["unit/all"]["n"], "Challenge total")
    check(evidence["total_questions"] == questions + evidence["challenge"]["questions"], "Response total")
    for rows in [q["held_demo"], *policy.values()]:
        for row in rows.values():
            base = row["qwen3"]
            for k, d in row.items():
                if k in ("starts", "n"):
                    continue
                confusion(d, row["n"], base["pos"])
                check(
                    (base["fp"] + base["fn"]) - (d["fp"] + d["fn"]) == d["corrections"] - d["introduced"],
                    "Matched answer changes",
                )
    for view in ["real", "rt"]:
        z = policy["h8/" + view]["all"]["committee"]
        check(
            z["fp"] + z["fn"] == reference["groups"]["all"]["committee"][view]["errors"],
            "Committee comparison support",
        )
    if require_r1 or "reasoning" in x:
        p = x["reasoning"]
        check(
            p["cases"] == 100 * p["blocks"] + p["partial_cases"] <= main["episodes"], "Reasoning blocks"
        )
        frames = p["verified_inputs"]
        check(
            frames["episodes"] == frames["paired_prefixes"] == p["cases"]
            and frames["videos"] == p["cases"] * 2,
            "Paired video count",
        )
        check(
            frames["complete_blocks"] == p["blocks"]
            and 2
            <= frames["min_photos"]
            <= frames["total_photos"] / frames["videos"]
            <= frames["max_photos"]
            <= 33,
            "Video support",
        )
        missing_scores(p["all_attempts"])
        check(p["complete"]["all"]["n"] == 100 * p["blocks"], "Incomplete reasoning block")
        for r in p["complete"].values():
            missing_scores(r)
            paired_scores(r["local_all"], r["n"], r["positives"])
            if r["valid_pairs"]:
                pair = r["parsed_pairs"]
                paired_scores(pair, r["valid_pairs"], pair["methods"]["r1"]["pos"])


def strict_improvement(loss, both, other):
    """Compare shared-denominator counts. Identical rates must never count as a win."""
    pos, neg = both["pos"], both["neg"]
    check((pos, neg) == (other["pos"], other["neg"]), "Endpoint denominators")
    check(loss in {"terminal", "joint"}, "Unknown decision rule")
    if not pos or not neg:
        return False
    if loss == "terminal":
        return (both["tp"] - other["tp"]) * neg > (both["fp"] - other["fp"]) * pos
    return (
        both["hard_pair"]["both_correct"] > other["hard_pair"]["both_correct"]
        and both["fp"] <= other["fp"]
    )


def end_of_episode(data, d, panels):
    check(list(data) == panels, "Score panels")
    check(len({v["calibrator_hash"] for v in data.values()}) == 1, "Changed calibration")
    for name, table in data.items():
        support = load(d / (name + "-observer.json"))["groups"]
        check(set(table["groups"]) == {"terminal", "joint", "boundary"}, "Endpoint rules")
        for loss, groups in table["groups"].items():
            check(set(groups) == GROUPS, "Endpoint sample")
            passes = []
            for g, record in groups.items():
                t = support[g]["terminal"]
                paired_scores({**record, "paired": {}}, t["n"], t["success"])
                both = record["methods"]["both"]
                for src in ("local", "public"):
                    other = record["methods"][src]
                    for key, q in record["contrasts"][src].items():
                        if q["value"] is not None:
                            close(q["value"], both[key] - other[key])
                    if loss == "boundary":
                        continue
                    met = strict_improvement(loss, both, other)
                    check(record["screen"][src] == met, "Unmet criterion")
                    if g in ("all", "transfer"):
                        passes.append(met)
            if passes:
                check(table["criteria"][loss] == all(passes), "Endpoint criterion")
        audit = table["count_audit"]
        check(audit["episodes"] == support["all"]["terminal"]["n"], "Audit size")
        for item in audit["adjustments"]:
            row = table["groups"][item["loss"]][item["group"]]
            other = item["comparator"]
            check(item["previous"] != item["exact"] == row["screen"][other], "Unreconciled decision")

            def count(name):
                return row["methods"][name]["hard_pair"]["both_correct"]

            check(item["loss"] == "joint" and count("both") == count(other), "Not a tied count")


def scene_audit(data, d, panels):
    check(list(data["panels"]) == panels, "Archive panels")
    for name, item in data["panels"].items():
        arc = item["archive"]
        evidence = load(d / (name + "-motion.json"))
        t = evidence["total"]
        check(arc["episodes"] == t["episodes"] and arc["starts"] == t["physical_starts"], "Archive size")
        check(arc["success"] == t["success"], "Raw capture outcomes")
        check(arc["complete_calls"] == t["windows"] + t["episodes"], "Initial plan exclusion")
        check((arc["issued_calls"] > 0) == (name != "primary"), "Proposed command ledger")
        check(arc["verified_commands"] <= 8 * arc["issued_calls"], "Checked prefix length")
        info = arc["paired"]
        check(info["pairs"] * 2 == arc["episodes"], "Capture pairing")
        for key in ("same_state", "same_condition", "same_reset"):
            check(0 <= info["counts"].get(key, 0) <= info["pairs"], "Paired scene states")
        if info["counts"]["same_state"] == info["pairs"]:
            check(all(v == 0 for v in info["largest_absolute_difference"].values()), "State mismatch")
        check(set(arc["photo_groups"]) == {"real", "observed", "rt", "imag"}, "Source images")
        check(arc["pooled"]["distinct"] > 0, "Empty photo audit")
        for group in [*arc["photo_groups"].values(), arc["pooled"]]:
            check(0 <= group["training"] + group["development"] <= group["distinct"], "Known images")
        for key in ("training", "development", "distinct"):
            totals = [r[key] for r in arc["photo_groups"].values()]
            check(max(totals) <= arc["pooled"][key] <= sum(totals), "Image hash union")
        for g, r in item["groups"].items():
            cells = list(evidence["cells"].values()) if g == "all" else [evidence["cells"][g]]
            n = r["pairs"]
            check(n == sum(v["ordinary"]["n"] for v in cells), "Clock pairs")
            check(
                0 <= r["flips"] <= r["shared"] <= min(r["ordinary_intervals"], r["shift_intervals"]),
                "Common support",
            )
            counts = r["successes"]
            check(sum(counts.values()) == n, "Paired outcomes")
            for j, label in enumerate(["ordinary", "shift"]):
                hits = sum(z[label]["success"] for z in cells)
                check(hits == sum(v for k, v in counts.items() if k[j] == "1"), "Paired successes")
                close(r["success_rate"][label], hits / n)
                check(
                    r[label + "_intervals"] == sum(z[label]["all"]["windows"] for z in cells),
                    "Interval pair",
                )
                for field, w in r["all"].items():
                    close(w[label], fmean(z[label]["all"]["mean"][field] for z in cells))
            close(r["success_rate"]["difference"], (counts["01"] - counts["10"]) / n)
            for arm in ("first", "common", "all"):
                for w in r[arm].values():
                    close(w["difference"], w["shift"] - w["ordinary"])
                for source in ("ordinary", "shift", "difference"):
                    gains({k: w[source] for k, w in r[arm].items()})
            if g == "all":
                for pattern, v in counts.items():
                    check(info["counts"].get("success_" + pattern, 0) == v, "Physical archive agreement")


def validate(d, panels):
    identity = load(d / "design.json")
    check(identity["panels"] == panels, "Missing or duplicated panel")
    check(set(identity["policies"]) == set(POLICIES), "Checkpoints")
    check(identity["starting_states"] == {k: v[1] for k, v in PANELS.items()}, "Starts by panel")
    check(identity["physical_starts"] == 30 + 10 * ("fresh" in panels), "Count each physical start once")
    proxies = {k for k, v in identity["policies"].items() if v["proxy"]}
    check(proxies == {"fasterwam", "longwam_idm"}, "Future pathways")
    check(
        identity["environment"]["tracking_offsets"] == [4, 8] and identity["threshold"] == 2,
        "Measurement rule",
    )
    for v in identity["policies"].values():
        check(v["sha256"] and len(v["revision"]) == 40, "Policy identity")
        check(
            all(len(digest) == 64 and int(digest, 16) >= 0 for digest in v["sha256"].values()),
            "Weight digest",
        )
    check(identity["episode_count"] == sum(PANELS[k][0] for k in panels), "Total episodes")
    check(identity["human_labels"] == identity["generated_goal_labels_verified"] == 0, "Reference labels")
    original = None
    extras = load(d / "paired_changes.json")
    supplement = load(d / "sensitivity.json")
    check(set(supplement["outcome_support"]) == set(panels), "Outcome support panels")
    check(set(supplement["issued_batches"]) == set(panels), "Batch panels")
    for name in panels:
        totals = motion(name, load(d / (name + "-motion.json")))
        for field in ["track_gain", "local_gain"]:
            close(
                extras[f"{name}/{field}_filter_change"]["mean"],
                totals["thresholds"][1]["mean"][field] - totals["weighted"]["mean"][field],
            )
        if "motion_given_commands" in totals:
            commands = totals["motion_given_commands"]["mean"]
            for n in (0, 1, 8):
                close(commands[f"plan{n}"] - commands[f"plan{n}_local"], commands[f"plan{n}_gain_local"])
                close(commands[f"k{n}_repeat"] - commands[f"k{n}_local"], commands[f"k{n}_local_gain"])
            close(
                extras[f"{name}/decline_0_to_8"]["mean"],
                commands["plan0_gain_local"] - commands["plan8_gain_local"],
            )
        if name == "third":
            for field in ("track_gain", "local_gain", "vs_fit", "track_gap"):
                close(
                    extras["third_minus_primary/" + field]["mean"],
                    totals["weighted"]["mean"][field] - original["weighted"]["mean"][field],
                )
        obs = load(d / (name + "-observer.json"))
        observer(name, obs, totals)
        forecast = load(d / (name + "-prediction.json"))
        check(
            all(("condition_on_issued" in row) == (name == "third") for row in forecast.values()),
            "Issued analysis cohort",
        )
        predictions(forecast, obs, totals)
        role_support(supplement["outcome_support"][name], forecast, name)
        batch_consistency(supplement["issued_batches"][name], forecast, totals)
        readout = load(d / (name + "-readings.json"))
        readings(readout, forecast)
        screen_budget(name, obs, readout)
        if name == "primary":
            original = totals
        print(
            f"{name}  {totals['episodes']} episodes, {totals['windows']} intervals, "
            f"{totals['success']} successful episodes"
        )
    scene_audit(load(d / "paired_scenes.json"), d, panels)
    end_of_episode(load(d / "terminal.json"), d, panels)
    branches(load(d / "branch_comparison.json"))
    sensitivity(supplement, original)
    external(
        load(d / "external.json"),
        original,
        load(d / "primary-observer.json"),
        require_r1="fresh" in panels,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=BASE, help="Directory containing the aggregate report"
    )
    args = parser.parse_args()
    count = integrity(args.root)
    validate(args.root / "numbers", list(PANELS))
    print(f"Verified {count} file digests and aggregate checks.")
