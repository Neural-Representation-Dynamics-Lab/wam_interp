"""Build and verify the displayed whole-episode tables from aggregate evidence."""
from __future__ import annotations

import sys

from audit import ROOT, check, read


def table(head, rows):
    def line(data):
        check(len(data) == len(head), "Unexpected width")
        return "| " + " | ".join(str(x) for x in data) + " |"

    return "\n".join([line(head), line(["---"] + ["---:"]*(len(head)-1)), *map(line, rows)])


def interval(values, scale=1, places=4):
    return "[" + ", ".join(f"{n*scale:.{places}f}" for n in values) + "]"


def pct(value):
    return "—" if value is None else f"{100*value:.2f}%"


def episodes():
    rows, external, details = [], [], []
    for net, title, filename in (("rr", "RoboReward", "episodic-sft"), ("r1", "Reward-R1", "episodic")):
        data = read(filename)
        q = data["paired"]["total"]
        for key, label, setting in ((net, "33 frames", "long"), ("small", "8 frames", "short")):
            if key not in q["methods"]:
                continue
            r = q["methods"][key]
            ordered = q["scores"][setting]["ranks"]["emitted"]
            rows.append([title + ", " + label, r["success"]["correct_both"], r["early"]["fp"], r["end"]["tp"],
                         r["end"]["tn"], r["failure"]["both_no"], pct(ordered["credit"])])
        for section, panel in (("external", "WorldFailBench"), ("generated", "Generated")):
            m = data[section]
            for method, cutoff in ((net, "5"), ("loose", "4+")):
                r = m["scores"][method]["overall"] if section == "external" else m["methods"][method]["full"]
                external.append([title + " · " + panel, cutoff, f"{r['tp']}/{r['pos']}", f"{r['tn']}/{r['neg']}",
                                 r["n"] - r["answered"], pct(r["bounds_ba"][0])])
        for label, part in (("33 frames", data["paired"]["profiles"]["long"]),
                            ("8 frames", data["paired"]["profiles"].get("short")),
                            ("WorldFailBench", data["external"]["profile"]),
                            ("Generated", data["generated"]["profile"])):
            if part:
                details.append([title + " · " + label, part["n"], part["valid"], part["strict"], part["available"]])
    return {
        "endings": table(["Reader and clip", "Both right /506", "Early alarms /600", "Hits at T /506",
                          "Correct timeout ends /94", "Both negative /94", "Order credit"], rows),
        "public": table(["Reader and test", "Complete at", "Hits", "Correct negatives", "Missing", "Balanced accuracy"],
                        external),
        "formats": table(["Reader and input", "Calls", "Grades", "Strict format", "Aligned logits"], details),
    }


def benchmark():
    z = read("reward-benchmark")["scores"]
    panel = z["panels"]["all"]
    methods = [("sft", "RoboReward"), ("reasoning", "Reward-R1"), ("mixture", "Equal mixture")]
    rows, paired = [], []
    for name, label in methods:
        r = panel["methods"][name]
        rows.append([label, f"{r['mae']:.4f}", f"{z['macro_mae'][name]:.4f}",
                     *[f"{z['panels'][k]['methods'][name]['mae']:.4f}" for k in ("arena", "oxe")],
                     f"{r['exact']:,}", f"{r['within_one']:,}", pct(r["full_ba"])])
    for name, label in (("reasoning_minus_sft", "R1 − supervised"), ("mixture_minus_reasoning", "Mixture − R1")):
        f = panel["families_boot"]["intervals"][name]
        r = panel["rows_boot"]["intervals"][name]
        paired.append([label, f"{panel['paired_errors'][name]['delta']:+.4f}", interval(r["p95"]),
                       interval(f["p95"]), interval(f["p975"])])
    return {
        "mae": table(["Method", "Per rating", "Per source", "RoboArena", "OXE", "Exact", "Within one",
                      "Grade 5 balanced accuracy"], rows),
        "error": table(["Grade error difference", "Estimate", "Rows, 95%", "Families, 95%", "Families, 97.5%"], paired),
    }


def comparisons():
    data = read("comparison-order")["results"]["same_view"]
    rows = []
    for k, name in (("r1", "Reward-R1"), ("rr", "RoboReward"), ("ia", "RoboJudge"),
                    ("single", "Single image"), ("locked", "Locked reader")):
        r = data["counts"][k]
        q = r["AC_minus_BC"]
        rows.append([name, pct(r["AC"]["score"]), pct(r["BC"]["score"]), pct(r["AB"]["score"]),
                     f"{q['score']*100:+.2f} " + interval(q["within"]["ci95"], 100, 2)])
    return {"order": table(["Reader", "A over C", "B over C", "A over B", "A over C minus B over C, points [95%]"],
                           rows)}


def ceilings():
    data = read("thresholds")["samples"]
    names = [("generated", "Generated"), ("world", "WorldFailBench"), ("terminal", "Ending"), ("transition", "First success")]
    rows, fixed = [], []
    for key, label in names:
        sample = data[key]
        fits = sample["thresholds"]
        row = [label]
        for net in ("rr", "r1", "ia", "equal"):
            trial = fits[net]["selective"]
            row.append(pct(trial["best"]["balanced"]) if trial["best"] else "Ineligible")
        row.append(sum(r["selective"]["met"] > 0 for r in fits.values()))
        rows.append(row)
        for method, desc in (("majority", "Vote"), ("unanimous", "Unanimous"), ("equal", "Mean")):
            m = sample["rules"][method]
            fixed.append([label + " · " + desc, pct(m["coverage_pos"]), pct(m["coverage_neg"]), pct(m["fpr"]),
                          pct(m["balanced"]), "Yes" if m["meets"] else "No"])
    return {
        "oracle": table(["Panel", "RoboReward", "Reward-R1", "RoboJudge", "Equal mean", "Feasible scores /4"], rows),
        "votes": table(["Panel and rule", "Positive coverage", "Negative coverage", "False alarms", "Balanced accuracy",
                        "Meets all three"], fixed),
    }


def grades():
    data = read("grade-transfer")["ratings"]
    rows = []
    for axis, label in (("IA", "Instruction"), ("pooled", "Both")):
        base = data["mean"][axis]["scores"]["greedy"]
        for method, name in ((None, "RoboJudge"), ("rr", "RoboReward"), ("r1", "Reward-R1"), ("mean", "Mean")):
            if method is None:
                score, change = base, "Reference"
            else:
                item = data[method][axis]
                score = item["scores"]["expectation"]
                r = item["contrasts"]["pearson"]
                change = f"{r['point']:+.5f} " + interval(r["ci95"], places=5)
            rows.append([label, name, f"{score['pearson']:.5f}", change, f"{score['mae']:.4f}", f"{score['mse']:.4f}"])
    return {"grade": table(["Ratings", "Instruction score", "Pearson r", "Difference [95%]", "MAE", "MSE"], rows)}


def throughput():
    panels = read("deployment")["profiles"]
    quick = read("timing-direct")
    direct, deploy, counts = [], [], []
    for model, label in (("judge", "RoboJudge"), ("qwen", "Qwen")):
        for b in (12, 48):
            for name, path in (("end", "End to end"), ("resident", "On device")):
                r = quick[model][f"{name}_{b}"]
                times = [f"{r[k]['median_seconds']*1000/r['n']:.3f}" for k in ("v01", model)]
                direct.append([label, path, b, *times, f"{r['median_ratio']:.2f}×",
                               r[model]["different_from_generation"]])
        for b in (12, 1):
            p = panels[f"{model}_{b}"]
            arms = p["methods"]
            times = [f"{arms[k]['median_seconds']*1000/p['n']:.3f}" for k in ("locked", "graph", "four", "single")]
            ratios = [f"{p['ratios'][k]['median']:.2f}×" for k in ("four__locked", "four__graph", "single__locked")]
            deploy.append([label, b, *times, *ratios])
            if b == 12:
                for k, kind in (("locked", "Blend"), ("graph", "Graph"), ("four", "Four"), ("single", "One")):
                    a = arms[k]
                    counts.append([label, kind, a["answers"]["correct"], a["joint_success"]["correct_both"],
                                   a["joint_timeout"]["both_no"], a["both_correct"]])
    return {
        "direct": table(["Model", "Timing", "Batch", "v01 ms", "Model ms", "Ratio", "Disagreements /860"], direct),
        "deployment": table(["Model", "Batch", "Blend ms", "Graph ms", "Four ms", "One ms", "Four / blend",
                             "Four / graph", "One / blend"], deploy),
        "accuracy": table(["Comparison", "Method", "Correct /380", "Exact on success", "Both no on timeout",
                          "Both right /100"], counts),
    }


def paired_interval(point, comp, scale=1, places=2):
    cells = [f"{point*scale:+.{places}f}"]
    for axis in ("starts", "tasks"):
        sample = comp.get(axis, {}).get("ci95")
        cells.append(interval(sample, scale, places) if sample else "Unavailable")
    return cells


def held_rows():
    data = read("reserved")
    panel = data["windows"]
    t = data["terminal"]
    successes = t["successes"]
    methods = [("persistence", "Copy the opening"), ("single", "Single image"),
               ("locked", "Locked ensemble"), ("anchored", "Opening and endpoint"),
               ("endpoint", "Additional end scores"), ("differences", "Differences alone"),
               ("temporal", "Within-window comparison"), ("temporal_strict", "Same model, alternate cutoff")]
    last = []
    for k, name in methods:
        result = t["results"][k]
        last.append([name, *[result["success"][col] for col in ("correct_both", "both_no", "both_yes", "reversed")],
                     result["timeout"]["both_no"]])
    totals, paired, models = [], [], []
    for key, title in (("real", "Camera"), ("rt", "Reconstruction"), ("imag", "Forecast")):
        d = panel["views"][key]
        m = d["overall"]["temporal"]
        totals.append([title, m["tp"], m["fp"], m["missed"], m["errors"], pct(m["precision"]), pct(m["recall"]),
                       f"{m['f1']:.3f}"])
        for ref, field, sign, factor, label in (("persistence", "errors_per_1000", -1, 1, "Errors avoided"),
                                                 ("anchored", "f1", 1, 100, "F1 gain")):
            base = d["overall"][ref]
            delta = (m["f1"]-base["f1"]) if sign == 1 else (base["errors"]-m["errors"])*1000/m["n"]
            comp = {}
            for axis, r in d["boot"].items():
                values = r["changes"][ref][field]["ci95"]
                if values:
                    comp[axis] = {"ci95": sorted(x*sign for x in values)}
            paired.append([title, label, *paired_interval(delta, comp, factor)])
    for k, name in (("fastwam_idm", "FastWAM IDM"), ("fasterwam", "Faster-WAM"), ("lingbot_va", "LingBot-VA"),
                    ("longwam_idm", "Long-WAM IDM"), ("openwam", "OpenWAM")):
        key = "model/" + k
        group = panel["views"]["real"]["groups"][key]
        m = group["temporal"]
        yes = t["groups"][key]
        models.append([name, m["n"], m["events"], m["tp"], m["fp"], m["missed"],
                       f"{group['anchored']['f1']:.3f}", f"{m['f1']:.3f}",
                       f"{yes['results']['temporal']['success']['correct_both']}/{yes['successes']}"])
    return {
        "held": table(["Input", "Found", "False alarms", "Missed", "All errors", "Precision", "Recall", "F1"], totals),
        "intervals": table(["Input", "Comparison", "Gain", "Starts, 95%", "Tasks, 95%"], paired),
        "policies": table(["Policy", "Checks", "Changes", "Found", "False alarms", "Missed",
                           "Opening and end F1", "Within-window F1", "Final pairs"], models),
        "last": table(["Method", f"Correct pair /{successes}", "Both no", "Both yes", "Reversed",
                       f"Both no on timeout /{t['n']-successes}"], last),
    }


def camera_rows():
    data = read("cameras")
    counts, effects = [], []
    for k, name in (("front", "Front only"), ("wrist", "Wrist only"), ("both", "Both"),
                    ("same_size_1", "Both, first seed only"), ("same_size_2", "Both, second seed only"),
                    ("v01", "v01 with shift"), ("v23", "v23 with shift"),
                    ("v01_original", "v01 original"), ("v23_original", "v23 original")):
        row = data["results"][k]["overall"]
        counts.append([name, row["ordered"], row["exact"], row["earlier"], row["timeout"], row["loss"],
                       row["clean_success"]])
    for k, label in (("exact", "Exact pair"), ("earlier", "Earlier alarm"), ("timeout", "Incorrect timeout"),
                     ("loss", "Penalty per 100 episodes")):
        record = data["comparisons_to_front"]["both"][k]
        effects.append([label, *paired_interval(record["delta"], record)])
    n, s = row["n"], row["success"]
    return {
        "cameras": table(["Method", f"Ordered /{s}", f"Exact /{s}", f"Earlier alarm /{n}",
                          f"Incorrect timeout /{n-s}", "Penalty", f"Clean /{s}"], counts),
        "differences": table(["Change with both cameras", "Difference", "Starts, 95%", "Tasks, 95%"], effects),
    }


READER_NAMES = (("v01", "v01"), ("selected", "Locked"), ("selective", "Locked, abstaining"),
                ("molmo-single-task", "Molmo3"), ("judge-single-strict", "RoboJudge"),
                ("qwen-single-strict", "Qwen3-VL"), ("floraq4-single-brief", "Flora NF4"),
                ("majority", "Vote among pretrained readers"))


def regular():
    p = read("off-the-shelf")
    d = read("prospective")
    grid, last = p["grid"]["results"], p["terminal"]["results"]
    check(set(last) == set(grid) | {"selected", "v01", "selective"}, "Grid/ending mismatch")
    check({k for k, _ in READER_NAMES} >= set(last), "Missing reader label")
    rows, endings = [], []
    for key, name in READER_NAMES:
        if key not in last:
            continue
        e = last[key]
        transition = e["paired_success"]
        endings.append([name, transition["correct_both"], transition["both_no"], transition["both_yes"],
                        transition["reversed"], transition["abstained"], e["both_negative_timeout"]])
        for tag, label in (("real", "Camera"), ("rt", "Reconstruction")):
            a = grid[key][tag]["per_question"] if key in grid else d["overall"][key][tag]
            y = a["all"]
            rows.append([name, label, y["correct"], y["n"]-y["answered"], pct(y["bounds_ba"][0]),
                         y["fp"], a["correct_changes"], a["false_changes"]])
    return {
        "grid": table(["Reader", "View", "Correct", "Unanswered", "Strict BA", "FP", "Changes found",
                       "False changes"], rows),
        "ending": table(["Reader", "Exact", "Both no", "Both yes", "Reversed", "Unanswered",
                         "Both no on timeout"], endings),
    }


def world_rows():
    d = read("external-outcomes")["methods"]
    native = read("video-outcomes")["methods"]
    names = READER_NAMES + (("v01_opening", "v01, opening"), ("selected_opening", "Locked, opening"),
                            ("selective_opening", "Abstaining, opening"), ("greedy", "Alignment, emitted"),
                            ("expectation", "Alignment, expected"), ("privileged_peer", "Other nine trials"),
                            ("privileged_side", "Given higher-success side"))
    rows = []
    for shared in set(d) & set(native):
        check(d[shared] == native[shared], f"Inconsistent shared outcome diagnostic {shared}")
    methods = {**d, **native}
    check(set(methods) <= {k for k, _ in names}, "Missing transfer label")
    for key, name in names:
        if key not in methods:
            continue
        z = methods[key]
        c = z["overall"]
        rows.append([name, c["tp"], c["fp"], c["tn"], c["fn"], c["n"]-c["answered"], pct(z["strict_ba"]),
                     pct(z["equal_task_ba"])])
    return {"transfer": table(["Reader", "TP", "FP", "TN", "FN", "Unanswered", "Strict BA", "Equal tasks"], rows)}


def verify_rating_tables():
    n = 0
    for name, sections in (("EPISODES.md", [episodes, benchmark, comparisons]), ("CUTOFFS.md", [ceilings]),
                           ("BENCHMARKS.md", [grades]), ("SPEED.md", [throughput]),
                           ("HELD.md", [held_rows]), ("CAMERAS.md", [camera_rows]),
                           ("PRETRAINED.md", [regular]), ("TRANSFER.md", [world_rows])):
        doc = (ROOT/name).read_text(encoding="utf-8")
        for fn in sections:
            for key, value in fn().items():
                check(doc.count(value) == 1, f"Review the {key} table in {name}")
                n += 1
    print(f"Rating tables    {n} tables match the aggregate files")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for method in (episodes, benchmark, comparisons, ceilings, grades, throughput, held_rows, camera_rows, regular, world_rows):
            if method.__name__ in sys.argv[1:]:
                for key, value in method().items():
                    print(key, value, sep="\n")
    else:
        verify_rating_tables()
