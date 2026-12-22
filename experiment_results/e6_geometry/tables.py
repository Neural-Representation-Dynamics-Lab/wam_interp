"""Render the numerical appendix from the public JSON. Uses the Python standard library."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POLICIES = {
    "fastwam_idm": "FastWAM IDM",
    "fasterwam": "Faster-WAM",
    "longwam_idm": "Long-WAM IDM",
    "lingbot_va": "LingBot-VA",
    "openwam": "OpenWAM",
    "suite/idb": "LIBERO",
    "suite/ood": "LIBERO-Plus",
}
SYSTEMS = {
    "rgb": "RGB",
    "both": "Physical + crop",
    "history": "With history",
    "combined": "Combined",
    "hardq": "Qwen hardq",
}
STREAMS = {"real": "Execution", "reconstruction": "Codec", "forecast": "Forecast"}
SPLITS = {
    "prospective": "Fresh starts",
    "test": "Prior replication",
    "dev": "Development",
}


def load(root, name):
    return json.loads((root / (name + ".json")).read_bytes())


def ratio(x, n):
    return f"{x}/{n}" if n else "—"


def pct(x, n):
    return f"{100 * x / n:.1f}%" if n else "—"


def measure(m):
    (un, tn, fp), (up, fn, tp) = m
    n, p = tn + fp, fn + tp
    ba = pct(tn / n + tp / p, 2) if n and p else "—"
    return [ratio(tp, p), ratio(fp, n), ba, pct(p, p + up), pct(n, n + un)]


def entry(result):
    z = result["zero"]
    m = z["pair"]
    s = z["successes"]
    return [
        ratio(m[1][2], s),
        pct(m[1][2], s),
        m[1][1],
        m[2][2],
        m[2][1],
        ratio(z["terminal"][1][2], s),
        ratio(z["terminal"][0][2], z["attempts"] - s),
        ratio(z["early"], z["attempts"]),
        ratio(z["first_at_T"], s),
        ratio(result["rank"]["higher"], s),
    ]


def table(lines, titles, rows):
    lines.extend(["", "| " + " | ".join(titles) + " |", "|" + "---|" * len(titles)])
    for row in rows:
        if len(row) != len(titles):
            raise ValueError("Bad table row")
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    lines.append("")


def ci(row):
    if not row["support"]:
        return "—"
    lo, hi = row["ci95"]
    return f"{100 * row['change'] / row['support']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def history(lines, root, totals):
    old = load(root, "legacy")["all"]
    s = totals["successes"]
    failed = totals["attempts"] - s
    lines.append(
        f"The earlier four-frame vote reads **{ratio(old['pair'][0][1], s)}** transitions exactly. "
        f"It fires on {ratio(old['terminal'][0][2], failed)} timeouts at the last frame and on "
        f"{ratio(old['any_timeout'], failed)} at either of the last two frames. It uses different inputs."
    )


def endpoint_tables(lines, root, summary):
    methods = summary["methods"]
    lines.append("### Completion at the first success")
    labels = [
        "Reader",
        "Exact",
        "Rate",
        "Late",
        "Early pair",
        "Reversed",
        "Yes at T",
        "Timeout FP",
        "Earlier alarm",
        "First at T",
        "Ranked higher",
    ]
    names = list(SYSTEMS) + sorted(set(methods).difference(SYSTEMS))
    table(lines, labels, ([f"`{k}`", *entry(methods[k])] for k in names))
    history(lines, root, methods["combined"]["zero"])
    lines.extend(
        [
            "",
            "### Fixed contrasts",
            "",
            (
                "Changes in percentage points with 95% paired intervals, first reader minus second. "
                "A negative number is favorable in the last two columns."
            ),
        ]
    )
    pairs = load(root, "paired")["contrasts"]
    table(
        lines,
        ["Comparison", "Exact", "First at T", "Any earlier alarm", "Timeout FP"],
        (
            [f"`{k}`"] + [ci(row[m]) for m in ("exact", "first_at_T", "early", "timeout_fpr")]
            for k, row in pairs.items()
        ),
    )


def decision_limits(lines, summary):
    lines.extend(
        [
            "### Which timing errors could a cutoff address?",
            "",
            (
                "The first three counts partition successful pairs at the zero cutoff. An exact call "
                "requires a rise across zero. A rise that misses zero could be separated for that pair "
                "alone. Different pairs can require incompatible cutoffs. A flat or falling score cannot "
                "be corrected by any single increasing threshold rule. The calibrated rule uses a "
                "cutoff chosen on development. The reject rule can leave either or both frames undecided."
            ),
            "",
            (
                "Coverage counts pairs with both decisions. The last column counts exact calls over "
                "all successes, counting deferrals as missed opportunities."
            ),
        ]
    )
    rows = []
    for name, label in SYSTEMS.items():
        m = summary["methods"][name]
        actual = m["zero"]["pair"][1][2]
        s = m["zero"]["successes"]
        rise = m["rank"]["higher"]
        tuned = m["tuned"]
        selective = m["selective"]["pair"]
        both = sum(sum(row[1:]) for row in selective[1:])
        rows.append(
            [
                label,
                actual,
                rise - actual,
                s - rise,
                ratio(tuned["pair"][1][2], s),
                ratio(tuned["terminal"][0][2], tuned["attempts"] - s),
                ratio(both, s),
                ratio(selective[1][2], s),
            ]
        )
    table(
        lines,
        [
            "Reader",
            "Exact",
            "Rose and missed",
            "Flat or fell",
            "Calibrated exact",
            "Calibrated timeout FP",
            "Reject rule coverage",
            "Reject rule exact",
        ],
        rows,
    )


def by_group(lines, docs):
    lines.append("### Policy and benchmark")
    rows = []
    for group, label in POLICIES.items():
        key = group if "/" in group else "model/" + group
        methods = [docs[k]["end"]["zero"][key] for k in SYSTEMS]
        s = methods[0]["successes"]
        n = methods[0]["attempts"]
        rows.append(
            [label, ratio(s, n)]
            + [str(x["pair"][1][2]) + " / " + str(x["terminal"][0][2]) for x in methods]
        )
    lines.extend(
        [
            "",
            (
                "Each reader cell gives **exact transitions / false positives on timeouts**. "
                "These are two counts with separate denominators. Use the success count for exact "
                "transitions and the remaining attempts for timeout errors."
            ),
        ]
    )
    table(lines, ["Group", "Successful attempts", *SYSTEMS.values()], rows)


def pr56(lines, root):
    upstream = load(root, "pr56")
    lines.append("### PR 56 metrics on this clock")
    lines.extend(
        [
            "",
            (
                f"The upstream code scored {upstream['questions']:,} requirements on "
                f"{upstream['real_images']:,} execution images. Negatives within one to five commands "
                "of the next positive change form the near set. Change F1 compares consecutive "
                "available images, which can be several commands apart. "
                f"Only {upstream['successes_with_T_minus_5']}/{upstream['successes']} successes have T−5. "
                "The tolerance statistic in the JSON uses the available images only."
            ),
        ]
    )
    rows = []
    for name, label in SYSTEMS.items():
        row = upstream["methods"][name]
        rows.append(
            [
                label,
                pct(row["ba_all"], 1),
                pct(row["transition"]["adjacent_ba"], 1),
                ratio(row["near_false_yes"], upstream["near_negatives"]),
                f"{row['change']['f1']:.3f}",
            ]
        )
    table(lines, ["Reader", "All requirement BA", "Adjacent goal BA", "Near false yes", "Change F1"], rows)


def clocks(lines, docs, summary):
    lines.append("### Scheduled requirements")
    lines.extend(
        [
            "",
            (
                f"All {summary['scheduled']:,} complete +8 windows. Execution is the reference "
                "for every column. Forecast rows measure agreement with execution. "
                "A forecast can depict something different."
            ),
        ]
    )
    labels = [
        "Reader",
        "Stream",
        "TP / positive",
        "FP / negative",
        "BA",
        "Positive coverage",
        "Negative coverage",
    ]
    rows = []
    for name, label in SYSTEMS.items():
        for stream, display in STREAMS.items():
            raw = docs[name]["scheduled"]["zero"]["all"][stream]["questions"]
            rows.append([label, display, *measure(raw)])
    table(lines, labels, rows)
    lines.append("### When the requirement changes")
    lines.extend(
        [
            "",
            (
                "Counts of correct +8 execution calls, by whether the requirement changed since "
                "the beginning of the window. Copy uses the true starting predicate from the simulator. "
                "The other rows use images."
            ),
        ]
    )
    control = docs["combined"]["persistence"]["copy"]
    rows = []
    for name, label in [("copy", "Copy"), *SYSTEMS.items()]:
        group = control if name == "copy" else docs[name]["persistence"]["zero"]["real"]
        row = [label]
        for field in ("changed", "unchanged"):
            m = group[field]
            row.append(ratio(m[0][1] + m[1][2], sum(map(sum, m))))
        rows.append(row)
    table(lines, ["Reader", "Changed", "Unchanged"], rows)
    lines.append("### Abstention on scheduled requirements")
    rows = []
    for name in ("combined", "rgb", "v23", "hardq"):
        sel = docs[name]["scheduled"]["selective"]
        counts = sel["gate"]["counts"]
        for stream, label in list(STREAMS.items())[:2]:
            rows.append(
                [
                    name,
                    label,
                    *measure(sel["all"][stream]["questions"]),
                    " / ".join(str(counts.get(k, 0)) for k in ("pass", "fail", "insufficient"))
                    if stream == "real"
                    else "",
                ]
            )
    table(lines, [*labels, "Joint pass / fail / sparse"], rows)


def scheduled_completion(lines, docs):
    lines.extend(
        [
            "### How often does a whole-task yes coincide with executed success?",
            "",
            (
                "Each row uses the execution at +8 as the reference. The first view counts every "
                "available window. The second keeps just the last available window per attempt, "
                "identified retrospectively. Success stops the rollout, and the +8 clock often "
                "misses that instant. Neither view is the final-frame test."
            ),
            "",
            (
                "A hit requires a yes on a positive window. The denominator for hits includes "
                "deferred positives. Yes precision is the share of yes calls coinciding with "
                "executed success. On forecasts this measures agreement with execution. "
                "It cannot tell us whether the pictured event occurred in the forecast."
            ),
        ]
    )
    rows = []
    for field, clock in (("complete", "All"), ("last_complete", "Last")):
        for name in ("rgb", "combined", "hardq", "v23"):
            for rule in ("zero", "selective"):
                stream = docs[name]["scheduled"][rule]["all"]
                for source, label in STREAMS.items():
                    negative, positive = stream[source][field]
                    n, p = sum(negative), sum(positive)
                    tp, fp = positive[2], negative[2]
                    rows.append(
                        [
                            clock,
                            name,
                            rule,
                            label,
                            ratio(p, p + n),
                            ratio(tp, p),
                            ratio(fp, n),
                            ratio(tp, tp + fp),
                            pct(tp, tp + fp),
                            ratio(negative[0] + positive[0], p + n),
                        ]
                    )
    table(
        lines,
        [
            "Window",
            "Reader",
            "Rule",
            "Stream",
            "Positive",
            "Hits",
            "Yes on negatives",
            "Hits / yes",
            "Yes precision",
            "Deferred",
        ],
        rows,
    )


def boundaries(lines, root, docs):
    lines.append("### Crossing type")
    groups = docs["combined"]["boundaries"]
    rows = []
    for k, row in groups.items():
        rows.append([k, row["attempts"]] + [docs[m]["boundaries"][k]["pair"][0][1] for m in SYSTEMS])
    table(lines, ["Constraint", "Successes", *SYSTEMS.values()], rows)
    lines.append("### Localization")
    aux = load(root, "auxiliary")
    rows = []
    for k in ("matched/both", "matched/crop", "matched/history", "noaux/both", "question_median"):
        row = [k]
        for view in ("grid", "idb", "ood", "crossing"):
            m = aux[view][k]["object"]
            row.append(f"{m['absolute_sum'] / m['n']:.2f}" if m["n"] else "—")
        rows.append(row)
    table(lines, ["Model", "All +8", "LIBERO +8", "Plus +8", "Adjacent"], rows)

    lines.append("### Physical error on the planning clock")
    lines.extend(
        [
            "",
            (
                "Mean absolute error after applying the same target clipping. "
                "Position and height are in millimeters. Door, drawer and switch values are in 1,000 times "
                "the native joint coordinate. The contact row reports the wrong-sign percentage."
            ),
        ]
    )
    fields = (
        "x distance",
        "y distance",
        "height minimum",
        "height maximum",
        "radius",
        "height",
        "joint",
        "switch",
        "contact",
    )
    rows = []
    for key in fields:
        group = aux["grid"]
        row = [key, group["question_median"][key]["n"]]
        for arm in (
            "question_median",
            "matched/physical",
            "matched/both",
            "matched/history",
            "rule/direct",
        ):
            measurement = group[arm][key]
            error, n = measurement["absolute_sum"], measurement["n"]
            row.append(pct(error, n) if key == "contact" else f"{error / n:.2f}" if n else "—")
        rows.append(row)
    table(lines, ["Channel", "Count", "Median", "Physical", "Physical + crop", "History", "Direct"], rows)


def seeds(lines, root):
    data = load(root, "repeats")
    lines.append("### Training variability in Qwen")
    lines.extend(
        [
            "",
            (
                "The base and all three Qwen fits read the same ending photographs in batches of eight. "
                "The mean averages three margins before applying the zero cutoff. "
                "Earlier alarms here cover only the last four commands before the end."
            ),
        ]
    )
    rows = []
    for name in ("base", "q0", "q1", "q2", "qmean", "rgb", "both", "combined"):
        counts = data["methods"][name]["zero"]
        pair = counts["pair"]
        rows.append(
            [
                name,
                ratio(pair[1][2], counts["successes"]),
                pair[1][1],
                pair[2][2],
                pair[2][1],
                ratio(counts["first_at_T"], counts["successes"]),
                ratio(counts["terminal"][0][2], counts["attempts"] - counts["successes"]),
            ]
        )
    table(
        lines,
        ["Reader", "Exact", "Late", "Early pair", "Reversed", "First at T in tail", "Timeout FP"],
        rows,
    )
    contrasts = data["paired"]["contrasts"]
    table(
        lines,
        ["Comparison", "Exact difference in points", "First in tail difference"],
        ([k, ci(d["exact"]), ci(d["first_at_T"])] for k, d in contrasts.items()),
    )
    diff = data["seed0_batch_check"]
    lines.extend(
        [
            (
                f"Re-batching the main fit changed {diff['changed_units']} requirement decisions and "
                f"{diff['changed_frames']} whole-task decisions across the last five images per episode."
            ),
            "",
        ]
    )


def serving(lines, root):
    lines.extend(
        [
            "### Single-query replay",
            "",
            (
                "Differences from the original batched scores on the first scheduled call of one "
                "attempt per task, policy and appearance. The first two rows per stream use the "
                "combined reader. The scheduled screen can return yes, no or defer. A different "
                "decision on a forecast does not reveal which answer is correct."
            ),
        ]
    )
    rows = []
    values = load(root, "serving")["results"]
    for key, stream in (("real", "Execution"), ("rt", "Codec"), ("imag", "Forecast")):
        for method, label in (("cpu", "CPU"), ("cuda", "GPU"), ("hardq", "Qwen GPU")):
            result = values[method][key]
            rows.append(
                [
                    stream,
                    label,
                    ratio(result["raw_goal_differences"], result["inputs"]),
                    ratio(result["scheduled_goal_differences"], result["inputs"]),
                    ratio(result["unit_call_differences"], result["units"]),
                ]
            )
    table(lines, ["Stream", "Reader", "Zero goal", "Screened goal", "Screened requirement"], rows)


def verdict(m):
    (dn, tn, fp), (dp, fn, tp) = m
    neg, pos = tn + fp, fn + tp
    if neg < 50 or pos == 0:
        return "sparse"
    good = (
        5 * neg >= 4 * (neg + dn)
        and 5 * pos >= 4 * (pos + dp)
        and 50 * fp <= neg
        and 10 * (tn * pos + tp * neg) >= 17 * neg * pos
    )
    return "pass" if good else "fail"


def joint(entry):
    calls = [verdict(entry[name]) for name in ("real", "reconstruction")]
    return "fail" if "fail" in calls else ("pass" if calls == ["pass"] * 2 else "sparse")


def stable(lines, root):
    files = {key: load(root / key, "requirements") for key in SPLITS}
    questions = load(ROOT.parents[1] / "scripts" / "e6_geometry", "questions")
    lines.extend(
        [
            "## Repeatability of individual requirements",
            "",
            (
                "The two screens have separate thresholds. An item qualifies only if both execution and "
                "reconstruction meet the diagnostic floors on all three panels. Pooling uses the same "
                "question text across policies and appearances. The finer check keeps every task, "
                "requirement, policy and appearance separate. Few starts contribute to each item."
            ),
            "",
        ]
    )
    totals = []
    for name in ("combined", "rgb", "hardq", "v23"):
        base = {key: load(root / key, name)["scheduled"] for key in SPLITS}
        for mode in ("zero", "selective"):
            keep = [
                i
                for i in range(17)
                if all(joint(data[name][mode][str(i)]["all"]) == "pass" for data in files.values())
            ]
            sets = []
            for group in base.values():
                cells = group[mode]["gate"]["tables"]
                sets.append({tag for tag, (a, b) in cells.items() if verdict(a) == verdict(b) == "pass"})
            totals.append(
                [
                    name,
                    mode,
                    ratio(len(keep), 17),
                    ", ".join(map(str, keep)) or "—",
                    ratio(len(set.intersection(*sets)), 190),
                ]
            )
    table(lines, ["Reader", "Rule", "Pooled", "Question IDs", "Detailed"], totals)
    lines.append("### Combined reader by question")
    lines.extend(
        [
            "",
            (
                "Each screen column requires both real and reconstructed images. Change columns count correct "
                "answers over **all** changed requirements on fresh starts, including deferrals in the denominator. "
                "The prediction on an imagined frame has no direct validation here."
            ),
        ]
    )
    for mode in ("zero", "selective"):
        lines.append(f"#### {mode.capitalize()} rule")
        rows = []
        for i, prompt in enumerate(questions):
            panels = [files[s]["combined"][mode][str(i)] for s in ("dev", "test", "prospective")]
            x = panels[-1]["changed"]
            changed = [ratio(t[0][1] + t[1][2], sum(map(sum, t))) for t in (x["real"], x["reconstruction"])]
            rows.append([i, prompt, *[joint(p["all"]) for p in panels], x["starts"], *changed])
        table(
            lines,
            ["ID", "Question", "Dev", "Prior", "Fresh", "Changed starts", "Real changes", "Codec changes"],
            rows,
        )


def score_limits(lines, root, split):
    bounds = load(root, "cutoff_bounds")["panels"][split]
    lines.extend(
        [
            "### What can a scalar cutoff recover in hindsight?",
            "",
            f"Post hoc upper bounds on the {bounds['successes']} successes only. Each row keeps the whole-task "
            "score fixed. One cutoff is shared by all attempts, or one is allowed per task. "
            "The first-alarm variant also requires silence on every earlier sampled execution frame. "
            "The ceilings use all labels and ignore timeouts. They are deliberately optimistic. "
            "No threshold is retained.",
        ]
    )
    rows = []
    for name, label in SYSTEMS.items():
        record = bounds["readers"][name]
        rows.append(
            [label]
            + [
                record[clock][key]
                for clock in ("adjacent", "first")
                for key in ("at_zero", "ceiling", "per_task_ceiling")
            ]
        )
    table(
        lines,
        [
            "Reader",
            "Exact at zero",
            "One cutoff",
            "Per task",
            "First at T at zero",
            "First with one cutoff",
            "First per task",
        ],
        rows,
    )


def kit_replay(lines, root):
    data = load(root, "kit")["original_rows_kit_columns"]
    lines.extend(
        [
            "## Portable reader check",
            "",
            "Post hoc run on the final five real observations of all held attempts. The combined reader "
            "used batches of up to 64 requests. Qwen processed one request at a time. "
            "A change in exact status means the pair was correct in only one run. "
            "Different changes can cancel in the totals.",
        ]
    )
    rows = []
    readers = {"combined": "Combined GPU", "cpu": "Combined CPU", "hardq": "Qwen hardq GPU"}
    for split in ("prospective", "test"):
        for name, label in readers.items():
            result = data[split][name]
            (_, gain), (loss, kept) = result["exact"]
            changes = []
            for outcome in ("questions", "calls", "exact", "positive_at_timeout"):
                m = result[outcome]
                changes.append(ratio(m[0][1] + m[1][0], sum(map(sum, m))))
            rows.append([SPLITS[split], label, kept + loss, kept + gain, *changes])
    table(
        lines,
        [
            "Panel",
            "Reader",
            "Original exact",
            "Portable exact",
            "Questions changed",
            "Calls changed",
            "Exact status changed",
            "Timeout calls changed",
        ],
        rows,
    )


def common_success(lines, root, split):
    p = load(root, "appearance")["panels"][split]
    (neither, plus_only), (ordinary_only, both) = p["all"]["success"]
    lines.extend(
        [
            "### Did both executions succeed?",
            "",
            f"Post hoc pairing by policy, physical start and seed. Both succeeded in {both} pairs from "
            f"{p['contributing']}/{p['starts']} contributing starts. Only ordinary succeeded in {ordinary_only}, "
            f"only Plus in {plus_only}, and neither in {neither}. The following table uses only common successes. "
            "The Plus minus ordinary column is the percentage-point difference with a paired 95% interval. "
            "The two executed trajectories may still differ.",
        ]
    )
    rows = []
    for name, label in SYSTEMS.items():
        (neither, extra), (lost, same) = p["all"]["exact"][name]
        low, high = p["intervals"][name]
        change = f"{100 * (extra - lost) / both:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]"
        rows.append(
            [label, ratio(same + lost, both), ratio(same + extra, both), same, lost, extra, neither, change]
        )
    table(
        lines,
        [
            "Reader",
            "Ordinary exact",
            "Plus exact",
            "Both",
            "Ordinary only",
            "Plus only",
            "Neither",
            "Plus minus ordinary",
        ],
        rows,
    )
    rows = []
    for model, v in p["by_policy"].items():
        count = v["success"][1][1]
        row = [POLICIES[model], count]
        for name in SYSTEMS:
            (_none, gain), (loss, keep) = v["exact"][name]
            row.append(f"{loss + keep} / {gain + keep}")
        rows.append(row)
    lines.append(
        "Per policy, each cell gives the two counts of exact transitions in ordinary / Plus order. Both use the common denominator."
    )
    table(lines, ["Policy", "Common", *SYSTEMS.values()], rows)


def render_checks(lines, root):
    v = load(root, "views")
    q = v["audit"]
    lines.extend(
        [
            "## Holding the recorded state fixed",
            "",
            "Post hoc check on fresh execution states. A trajectory source identifies the original policy run. "
            "The same recorded states are rendered under ordinary and Plus appearances. "
            "The source counts condition on the successful executions in that source. "
            "For these rows the combined and Qwen readers use the portable inference settings. "
            "The last column gives the number of first-success pairs with a changed exact status when "
            "re-rendered in their native appearance instead of read from the archived photographs.",
            "",
            f"The renders changed {q['changed_images']:,} of {4 * q['attempts']:,} images between appearances. "
            f"Maximum disagreement between the two appearances in rendered gripper or tracked object position was "
            f"{q['shown_max_m']:.3g} m. The native re-render had mean absolute pixel error "
            f"{q['native_image_mae']['mean']:.3f} on the 8-bit scale. [Camera timing check](paired_views/CLOCK.md).",
        ]
    )

    def change(r):
        m = r["exact"]
        if not r["successes"]:
            return "—"
        lo, hi = r["interval"]
        return f"{100 * (m[0][1] - m[1][0]) / r['successes']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"

    rows = []
    groups = []
    for suite, label in (("idb", "Ordinary"), ("ood", "Plus")):
        for name, who in (("combined", "Combined"), ("hardq", "Qwen")):
            doc = v["readers"][name][suite]
            for kind in ("all", "qualified"):
                a = doc[kind]
                old = a["archived_vs_native_exact"]
                count = a["successes"]
                rows.append(
                    [
                        label,
                        who,
                        kind,
                        ratio(a["archived_pair"][0][1], count),
                        ratio(a["ordinary_pair"][0][1], count),
                        ratio(a["plus_pair"][0][1], count),
                        change(a),
                        ratio(old[0][1] + old[1][0], count),
                    ]
                )
            for style, r in doc["styles"].items():
                m = r["timeout"]
                t = r["attempts"] - r["successes"]
                groups.append(
                    [
                        label,
                        who,
                        style,
                        ratio(r["ordinary_pair"][0][1], r["successes"]),
                        ratio(r["plus_pair"][0][1], r["successes"]),
                        ratio(m[1][0] + m[1][1], t),
                        ratio(m[0][1] + m[1][1], t),
                    ]
                )
    table(
        lines,
        [
            "Trajectory source",
            "Reader",
            "Checks",
            "Archived exact",
            "Ordinary exact",
            "Plus exact",
            "Plus minus ordinary in points [95% interval]",
            "Native flips",
        ],
        rows,
    )
    lines.extend(
        [
            "Qualified rows require the cached object and goal checks, matched rendered positions and mean "
            "absolute native image error at most one level on every frame. Full rows retain all attempts. "
            "The table below uses full rows. Timeout FP counts a yes on a timeout ending. "
            "The appearance categories identify the paired Plus variant even for ordinary trajectories.",
        ]
    )
    table(
        lines,
        [
            "Trajectory source",
            "Reader",
            "Variant",
            "Ordinary exact",
            "Plus exact",
            "Ordinary timeout FP",
            "Plus timeout FP",
        ],
        groups,
    )
    timing = []
    for suite, label in (("idb", "Ordinary"), ("ood", "Plus")):
        d = v["by_source"][suite]
        m = d["direct_pair"]
        timing.append(
            [
                label,
                d["attempts"],
                d["geometry"],
                d["pixels"],
                d["qualified"],
                ratio(d["direct_predicate_flips"], d["predicate_count"]),
                ratio(m[0][1], d["successes"]),
                ratio(d["direct_yes_on_timeout"], d["attempts"] - d["successes"]),
            ]
        )
    lines.append(
        "The final two columns use simulator predicates after a direct forward pass from the saved state. "
        "The reference stays the online cached predicate. This diagnostic uses no neural reader."
    )
    table(
        lines,
        [
            "Source",
            "Attempts",
            "Geometry OK",
            "Images OK",
            "Both OK",
            "Changed predicates",
            "No then yes",
            "Yes at timeout",
        ],
        timing,
    )


def render(root):
    lines = [
        "# Numerical appendix",
        "",
        (
            "Generated from the [aggregate JSON](numbers) with [tables.py](tables.py). "
            "See [the methods](METHODS.md) for the training designs and clock. "
            "The fresh panel is the primary new check. The prior panel had published baseline results. "
            "Development informed the procedure and is shown for transparency."
        ),
        "",
        (
            "A successful execution supplies one pair ending at T. Exact means no then yes. "
            "Late means two no calls, early pair means two yes calls, and reversed means yes then no. "
            "An earlier alarm is any yes before the end of a success or a timeout on the available clock. "
            "First at T requires a yes at T and silence at every earlier observed step. "
            "Ranked higher requires only an increase in score."
        ),
        "",
        (
            "BA is balanced accuracy among answered examples. TP and FP are true and false positive counts. "
            "Scheduled cells pool repeated observations. Each joint screen considers the same task requirement, "
            "policy and appearance on execution and reconstruction, separately for 190 combinations. "
            "The last table in each section gives mean absolute object-center error per coordinate in pixels "
            "on a 128-pixel grid. The crossing table counts exact pairs by the failed constraint at T−1."
        ),
        "",
    ]
    for split, heading in SPLITS.items():
        folder = root / split
        summary = load(folder, "summary")
        docs = {k: load(folder, k) for k in [*SYSTEMS, "v23"]}
        lines.extend([f"## {heading}", ""])
        endpoint_tables(lines, folder, summary)
        decision_limits(lines, summary)
        score_limits(lines, root, split)
        by_group(lines, docs)
        if split != "dev":
            common_success(lines, root, split)
        pr56(lines, folder)
        if split != "dev":
            seeds(lines, folder)
            serving(lines, folder)
        clocks(lines, docs, summary)
        scheduled_completion(lines, docs)
        boundaries(lines, folder, docs)
    stable(lines, root)
    kit_replay(lines, root)
    render_checks(lines, root)
    return "\n".join(lines).rstrip() + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    path = ROOT / "TABLES.md"
    data = render(ROOT / "numbers").encode("utf-8")
    if args.check:
        if path.read_bytes() != data:
            raise SystemExit("The appendix differs from the public numbers")
        print("Numerical appendix verified")
    else:
        path.write_bytes(data)
