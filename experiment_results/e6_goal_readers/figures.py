"""Render paper figures from the aggregate JSON. Requires matplotlib >= 3.7."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

ROOT = Path(__file__).resolve().parent
INK = "#172533"
SHADE = "#495B6B"
RULE = "#DBE3EB"
GREEN = "#007868"
NAVY = "#2F5590"
OCHRE = "#BF552C"
NEUTRAL = "#A0ADBB"
PALE = "#F2F5F8"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": False,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": SHADE, "ytick.color": SHADE, "pdf.fonttype": 42,
    "axes.unicode_minus": True, "xtick.major.size": 0, "ytick.major.size": 0,
})


def load(name):
    return json.loads((ROOT / "numbers" / f"{name}.json").read_bytes())


def canvas(title, subtitle, h=5.6):
    fig = plt.figure(figsize=(12, h), facecolor="white")
    fig.text(.045, .925, title, weight="bold", fontsize=18)
    fig.text(.045, .863, subtitle, color=SHADE, fontsize=11.3)
    fig.add_artist(Line2D([.045, .955], [.814, .814], color=RULE, lw=1, transform=fig.transFigure))
    return fig


def heading(fig, x, y, text):
    fig.text(x, y, text, fontsize=12.4, weight="bold")


def notes(fig, text):
    fig.add_artist(Line2D([.045, .955], [.122, .122], color=RULE, lw=.9, transform=fig.transFigure))
    fig.text(.045, .051, text, color=SHADE, fontsize=9.2, linespacing=1.5,
             ha="left", va="center")


def finish(fig, name, folder, fmt):
    folder.mkdir(exist_ok=True, parents=True)
    fig.savefig(folder / f"{name}.{fmt}", facecolor="white", dpi=175)
    plt.close(fig)


def ordinal(out, fmt):
    b = load("robojudge")
    overall = b["raw_metrics"]["pooled"]
    r0 = overall["greedy"]["pearson"]
    r1 = overall["expectation"]["pearson"]
    fig = canvas("Using rating probabilities raises correlation with human scores",
                 f"RoboJudge-Bench   /   800 videos, 1,600 ratings   /   Pooled Pearson r rose from {r0:.4f} to {r1:.4f} in the same model calls.")
    heading(fig, .045, .741, "A   Change in Pearson correlation")
    heading(fig, .555, .741, "B   Which attempt completed more of the task?")
    ax = fig.add_axes([.203, .277, .292, .41])
    rows = [("Macro mean", "macro"), ("Pooled ratings", "pooled"),
            ("Instruction", "IA"), ("Physics", "PA")]
    for i, (title, col) in enumerate(rows):
        val = b["raw_metrics"][col]["difference"]
        a, c = b["task_ci"]["intervals"][col]["delta"]
        y = 3-i
        color = GREEN if i < 2 else NAVY
        ax.plot([a, c], [y, y], lw=2, color=color, solid_capstyle="round")
        ax.plot(val, y, marker="o", ms=7.5, lw=0, mec="white", color=color)
        ax.text(-.08, y, title, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=10.7)
        ax.text(val, y+.24, f"{val:+.4f}", ha="center", va="bottom", color=color,
                weight="bold", fontsize=9.6)
    ax.set(yticks=[], ylim=(-.5, 3.8), xlim=(-.0006, .0174), xticks=[0, .005, .010, .015])
    ax.axvline(0, color=NEUTRAL, lw=1.15)
    ax.grid(axis="x", color=RULE, lw=.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Expected rating minus decoded integer", labelpad=8)
    g = b["completion"]["full_vs_other"]["within_task"]
    rank = g["counts_order_tie_reverse"]
    p = fig.add_axes([.56, .408, .387, .24])
    for i, row in enumerate(rank):
        start = 0
        y = 1-i
        p.text(0, y+.34, ["Decoded integer", "Expected rating"][i], va="bottom", weight="bold", fontsize=10)
        for j, count in enumerate(row):
            if not count:
                continue
            p.barh(y, count, left=start, height=.49, color=[GREEN, NEUTRAL, OCHRE][j])
            p.text(start+count/2, y, f"{count}", ha="center", va="center",
                   color="white" if j != 1 else INK, weight="bold", fontsize=10.3)
            start += count
    p.set(xlim=(0, g["crosses"]), ylim=(-.4, 1.7))
    p.axis("off")
    for i, (name, color) in enumerate(zip(("Correct", "Tied", "Reversed"), (GREEN, NEUTRAL, OCHRE))):
        x = .566+i*.123
        fig.add_artist(Line2D([x, x+.012], [.358, .358], color=color, lw=6,
                              transform=fig.transFigure, solid_capstyle="butt"))
        fig.text(x+.019, .358, name, fontsize=9.8, va="center")
    fig.text(.556, .264, f'{g["crosses"]} within-task comparisons across {g["groups_with_contrasts"]} groups. '
                         f'One clip\nreceived full completion, the other a lower mark.',
             fontsize=10.1, color=SHADE, va="center", linespacing=1.52)
    notes(fig, "A   Bars show 95% intervals from 10,000 paired resamples of task groups within each source. The macro mean weights the two axes equally.\n"
               "B   The judge ranks clips by instruction alignment. The reference is a separate completion label. A higher ranking score can still reverse some pairs.")
    finish(fig, "ordinal", out, fmt)


def completion(out, fmt):
    grade = load("completion")
    methods = grade["methods"]
    names = ["three_direct", "three_evidence", "video_direct", "video_evidence"]
    labels = ["Three images · direct", "Three images · describe", "Video · direct", "Video · describe"]
    fig = canvas("How often does the judge recognize completion?",
                 "RoboJudge-9B   /   The same 800 videos and instructions, with two input formats and two ways of asking.")
    heading(fig, .045, .739, "A   Correct grades out of 800")
    heading(fig, .597, .739, "B   Which clips did it call complete?")
    a = fig.add_axes([.22, .33, .324, .338])
    p = fig.add_axes([.60, .33, .34, .338])
    for i, name in enumerate(names):
        y = 3-i
        v = methods[name]
        n = v["exact"]["correct"]
        color = NAVY if i < 2 else GREEN
        a.text(-.055, y, labels[i], transform=a.get_yaxis_transform(), fontsize=10.1, va="center", ha="right")
        a.barh(y, n, height=.54, color=color)
        a.text(n + 15, y, str(n), weight="bold", va="center", fontsize=10)
        clicks = [r[2] for r in v["responses"]]
        left = 0
        for count, shade in [(clicks[2], GREEN), (sum(clicks[:2]), OCHRE)]:
            p.barh(y, count, height=.54, left=left, color=shade)
            if count:
                p.text(left+count/2, y, str(count), color="white", fontsize=10, va="center", weight="bold", ha="center")
            left += count
    for ax, n in ((a, 800), (p, 100 * (1 + max(
            sum(r[2] for r in v["responses"]) for v in methods.values()) // 100))):
        ax.set_axisbelow(True)
        ax.set(xlim=(0, n), ylim=(-.6, 3.6), yticks=[])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.grid(axis="x", color=RULE)
        ax.axvline(0, lw=1.1, color=NEUTRAL)
        ax.axhline(1.5, color=RULE, lw=.9)
    fig.text(.22, .207, "Exact matches on a three-level scale", fontsize=10, color=SHADE)
    for x, color, txt in [(.602, GREEN, "Complete"), (.748, OCHRE, "False alarm")]:
        fig.add_artist(Line2D([x, x+.012], [.214, .214], color=color, lw=6,
                              transform=fig.transFigure, solid_capstyle="butt"))
        fig.text(x+.019, .214, txt, fontsize=10, va="center")
    notes(fig, "The release marks 196 clips complete, 337 intermediate and 267 incomplete. Either lower grade counts as a false alarm in B when called complete.\n"
               "Video uses the model’s sampling pipeline. Describe asks for a short account of the visual change before choosing the grade. Unanswered clips earn no credit.")
    finish(fig, "completion", out, fmt)


def pose(out, fmt):
    raw = load("pose")["comparisons"]
    fig = canvas("Fixed-arm training helps most on large changes",
                 "Both answers must be correct. Each pair changes one requirement while the robot holds the same pose.", 5.7)
    labels = [
        ("v01", "Original image reader"),
        ("v22", "Short rollouts"),
        ("v21", "Fixed-arm pairs"),
        ("v23", "Both sources"),
        ("v24", "Both + pair losses"),
        ("v25", "Both + losses, seed 2"),
    ]
    heading(fig, .248, .748, "Large changes")
    heading(fig, .645, .748, "Near a physical boundary")
    for left, section, color in [(.248, "visible_scale", GREEN), (.645, "boundary", OCHRE)]:
        panel = raw[section]
        n = panel["n"]
        ax = fig.add_axes([left, .211, .301, .481])
        ax.set_xlim(0, 100)
        ax.set_ylim(-.60, len(labels)-.4)
        ax.set_yticks([])
        ax.set_xticks([0, 25, 50, 75, 100], labels=["0", "25", "50", "75", "100%"])
        ax.tick_params(axis="x", labelsize=9, pad=3)
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=.75, color=RULE)
        for i, (tag, name) in enumerate(labels):
            y = len(labels) - i - 1
            if section == "visible_scale":
                fig.text(.045, .211 + .481 * (y+.60) / (len(labels)+.2), name,
                         fontsize=10.7, va="center", weight="bold" if not i else "normal")
            m = panel["models"][tag]["paired"]["correct_both"]
            pct = 100 * m / n
            c = NAVY if i == 0 else color
            ax.barh(y, pct, color=c, height=.44)
            if not pct:
                ax.scatter(0, y, marker="|", s=120, color=c, lw=2, clip_on=False)
            if pct > 65:
                ax.text(pct - 2.0, y, f"{m} / {n}", color="white", fontsize=9.7, ha="right", va="center", weight="bold")
            else:
                ax.text(pct + 2.5, y, f"{m} / {n}", color=INK, fontsize=9.7, va="center", weight="bold")
    notes(fig, "All six versions use the same single-image architecture. The changes are in training examples, losses or random seed.\n"
               "The 720 large changes and 113 near-boundary changes share source demonstrations. Two boundary pairs have identical RGB images.")
    finish(fig, "fixed-arm", out, fmt)


def requirement_tests(out, fmt):
    p = load("prospective")
    j = load("joint-completion")["study"]["primary"]["results"]["locked"]
    controls = p["overall"]["selected"]
    a = controls["real"]
    b = controls["rt"]
    pair = p["terminal"]["real_endpoints"]["selected"]["last_step_on_success"]
    n = pair["eligible"]
    coverage = p["qualification"]["selected"]["total"]
    fig = canvas("When can a camera tell us that a task is complete?",
                 f"{p['cases']:,} executions   /   {p['starts']} shared starts   /   Five policies   /   Predictions are compared with simulator state.", 6.15)
    heading(fig, .045, .747, "A   Individual requirements at the eight-step check")
    heading(fig, .576, .747, "B   Whole task at the last two steps")
    ax = fig.add_axes([.222, .294, .232, .382])
    rows = [("Accuracy across queries", "all", "correct", "n"),
            ("Accuracy on changes", "changed", "correct", "n"),
            ("Precision of changes¹", "change_detection", "tp", "tp+fp")]
    for i, (title, group, hit, denom) in enumerate(rows):
        y = 2 - i
        ax.text(-.04, y, title, ha="right", va="center", transform=ax.get_yaxis_transform(), fontsize=10)
        for v, sign, color in [(a, .133, NAVY), (b, -.133, GREEN)]:
            r = v[group]
            total = sum(r[k] for k in denom.split("+"))
            rate = 100 * r[hit] / total
            ax.barh(y + sign, rate, height=.23, color=color)
            ax.text(rate + 2, y + sign, f"{rate:.1f}%", color=color, fontsize=10,
                    fontweight="bold", va="center")
    ax.set(ylim=(-.46, 2.46), xlim=(0, 100), xticks=[0, 25, 50, 75, 100], yticks=[])
    ax.set_axisbelow(True)
    ax.xaxis.grid(color=RULE)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda n_, _: f"{n_:g}%"))
    fig.text(.221, .203, "■  Camera", color=NAVY, weight="bold")
    fig.text(.318, .203, "■  Reconstructed camera", color=GREEN, weight="bold")
    ax = fig.add_axes([.747, .294, .161, .382])
    for y, (label, count, color) in enumerate([
            ("Both answers correct", pair["correct_both"], OCHRE),
            ("Success recognized", j["final_positive"], NAVY),
            ("Final score increased", j["ordered"]["ordered"], NAVY)]):
        ax.text(-.058, y, label, ha="right", va="center", transform=ax.get_yaxis_transform(), fontsize=10)
        rate = 100 * count / n
        ax.barh(y, rate, color=color, height=.45)
        ax.text(rate + 2, y, f"{count}/{n}", va="center", fontsize=9.6, color=color, weight="bold")
    ax.set(ylim=(-.46, 2.46), xlim=(0, 100), xticks=[0, 50, 100], yticks=[])
    ax.set_axisbelow(True)
    ax.xaxis.grid(color=RULE)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda n_, _: f"{n_:g}%"))
    fig.text(.576, .203, "Successful episodes only  ·  Camera images", color=SHADE)
    supported = (f"{coverage['pass']} of {coverage['support']} sufficiently sampled groups met both control thresholds."
                 if coverage["support"] else "No group had sufficient independent observations for testing.")
    notes(fig, f"¹ Precision among predicted changes, given the opening simulator state. Only {p['changes']:,} of {p['conditions']:,} queries changed over eight steps.\n"
          f"Both answers correct requires a negative followed by a positive. {supported}")
    finish(fig, "goal-checks", out, fmt)


def incremental(out, fmt):
    p = load("prediction-new")
    m = load("motion-replication")["panels"]
    fig = canvas("How much information does a forecast add?",
                 "Five policies   /   60 matched starts   /   Positive differences favor access to the forecast in every column.", 6.2)
    heading(fig, .198, .755, "A   Which requirement changes?")
    heading(fig, .605, .755, "B   Where does the hand go?")
    labels = [("OpenWAM", "openwam"), ("LingBot-VA", "lingbot_va"),
              ("FastWAM IDM", "fastwam_idm"), ("Faster-WAM*", "fasterwam"),
              ("Long-WAM IDM*", "longwam_idm"), ("Combined", "all")]
    cols = [(.203, "ap", "AP gain (points)", 100), (.402, "brier", "Brier reduction × 1,000", -1000),
            (.607, "adv", "Tracker gain (px)", 1), (.806, "local_gain", "Local gain (px)", 1)]
    for left, key, title, mult in cols:
        fig.text(left, .694, title, color=SHADE, weight="bold", fontsize=10.5)
        ax = fig.add_axes([left, .272, .15, .388])
        xs = [0]
        for i, (text, model) in enumerate(labels):
            y = 5 - i
            if key in ("ap", "brier"):
                d = p["groups"][model]["all"]["change"][key]
                p0, interval = d["delta"], d["bootstrap"]["ci95"]
            else:
                row = m[model + "/all"]["all"]
                p0, interval = row["values"][key], row["intervals"][key]["ci95"]
            x = mult * p0
            xs.append(x)
            color = INK if model == "all" else (GREEN if i < 2 else NAVY)
            if left == cols[0][0]:
                ax.text(-.09, y, text, ha="right", va="center", transform=ax.get_yaxis_transform(),
                        fontsize=10.4, color=color, weight="bold" if i in (0, 1, 5) else "normal")
            if interval is not None:
                bounds = [t * mult for t in interval]
                xs.extend(bounds)
                ax.plot(bounds, [y, y], color=color, lw=2.15, solid_capstyle="round")
            ax.plot(x, y, "D" if i == 5 else "o", ms=7, color=color, mec="white" if interval is not None else color,
                    mfc=color if interval is not None else "white", mew=.9)
        margin = .057 * (max(xs) - min(xs)) or .05
        ax.set(xlim=(min(xs) - margin, max(xs) + margin), ylim=(-.47, 5.47), yticks=[])
        ax.axvline(0, lw=1, ls="--", color=SHADE, zorder=0)
        ax.axhspan(-.47, .47, color=PALE, zorder=-2)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis="x", labelsize=8.9)
        ax.xaxis.grid(color=RULE, linewidth=.7)
    fig.text(.045, .163, "Green rows mark policies held out of change-predictor fitting.  * Diagnostic video decode.", color=SHADE)
    notes(fig, "A   Extra video scores beyond state, actions and forecast hand motion.   B   Error saved against a matched earlier trajectory.\n"
          "Points show estimates. Bars give 95% intervals from 10,000 paired resamples of physical starts within tasks. All eligible windows are included.")
    finish(fig, "forecast-gains", out, fmt)


def filter_effect(out, fmt):
    record = load("motion-replication")["panels"]["all/all"]
    n, good = record["total"], record["kept"]
    items = [("All intervals", "common", NAVY), ("After filter", "selected", GREEN)]
    fig = canvas("The tracking filter changes which forecasts look accurate",
                 f"The same {record['common']['episodes']} episodes   /   {good:,} of {n:,} intervals pass   /   Error is measured in pixels on a 128 × 128 camera view.", 6.05)
    heading(fig, .045, .745, "A   Hand position error")
    heading(fig, .558, .745, "B   Forecast gain over the reference")
    for x, (title, _, color) in zip([.045, .196], items):
        fig.text(x, .679, "■  " + title, color=color, weight="bold", fontsize=10.3)
    ax = fig.add_axes([.208, .245, .255, .388])
    for y, (title, key) in enumerate([("Dedicated forecast", "local_forecast"),
                                      ("Tracker forecast", "forecast"),
                                      ("Tracker on camera", "tracker"),
                                      ("State reference", "lookup")]):
        ax.text(-.044, y, title, ha="right", va="center", transform=ax.get_yaxis_transform(), fontsize=10.5)
        for shift, (_, group, color) in zip((.146, -.146), items):
            val = record[group]["values"][key]
            ax.barh(y + shift, val, color=color, height=.238)
            ax.text(val + .055, y + shift, f"{val:.2f}", color=color, weight="bold", va="center", fontsize=9.6)
    ax.set(ylim=(-.48, 3.48), xlim=(0, 2.72), xticks=[0, .5, 1, 1.5, 2, 2.5], yticks=[])
    ax.set_axisbelow(True)
    ax.xaxis.grid(color=RULE)
    ax.set_xlabel("Lower is better", labelpad=7, fontsize=10)
    fig.text(.558, .681, "Reference error minus forecast error", color=SHADE, fontsize=10.5)
    right = fig.add_axes([.685, .245, .251, .388])
    for row, (title, key) in enumerate([("Dedicated", "local_gain"), ("Tracker", "adv")]):
        right.text(-.05, row, title, ha="right", va="center", transform=right.get_yaxis_transform(), fontsize=10.5)
        for shift, (_, group, color) in zip((.144, -.144), items):
            val = record[group]["values"][key]
            limits = record["all" if group == "common" else group]["intervals"][key]["ci95"]
            if limits:
                right.plot(limits, [row + shift] * 2, lw=2.4, color=color, solid_capstyle="round")
            right.plot(val, row + shift, "o", color=color, ms=8, mec="white")
            text = "≈ 0" if abs(val) < .0005 else f"{val:+.3f}"
            right.text((limits[1] if limits else val) + .057, row + shift,
                       text, color=color, weight="bold", va="center", fontsize=9.6)
    right.set(ylim=(-.48, 1.48), xlim=(-.25, 1.91), xticks=[0, .5, 1, 1.5], yticks=[])
    right.axvline(0, color=SHADE, lw=1, ls="--", zorder=-1)
    right.set_axisbelow(True)
    right.xaxis.grid(color=RULE, lw=.65)
    right.set_xlabel("Higher is better", labelpad=7, fontsize=10)
    if record["all"]["episodes"] != record["common"]["episodes"]:
        raise ValueError("This comparison requires identical episodes before and after filtering")
    notes(fig, "A window passes when CoTracker’s error on the executed images is at most two pixels at both +4 and +8.\n"
          "The dedicated reader estimates hand displacement from image crops. Bars in B give 95% intervals from resampling starts within tasks.")
    finish(fig, "motion-filter", out, fmt)


def appearance(out, fmt):
    r = load("appearance")["panels"]
    all_runs = r["original"]["all"]
    fig = canvas("A larger advantage can come from a weaker baseline",
                 "Standard and perturbed LIBERO scenes   /   300 episode pairs from 60 physical starts   /   Five policies", 5.85)
    heading(fig, .045, .742, "A   Average hand error in pixels")
    heading(fig, .527, .742, "B   Change in forecast advantage")
    labels = [("Prior state lookup", "lookup"), ("Fitted from history", "fitted"),
              ("Forecast", "local_forecast"), ("Camera", "local_real")]
    ax = fig.add_axes([.188, .30, .27, .37])
    for y, (label, k) in enumerate(labels[::-1]):
        v, b = all_runs["ood"][k], all_runs["idb"][k]
        ax.plot([b, v], [y-.102, y+.102], color=NEUTRAL, lw=2, zorder=0)
        ax.text(-.04, y, label, transform=ax.get_yaxis_transform(), va="center", ha="right",
                color=INK, weight="bold" if k == "local_forecast" else "normal")
        for value, shift, col in [(b, -.312, NAVY), (v, .312, OCHRE)]:
            ax.plot(value, y+shift*.327, marker="o", color=col, ms=8.5, mfc=col if shift > 0 else "white", mew=2)
            ax.text(value, y+shift, f"{value:.2f}", color=col, fontsize=9.4, ha="center", va="center")
    ax.set(xlim=(0, 3.05), xticks=[0, 1, 2, 3], ylim=(-.45, 3.5), yticks=[])
    ax.set_axisbelow(True)
    ax.xaxis.grid(color=RULE, lw=.8)
    ax.set_xlabel("Lower error is better", labelpad=8)
    fig.text(.191, .171, "○  Standard", color=NAVY, weight="bold")
    fig.text(.31, .171, "●  Variant", color=OCHRE, weight="bold")
    right = fig.add_axes([.686, .30, .255, .37])
    right.axvline(0, ls="--", color=SHADE, lw=1.1)
    for y, (k, name) in enumerate([("local_fit", "vs fitted history"), ("local_gain", "vs prior state")]):
        right.text(-.06, y, name, transform=right.get_yaxis_transform(), ha="right", va="center")
        for arm, dy, color in [("original", .17, GREEN), ("paired_time", -.17, INK)]:
            q = r[arm]["all"]
            x = q["delta"][k]
            lo, hi = q["intervals"][k]["ci95"]
            right.plot([lo, hi], [y+dy]*2, color=color, lw=2.4, solid_capstyle="round")
            right.plot(x, y+dy, "o" if dy > 0 else "D", ms=7.5, color=color, mec="white")
            right.text(hi+.04, y+dy, f"{x:+.2f}", color=color, va="center", weight="bold")
    right.set(xlim=(-1.03, 1.03), xticks=[-1, -.5, 0, .5, 1], ylim=(-.52, 1.52), yticks=[])
    right.set_axisbelow(True)
    right.xaxis.grid(color=RULE, lw=.8)
    right.set_xlabel("Variant minus standard, pixels", labelpad=8)
    fig.text(.59, .171, "●  All later windows", color=GREEN, weight="bold")
    fig.text(.78, .171, "◆  Matched times", color=INK, weight="bold")
    notes(fig, "A   The dedicated hand reader sees the forecast or the actual camera view. Ground truth is the simulator projection on a 128-pixel view.\n"
          "B   Advantage equals baseline error minus forecast error. Bars show 95% intervals from a paired bootstrap over starts within tasks.")
    finish(fig, "appearance", out, fmt)


def change_errors(out, fmt):
    rows = load("relative-reader")["summary"]["new"]["views"]["real"]
    panel = rows["overall"]
    count = panel["persistence"]["events"]
    fig = canvas("Comparing images within a scene removes many false alarms",
                 f"{count:,} changes across {panel['temporal']['n']:,} requirement checks  ·  Camera images  ·  Exploratory analysis", h=5.9)
    heading(fig, .045, .737, "A    Two kinds of mistakes")
    heading(fig, .605, .737, "B    False alarms by appearance")
    ax = fig.add_axes([.184, .263, .338, .414])
    order = [("locked", "Image ensemble"), ("vote", "Prior vote"),
             ("anchored", "Opening + end"), ("persistence", "Copy opening"),
             ("temporal", "Within-window"), ("differences", "Differences only")]
    for i, (tag, _) in enumerate(order):
        a = panel[tag]
        left, right = a["missed"], a["fp"]
        ax.barh(i, left, height=.59, color=NAVY)
        ax.barh(i, right, height=.59, left=left, color=OCHRE)
        ax.text(left + right + 15, i, str(a["errors"]), va="center", fontsize=10, weight="bold")
    ax.set(yticks=range(len(order)), yticklabels=[v for _, v in order], xticks=[0, 250, 500, 750, 1000],
           ylim=(len(order)-.5, -.5), xlim=(0, 1100))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=RULE)
    ax.get_yticklabels()[-2].set_weight("bold")
    fig.text(.186, .168, "■  Missed change", weight="bold", color=NAVY)
    fig.text(.345, .168, "■  False alarm", weight="bold", color=OCHRE)
    bx = fig.add_axes([.702, .263, .24, .414])
    settings = [("id", "Ordinary"), ("Background Textures", "Background"),
                ("Camera Viewpoints", "Camera"), ("Light Conditions", "Lighting")]
    for y, (key, _) in enumerate(settings):
        data = rows["groups"]["appearance/"+key]
        a, b = data["anchored"]["fp"], data["temporal"]["fp"]
        bx.plot([b, a], [y]*2, color=RULE, linewidth=3, zorder=2)
        for num, color, side, align in [(a, SHADE, 1, "left"), (b, GREEN, -1, "right")]:
            bx.scatter([num], [y], s=50, color=color, edgecolor="white", linewidth=.8, zorder=3)
            bx.annotate(str(num), (num, y), xytext=(7*side, 0), textcoords="offset points",
                        color=color, weight="bold", va="center", ha=align)
    bx.set(yticks=range(4), yticklabels=[s for _, s in settings], xticks=[0, 100, 200],
           ylim=(3.5, -.5), xlim=(-38, 236))
    bx.grid(axis="x", color=RULE)
    bx.set_axisbelow(True)
    fig.text(.632, .168, "●  Opening + end", weight="bold", color=SHADE)
    fig.text(.8, .168, "●  Within-window", weight="bold", color=GREEN)
    notes(fig, "A   Methods below the prior vote receive the true starting status. Copying misses every change. Labels give total errors.\n"
          "B   Each pair of points uses the same questions. Counts across appearances differ. The ordinary view contributes 12,327 checks.")
    finish(fig, "change-errors", out, fmt)


def delays(out, fmt):
    data = load("asymmetric")["estimates"]
    fig = canvas("The gap between pictures changes measured accuracy",
                 "Both calls must be correct. The task requirement first holds at T and remains true through T+8.", 5.5)
    labels = [("T−1", "T"), ("T−1", "T+8"), ("T−8", "T"), ("T−8", "T+8")]
    for i, (key, name) in enumerate([("conditions", "A   One requirement"), ("tasks", "B   Entire instruction")]):
        x = .045 + .472*i
        p = data[key]["arms"]["v24"]["panels"][-1]
        n = p["n"]
        heading(fig, x, .75, name)
        fig.text(x, .692, f"{n} stable transitions  ·  {4*n:,} pairs of images", color=SHADE)
        ax = fig.add_axes([x+.096, .247, .322, .397])
        for row, (a, b) in enumerate(((0, 0), (0, 1), (3, 0), (3, 1))):
            for j, (domain, total, color) in enumerate([("each", n*4, NAVY), ("all_four", n, GREEN)]):
                correct = p["both"][domain][a][b]
                pct = 100*correct/total
                y = row + (j-.5)*.324
                ax.barh([y], [pct], height=.257, color=color, zorder=3)
                ax.text(pct+1.45, y, f"{pct:.1f}%", fontsize=9.6, color=color,
                        ha="left", va="center", weight="bold")
        ax.set(yticks=range(4), yticklabels=[f"{a}  →  {b}" for a, b in labels],
               xticks=[0, 20, 40, 60, 80], xlim=(0, 85), ylim=(3.53, -.54))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))
        ax.grid(axis="x", color=RULE)
    fig.text(.282, .161, "■  Per appearance", weight="bold", color=NAVY)
    fig.text(.493, .161, "■  Right on all four appearances", weight="bold", color=GREEN)
    notes(fig, "Each pair shares one state trajectory under four render settings. Green requires both answers on every setting.\n"
          "Single-picture reader v24, fixed cutoffs. The demonstrations in A and B overlap. The live benchmark stops at success.")
    finish(fig, "timing-gap", out, fmt)


def oracle_limits(out, fmt):
    """All eligible thresholds are evaluated against known answers."""
    data = load("thresholds")["samples"]
    fig = canvas("Can any cutoff meet the accuracy target?",
                 "Best balanced accuracy with the answers known. Require at least 80% coverage in each class and at most 2% false alarms.", 5.8)
    panels = [("generated", "Generated videos"), ("world", "WorldFailBench"),
              ("terminal", "Episode endings"), ("transition", "First success")]
    readers = [("rr", "RoboReward"), ("r1", "Reward-R1"), ("ia", "RoboJudge"), ("equal", "Equal mean")]
    for i, (key, label) in enumerate(panels):
        q = data[key]["thresholds"]
        left = .169+.201*i
        fig.text(left+.08, .744, label, fontsize=11.2, weight="bold", ha="center")
        neg, pos = q["rr"]["negative"], q["rr"]["positive"]
        fig.text(left+.08, .697, f"{neg:,} negative  ·  {pos:,} positive", fontsize=9.1, color=SHADE, ha="center")
        ax = fig.add_axes([left, .275, .161, .375])
        ax.set(xlim=(46, 103), ylim=(3.5, -.5), xticks=(50, 65, 85, 100), yticks=range(4))
        ax.set_yticklabels([v if not i else "" for _, v in readers], color=INK, fontsize=10.3, weight="bold")
        ax.tick_params(axis="x", labelsize=9)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
        ax.grid(axis="x", color=RULE, lw=.7)
        ax.axvline(85, lw=1.4, color=OCHRE, ls=(0, (3, 2)))
        for j, (name, _) in enumerate(readers):
            point = q[name]
            single, pair = point["single"]["best"], point["selective"]["best"]
            if pair is None:
                ax.text(50, j, "No eligible rule", color=SHADE, va="center", fontsize=8.8)
                continue
            hi = 100*pair["balanced"]
            if single:
                lo = 100*single["balanced"]
                ax.plot([lo, hi], [j, j], lw=3, color=NEUTRAL, zorder=3)
                ax.scatter(lo, j, s=65, edgecolor=NAVY, facecolor="white", linewidth=1.7, zorder=4)
            ax.scatter(hi, j, s=26, color=GREEN, zorder=5)
            end, side = (hi+2.3, "left") if hi < 88 else (hi-2.3, "right")
            ax.text(end, j-.239, f"{hi:.1f}", color=GREEN, weight="bold", va="center", ha=side, fontsize=8.9,
                    bbox=dict(facecolor="white", edgecolor="none", pad=.2), zorder=7)
    fig.text(.183, .17, "○   Single cutoff", color=NAVY, weight="bold")
    fig.text(.4, .17, "●   Can abstain between cutoffs", color=GREEN, weight="bold")
    fig.text(.722, .17, "┊   85% target", color=OCHRE, weight="bold")
    notes(fig, "Best scores use the evaluation labels. This measures the limits of four fixed scores and does not estimate performance on new clips.\n"
          "Endings include successes and timeouts. First success includes two individual decisions per success, one command apart.")
    finish(fig, "cutoff-limits", out, fmt)


def negative_examples(out, fmt):
    data = load("comparison-order")["results"]
    fig = canvas("Can a high progress score locate the successful command?",
                 "Each row uses the same successes for all three comparisons. A tie or a missing score earns half credit.", 6.15)
    labels = [("r1", "Reward-R1"), ("rr", "RoboReward"), ("ia", "RoboJudge"),
              ("single", "Single image"), ("locked", "Locked reader")]
    panels = [("same_view", "A   Same start and appearance"), ("same_policy", "B   Same start and policy")]
    scores = [("AC", "Success over timeout", NAVY, "o"), ("BC", "One step early over timeout", OCHRE, "s"),
              ("AB", "Success over one step early", GREEN, "D")]
    edge = min(r["counts"][name][event]["within"]["ci95"][0] for k, _ in panels for r in [data[k]]
               for name, _ in labels for event, *_ in scores)
    min_x = max(0, min(40, int(edge*10-.1)*10))
    for col, (key, title) in enumerate(panels):
        r = data[key]
        offset = .045 + .469*col
        heading(fig, offset, .752, title)
        fig.text(offset, .702, f"{r['n']} triples from {r['starts']} starts, {r['successes']} distinct successes", color=SHADE)
        ax = fig.add_axes([offset+.117, .259, .321, .415])
        for i, (name, _) in enumerate(labels):
            for j, (event, _, color, mark) in enumerate(scores):
                item = r["counts"][name][event]
                center = item["score"]*100
                lo, hi = (100*x for x in item["within"]["ci95"])
                y = i+.223*(j-1)
                ax.plot([lo, hi], [y, y], lw=1.65, color=color, alpha=.77, zorder=2)
                ax.scatter(center, y, s=30, color=color, edgecolor="white", lw=.42, marker=mark, zorder=3)
        ax.set(xlim=(min_x, 102), xticks=list(range(min_x, 101, 10)), ylim=(4.52, -.52), yticks=range(5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))
        ax.tick_params(axis="x", labelsize=9)
        ax.set_yticklabels([name for _, name in labels], color=INK, fontsize=10, weight="bold")
        ax.grid(axis="x", color=RULE, lw=.7)
        ax.axvline(50, color=SHADE, ls=(0, (3, 3)), lw=1)
    labels = [Line2D([0], [0], marker=mark, color=color, linestyle="None", label=title)
              for _, title, color, mark in scores]
    fig.legend(handles=labels, ncol=3, frameon=False, loc="center", bbox_to_anchor=(.5, .161),
               handletextpad=.15, fontsize=10.2)
    notes(fig, "Intervals resample physical starts within task. Points show the fraction ordered by score. Both orange inputs are incomplete.\n"
          "In A the timeout comes from a different policy. In B it comes from a different appearance. The successful episode supplies the two adjacent scores.")
    finish(fig, "comparison-order", out, fmt)


def change_replication(out, fmt):
    initial = load("relative-reader")["summary"]["new"]
    fresh = load("reserved")
    fig = canvas("Does comparing images within a scene help on fresh starts?",
                 f"Five policies  ·  Ten tasks  ·  {initial['starts']} development starts and "
                 f"{fresh['sample']['starts']} separate starts  ·  Eight commands per window", h=6.15)
    heading(fig, .045, .727, "Input")
    heading(fig, .282, .727, "A    Errors avoided per 1,000 checks")
    heading(fig, .655, .727, "B    Change F1 gain in points")
    rows = []
    for i, (key, name) in enumerate((("real", "Camera"), ("rt", "Reconstructed"), ("imag", "Forecast"))):
        for j, (data, level) in enumerate(((initial, "task"), (fresh["windows"], "tasks"))):
            view = data["views"][key]
            counts = view["overall"]
            ci = view["boot"][level]["changes"]
            test = counts["temporal"]
            a = 1000*(counts["persistence"]["errors"]-test["errors"])/test["n"]
            b = 100*(test["f1"]-counts["anchored"]["f1"])
            first = ci["persistence"]["errors_per_1000"]["ci95"]
            second = ci["anchored"]["f1"]["ci95"]
            y = 2.58*i+j
            rows.append((y, (a, -first[1], -first[0]), (b, second[0]*100, second[1]*100)))
            ypos = .66 - .069*y
            if j == 0:
                fig.text(.045, ypos-.0345, name, fontsize=10, weight="bold", va="center")
            fig.text(.17, ypos, ("Development", "New starts")[j],
                     color=(SHADE, GREEN)[j], va="center", weight=("normal", "bold")[j])
            if i and j == 0:
                fig.add_artist(Line2D([.045, .955], [ypos+.054]*2, transform=fig.transFigure, lw=.8, color=RULE))
    for axis, x in enumerate((.282, .655), 1):
        ax = fig.add_axes([x, .66-.069*6.61, .24, .069*7.06])
        extent = [v for row in rows for v in row[axis]] + [0.]
        lo, hi = min(extent), max(extent)
        margin = .08*max(hi-lo, 1)
        ax.set(xlim=(lo-margin, hi+margin), ylim=(6.61, -.45), yticks=[])
        ax.axvline(0, color=SHADE, lw=1.1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=RULE, lw=.7)
        for r, row in enumerate(rows):
            val, left, right = row[axis]
            color = (SHADE, GREEN)[r % 2]
            ax.plot([left, right], [row[0]]*2, color=color, lw=2)
            ax.plot(val, row[0], "o", color=color, ms=6.5, mfc=color if r % 2 else "white", mew=1.8)
            fig.text(x+.298, .66-.069*row[0], f"{val:+.2f}", color=color, ha="right", va="center",
                     weight="bold" if r % 2 else "normal")
    notes(fig, "Positive values favor the within-window reader over copying the opening (A) or using the opening bit and end score (B).\n"
          "Bars show 95% intervals resampling tasks. Forecasts are scored against later execution. Only the first two inputs count toward the test.")
    finish(fig, "new-starts", out, fmt)


def reader_cost(out, fmt):
    from statistics import median

    generated = load("timing")
    direct = load("timing-direct")
    blend = load("deployment")["profiles"]

    again = load("time-repeat")["readers"]

    def repeat(model, size, ref):
        ns = again[model]["profiles"][str(size)]["ns"]
        return [a / b for a, b in zip(ns["four"], ns[ref], strict=True)]

    def series(k):
        return [
            generated[k]["1"]["speed_ratio"],
            generated[k]["12"]["speed_ratio"],
            direct[k]["end_12"]["speed_ratio"],
            direct[k]["end_48"]["speed_ratio"],
            blend[k+"_1"]["ratios"]["four__locked"]["per_pass"],
            blend[k+"_12"]["ratios"]["four__locked"]["per_pass"],
            repeat(k, 1, "locked"), repeat(k, 12, "locked"),
            blend[k+"_1"]["ratios"]["four__graph"]["per_pass"],
            blend[k+"_12"]["ratios"]["four__graph"]["per_pass"],
            repeat(k, 1, "graph"), repeat(k, 12, "graph"),
        ]

    fig = canvas("How much inference time does a smaller reader save?",
                 "End-to-end time for the language model divided by time for the specialized reader  ·  Two sessions on one A100",
                 h=9.8)
    heading(fig, .045, .749, "Comparison")
    heading(fig, .255, .749, "Batch")
    heading(fig, .36, .749, "Time ratio across three passes")
    for x, color, name in ((.815, NAVY, "Judge"), (.932, GREEN, "Qwen")):
        fig.text(x, .749, name, weight="bold", color=color, ha="right", fontsize=12.4)
    top, step = .713, .047
    ax = fig.add_axes([.36, top - 11.5*step, .36, step*12])
    runs = [series("judge"), series("qwen")]
    values = [x for panel in runs for row in panel for x in row]
    ticks = [x for x in (.1, .3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000)
             if .3*min(values) < x < 2.1*max(values)]
    ax.set_xscale("log")
    ax.set(xticks=ticks, xticklabels=[f"{x:g}×" for x in ticks], yticks=[], ylim=(11.5, -.5),
           xlim=(min(ticks[0], min(values))*.84, max(ticks[-1], max(values))*1.19))
    ax.minorticks_off()
    ax.grid(axis="x", color=RULE, lw=.8)
    if min(values) < 100 < max(values):
        ax.axvline(100, color=SHADE, lw=.9, ls="--")
    labels = ["v01 vs. one token", "v01 vs. direct", "Blend, first session", "Blend, repeat",
              "Graph, first session", "Graph, repeat"]
    sizes = [1, 12, 12, 48] + [1, 12]*4
    for i, b in enumerate(sizes):
        y = top - step*i
        fig.text(.281, y, f"{b}", ha="center", va="center", fontsize=10.5)
        if i % 2 == 0:
            fig.text(.045, y-step/2, labels[i//2], va="center", fontsize=10.5, weight="bold")
            if i > 0:
                fig.add_artist(Line2D([.045, .955], [y+step/2]*2, transform=fig.transFigure, lw=.8, color=RULE))
        for j, (x, color, offset, symbol) in enumerate(((.815, NAVY, -.15, "o"), (.932, GREEN, .15, "D"))):
            row = runs[j][i]
            val = median(row)
            ax.plot([min(row), max(row)], [i+offset]*2, lw=2, color=color, solid_capstyle="round")
            ax.plot(val, i+offset, marker=symbol, color=color, ms=5.6, ls="none")
            fig.text(x, y, f"{val:.2f}×", color=color, weight="bold", ha="right", va="center")
    notes(fig, "Points and numbers show medians. Lines span observed values on a log scale. Judge = RoboJudge-9B. Qwen = Qwen3-VL-4B.\n"
          "v01 uses one image. The blend, CUDA graph and their comparators use four. These timings exclude training and say nothing about task success.")
    finish(fig, "reader-cost", out, fmt)


def stopping(out, fmt):
    data = load("stopping")
    a = data["held"]["methods"]
    w = data["external"]["methods"]
    methods = [("level", "Goal level"), ("rise", "Goal rise"),
               ("end", "Ending fit"), ("timing", "Timing fit"),
               ("pixels", "Pixel motion"), ("any_head", "All heads")]
    fig = canvas("Which frames count as evidence of success?",
                 "Balanced accuracy (%) using the same fixed rule in each pair. Each line connects two evaluations.", h=6.0)
    n = a["rise"]["positive"] + a["rise"]["negative"]
    for j, (x, title, labels) in enumerate([
            (.202, f"A   Final vs. adjacent ({n} attempts)", ("Final", "Adjacent")),
            (.608, "B   Camera convention (1,200 attempts)", ("Original", "Aligned"))]):
        heading(fig, x, .752, title)
        ax = fig.add_axes([x, .204, .225, .461])
        ax.set_xlim(0, 100)
        ax.set_ylim(5.5, -.5)
        ax.set_yticks([])
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="x", pad=5, labelsize=9)
        ax.grid(axis="x", color=RULE, lw=.65)
        ax.axvline(50, lw=.95, ls="--", color=NEUTRAL)
        for i in range(6):
            if i == 1:
                ax.axhspan(i-.45, i+.45, color=PALE, zorder=-1)
            if i == 4:
                ax.axhline(i-.5, lw=1, color=RULE)
        for off, text, color in [(.277, labels[0], NAVY), (.345, labels[1], OCHRE)]:
            fig.text(x+off, .691, text, ha="right", fontsize=9.4, weight="bold", color=color)
        for i, (key, name) in enumerate(methods):
            y = .665 - .461*(i+.5)/6
            if not j:
                fig.text(.045, y, name, fontsize=10.6, va="center",
                         weight="bold" if i == 1 else "normal")
            values = (a[key]["ba"], a[key]["adjacent"]) if not j else (w[key]["ba"], w[key+"_flip"]["ba"])
            ax.plot([100*u for u in values], [i, i], color=NEUTRAL, lw=2.3, zorder=2)
            for k, (off, marker, color, size) in enumerate([(.277, "o", NAVY, 7.7), (.345, "D", OCHRE, 5.5)]):
                ax.plot(100*values[k], i, ls="none", marker=marker, ms=size, color=color, zorder=3+k,
                        markeredgecolor="white", markeredgewidth=.75)
                fig.text(x+off, y, f"{100*values[k]:.1f}", color=color, weight="bold", fontsize=10.2,
                         ha="right", va="center")
        for k, (off, marker, color) in enumerate([(0, "o", NAVY), (.085, "D", OCHRE)]):
            fig.add_artist(Line2D([x+off+.005], [.698], marker=marker, ms=5, color=color, transform=fig.transFigure))
            fig.text(x+off+.015, .691, labels[k], color=color, fontsize=9.1)
    notes(fig, f"A compares {a['rise']['positive']} successes with {a['rise']['negative']} timeouts, then each first success with the preceding instant. "
          "Changes use a lag of four commands.\nB reflects the WorldFailBench frames left to right based on openings. "
          "Pixel motion is identical in both views. Neither test verifies imagined goals.")
    finish(fig, "stopping", out, fmt)


def history_effect(out, fmt):
    seen = load("history")["subsets"]["all"]
    total = sum(map(sum, seen["direct_broad"]["successful"]))
    fig = canvas("Seeing the whole attempt helps with the ending, less with timing",
                 f"RoboJudge-9B   /   {total} successful attempts   /   Each pair ends one command before success and at success.",
                 h=5.9)
    heading(fig, .045, .742, "Question and history")
    heading(fig, .278, .742, "Positive at first success")
    for x, label, col in [(.744, "Total", INK), (.815, "Exact", GREEN), (.948, "Already yes", OCHRE)]:
        fig.text(x, .742, label, weight="bold", fontsize=11.3, ha="right", color=col)
    ax = fig.add_axes([.278, .212, .396, .479])
    ys = [6, 5, 4, 2.6, 1.6, .6]
    ax.set(yticks=[], ylim=(0, 6.6), xlim=(0, total), xticks=[0, 100, 200, 300, 400, total])
    ax.set_axisbelow(True)
    for j, (method, label) in enumerate([("native", "Grade 5"), ("direct", "Direct")]):
        for i, (key, name) in enumerate([("rolling", "3 images"), ("late", "33 late"), ("broad", "33 full")]):
            mat = seen[f"{method}_{key}"]["successful"]
            assert sum(map(sum, mat)) == total and mat[0][2] == 0
            n, early = mat[1][2], mat[2][2]
            y = ys[3*j+i]
            ax.barh(y, total, color=PALE, height=.55)
            ax.barh(y, n, color=GREEN, height=.55)
            ax.barh(y, early, left=n, color=OCHRE, height=.55)
            v = .212 + .479*y/6.6
            if not i:
                fig.text(.045, v, label, va="center", weight="bold", fontsize=10.7)
            fig.text(.139, v, name, va="center", color=SHADE, fontsize=10.5)
            for x, num, col in [(.744, n+early, INK), (.815, n, GREEN), (.948, early, OCHRE)]:
                fig.text(x, v, str(num), ha="right", va="center", weight="bold", color=col, fontsize=11.8)
    fig.add_artist(Line2D([.045, .955], [.4515, .4515], color=RULE, lw=.75, transform=fig.transFigure))
    notes(fig, "Only a no followed by a yes locates the transition. Each 33-picture pair holds the first 32 pictures fixed.\n"
          "Full histories span the attempt. Late histories cover its final eight commands. The three-picture history rolls forward.")
    finish(fig, "history-length", out, fmt)


def collisions(out, fmt):
    data = load("rating-collisions")
    parts = data["sensitivity"]["dependence"]
    all_four = data["cells"]["four"]
    n = all_four["pairs"]
    learned = sum(r[2] for r in data["groups"])
    def separate(k):
        return sum(v["best"] for v in parts[k]["blocks"].values())

    fig = canvas("Four video ratings can stay unchanged as the robot succeeds",
                 "506 first successes. An exact call requires “no” one command earlier and “yes” at success.", 5.65)
    heading(fig, .045, .737, "How many grades changed?")
    heading(fig, .489, .737, "Most pairs any grade lookup could get right")
    blocks = [(0, "No change"), (1, "One"), (2, "Two"), (3, "Three or four")]
    ax = fig.add_axes([.157, .229, .222, .429])
    for i, (count, name) in enumerate(blocks):
        y = len(blocks)-1-i
        value = data["changed"][count] if count < 3 else sum(data["changed"][3:])
        color = OCHRE if i == 0 else NAVY
        ax.barh(y, value, height=.53, color=color)
        ax.text(value+8, y, f"{value}  ({value/n:.1%})", va="center", color=color, weight="bold")
    ax.set(yticks=range(4), yticklabels=[label for _, label in reversed(blocks)],
           xticks=[0, 100, 200, 300], xlim=(0, 405), ylim=(-.49, 3.49))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=RULE, lw=.8)
    ax.tick_params(axis="both", labelsize=9.6)
    fig.text(.045, .159, f"{all_four['identical']} pairs had the same four grades twice.", fontsize=10.3, color=OCHRE, weight="bold")
    rows = [
        ("One shared rule", all_four["best"]), ("By policy", separate("policy")),
        ("By task", separate("task")), ("Task + policy", parts["task_policy"]["best"]),
        ("Also by appearance", parts["task_policy_appearance"]["best"]),
    ]
    ax = fig.add_axes([.644, .223, .294, .446])
    for i, (label, value) in enumerate(reversed(rows)):
        ax.barh(i, value, height=.56, color=NAVY)
        ax.text(value+5, i, str(value), va="center", weight="bold", color=NAVY)
    ax.axvline(all_four["different"], ls=(0, (3, 2)), color=OCHRE, lw=1.35)
    ax.set(yticks=range(len(rows)), yticklabels=[label for label, _ in reversed(rows)],
           xticks=[0, 50, 100, 150, 192], xlim=(0, 205), ylim=(-.48, 4.48))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=RULE, lw=.8)
    ax.tick_params(axis="both", labelsize=9.6)
    fig.text(.489, .159, f"Only {all_four['different']} pairs had distinguishable grades.",
             fontsize=10.3, color=OCHRE, weight="bold")
    notes(fig, f"All ceilings use the answer key. Each rule must give the same verdict for the same four integer grades within its group.\n"
               f"The trained image reader got {learned} pairs right on this panel. It sees images directly and has different training and input histories.")
    finish(fig, "grade-collisions", out, fmt)


def partial_completion(out, fmt):
    panel = load("grade-limits")["generated"]
    methods = dict(ia="RoboJudge", rr="RoboReward", r1="Reward-R1", jv="JevAny", mean="Equal mean")
    low, middle = (panel["result"][k] for k in ("lowest", "partial"))
    fig = canvas("Partial completions are harder to distinguish from successes",
                 f"RoboJudge-Bench   /   Same {middle['positive']} full completions against "
                 f"{low['negative']} lowest or {middle['negative']} intermediate outcomes", h=5.7)
    heading(fig, .045, .751, "A    Ranking by expected grade")
    heading(fig, .562, .751, "B    Additional false positives")
    fig.text(.045, .696, "AUC against the", fontsize=10.5, color=SHADE)
    fig.text(.15, .696, "●  lowest", fontsize=10.5, color=NAVY, weight="bold")
    fig.text(.225, .696, "or", fontsize=10.5, color=SHADE)
    fig.text(.246, .696, "◆  intermediate", fontsize=10.5, color=OCHRE, weight="bold")
    fig.text(.361, .696, "category", fontsize=10.5, color=SHADE)
    fig.text(.562, .696, "Intermediate minus lowest, percentage points", fontsize=10.5, color=SHADE)
    a = fig.add_axes([.147, .216, .337, .437])
    b = fig.add_axes([.565, .216, .375, .437])
    for ax in a, b:
        ax.set_ylim(-.45, 4.45)
        ax.grid(axis="x", color=RULE, lw=.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", pad=7)
    a.set_xlim(.58, 1.02)
    a.set_xticks([.6, .7, .8, .9, 1], ["0.60", "0.70", "0.80", "0.90", "1.00"])
    a.set_yticks(range(4, -1, -1), methods.values())
    a.tick_params(axis="y", labelsize=10.6, pad=7)
    b.set_xlim(-1, 40)
    b.set_yticks([])
    b.set_xticks([0, 10, 20, 30, 40])
    b.axvline(0, lw=1, color=SHADE)
    for i, key in enumerate(methods):
        y = 4-i
        x1, x2 = (v["methods"][key]["auc"]["point"] for v in (low, middle))
        a.plot([x1, x2], [y]*2, color=NEUTRAL, lw=1.8, zorder=1)
        a.scatter(x1, y, s=50, c=NAVY, zorder=3)
        a.scatter(x2, y, s=47, c=OCHRE, marker="D", zorder=3)
        a.text(x1+.013, y, f"{x1:.3f}", ha="left", va="center", color=NAVY, fontsize=9.7)
        a.text(x2-.013, y, f"{x2:.3f}", ha="right", va="center", color=OCHRE, fontsize=9.7)
        change = panel["intermediate_minus_lowest"][key]["fpr"]
        delta = 100*change["point"]
        small, large = [100*v for v in change["ci95"]]
        b.plot([small, large], [y]*2, lw=2.3, c=GREEN)
        b.scatter(delta, y, c=GREEN, s=63, zorder=3)
        b.text(large+.85, y, f"+{delta:.1f}", va="center", fontsize=10.4, weight="bold")
    notes(fig, "All comparisons require the highest agent and object marks. An individual reader calls grade 5 complete. The equal mean requires 4.5.\n"
               "Bars show paired 95% intervals from 10,000 draws of source–task groups within source. The two groups of incomplete videos differ.")
    finish(fig, "partial-completion", out, fmt)


def tools_and_images(out, fmt):
    # The panel is selected by protocol, independently of which model wins.
    models = load("supervision")["studies"]
    panel = [models[k]["h2"] for k in ("qwen", "molmo")]
    entries = [("checklist", "Pictures + checklist"), ("state", "With physical readings"),
               ("state_blank", "Physical readings, gray"), ("state_swap", "Physical, opposite time"),
               ("vision", "With RGB margins"), ("vision_blank", "RGB margins, gray"),
               ("vision_swap", "RGB, opposite time"), ("margin_rule", "Direct RGB threshold")]
    ref = panel[0]["methods"]["margin_rule"]
    n, m = ref["success"], ref["timeout"]
    fig = canvas("Can a supervisor tell exactly when the robot succeeds?",
                 f"200 additional executions   /   {n} successful attempts and {m} timeouts   /   five policies across ten tasks",
                 h=6.35)
    for i, (x, label, higher) in enumerate(((.258, "A    Exact changes", "Higher is better"),
                                            (.623, "B    Premature calls", "Lower is better"))):
        heading(fig, x, .75, label)
        fig.text(x, .708, higher, color=SHADE, fontsize=10.6)
        ax = fig.add_axes([x, .205, .296, .456])
        ax.set_ylim(-.55, len(entries)-.45)
        ax.set_xlim(-.025, 1.025)
        ax.set_xticks([0, .2, .4, .6, .8, 1], ["0%", "20%", "40%", "60%", "80%", "100%"])
        ax.tick_params(axis="both", pad=6)
        ax.set_yticks(range(len(entries)), [title for _, title in entries[::-1]] if not i else [])
        ax.grid(axis="x", color=RULE, lw=.8, zorder=0)
        ax.set_axisbelow(True)
        for j, (key, title) in enumerate(entries[::-1]):
            def rate(d):
                return d["methods"][key]["early" if i else "exact"]/n
            if key == "margin_rule":
                ax.scatter(rate(panel[0]), j, s=58, color=INK, marker="s", zorder=4)
            else:
                u, v = [rate(d) for d in panel]
                ax.plot([u, v], [j+.075, j-.075], color=NEUTRAL, lw=1.8)
                ax.scatter(u, j+.075, s=61, color=NAVY, marker="o", edgecolor="white", linewidth=.6, zorder=4)
                ax.scatter(v, j-.075, s=48, color=OCHRE, marker="D", edgecolor="white", linewidth=.6, zorder=4)
        for h in (.5, 3.5, 6.5):
            ax.axhline(h, color=RULE, lw=1)
    for y, s, color in [(.748, "●  Qwen3-VL 4B", NAVY), (.705, "◆  Molmo3 8B", OCHRE),
                         (.662, "■  Frozen RGB rule", INK)]:
        fig.text(.044, y, s, color=color, weight="bold", fontsize=10.4)
    notes(fig, "Both rates use the same successful attempts. An exact change needs No followed by Yes. A premature call is Yes on the preceding step.\n"
               "Gray hides the pictures. Opposite time swaps the readings between the two instants. Physical measurements are unavailable for imagined video.")
    finish(fig, "supervisor-tools", out, fmt)


def visible_steps(out, fmt):
    data = load("displacement")["studies"]["qwen"]
    fig = canvas("How much did the object move when the placement became true?",
                 "Locked RGB reader   /   exact No–Yes pairs on successful placements with in-frame object centers",
                 h=6.45)
    fig.text(.045, .752, "●  Below 1 pixel", fontsize=11.1, color=NAVY, weight="bold")
    fig.text(.217, .752, "◆  At least 1 pixel", fontsize=11.1, color=OCHRE, weight="bold")
    fig.text(.465, .752, "Counts are correct pairs over eligible placements.", color=SHADE, fontsize=10.7)
    names = ["0   Soup + sauce", "1   Cheese + butter", "2   Moka pot", "4   Two mugs", "5   Book",
             "6   Mug + pudding", "7   Soup + cheese", "8   Two pots", "All eligible"]
    for j, (key, label) in enumerate((("old", "Earlier 600 executions"), ("h2", "Additional 200 executions"))):
        z = data[key]
        tasks = [z["tasks"][n] for n in (0, 1, 2, 4, 5, 6, 7, 8)] + [z["total"]]
        x0 = .208+.396*j
        heading(fig, x0, .677, label)
        a = fig.add_axes([x0, .208, .192, .441])
        a.set_xlim(-.04, 1.04)
        a.set_ylim(8.55, -.5)
        a.set_xticks([0, .5, 1], ["0%", "50%", "100%"])
        a.set_yticks(range(9), names if j == 0 else [])
        a.tick_params(axis="both", labelsize=9.9, pad=8)
        a.grid(axis="x", color=RULE)
        a.set_axisbelow(True)
        a.axhline(7.5, color=RULE)
        for i, row in enumerate(tasks):
            coords = []
            for ix, (g, marker, color) in enumerate((("small", "o", NAVY), ("larger", "D", OCHRE))):
                counts = row[g]["margin_rule"]
                n = sum(counts)
                text = f"{counts[1]}/{n}" if n else "—"
                a.text(1.20+ix*.35, i, text, color=color, va="center", ha="center", fontsize=9.2,
                       weight="bold" if i == 8 else "normal", clip_on=False)
                if n:
                    rate = counts[1]/n
                    a.scatter(rate, i, color=color, s=48, marker=marker, zorder=3)
                    coords.append(rate)
            if len(coords) == 2:
                a.plot(coords, [i, i], color=NEUTRAL, lw=1.3, zorder=1)
    notes(fig, "One pixel is measured in the 128 × 128 front input. Rows omit newly satisfied joint conditions and centers outside the frame.\n"
               "A dash means no eligible examples. Movement, task and visibility are associated. This is not a controlled change in resolution.")
    finish(fig, "object-displacement", out, fmt)


def input_settings(out, fmt):
    data = load("video-formats")
    grade = data["official"]["results"]["paired"]
    timing = data["paired"]["results"]["starts"]
    fig = canvas("How does the input video change a judge’s answer?",
                 "2,831 public ratings   /   600 robot executions   /   Same checkpoints, prompts and attempts across video settings",
                 h=6.6)
    fig.text(.045, .752, "●  RoboReward", color=NAVY, weight="bold", fontsize=11.1)
    fig.text(.212, .752, "◆  Reward-R1", color=OCHRE, weight="bold", fontsize=11.1)
    fig.text(.449, .752, "Lower is better in A. Higher is better in B and C.", color=SHADE, fontsize=10.9)
    shapes = ("8x256", "8x512", "33x256", "33x512")
    models = (("rr", "o", NAVY, -.138), ("r1", "D", OCHRE, .138))
    xaxis = (.16, .444, .728)
    panels = ((grade, "A   Absolute grade error"), (timing["balanced"], "B   Final balanced accuracy"),
              (timing["exact"], "C   Exact timing"))
    fig.text(.045, .667, "Frames × side", fontsize=11.1, weight="bold")
    for j, (values, title) in enumerate(panels):
        heading(fig, xaxis[j], .667, title)
        a = fig.add_axes([xaxis[j], .228, .193, .404])
        a.set_ylim(3.55, -.55)
        a.axhspan(1.5, 3.55, color=PALE, zorder=-2)
        if j == 1:
            a.axvline(.5, color=NEUTRAL, ls="--", lw=1, zorder=0)
        a.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        a.grid(axis="x", lw=.9, color=RULE)
        a.set_yticks([])
        a.tick_params(axis="x", labelsize=10)
        if j:
            a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0%}"))
        if j == 2:
            a.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 4, 8, 10]))
        for i, shape in enumerate(shapes):
            if j == 0:
                a.text(-.60, i, shape.replace("x", " × "), transform=a.get_yaxis_transform(),
                       va="center", fontsize=11, color=INK)
            for name, marker, color, shift in models:
                row = values[name][shape]
                lo, hi = row["ci95"]
                m = row["point"]
                y = i + shift
                a.plot([lo, hi], [y, y], color=color, lw=1.85, solid_capstyle="round")
                a.scatter(m, y, s=48, marker=marker, color=color, edgecolor="white", zorder=3)
                a.text(1.30, y, f"{m:.2%}" if j else f"{m:.4f}", ha="right", va="center",
                       transform=a.get_yaxis_transform(), fontsize=10.2, color=color, weight="bold")
        a.margins(x=.087)
    notes(fig, "Bars show 95% resampling intervals across video families within sources in A and physical starts within tasks in B and C.\n"
               "B weights the 506 successes and 94 timeouts equally. C requires a grade below 5 just before a success and 5 at success.")
    finish(fig, "video-settings", out, fmt)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "figures")
    cli.add_argument("--format", choices=("png", "pdf"), default="png")
    args = cli.parse_args()
    ordinal(args.out, args.format)
    completion(args.out, args.format)
    pose(args.out, args.format)
    requirement_tests(args.out, args.format)
    incremental(args.out, args.format)
    filter_effect(args.out, args.format)
    appearance(args.out, args.format)
    change_errors(args.out, args.format)
    delays(args.out, args.format)
    oracle_limits(args.out, args.format)
    negative_examples(args.out, args.format)
    change_replication(args.out, args.format)
    reader_cost(args.out, args.format)
    stopping(args.out, args.format)
    history_effect(args.out, args.format)
    collisions(args.out, args.format)
    partial_completion(args.out, args.format)
    tools_and_images(args.out, args.format)
    visible_steps(args.out, args.format)
    input_settings(args.out, args.format)


if __name__ == "__main__":
    main()
