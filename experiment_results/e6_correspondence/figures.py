"""Rebuild E6 figures using only the numerical release and Matplotlib."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
POLICIES = {
    "fastwam_idm": "FastWAM IDM",
    "fasterwam": "Faster-WAM*",
    "longwam_idm": "Long-WAM IDM*",
    "openwam": "OpenWAM",
    "lingbot_va": "LingBot-VA",
}
NAMES = {"primary": "First two draws", "third": "Third draw", "fresh": "New scenes"}
INK, SLATE, GRID = "#15293b", "#4e6476", "#dae3e8"
TEAL, CLAY, BLUE = "#006962", "#ae4619", "#34569a"


def read(root, stem):
    return json.loads((root / (stem + ".json")).read_bytes())


def header(title, subtitle, height):
    fig = plt.figure(figsize=(12.6, height))
    fig.text(0.032, 0.963, title, va="top", size=17, weight="bold")
    fig.text(0.032, 0.902, subtitle, va="top", size=10.6, color=SLATE)
    return fig


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / (name + ".png"), dpi=176, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


def keys(fig, specs, x, y, dx):
    for j, (marker, col, name) in enumerate(specs):
        fig.text(x + dx * j, y, marker + "  " + name, size=9.4, color=col, weight="bold")


def motion(data, folder):
    fig = header(
        "The estimated motion advantage depends on how we measure the hand",
        "Error of nearest-state transfer minus error of the forecast, at commands 4 and 8. Positive values favor the forecast.",
        7.0,
    )
    labels = [label + "    " + env for label in POLICIES.values() for env in ("ID", "shift")]
    styles = [
        ("all", "track_gain", CLAY, "o"),
        ("kept", "track_gain", BLUE, "D"),
        ("all", "local_gain", TEAL, "s"),
    ]
    cols = len(data)
    values = [
        q[s]["mean"][k]
        for info in data.values()
        for g in info["cells"].values()
        for q in g.values()
        for s, k, _, _ in styles
        if "mean" in q[s]
    ]
    left, right = min(-0.7, min(values) - 0.20), max(2.25, max(values) + 0.19)
    width = 0.76 / cols
    for j, (stage, info) in enumerate(data.items()):
        x = 0.195 + j * width
        ax = fig.add_axes([x, 0.248, width - 0.036, 0.485])
        ax.set_xlim(left, right)
        ax.set_ylim(-0.58, 9.65)
        ax.set_yticks(range(9, -1, -1), labels if not j else [])
        ax.tick_params(labelsize=9, pad=6)
        ax.grid(axis="x", lw=0.7, color=GRID)
        ax.axvline(0, color=SLATE, lw=1.12)
        for i in range(1, 9, 2):
            ax.axhline(i + 0.5, color=GRID, lw=0.85)
        for i, (m, g) in enumerate((m, g) for m in POLICIES for g in ("ordinary", "shift")):
            z = info["cells"][m][g]
            for offset, (part, key, col, marker) in zip([0.18, 0, -0.18], styles):
                if "mean" not in z[part]:
                    continue
                y = 9 - i + offset
                v = z[part]["mean"][key]
                if "ci95" in z[part]:
                    lo, hi = z[part]["ci95"][key]
                    ax.plot(
                        [max(left, lo), min(right, hi)],
                        [y, y],
                        c=col,
                        lw=1.12,
                        solid_capstyle="round",
                        alpha=0.78,
                    )
                    for bound, direction in [(lo, "<"), (hi, ">")]:
                        if not left <= bound <= right:
                            ax.scatter(
                                min(right, max(left, bound)),
                                y,
                                marker=direction,
                                c=col,
                                s=13,
                                edgecolor="none",
                                zorder=4,
                            )
                ax.scatter(v, y, marker=marker, s=28, color=col, edgecolor="white", lw=0.56, zorder=5)
        t = info["total"]
        fig.text(x, 0.794, NAMES[stage], size=11.7, weight="bold")
        fig.text(
            x,
            0.758,
            f"{t['physical_starts']} starts   /   {t['episodes']} episodes",
            size=9.1,
            color=SLATE,
        )
        ax.set_xlabel("Mean error reduction (pixels)", size=9.25)
    keys(
        fig,
        [
            ("●", CLAY, "Tracker, all intervals"),
            ("◆", BLUE, "Tracker, selected"),
            ("■", TEAL, "Local displacement, all intervals"),
        ],
        0.193,
        0.133,
        0.212,
    )
    fig.text(
        0.032,
        0.078,
        "Bars give 95% intervals over matched starts within task. Triangles mark clipped intervals. The ten new starts have no within-task repeats.",
        size=9.05,
    )
    fig.text(
        0.032,
        0.037,
        "Selection requires real tracking error ≤2 px at both times. Shift covers selected LIBERO-Plus variants.  * The image is a diagnostic proxy.",
        size=9.05,
        color=SLATE,
    )
    save(fig, folder, "motion")


def compare(data, folder):
    fig = header(
        "Do the pictures add information about the next action chunk?",
        "OpenWAM and LingBot-VA held out from prediction-head training. Each row compares two predictors on the same opportunities.",
        5.95,
    )
    rows = [
        ("finish_eight", "Finish within eight commands"),
        ("finish_next", "Finish before the next replan"),
        ("change_complete", "Condition changes  /  complete plans"),
        ("change_with_stops", "Condition changes  /  include stops"),
    ]
    width = 0.665 / len(data)
    for i, (stage, info) in enumerate(data.items()):
        x = 0.296 + i * width
        ax = fig.add_axes([x, 0.307, width - 0.044, 0.423])
        ax.set_xlim(-0.065, 1.07)
        ax.set_xticks([0, 0.25, 0.50, 0.75, 1.0], ["0", ".25", ".50", ".75", "1"])
        ax.tick_params(axis="x", labelsize=9.1, pad=4)
        ax.set_xlabel("Average precision", size=9.25)
        ax.set_ylim(-0.53, 3.54)
        ax.set_yticks([], [])
        ax.grid(axis="x", color=GRID, lw=0.85)
        fig.text(x, 0.767, NAMES[stage], size=11.4, weight="bold")
        for j, (key, label) in enumerate(rows):
            y = 3 - j
            if i == 0:
                ax.text(-0.117, y, label, weight="bold", size=9.6, ha="right", va="center", clip_on=False)
            v = info["transfer"][key]
            if not v["events"]:
                ax.text(0.5, y, "No positive examples", ha="center", size=8.85)
                continue
            old = v["before"]["ap"]
            new = v["after"]["ap"]
            ax.plot([old, new], [y, y], c=SLATE, lw=1.65, zorder=2)
            for val, col, mark in [(old, CLAY, "D"), (new, TEAL, "o")]:
                ax.scatter(val, y, marker=mark, c=col, s=48, edgecolor="white", lw=0.7, zorder=4)
            ax.text(0.5, y + 0.246, f"{old:.3f}  →  {new:.3f}", ha="center", size=9.1, weight="bold")
            ax.text(
                0.50, y - 0.30, f"{v['events']:,} / {v['queries']:,}", ha="center", size=8.6, color=SLATE
            )
    keys(fig, [("◆", CLAY, "Baseline"), ("●", TEAL, "With forecast evidence")], 0.292, 0.167, 0.144)
    fig.text(
        0.032,
        0.105,
        "Counts show events / eligible opportunities. Finish tests already have the observed state, first command and opening frame.",
        size=9.15,
    )
    fig.text(
        0.032,
        0.064,
        "The complete-plan test controls for eight commands and decoded hand motion. The last row uses a visual change detector and retains early stops.",
        size=9.15,
        color=SLATE,
    )
    fig.text(
        0.032,
        0.026,
        "Targets, training and coverage differ by row. These comparisons measure prediction of the execution, without certifying the content of the video.",
        size=9.15,
        color=SLATE,
    )
    save(fig, folder, "prediction")


def branches(z, folder):
    fig = header(
        "Correct assignment can coexist with a poor estimate of distance",
        "New paired predictions from identical inputs. Later requests overrepresent sites where the original run changed a goal condition.",
        5.65,
    )
    panels = [
        (0.157, "A   Correct assignment", (0.44, 1.04), "Correct pairing (%)"),
        (0.444, "B   Separation", (-0.04, 1.1), "RMS separation (pixels)"),
        (0.723, "C   Gain over zero", (-0.515, 0.285), "Reduction in squared error (px²)"),
    ]
    names = list(POLICIES.values())
    for i, (x, title, limits, unit) in enumerate(panels):
        width = 0.219 if i < 2 else 0.24
        ax = fig.add_axes([x, 0.303, width, 0.422])
        fig.text(x, 0.758, title, size=11.5, weight="bold")
        ax.set_xlim(*limits)
        ax.set_ylim(-0.57, 4.56)
        ax.set_yticks(range(4, -1, -1), names if i == 0 else [])
        ax.tick_params(labelsize=9.3, pad=5)
        ax.grid(axis="x", lw=0.76, color=GRID)
        ax.set_xlabel(unit, size=9.4)
        if i == 0:
            ax.set_xticks([0.5, 0.625, 0.75, 0.875, 1.0], ["50", "62.5", "75", "87.5", "100"])
            ax.axvline(0.5, ls="--", color=SLATE, lw=1.0)
        elif i == 2:
            ax.axvline(0, color=SLATE, lw=1.0)
            ax.set_xticks([-0.5, -0.25, 0, 0.25])
        for j, m in enumerate(POLICIES):
            early = z[m + "/initial"]["local"]["summary"]
            late = z[m + "/later"]["local"]["summary"]
            y = 4 - j
            src = [
                (early["hit"], late["hit"]),
                (late["forecast_rms"], late["executed_rms"]),
                (late["raw"], late["gain"]),
            ][i]
            if i:
                ax.plot([q["value"] for q in src], [y, y], lw=2.6, c=GRID)
            for k, (q, marker, col) in enumerate(zip(src, ["D", "o"], [CLAY, TEAL])):
                yy = y if i else y + 0.125 - 0.25 * k
                if not i or (i == 2 and k):
                    ax.plot(q["ci95"], [yy, yy], color=col, lw=1.35)
                ax.scatter(q["value"], yy, c=col, marker=marker, ec="white", lw=0.65, s=39, zorder=3)
        v1, v2 = [("First", "Later"), ("Forecast", "Execution"), ("Raw", "Rescaled")][i]
        keys(fig, [("◆", CLAY, v1), ("●", TEAL, v2)], x, 0.166, 0.108)
    fig.text(
        0.032,
        0.087,
        "A compares the first and later requests. B and C cover later requests only. Rescaling estimates a single multiplier on the other nine tasks.",
        size=9.25,
    )
    fig.text(
        0.032,
        0.041,
        "The dashed line marks chance. Bars resample starts within tasks. Rescaling is exploratory.  * The image is a diagnostic proxy.",
        size=9.25,
        color=SLATE,
    )
    save(fig, folder, "branches")


def compare_readers(data, folder):
    cohort = data["matched"]["native"]["all"]
    rows = cohort["methods"]
    pos = rows["history"]["pos"]
    fig = header(
        "A high score at the stop can hide errors one command earlier",
        "Eight matched camera views. Replace only the last view to compare a successful stop with its immediate predecessor.",
        6.08,
    )
    items = [
        ("history", "Local history"),
        ("conjunction", "Local conjunction"),
        ("single", "Local single query"),
        ("robometer", "Robometer 4B"),
        ("roboprogress", "RoboProgress 4B"),
        ("roboreward", "RoboReward 4B"),
    ]
    panels = [
        ("ba", "A   Stop classification", f"Balanced accuracy, n = {cohort['cases']}"),
        ("matched_rank", "B   Stop scored higher", f"Pair ordering, n = {pos}"),
        ("both", "C   Both calls correct", f"Successful episodes, n = {pos}"),
    ]
    for col, (key, title, desc) in enumerate(panels):
        left = 0.155 + 0.28 * col
        fig.text(left, 0.788, title, size=11.55, weight="bold")
        fig.text(left, 0.743, desc, color=SLATE, size=9.55)
        ax = fig.add_axes([left, 0.279, 0.196, 0.428])
        ax.set_xlim(-0.025, 1.025)
        ax.set_ylim(-0.55, 5.55)
        ax.grid(axis="x", color=GRID, lw=0.75)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100%"])
        ax.set_yticks(range(5, -1, -1), [name for _, name in items] if col == 0 else [])
        ax.tick_params(labelsize=9.3, pad=5)
        ax.axhline(2.5, lw=1, c=GRID, zorder=1)
        if key != "both":
            ax.axvline(0.5, lw=0.8, ls="--", c=SLATE)
        for j, (reader, _) in enumerate(items):
            row = rows[reader]
            value = row[key]
            lo, hi = row["bootstrap"][key]["ci95"]
            color = TEAL if j < 3 else BLUE
            ax.plot([lo, hi], [5 - j] * 2, lw=2.2, c=color, solid_capstyle="round", zorder=3)
            ax.scatter(
                value,
                5 - j,
                s=43,
                marker="o" if j < 3 else "D",
                c=color,
                lw=0.7,
                edgecolors="white",
                zorder=4,
            )
            label = f"{value:.1%}"
            if key == "both":
                label += f" ({row['hard_pair']['both_correct']})"
            ax.text(1.055, 5 - j, label, color=color, size=9.2, va="center")
    fig.text(
        0.032,
        0.167,
        "A uses successes and timeouts. B awards half credit for ties. C requires rejecting the prior frame and accepting the stop. Counts in parentheses.",
        size=9.25,
    )
    fig.text(
        0.032,
        0.115,
        "Bars show 95% intervals from resampling matched starts within task. Each method uses its default rule. Local readers have task-specific supervision.",
        size=9.25,
        color=SLATE,
    )
    fig.text(
        0.032,
        0.063,
        "The episodes and source images are shared. Pretraining, task information and use of history differ. The comparison uses executed trajectories only.",
        size=9.25,
        color=SLATE,
    )
    save(fig, folder, "readers")


def threshold_chart(total, sensitivity, folder):
    fig = header(
        f"The tracking filter raises the apparent gain by {total['kept_cells_mean']['track_gain'] - total['all_cells_mean']['track_gain']:.2f} pixels",
        f"First two draws across five policies. The filter looks at real video after the prediction. All {total['episodes']} episodes contribute at each cutoff.",
        6.02,
    )
    fig.text(0.04, 0.789, "A   Vary the real tracking tolerance", size=11.6, weight="bold")
    fig.text(0.58, 0.789, "B   Gain components at the 2 px cutoff", size=11.6, weight="bold")
    sweep = [*total["thresholds"], total["weighted"]]
    ax = fig.add_axes([0.082, 0.287, 0.421, 0.449])
    ax.set_ylim(-0.25, 1.65)
    ax.set_xlim(-0.45, 5.5)
    ax.axhline(0, lw=1, ls="--", color=SLATE)
    ax.axvspan(0.68, 1.32, color="#eef0f6", zorder=0)
    ax.set_xticks(
        range(len(sweep)),
        [str(x.get("limit_px", "All")) + "\n" + format(x["windows"], ",d") for x in sweep],
    )
    ax.set_yticks([0, 0.4, 0.8, 1.2, 1.6])
    ax.set_ylabel("Gain over pose lookup (px)", size=9.5)
    ax.grid(axis="y", lw=0.7, color=GRID)
    ax.tick_params(labelsize=9.2, pad=5)
    for k, col, sym, shift in [("track_gain", CLAY, "o", -0.036), ("local_gain", TEAL, "s", 0.036)]:
        mu = [r["mean"][k] for r in sweep]
        x = [i + shift for i in range(len(sweep))]
        low = [m - r["ci95"][k][0] for m, r in zip(mu, sweep)]
        hi = [r["ci95"][k][1] - m for m, r in zip(mu, sweep)]
        ax.errorbar(
            x,
            mu,
            yerr=[low, hi],
            color=col,
            elinewidth=1.3,
            capsize=3,
            lw=1.75,
            marker=sym,
            ms=6,
            markeredgewidth=0.8,
            zorder=3,
        )
    keys(fig, [("●", CLAY, "CoTracker"), ("■", TEAL, "Local displacement")], 0.151, 0.162, 0.108)
    full = total["all_cells_mean"]
    kept = total["kept_cells_mean"]
    terms = [
        ("Reference gap", full["track_gap"] - kept["track_gap"]),
        ("Track agreement", full["tracked"] - kept["tracked"]),
        ("Lookup error", kept["lookup"] - full["lookup"]),
        ("Net change", kept["track_gain"] - full["track_gain"]),
    ]
    ax = fig.add_axes([0.7, 0.354, 0.21, 0.38])
    ax.set_xlim(-0.10, 1.11)
    ax.set_ylim(-0.57, 3.57)
    ax.axvline(0, color=GRID, lw=1.4, zorder=1)
    ax.set_yticks(range(3, -1, -1), [k for k, v in terms])
    ax.tick_params(labelsize=9.4, pad=5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="x", lw=0.75, color=GRID)
    ax.set_xlabel("Contribution to tracked gain (px)", size=9.5, labelpad=8)
    for j, (name, value) in enumerate(terms):
        ax.barh(3 - j, value, height=0.38, color=CLAY if j == 3 else BLUE)
        ax.text(max(value, 0) + 0.04, 3 - j, f"{value:+.3f}", va="center", size=9.4, weight="bold")
    r = sensitivity["alternate_render"]
    fig.text(0.58, 0.206, "Changing appearance with motion fixed changed eligibility", size=9.4)
    fig.text(
        0.58,
        0.166,
        f"in {r['switches']:,} of {r['n']:,} intervals, versus {r['repeat']} with the same appearance.",
        size=9.4,
    )
    fig.text(
        0.032,
        0.086,
        "A shows the cutoff in pixels and retained interval count. Bars give 95% intervals across starts within task. Positive gains favor the forecast.",
        size=9.35,
        color=SLATE,
    )
    fig.text(
        0.032,
        0.044,
        "B partitions the shift in gain by changing the reference from camera track to simulator projection. The three terms add up by construction.",
        size=9.35,
        color=SLATE,
    )
    save(fig, folder, "filter")


def population_plot(support, panels, folder):
    fig = header(
        "Does matching each score to its goal help prediction?",
        "OpenWAM and LingBot-VA. Compare assigned scores with scores sorted by value. Each row changes which plans count.",
        6.24,
    )
    labels = {
        "complete": "Complete windows",
        "observed": "All observed at +8",
        "eligible": "Include early stops",
    }
    rows = []
    for stage in panels:
        block = support[stage]["familiar"]["transfer"]["groups"]
        for name in ["complete"] if stage == "primary" else labels:
            rows.append((stage, name, block[name]))
    axis = [0.68, 0.241, 0.28, 0.505]
    ax = fig.add_axes(axis)
    ymin, ymax = -0.5, len(rows) - 0.5
    ax.set_ylim(ymin, ymax)
    ax.set_yticks([])
    ax.axvline(0, c=INK, lw=1)
    ax.grid(axis="x", lw=0.6, color=GRID)
    ax.tick_params(labelsize=9, pad=6)
    ax.locator_params(axis="x", nbins=5)
    for x, label, side in (
        (0.032, "Panel", "left"),
        (0.168, "What enters", "left"),
        (0.427, "Changes / queries", "right"),
        (0.51, "Assigned", "right"),
        (0.586, "Sorted", "right"),
        (0.651, "Gap", "right"),
        (0.82, "AP gap and uncertainty", "center"),
    ):
        fig.text(x, 0.79, label, weight="bold", ha=side, size=10.1)
    bound = 0.1
    for i, (stage, name, obs) in enumerate(rows):
        level = len(rows) - 1 - i
        h = axis[1] + ((level - ymin) / (ymax - ymin)) * axis[3]

        def label(x, txt, align="right", color=INK, bold=False):
            fig.text(
                x,
                h,
                txt,
                size=9.8,
                va="center",
                ha=align,
                weight="bold" if bold else "normal",
                color=color,
            )

        if name == "complete":
            label(0.032, NAMES[stage], "left", INK, True)
            if i:
                fig.add_artist(
                    mpl.lines.Line2D(
                        [0.032, 0.965], [h + axis[3] / len(rows) / 2] * 2, lw=0.65, color=GRID
                    )
                )
        label(0.168, labels[name], "left", SLATE)
        label(0.427, f"{obs['events']:,} / {obs['n']:,}")
        v = obs["difference"]["anonymous"]
        assigned, sorted_ap = (obs["methods"][k]["ap"] for k in ["ordered", "anonymous"])
        if assigned is None or sorted_ap is None:
            label(0.651, "No changes in this set", "right", SLATE)
            continue
        label(0.51, f"{assigned:.3f}")
        label(0.586, f"{sorted_ap:.3f}")
        value = v["ap"]
        color = TEAL if value >= 0 else CLAY
        label(0.651, f"{value:+.3f}", "right", color, True)
        fresh = stage == "fresh"
        band = v["omit_task" if fresh else "ci95"]["ap"]
        if band:
            ax.plot(band, [level] * 2, lw=2, c=color, ls=":" if fresh else "-", solid_capstyle="round")
        bound = max(bound, abs(value), *map(abs, band or []))
        ax.plot(
            value,
            level,
            marker="D" if fresh else "o",
            color=color,
            ms=6.8,
            markeredgecolor="white",
            mew=0.8,
        )
    ax.set_xlim(-1.12 * bound, 1.12 * bound)
    fig.text(
        0.032,
        0.134,
        "Positive gaps favor assigned scores over sorted scores. Both fits knew the task, subject and destination. The first two draws only support complete windows.",
        color=SLATE,
        size=9.22,
    )
    fig.text(
        0.032,
        0.091,
        "Within each follow-up, add observed short plans, then successful earlier stops. We carry success forward without generating a new observation.",
        color=SLATE,
        size=9.22,
    )
    fig.text(
        0.032,
        0.048,
        "Solid lines give 95% intervals over starts within task. Dotted lines give the range after omitting each task. This sensitivity analysis is exploratory.",
        color=SLATE,
        size=9.22,
    )
    save(fig, folder, "support")


def timing_chart(data, folder):
    fig = header(
        "Does the forecast distinguish an early finish from a late one?",
        "Only plans ending in success within eight commands enter. Pick the half with the larger rise in the visual goal score.",
        5.84,
    )
    keys(
        fig,
        [("●", TEAL, "Forecast"), ("◆", SLATE, "Always pick the more frequent half in that row")],
        0.032,
        0.79,
        0.124,
    )
    labels = dict(POLICIES, all="Pooled plans")
    for j, (stage, record) in enumerate(data.items()):
        x = 0.178 + 0.281 * j
        fig.text(x, 0.711, NAMES[stage], size=11.3, weight="bold")
        fig.text(x + 0.243, 0.711, "Credit / n", size=9.5, color=SLATE, ha="right")
        ax = fig.add_axes([x, 0.235, 0.171, 0.448])
        ax.set_xlim(-0.028, 1.028)
        ax.set_ylim(-0.53, 5.59)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
        ax.set_yticks(list(range(5, -1, -1)), list(labels.values()) if j == 0 else [""] * 6)
        ax.tick_params(axis="x", labelsize=9.1, pad=3)
        ax.tick_params(axis="y", labelsize=10.1, pad=12)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.axvline(0.5, color=SLATE, ls="--", lw=1, zorder=1)
        ax.axhline(0.55, color=GRID, lw=0.8)
        for i, name in enumerate(labels):
            y = 5 - i
            row = record[name]["matched_timing"].get("8")
            if not row:
                ax.text(1.43, y, "—", ha="right", va="center")
                continue
            obs = row["clip"]["direct"]
            n = sum(row["bin_counts"])
            reference = max(row["bin_counts"]) / n
            rate = obs["rank"]
            ax.plot([reference, rate], [y, y], color=GRID, lw=3.4, zorder=2)
            ax.scatter([reference], [y], s=41, color=SLATE, marker="D", zorder=3)
            ax.scatter([rate], [y], s=67, fc=TEAL, ec="white", marker="o", lw=1.0, zorder=4)
            ax.text(
                1.485,
                y,
                f"{obs['wins'] + 0.5 * obs['ties']:g} / {n}",
                ha="right",
                va="center",
                weight="bold" if name == "all" else "normal",
                size=9.8,
            )
    fig.text(0.432, 0.14, "Correct half (%)", color=SLATE, size=9.9)
    fig.text(
        0.032,
        0.085,
        "Early covers commands 1–4 and late covers 5–8. Ties earn half credit. Each eligible plan contributes once. The grey marker uses the observed class balance.",
        color=SLATE,
        size=9.15,
    )
    fig.text(
        0.032,
        0.042,
        "This comparison conditions on success. It cannot detect whether a task will finish. The last panel adds one start per task. * Diagnostic visual proxy.",
        color=SLATE,
        size=9.15,
    )
    save(fig, folder, "timing")


def render(numbers, output, panels):
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": SLATE,
            "xtick.color": SLATE,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.axisbelow": True,
            "axes.formatter.useoffset": False,
        }
    )
    motion({k: read(numbers, k + "-motion") for k in panels}, output)
    forecast = {k: read(numbers, k + "-prediction") for k in panels}
    compare(forecast, output)
    timing_chart(forecast, output)
    branches(read(numbers, "branch_comparison")["pairs"], output)
    compare_readers(read(numbers, "external"), output)
    sensitivity = read(numbers, "sensitivity")
    threshold_chart(read(numbers, "primary-motion")["total"], sensitivity, output)
    population_plot(sensitivity["outcome_support"], panels, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "rebuilt")
    render(ROOT / "numbers", parser.parse_args().out, list(NAMES))
